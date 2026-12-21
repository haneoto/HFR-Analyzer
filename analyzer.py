"""High-frame-rate (HFR) video forensic analysis engine.

Implements a low-cost to high-confidence pipeline:
  Stage 1: Container & stream metadata (ffprobe)
  Stage 2: Full-episode packet & keyframe forensics (zero decode)
  Stage 3: Sampled pure-active scene pixel forensics (KF-aligned, unscaled crop)
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Optional

import numpy as np

# Prevent console windows from flashing on Windows when spawning ffmpeg/ffprobe
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

# Display/key values for candidate source rates.  NTSC rates are rational:
# 24000/1001, 30000/1001 and 60000/1001.  Phase maths uses the exact fractions
# below so a 59.94 output does not drift against its own candidate grid.
NTSC_24 = 24000 / 1001
NTSC_30 = 30000 / 1001
NTSC_60 = 60000 / 1001
CANDIDATE_FPS = [23.976, 24.0, 24.975, 25.0, 25.025, 29.97, 30.0, 50.0, 59.94, 60.0]
_EXACT_CANDIDATE_HZ = {23.976: NTSC_24, 29.97: NTSC_30, 59.94: NTSC_60}
# Physical HEVC Main 10 skip-frame packet floor sits at ~80-180 B regardless of bitrate
DUP_PKT_BYTES = 200
# Duplicate pictures can also be carried by a cheap forward-referenced B frame a little
# above 200 B (observed up to ~310 B) followed by the large reference original.  Screening
# therefore looks for a *one-sided* tiny-packet population on either parity, not only odd<200.
HOLD_PKT_BYTES = 350
HOLD_PKT_HEAVY_PCT = 70.0
HOLD_PKT_OTHER_MAX_PCT = 10.0
HOLD_PKT_MIXED_PCT = 25.0
HOLD_PKT_MIXED_OTHER_MAX_PCT = 20.0
HOLD_PKT_SCREEN_PCT = 50.0
HOLD_PKT_SCREEN_OTHER_MAX_PCT = 20.0
# Decoded pixel cadence: a held frame is nearly identical to its predecessor.
HOLD_PIX_MAE = 0.05
HOLD_PIX_ACTIVE_MAE = 0.25
# A held picture is not bit-exact: HEVC Main10 at broadcast bitrates leaves ~0.1-0.4
# grey-level MAE on a duplicated frame (observed 0.02-0.20 at 640x360 luma).  The
# 0.05 floor only catches near-lossless encodes, so hold detection also accepts an
# absolute duplicate test: the held parity is dominated by near-zero differences
# (< HOLD_PIX_SCREEN_MAE) while the other parity is genuinely moving.
HOLD_PIX_SCREEN_MAE = 1.0
HOLD_PIX_SCREEN_RATE = 0.75
# The opposite parity may still hold on slow-motion shots (observed 0.55 of even
# frames under 1.0 while every odd frame repeated), so the guard only has to keep
# genuinely static shots -- where both parities sit near 1.0 -- out of the class.
HOLD_PIX_SCREEN_OTHER_MAX = 0.70
SCENE_EVIDENCE_THRESHOLD = 3.5
SCENE_EVIDENCE_SELECTIVITY = 1.8
# A miniGOP even/odd offset layer whose median packet sizes differ by >=2x is
# strong enough to create a 25 Hz sharpness/HF cadence by itself (I/P reference
# layers vs cheap B layers).  Weak layer contrast (e.g. ~1.1x) cannot explain
# a full 25 Hz sharpness pulse on its own.
LAYER_PACKET_CONTRAST_STRONG = 2.0


def find_binary(name: str) -> Optional[str]:
    """Find ffmpeg/ffprobe in PATH, then next to the executable/app directory."""
    found = shutil.which(name)
    if found:
        return found
    exe = name + (".exe" if os.name == "nt" else "")
    roots = [os.path.dirname(os.path.abspath(__file__))]
    if getattr(sys, "frozen", False):
        roots.insert(0, os.path.dirname(os.path.abspath(sys.executable)))
    for root in roots:
        candidate = os.path.join(root, exe)
        if os.path.isfile(candidate):
            return candidate
    return None


def parse_frac(val: str) -> float:
    if not val or val == "0/0":
        return 0.0
    if "/" in val:
        a, b = val.split("/", 1)
        bf = float(b)
        return float(a) / bf if bf else 0.0
    return float(val)


def _rate_fraction(val: str) -> Optional[Fraction]:
    """Parse an ffprobe rational frame rate without throwing away 1001."""
    if not val or val in ("0/0", "N/A"):
        return None
    try:
        if "/" in val:
            a, b = val.split("/", 1)
            rate = Fraction(int(a), int(b))
        else:
            rate = Fraction(val).limit_denominator(1000000)
    except (ValueError, ZeroDivisionError):
        return None
    return rate if rate > 0 else None


def frame_indices_from_pts(pts, fps_rate: float) -> np.ndarray:
    """Map presentation timestamps to frame indices with the exact rational rate.

    ``round(pts * 59.94)`` drifts from the real 60000/1001 grid and collides at
    frame 500001 (~2h19m).  Callers should pass ``60000 / 1001`` for NTSC.
    """
    return np.rint(np.asarray(pts, dtype=np.float64) * float(fps_rate)).astype(np.int64)


def _candidate_hz(display_rate: float) -> float:
    """Return the exact frequency behind a rounded candidate-rate key."""
    return _EXACT_CANDIDATE_HZ.get(display_rate, display_rate)


def _is_ntsc_60(fps: float) -> bool:
    """True for the 59.94 (60000/1001) output family."""
    return abs(fps - 59.94) < 0.02


def _scene_fft_probe_hz(fps: float) -> tuple[float, float, float]:
    """Source-rate probes (24/25/30 slots) for the scene pixel FFT.

    59.94 output uses 23.976 / 25 / 29.97: probing 30.0 Hz would exceed the
    29.97 Hz Nyquist limit and fft_snr() would silently return zero.
    """
    if _is_ntsc_60(fps):
        return NTSC_24, 25.0, NTSC_30
    return 24.0, 25.0, 30.0


def _gop_harmonic_index(hz: float, fps: float, mini_gop: int) -> int:
    """Which miniGOP harmonic hz sits on (0 = not a harmonic).

    Packet-size periodicity comes from the encoder B-pyramid, whose spectrum
    peaks at ``fps / miniGOP`` and its multiples.  A source-rate probe landing
    on one of those bins carries no independent evidence, so callers must
    report it as a GOP harmonic instead of an "independent peak".
    """
    if mini_gop < 2 or fps <= 0 or hz <= 0:
        return 0
    step = fps / float(mini_gop)
    if step <= 0:
        return 0
    # Tolerance is half a harmonic step capped at 0.6 Hz: wide enough for the
    # rounded 24/25/29.97 probe labels, narrow enough to keep neighbours apart.
    tol = min(0.6, step * 0.5)
    k = int(round(hz / step))
    if k < 1:
        return 0
    return k if abs(hz - k * step) <= tol else 0


def chi_square_uniform(counts: list[int]) -> float:
    total = sum(counts)
    k = len(counts)
    if total == 0 or k == 0:
        return 0.0
    exp = total / k
    return sum((c - exp) ** 2 / exp for c in counts)


def _is_nyquist(hz: float, fs: float) -> bool:
    """True when hz sits on the Nyquist bin of a fs-sampled spectrum.

    At 50 fps the 25 Hz probe *is* the Nyquist bin.  That bin is a single real
    value equal to |sum((-1)^n x[n])|: it aggregates every odd/even alternation
    in the signal instead of isolating a narrow band, so a high value there is
    not evidence of a 25 Hz periodic peak.
    """
    return fs > 0 and abs(hz - fs / 2.0) <= 0.05


def _nyquist_is_broadband_aggregate(sig: np.ndarray, fs: float, shoulder_ratio: float = 4.0) -> bool:
    """Distinguish a real narrow peak at Nyquist from a broadband odd/even term.

    The Nyquist bin itself cannot tell the two apart, but its immediate
    neighbour can.  A genuine 25 Hz periodicity lifts the bin just below Nyquist
    into a clear shoulder; a pure odd/even alternation leaves it at the floor.

    Measured on real samples:
      * narrow peak  (25 Hz strongest bin, rising slope): neighbour = 13.3x floor
      * broadband    (25 Hz only rank 12, flat tail)    : neighbour =  1.04x floor

    Returns True when the neighbour stays near the background, i.e. the Nyquist
    value is an aggregate rather than the tip of a narrow peak.
    """
    s = np.asarray(sig, dtype=np.float64)
    if len(s) < 64 or fs <= 0:
        return False
    sp = np.abs(np.fft.rfft(s - np.mean(s)))
    fq = np.fft.rfftfreq(len(s), d=1.0 / fs)
    if len(sp) < 8:
        return False
    nyq = fs / 2.0
    df = float(fq[1] - fq[0]) if len(fq) > 1 else 0.0
    band = (fq > nyq * 0.85) & (fq < nyq - 4.0 * df)
    bg = float(np.median(sp[band])) if np.any(band) else float(np.median(sp))
    if bg <= 0:
        return False
    # The bin immediately below Nyquist is the decisive one: a narrow peak always
    # leaves a shoulder there, a broadband aggregate does not.
    shoulder = float(sp[-2])
    return shoulder < bg * shoulder_ratio


def fft_snr(sig: np.ndarray, fs: float, target_hz: float) -> float:
    """Compute local FFT SNR around target_hz (handles Nyquist bin properly)."""
    # The Nyquist band below is +-0.05 Hz wide.  A rounded display rate (59.94)
    # is 6e-5 Hz below the exact 60000/1001 Nyquist, so allow the same tolerance
    # here or the exact NTSC_30 probe (29.97003 Hz) silently returns zero.
    if len(sig) < 16 or target_hz <= 0 or target_hz > fs / 2.0 + 0.05:
        return 0.0
    s = np.asarray(sig, dtype=np.float64)
    s = s - np.mean(s)
    sp = np.abs(np.fft.rfft(s))
    fq = np.fft.rfftfreq(len(s), d=1.0 / fs)
    nyq = fs / 2.0

    # Nyquist bin (single real-valued bin at sp[-1])
    if abs(target_hz - nyq) < 0.05:
        bg_mask = (fq > max(1.0, nyq - 3.0)) & (fq < nyq - 0.4)
        bg = float(np.median(sp[bg_mask])) if np.any(bg_mask) else 1e-9
        return float(sp[-1] / (bg + 1e-9))

    # Narrow peak window proportional to frequency resolution
    df = fq[1] - fq[0] if len(fq) > 1 else 0.1
    half_win = max(0.05, min(0.25, 2.0 * df)) if len(sig) > 5000 else max(0.15, 1.5 * df)
    mask = np.abs(fq - target_hz) <= half_win
    bg_mask = (np.abs(fq - target_hz) > max(0.4, half_win * 2.5)) & (np.abs(fq - target_hz) < 2.5)
    if not np.any(mask) or not np.any(bg_mask):
        return 0.0
    peak = float(np.max(sp[mask]))
    bg = float(np.median(sp[bg_mask]))
    return peak / (bg + 1e-9)


def _step_phase_scores(pts: np.ndarray) -> dict[float, float]:
    """Phase concentration of consecutive PTS differences.

    A cut on a fixed low-fps grid may have its absolute phase reset between
    segments.  Differencing consecutive cut timestamps removes that absolute
    phase: intervals that stay on the same grid remain concentrated.

    A perfectly regular interval (e.g. a fixed encoder GOP) makes this score
    exactly 1.0 for every candidate frequency; callers must gate with
    ``_step_phase_usable`` before treating it as evidence.
    """
    dt = np.diff(np.asarray(pts, dtype=np.float64))
    if len(dt) == 0:
        return {fps_c: 0.0 for fps_c in CANDIDATE_FPS}
    return {
        fps_c: float(abs(np.mean(np.exp(2j * np.pi * _candidate_hz(fps_c) * dt))))
        for fps_c in CANDIDATE_FPS
    }


def _step_phase_usable(pts: np.ndarray) -> bool:
    """True when consecutive cut intervals vary enough for R_step to be meaningful."""
    dt = np.diff(np.asarray(pts, dtype=np.float64))
    if len(dt) < 3:
        return False
    if float(np.std(dt)) <= 0.01:
        return False
    return len(np.unique(np.round(dt, 3))) >= 3


def _detect_fixed_gops(kf_diffs: np.ndarray) -> list[int]:
    """Dominant repeated keyframe intervals (encoder GOP), any frame length.

    Not limited to multiples of 24/25/30: a regular 45-frame GOP is still an
    encoder period and must not feed keyframe phase statistics.
    """
    if len(kf_diffs) == 0:
        return []
    gop_counts = Counter(int(d) for d in kf_diffs)
    return sorted(
        k for k, v in gop_counts.items()
        if k > 0 and v >= max(15, int(len(kf_diffs) * 0.08))
    )


def _kf25_chain_rate(kf_frames: np.ndarray) -> float:
    """Share of consecutive cut intervals valid for a 25->60 frame cadence.

    Five source slots occupy 12 output frames (60/25 = 2.4).  Two cuts on the
    same (possibly shifted) 25fps coset can differ, modulo 12, by any residue
    except 1 / 6 / 11.  A phase reset between segments does not affect the
    within-segment intervals, so this rate survives global phase dilution.
    """
    if len(kf_frames) < 2:
        return 0.0
    d = np.mod(np.diff(np.asarray(kf_frames, dtype=np.int64)), 12)
    return float(np.mean(~np.isin(d, (1, 6, 11))))


def _has_phase_reset_locked_25(n_keyframes: int, r25_step: float, chain25: float) -> bool:
    """Conservative gate for 25->60 cadence whose absolute phase resets."""
    return n_keyframes >= 40 and r25_step >= 0.45 and chain25 >= 0.92


@dataclass
class SceneResult:
    start_sec: float
    frame_start: int
    n_frames: int
    n_keyframes: int
    dup_lt_005: int
    dup_lt_020: int
    zero_even_rate: float
    zero_odd_rate: float
    med_pkt_even: float
    med_pkt_odd: float
    pkt_ratio: float
    mae_med: float
    mae_even: float
    mae_odd: float
    mae_ratio: float
    lap_diff_ratio: float
    lin_res_ratio: float
    sharp_even: float
    sharp_odd: float
    sharp_ratio: float
    hf_even: float
    hf_odd: float
    hf_ratio: float
    fft_sharp_25: float
    fft_hf_25: float
    fft_mae_25: float
    fft_sharp_24: float
    fft_hf_24: float
    fft_mae_24: float
    fft_sharp_30: float
    fft_hf_30: float
    fft_mae_30: float
    gop_breakdown: list[tuple[int, float, float, float]] = field(default_factory=list)  # (off, med_KB, med_hf, med_sh)
    # "", "even"/"odd" (2-frame parity hold) or "pulldown" (repeating 5-frame 2:3 hold cadence)
    hold_kind: str = ""
    # Per output-frame-residue hold evidence for a 23.976/24 -> 59.94/60 2:3 pulldown:
    # zero rate of diff < HOLD_PIX_MAE and median diff for each residue mod 5.
    mod5_zero_rates: list[float] = field(default_factory=list)
    mod5_med_mae: list[float] = field(default_factory=list)
    # Share of frames whose difference to the previous frame stays under
    # HOLD_PIX_SCREEN_MAE.  Lossy duplicate pictures are not bit-exact, so this
    # absolute near-duplicate rate is the usable hold detector on broadcast encodes.
    dup_even_lt_1p0_rate: float = 0.0
    dup_odd_lt_1p0_rate: float = 0.0

    def fft_at(self, hz: float) -> tuple[float, float, float]:
        """Return (MAE, sharpness, HF-energy) FFT SNR at the diagnosed source rate."""
        # 23.976 / 29.97 share the storage slots of 24 / 30; probes are chosen
        # per output rate so 59.94 measures 29.97 at its Nyquist instead of 30.0.
        if abs(hz - 24.0) < 0.02 or abs(hz - 23.976) < 0.02:
            return self.fft_mae_24, self.fft_sharp_24, self.fft_hf_24
        if abs(hz - 30.0) < 0.02 or abs(hz - 29.97) < 0.02:
            return self.fft_mae_30, self.fft_sharp_30, self.fft_hf_30
        return self.fft_mae_25, self.fft_sharp_25, self.fft_hf_25


@dataclass
class AnalysisResult:
    path: str
    file_size_mb: float
    duration_sec: float
    codec: str
    profile: str
    width: int
    height: int
    pix_fmt: str
    r_frame_rate: str
    avg_frame_rate: str
    fps_nom: float
    has_b_frames: int
    bit_rate_mbps: float
    color_info: str
    total_packets: int
    pts_diff_med_ms: float
    is_cfr: bool

    # Keyframes
    total_keyframes: int
    non_gop_keyframes: int
    fixed_gop_intervals: list[int]
    kf_mod: dict[int, list[int]]
    kf_chi2: dict[int, float]
    kf_mod_non_gop: dict[int, list[int]]
    kf_chi2_non_gop: dict[int, float]
    kf_m2_switch_rate: float
    r_scores: dict[float, float]
    r_random_baseline: float
    chunk_mod12: list[tuple[float, float, list[int]]]  # (start_min, end_min, counts[12])

    # miniGOP & packet FFT
    mini_gop: int
    pkt_fft_freqs: list[float]
    pkt_fft_amps: list[float]
    pkt_fft_snr: dict[float, float]
    tiny_600_pct: float
    tiny_1k_pct: float

    # 2s window timeline (for duplication detection)
    win_times_min: list[float]
    win_dup_pct: list[float]
    win_pkt_ratio: list[float]
    win_active_pct: float
    win_heavy_dup_pct: float
    win_mixed_pct: float
    win_other_pct: float

    # Pixel scenes
    scenes: list[SceneResult] = field(default_factory=list)
    # Phase-reset-robust cadence evidence (see helpers above)
    r_step_scores: dict[float, float] = field(default_factory=dict)
    kf25_chain_rate: float = 0.0
    # True when the Nyquist bin is a broadband odd/even aggregate rather than a
    # narrow peak (only meaningful for 50 fps, where the 25 Hz probe is Nyquist).
    pkt_fft_nyquist_aggregate: bool = False
    # R / chi-square cut-point evidence is only meaningful with >=30 non-GOP cuts.
    # Fixed-GOP keyframes are never used as a fallback: their period aliases NTSC grids.
    r_scores_usable: bool = True

    # Verdict
    suspected_source_fps: float = 0.0
    verdict_code: str = "unknown"  # native | interp | hybrid | dup | non_hfr | uncertain
    verdict_title: str = ""
    verdict_confidence: str = ""
    verdict_explanation: str = ""
    verdict_caveat: str = ""
    analysis_mode: str = "deep"
    dup_pkt_thresh: int = DUP_PKT_BYTES
    tiny_dup_pct: float = 0.0
    hold_pkt_thresh: int = HOLD_PKT_BYTES
    win_hold_candidate_pct: float = 0.0


def _detect_mini_gop(pkts_decode: list[tuple[float, float, int, bool]], fps_nom: float) -> int:
    """Estimate miniGOP B-pyramid size from the reorder depth inside a GOP.

    The old heuristic looked only at the PTS jump right after a keyframe.  That
    breaks on encoders that put a short B frame first (observed: jumps of 1/3/5
    frames for a real B-pyramid of 4), reporting miniGOP=0 and disabling every
    GOP-harmonic correction downstream.

    A more robust signal is the maximum presentation reordering distance
    ``max(pts_index - dts_index)`` over a GOP: it equals the pyramid depth
    regardless of the order the packets are interleaved in.
    """
    if not pkts_decode:
        return 0

    # Primary: presentation reordering depth (pts - dts, in frames).
    depths = []
    for pts, dts, _size, _key in pkts_decode[:4000]:
        if dts is None:
            continue
        d = int(round((pts - dts) * fps_nom))
        if 0 <= d <= 16:
            depths.append(d)
    if depths:
        depth = max(depths)
        if depth in (2, 3, 4, 6, 8, 12, 16):
            return depth

    # Fallback: original keyframe-adjacent PTS jump heuristic.
    kf_indices = [i for i, p in enumerate(pkts_decode) if p[3]]
    jumps = []
    for ki in kf_indices[:25]:
        if ki + 1 < len(pkts_decode):
            dt = pkts_decode[ki + 1][0] - pkts_decode[ki][0]
            df = int(round(dt * fps_nom))
            if 1 <= df <= 16:
                jumps.append(df)
    if not jumps:
        return 0
    val, cnt = Counter(jumps).most_common(1)[0]
    if val in (2, 4, 8, 12, 16) and cnt >= max(2, len(jumps) // 3):
        return val
    return val if val in (2, 3, 4, 6, 8) else 0


def _read_metadata(ffprobe: str, path: str) -> dict:
    cmd = [
        ffprobe, "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        path,
    ]
    out = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace", creationflags=_CREATE_NO_WINDOW)
    return json.loads(out)


def _read_packets(
    ffprobe: str,
    path: str,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> list[tuple[float, float, int, bool]]:
    """Read all video packets in decode order: (pts_time, dts_time, size, is_key)."""
    cmd = [
        ffprobe, "-v", "quiet",
        "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,dts_time,size,flags",
        "-of", "csv=p=0",
        path,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_CREATE_NO_WINDOW,
    )
    pkts: list[tuple[float, float, int, bool]] = []
    assert proc.stdout is not None
    for idx, line in enumerate(proc.stdout):
        if cancel_check and (idx & 4095) == 0 and cancel_check():
            proc.terminate()
            proc.wait()
            raise InterruptedError("分析已取消")
        parts = line.strip().split(",")
        if len(parts) < 4:
            continue
        try:
            pts = float(parts[0])
            dts = float(parts[1]) if parts[1] != "N/A" else pts
            size = int(parts[2])
            is_key = "K" in parts[3]
            pkts.append((pts, dts, size, is_key))
        except ValueError:
            continue
    proc.wait()
    if proc.returncode != 0 and not pkts:
        raise RuntimeError("ffprobe 读取数据包失败，请确认文件未损坏。")
    return pkts


def _classify_packet_window(
    even_tiny_pct: float,
    odd_tiny_pct: float,
    med_even: float,
    med_odd: float,
    active_min_bytes: float,
) -> tuple[str, float, bool]:
    """Two-sided packet screening for a 2-second window.

    Encoding a held picture may produce the cheap copy on either presentation parity, and
    the following original frame can be a large packet.  The invariant is asymmetry: one
    parity is dominated by tiny packets while the other is not.  Windows where both sides
    are tiny are static/black-like and are deliberately not counted as frame duplication.

    Returns (category, plot_score_pct, sample_candidate).
    """
    e, o = float(even_tiny_pct), float(odd_tiny_pct)
    heavy_side = (e >= HOLD_PKT_HEAVY_PCT and o < HOLD_PKT_OTHER_MAX_PCT) or (
        o >= HOLD_PKT_HEAVY_PCT and e < HOLD_PKT_OTHER_MAX_PCT
    )
    if heavy_side:
        score = e if e >= o else o
        return "heavy", score, True

    mixed_side = (e >= HOLD_PKT_MIXED_PCT and o < HOLD_PKT_MIXED_OTHER_MAX_PCT) or (
        o >= HOLD_PKT_MIXED_PCT and e < HOLD_PKT_MIXED_OTHER_MAX_PCT
    )
    if mixed_side:
        score = e if e >= o else o
        candidate = (e >= HOLD_PKT_SCREEN_PCT and o < HOLD_PKT_SCREEN_OTHER_MAX_PCT) or (
            o >= HOLD_PKT_SCREEN_PCT and e < HOLD_PKT_SCREEN_OTHER_MAX_PCT
        )
        return "mixed", score, candidate

    # Symmetric noise floor: no one-sided tiny-packet population and both parities
    # carry real packet payload.  Both-high is static-like and stays in "other".
    if e < HOLD_PKT_MIXED_OTHER_MAX_PCT and o < HOLD_PKT_MIXED_OTHER_MAX_PCT and max(med_even, med_odd) > active_min_bytes:
        return "active", 0.0, False
    return "other", 0.0, False


def _scene_hold_kind(s: SceneResult) -> str:
    """Return parity ('even'/'odd') when decoded pixels show alternating holds.

    A hold needs both facts: the held parity is almost always identical to its predecessor,
    and the other parity is genuinely active.  Requiring both excludes native static shots
    and ordinary low-motion footage.
    """
    if s.n_frames < 40:
        return ""
    # Lossy duplicates are only *near* identical, so the 0.05 near-zero rate is a
    # weak detector on broadcast encodes (observed 0.1-0.5 on true holds).  Accept
    # a parity when most of its frames are within HOLD_PIX_SCREEN_MAE of the
    # previous frame while the opposite parity keeps moving.
    even_dup_rate = float(getattr(s, "dup_even_lt_1p0_rate", 0.0) or 0.0)
    odd_dup_rate = float(getattr(s, "dup_odd_lt_1p0_rate", 0.0) or 0.0)
    even_hold = (
        s.mae_ratio <= 0.30
        and s.mae_odd >= HOLD_PIX_ACTIVE_MAE
        and (
            (s.zero_even_rate >= 0.10 and s.zero_odd_rate < 0.15)
            or (even_dup_rate >= HOLD_PIX_SCREEN_RATE and odd_dup_rate < HOLD_PIX_SCREEN_OTHER_MAX)
        )
    )
    if even_hold:
        return "even"
    odd_hold = (
        s.mae_ratio >= 3.0
        and s.mae_even >= HOLD_PIX_ACTIVE_MAE
        and (
            (s.zero_odd_rate >= 0.10 and s.zero_even_rate < 0.15)
            or (odd_dup_rate >= HOLD_PIX_SCREEN_RATE and even_dup_rate < HOLD_PIX_SCREEN_OTHER_MAX)
        )
    )
    if odd_hold:
        return "odd"

    # 23.976/24 -> 59.94/60 2:3 pulldown repeats frames on a 5-frame cycle, so the
    # held frames land on both parities.  Accept it only when some mod-5 residues
    # are near-identical (holds) while the remaining residues carry real motion.
    zero5 = getattr(s, "mod5_zero_rates", []) or []
    med5 = getattr(s, "mod5_med_mae", []) or []
    if len(zero5) == 5 and len(med5) == 5:
        held = [r for r in range(5) if zero5[r] >= 0.60 and med5[r] < HOLD_PIX_MAE]
        moving = [r for r in range(5) if zero5[r] < 0.15 and med5[r] >= HOLD_PIX_ACTIVE_MAE]
        if len(held) >= 2 and len(moving) >= 1 and len(held) + len(moving) == 5:
            return "pulldown"
    return ""


def _clean_pixel_evidence(
    scenes: list,
    pure_scenes: list,
    mae_sym: bool,
    min_pure: int = 3,
) -> bool:
    """True when deep pixel sampling is consistent with native motion.

    Used when the keyframe-phase evidence is unavailable (fixed-GOP dominated
    file).  The pixel sample must cover at least 60% of the scenes as pure
    active motion with symmetric even/odd MAE; callers still handle holds and
    active low-difference scenes before calling this.
    """
    if not scenes:
        return False
    need = max(min_pure, math.ceil(len(scenes) * 0.6))
    return len(pure_scenes) >= need and bool(mae_sym)


def _pixels_contradict_interp(
    scenes: list,
    pure_scenes: list,
    avg_dup_pct: float,
    med_mae_25: float,
    sharp_hits: int,
) -> bool:
    """True when decoded pixels show NO interpolation signature at all.

    A keyframe grid locked to a low source rate only proves the material was
    *edited* on that timeline -- e.g. a 59.94 fps stream cut in a 29.97 fps
    project, or interlaced BD deinterlaced to 59.94p.  Those are native content
    on a low-rate grid, not interpolated frames.

    Interpolation leaves at least one of these traces:
      * repeated frames (a duplicated source frame),
      * a frame-difference rhythm at the source rate,
      * a sharpness/QP pulse at the source rate.
    With none of them the pixel evidence actively contradicts ``interp``, and
    the honest verdict is "needs review" rather than "interpolated".
    """
    if not scenes or not pure_scenes:
        # Without clean active scenes there is nothing to clear the file with.
        return False
    return (
        avg_dup_pct < 5.0
        and med_mae_25 < 2.0
        and sharp_hits == 0
    )


def _pixel_mae_symmetry(scenes: list) -> tuple[list, list, bool]:
    """Return ``(pure_scenes, symmetric_scenes, mae_symmetric)``.

    Smooth interpolation creates intermediate frames, so the motion on the two
    sides of each generated frame is similar and the even/odd MAE ratio stays
    near 1 while the 25 Hz MAE spectrum stays quiet.  A strong miniGOP layer
    alternates compressed/reference pictures instead and leaves an asymmetric
    MAE sequence (measured up to 3x between parities).
    """
    pure = [
        s for s in scenes
        if int(getattr(s, "dup_lt_005", 0) or 0) <= max(2, int((getattr(s, "n_frames", 0) or 0) * 0.02))
    ]
    n_pure = len(pure)
    sym = []
    for s in pure:
        ratio = float(getattr(s, "mae_ratio", 9.9))
        mae25 = getattr(s, "fft_mae_25", None)
        if mae25 is None:
            fft_at = getattr(s, "fft_at", None)
            if callable(fft_at):
                try:
                    mae25 = fft_at(25.0)[0]
                except Exception:  # pragma: no cover - defensive for partial test doubles
                    mae25 = 0.0
            else:
                mae25 = 0.0
        if 0.85 <= ratio <= 1.15 and float(mae25) < 2.5:
            sym.append(s)
    ok = (n_pure >= 2 and len(sym) >= max(2, math.ceil(n_pure * 0.6))) or (
        n_pure == 1 and len(sym) == 1
    )
    return pure, sym, ok


def _gop_layer_packet_contrast(scenes: list, mini_gop: int) -> float:
    """Median even/odd offset packet-size contrast across sampled scenes.

    ``gop_breakdown`` rows are (offset, median packet KB, median HF, median
    sharpness) relative to the last keyframe.  For an even miniGOP the even
    offsets are the reference/high-quality layer and the odd offsets the cheap
    B layer.  A ratio near 1 means the encoder is not strongly alternating
    quality by parity; >=2 means it is a plausible source of a 25 Hz pulse.
    """
    if mini_gop < 2 or mini_gop % 2:
        return 1.0
    ratios: list[float] = []
    for s in scenes:
        rows = getattr(s, "gop_breakdown", None) or []
        even = [float(r[1]) for r in rows if int(r[0]) % 2 == 0 and float(r[1]) > 0]
        odd = [float(r[1]) for r in rows if int(r[0]) % 2 == 1 and float(r[1]) > 0]
        if even and odd:
            e, o = float(np.mean(even)), float(np.mean(odd))
            if e > 0 and o > 0:
                ratios.append(max(e, o) / min(e, o))
    return float(np.median(ratios)) if ratios else 1.0


def _sharpness_evidence_policy(
    scenes: list,
    fps: float,
    mini_gop: int,
    pure_scenes: list | None = None,
    mae_sym: bool | None = None,
) -> dict:
    """Decide whether a 25 Hz sharpness cadence may count as interp evidence.

    The cadence alone is not proof: 50 fps HEVC with an even miniGOP puts 25 Hz
    on a GOP harmonic, and when every keyframe has the same parity the even/
    odd offset layers alias one-to-one onto absolute parity.  A strong layer
    contrast then produces a 25 Hz square wave with no interpolation at all.

    Keep the sharpness evidence only when it survives two independent checks:
      * ``mae_symmetric`` -- smooth in-between frames leave adjacent motion
        balanced; strong quality layers do not (e.g. measured 3.0x vs 1.0x).
      * the miniGOP even/odd packet layer is weak (<2x), so it cannot explain
        the pulse by itself (measured ~1.1x for a true interpolation sample
        vs 6-12x+ for layered native/confounded samples).
    """
    raw_hits, raw_snr, raw_sel = _sharpness_cadence(scenes)
    if pure_scenes is None or mae_sym is None:
        pure_scenes, _sym, mae_sym = _pixel_mae_symmetry(scenes)
    clean_mae = bool(pure_scenes and mae_sym)
    harmonic = (
        _gop_harmonic_index(25.0, fps, mini_gop)
        if fps > 0 and mini_gop >= 2
        else 0
    )
    layer_ratio = _gop_layer_packet_contrast(scenes, mini_gop)
    strong_layer = bool(harmonic and layer_ratio >= LAYER_PACKET_CONTRAST_STRONG)
    if harmonic:
        valid = bool(clean_mae and not strong_layer)
    else:
        valid = bool(clean_mae)
    evidence_veto = not valid
    veto_note = ""
    if evidence_veto:
        mae_txt = ""
        if not clean_mae:
            mae_txt = "，且帧间运动量 MAE 偶/奇不对称，不满足平滑插帧的对称运动特征"
        if harmonic and strong_layer:
            veto_note = (
                f"25 Hz 是 miniGOP={mini_gop} 的第 {harmonic} 次谐波，"
                f"且 even/odd offset 层的包大小中位对比达 {layer_ratio:.1f}×（≥{LAYER_PACKET_CONTRAST_STRONG:g}×），"
                f"强编码层级本身即可产生 25 Hz 交替{mae_txt}，按编码器周期排除"
            )
        elif harmonic:
            veto_note = (
                f"25 Hz 是 miniGOP={mini_gop} 的第 {harmonic} 次谐波{mae_txt}，按编码器周期排除"
            )
        else:
            veto_note = f"帧间运动量 MAE 偶/奇不对称{mae_txt}，不满足平滑插帧的对称性前提，不计为锐度周期证据"
    return {
        "raw_hits": raw_hits,
        "hits": raw_hits if valid else 0,
        "raw_snr": raw_snr,
        "raw_sel": raw_sel,
        "harmonic": harmonic,
        "mae_symmetric": clean_mae,
        "layer_packet_contrast": layer_ratio,
        "strong_layer": strong_layer,
        "valid": valid,
        "evidence_veto": evidence_veto,
        "veto_note": veto_note,
    }


def _sharpness_cadence(
    scenes: list,
    hz: float = 25.0,
    min_scenes: int = 2,
    fps: float = 0.0,
    mini_gop: int = 0,
) -> tuple[int, float, float]:
    """Count scenes whose sharpness/HF energy is locked to ``hz``.

    Interpolation leaves a sharpness signature at the *source* rate even when
    repeated frames do not: the synthesised frame is slightly softer than the
    real ones, so |Laplacian| energy oscillates at the source rate.  A scene
    counts only when the peak is *selective* -- 3.5x and clearly above the
    24 Hz neighbour -- so ordinary motion does not pass.

    With ``fps``/``mini_gop`` supplied, a probe landing on a miniGOP harmonic
    is rejected outright here.  Callers that have independent temporal
    evidence (symmetric MAE + weak layer contrast) use
    ``_sharpness_evidence_policy`` to decide whether the raw cadence may be
    counted despite the harmonic.

    Returns (qualifying_scene_count, median_snr, median_selectivity).
    """
    if fps > 0 and mini_gop >= 2 and _gop_harmonic_index(hz, fps, mini_gop):
        return 0, 0.0, 0.0
    hits = 0
    snrs: list[float] = []
    sels: list[float] = []
    for s in scenes:
        snr = max(float(getattr(s, "fft_hf_25", 0.0) or 0.0), float(getattr(s, "fft_sharp_25", 0.0) or 0.0))
        if snr < 3.5:
            continue
        # 25 Hz must beat the 24 Hz probe and the 30 Hz probe (0.0 at 50 fps).
        neighbour = max(
            float(getattr(s, "fft_hf_24", 0.0) or 0.0),
            float(getattr(s, "fft_sharp_24", 0.0) or 0.0),
            float(getattr(s, "fft_hf_30", 0.0) or 0.0),
            float(getattr(s, "fft_sharp_30", 0.0) or 0.0),
        )
        if snr < neighbour * 1.8:
            continue
        hits += 1
        snrs.append(snr)
        sels.append(snr / max(neighbour, 1e-9))
    if hits < min_scenes:
        return hits, 0.0, 0.0
    return hits, float(np.median(snrs)), float(np.median(sels))


def format_ratio(value: float, digits: int = 3, cap: float = 9999.0) -> str:
    """Format an even/odd ratio for tables and reports.

    When one side is a true hold its median MAE is ~0, so the raw quotient is
    either enormous or meaningless.  Small values keep ``digits`` decimals so the
    0.85-1.15 symmetry band stays readable; large values collapse to whole
    numbers so the magnitude survives (726 and 126 must not both read as "big").
    """
    if value != value or value in (float("inf"), float("-inf")):  # NaN / inf
        return f"≥{cap:g}"
    if value >= cap:
        return f"≥{cap:g}"
    if value >= 10.0:
        return f"{value:.0f}"
    return f"{value:.{digits}f}"


def _select_sample_starts(
    fps_nom: float,
    duration_sec: float,
    win_stats: list[tuple[int, float, float, float, float, bool, float, float]],
    n_scenes: int,
    scene_dur_sec: float,
    bit_rate_mbps: float = 10.0,
    frame_offset: int = 0,
) -> list[int]:
    """Select well-spaced sample starts: both packet-screened hold candidates and clean active windows.

    Sampling only windows that look "active" by packet size creates a selection bias: the
    Some encodes present the cheap copy on the parity an odd-only screener ignores, so every
    selected scene can actually be a held one.  Reserve about two thirds of the budget for
    two-sided packet-screened candidates; decoded pixels in Stage 3 decide whether they are
    real holds.
    """
    if n_scenes <= 0 or duration_sec < scene_dur_sec + 2:
        return []
    # win_stats rows carry *absolute* frame indices (PTS x fps).  Containers that start
    # at a non-zero time (broadcast TS, often >1 h) shift every index by a large
    # constant, so the selection range must live in the same space.  Mixing a relative
    # range with absolute rows leaves the pool empty and the fallback then asks for
    # frame 6000 of a 4.3M-frame file, i.e. a decode from the very beginning.
    base = int(frame_offset)
    margin = min(120.0, max(0.0, duration_sec * 0.08))
    lo_f = base + int(margin * fps_nom)
    hi_f = base + int(max(margin + scene_dur_sec, duration_sec - margin - scene_dur_sec) * fps_nom)

    # Bitrate-aware minimum odd-frame median packet size so low-bitrate encodes aren't starved
    min_odd_strict = 1500.0 if bit_rate_mbps < 8.0 else 4000.0
    min_odd_relaxed = 800.0 if bit_rate_mbps < 8.0 else 2000.0
    in_range = [w for w in win_stats if lo_f <= w[0] <= hi_f]
    hold_pool = [w for w in in_range if len(w) > 5 and bool(w[5])]
    strict_holds = [w for w in hold_pool if w[4] >= HOLD_PKT_HEAVY_PCT]
    loose_holds = [w for w in hold_pool if w[4] < HOLD_PKT_HEAVY_PCT]

    def even_pick(pool: list[tuple], k: int) -> list[int]:
        if k <= 0 or not pool:
            return []
        idxs = sorted({int(i) for i in np.linspace(0, len(pool) - 1, min(k, len(pool))).round().astype(int)})
        out = [pool[i][0] for i in idxs]
        if len(out) < k:
            for w in pool:
                if w[0] not in out:
                    out.append(w[0])
                if len(out) >= k:
                    break
        return out

    # Two thirds of the budget goes to packet-screened candidates: the screen has decent
    # recall but not perfect precision, so several independent candidates are needed.
    k_hold = min(len(hold_pool), max(1, (n_scenes * 2) // 3))
    picked: list[int] = even_pick(strict_holds, min(k_hold, len(strict_holds)))
    if len(picked) < k_hold:
        picked.extend(f for f in even_pick(loose_holds, k_hold - len(picked)) if f not in picked)
    remaining = n_scenes - len(picked)
    clean_pool = [w for w in in_range if len(w) <= 5 or not bool(w[5])]
    if remaining > 0:
        # Prefer symmetric, well-populated clean windows for the native-like control samples.
        pure = [w for w in clean_pool if w[4] == 0.0 and w[2] >= min_odd_strict]
        if len(pure) < remaining:
            pure = [w for w in clean_pool if w[4] < 10.0 and w[2] >= min_odd_relaxed]
        if len(pure) < remaining:
            pure = [w for w in clean_pool if w[1] > 1500]
        extra = even_pick(pure, remaining)
        picked.extend(f for f in extra if f not in picked)
        remaining = n_scenes - len(picked)
    if remaining > 0:
        # Last resort: fill from any unsampled in-range window, including other candidates.
        extra = even_pick([w for w in in_range if w[0] not in picked], remaining)
        picked.extend(f for f in extra if f not in picked)

    if not picked:
        # Fallback evenly spaced
        ts = np.linspace(lo_f, hi_f, n_scenes).astype(int)
        picked = [int(x) for x in ts]
    return sorted(picked)[:n_scenes]


def _analyze_scene_pixels(
    ffmpeg: str,
    path: str,
    f0: int,
    fps_nom: float,
    width: int,
    height: int,
    kf_frames: np.ndarray,
    pkts_by_f: dict[int, tuple[int, bool]],
    mini_gop: int,
    kf_pts: Optional[np.ndarray] = None,
    container_start_time: float = 0.0,
    dur_sec: float = 5.0,
) -> SceneResult:
    cw = min(640, (width // 2) * 2)
    ch = min(360, (height // 2) * 2)
    if cw < 64 or ch < 64:
        cw, ch = max(16, (width // 2) * 2), max(16, (height // 2) * 2)

    # Locate nearest preceding keyframe for exact frame-aligned seek
    idx_le = np.searchsorted(kf_frames, f0, side="right") - 1
    kf_f = int(kf_frames[idx_le]) if idx_le >= 0 else 0
    if idx_le >= 0 and kf_pts is not None and idx_le < len(kf_pts):
        # Actual packet PTS is more accurate than kf_f / fps when frame indices
        # were rounded to integers.
        kf_abs_t = float(kf_pts[idx_le])
    else:
        kf_abs_t = kf_f / fps_nom
    # ffmpeg input seeking interprets -ss relative to the container start_time
    # (TS broadcast captures often start at 1.4 s, not 0).  Frame indices here
    # are absolute PTS * fps, so subtract start_time; nudge back slightly so the
    # keyframe itself is not discarded by accurate_seek's timestamp compare.
    kf_t = max(0.0, kf_abs_t - float(container_start_time) - 0.001)
    skip = max(0, f0 - kf_f)
    n_need = max(60, int(round(dur_sec * fps_nom)))

    vf = f"select='between(n,{skip},{skip + n_need - 1})',crop={cw}:{ch}:(in_w-{cw})/2:(in_h-{ch})/2,format=gray"
    cmd = [
        ffmpeg, "-v", "error",
        "-ss", f"{kf_t:.6f}",
        "-i", path,
        "-vf", vf,
        "-frames:v", str(n_need),
        "-fps_mode", "passthrough",
        "-f", "rawvideo",
        "-",
    ]
    # Seeking straight to a CRA keyframe makes the decoder log missing-reference
    # warnings for RASL leading pictures that are outside the selected range;
    # the output frames match a clean sequential decode (verified), so keep the
    # console quiet.  A broken/short decode is still caught by the count check.
    raw = subprocess.check_output(
        cmd, stderr=subprocess.DEVNULL, creationflags=_CREATE_NO_WINDOW
    )
    frame_bytes = cw * ch
    n = len(raw) // frame_bytes
    if n < 20:
        raise RuntimeError(f"场景 {f0 / fps_nom:.1f}s 解码帧数过少 ({n})")

    arr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, ch, cw).astype(np.float32)
    fidx = np.arange(f0, f0 + n)
    psizes = np.array([pkts_by_f.get(int(f), (0, False))[0] for f in fidx], dtype=np.float64)
    pflags = [pkts_by_f.get(int(f), (0, False))[1] for f in fidx]

    lap = (
        arr[:, :-2, 1:-1] + arr[:, 2:, 1:-1]
        + arr[:, 1:-1, :-2] + arr[:, 1:-1, 2:]
        - 4.0 * arr[:, 1:-1, 1:-1]
    )
    sharp = np.var(lap, axis=(1, 2))
    hf = np.abs(lap).mean(axis=(1, 2))
    diff = np.abs(arr[1:] - arr[:-1]).mean(axis=(1, 2))
    lap_diff = np.abs(lap[1:] - lap[:-1]).mean(axis=(1, 2))
    lin_res = np.abs(arr[1:-1] - 0.5 * (arr[:-2] + arr[2:])).mean(axis=(1, 2))

    d_idx = fidx[1:]
    d_even_mask = d_idx % 2 == 0
    zero_even_rate = float(np.mean(diff[d_even_mask] < HOLD_PIX_MAE)) if np.any(d_even_mask) else 0.0
    zero_odd_rate = float(np.mean(diff[~d_even_mask] < HOLD_PIX_MAE)) if np.any(~d_even_mask) else 0.0
    dup_even_rate = float(np.mean(diff[d_even_mask] < HOLD_PIX_SCREEN_MAE)) if np.any(d_even_mask) else 0.0
    dup_odd_rate = float(np.mean(diff[~d_even_mask] < HOLD_PIX_SCREEN_MAE)) if np.any(~d_even_mask) else 0.0
    valid_d = diff < 20.0
    if not np.any(valid_d):
        valid_d = np.ones_like(diff, dtype=bool)
    mod5_zero_rates: list[float] = []
    mod5_med_mae: list[float] = []
    for r in range(5):
        mk = d_idx % 5 == r
        mod5_zero_rates.append(float(np.mean(diff[mk] < HOLD_PIX_MAE)) if np.any(mk) else 0.0)
        mv = mk & valid_d
        mod5_med_mae.append(float(np.median(diff[mv])) if np.any(mv) else 0.0)
    d_ev = diff[(d_idx % 2 == 0) & valid_d]
    d_od = diff[(d_idx % 2 == 1) & valid_d]
    ld_ev = lap_diff[(d_idx % 2 == 0) & valid_d]
    ld_od = lap_diff[(d_idx % 2 == 1) & valid_d]

    l_idx = fidx[1:-1]
    valid_l = (diff[:-1] < 20.0) & (diff[1:] < 20.0)
    l_ev = lin_res[(l_idx % 2 == 0) & valid_l] if np.any(valid_l) else np.array([0.0])
    l_od = lin_res[(l_idx % 2 == 1) & valid_l] if np.any(valid_l) else np.array([0.0])

    sz_ev = float(np.median(psizes[fidx % 2 == 0])) if np.any(fidx % 2 == 0) else 0.0
    sz_od = float(np.median(psizes[fidx % 2 == 1])) if np.any(fidx % 2 == 1) else 0.0
    sh_ev = float(np.median(sharp[fidx % 2 == 0])) if np.any(fidx % 2 == 0) else 0.0
    sh_od = float(np.median(sharp[fidx % 2 == 1])) if np.any(fidx % 2 == 1) else 0.0
    hf_ev = float(np.median(hf[fidx % 2 == 0])) if np.any(fidx % 2 == 0) else 0.0
    hf_od = float(np.median(hf[fidx % 2 == 1])) if np.any(fidx % 2 == 1) else 0.0

    # miniGOP offset breakdown (relative to most recent keyframe)
    # Use the detected miniGOP as-is (3, 4, 6, 8 ...).  Snapping an unusual value
    # to 8 invents layers that do not exist and mislabels every offset.
    gop_m = mini_gop if mini_gop >= 2 else 0
    last_kf = kf_f
    offs = []
    for i in range(n):
        if pflags[i]:
            last_kf = int(fidx[i])
        offs.append((int(fidx[i]) - last_kf) % gop_m if gop_m else 0)
    offs_arr = np.array(offs)
    gop_bd = []
    for o in range(max(gop_m, 1)):
        mk = offs_arr == o
        if np.any(mk):
            gop_bd.append((
                o,
                float(np.median(psizes[mk]) / 1000.0),
                float(np.median(hf[mk])),
                float(np.median(sharp[mk])),
            ))

    mae_ev_m = float(np.median(d_ev)) if len(d_ev) else 0.0
    mae_od_m = float(np.median(d_od)) if len(d_od) else 0.0
    ld_ev_m = float(np.median(ld_ev)) if len(ld_ev) else 0.0
    ld_od_m = float(np.median(ld_od)) if len(ld_od) else 0.0
    lr_ev_m = float(np.median(l_ev)) if len(l_ev) else 0.0
    lr_od_m = float(np.median(l_od)) if len(l_od) else 0.0

    diff_clip = np.clip(diff, 0.0, 15.0)
    # Probe NTSC source rates on NTSC outputs: 30.0 Hz is above the 59.94
    # Nyquist limit (29.97 Hz), so the old probe returned zero for every scene.
    hz_24, hz_25, hz_30 = _scene_fft_probe_hz(fps_nom)
    # At 59.94 fps the 29.97 Hz probe *is* the Nyquist bin, which aggregates every
    # odd/even alternation instead of isolating a band.  Its reading is therefore
    # not a usable cadence measurement and is zeroed out, exactly like the packet
    # FFT Nyquist handling.
    if _is_nyquist(hz_30, fps_nom):
        hz_30 = 0.0
    # Even/odd ratios divide by the opposite side.  When that side is a true hold
    # (median ~0) the raw quotient explodes to 1e9+, which is meaningless in a
    # report and unreadable in a table.  Cap the denominator at a small physical
    # floor so a perfect hold reads as a large finite ratio instead.
    _RATIO_FLOOR = 1e-2
    return SceneResult(
        # Report relative to the container start: broadcast TS captures often begin at a
        # large PTS offset, and an absolute value would read as "1435 分钟" for a 50 min clip.
        start_sec=max(0.0, f0 / fps_nom - float(container_start_time)),
        frame_start=int(f0),
        n_frames=n,
        n_keyframes=sum(pflags),
        dup_lt_005=int(np.sum(diff < 0.05)),
        dup_lt_020=int(np.sum(diff < 0.20)),
        zero_even_rate=zero_even_rate,
        zero_odd_rate=zero_odd_rate,
        dup_even_lt_1p0_rate=dup_even_rate,
        dup_odd_lt_1p0_rate=dup_odd_rate,
        med_pkt_even=sz_ev,
        med_pkt_odd=sz_od,
        pkt_ratio=sz_ev / max(sz_od, 1.0),
        mae_med=float(np.median(diff)),
        mae_even=mae_ev_m,
        mae_odd=mae_od_m,
        mae_ratio=mae_ev_m / max(mae_od_m, _RATIO_FLOOR),
        lap_diff_ratio=ld_ev_m / max(ld_od_m, _RATIO_FLOOR),
        lin_res_ratio=lr_ev_m / max(lr_od_m, _RATIO_FLOOR),
        sharp_even=sh_ev,
        sharp_odd=sh_od,
        sharp_ratio=sh_ev / max(sh_od, _RATIO_FLOOR),
        hf_even=hf_ev,
        hf_odd=hf_od,
        hf_ratio=hf_ev / max(hf_od, _RATIO_FLOOR),
        fft_sharp_25=fft_snr(sharp, fps_nom, hz_25),
        fft_hf_25=fft_snr(hf, fps_nom, hz_25),
        fft_mae_25=fft_snr(diff_clip, fps_nom, hz_25),
        fft_sharp_24=fft_snr(sharp, fps_nom, hz_24),
        fft_hf_24=fft_snr(hf, fps_nom, hz_24),
        fft_mae_24=fft_snr(diff_clip, fps_nom, hz_24),
        fft_sharp_30=fft_snr(sharp, fps_nom, hz_30),
        fft_hf_30=fft_snr(hf, fps_nom, hz_30),
        fft_mae_30=fft_snr(diff_clip, fps_nom, hz_30),
        gop_breakdown=gop_bd,
        mod5_zero_rates=mod5_zero_rates,
        mod5_med_mae=mod5_med_mae,
    )


def _decide_verdict(res: AnalysisResult) -> None:
    fps = res.fps_nom
    res.suspected_source_fps = 0.0
    r25 = res.r_scores.get(25.0, 0.0)
    r24976 = res.r_scores.get(23.976, 0.0)
    r24_only = res.r_scores.get(24.0, 0.0)
    r2997 = res.r_scores.get(29.97, 0.0)
    r30_only = res.r_scores.get(30.0, 0.0)
    r25_step = res.r_step_scores.get(25.0, 0.0)
    chain25 = res.kf25_chain_rate
    r24 = max(r24_only, r24976)
    r30 = max(r30_only, r2997)
    chi12 = res.kf_chi2_non_gop.get(12, res.kf_chi2.get(12, 0.0))
    chi5 = res.kf_chi2_non_gop.get(5, res.kf_chi2.get(5, 0.0))
    chi2 = res.kf_chi2_non_gop.get(2, res.kf_chi2.get(2, 0.0))
    pkt25 = res.pkt_fft_snr.get(25.0, 0.0)
    pkt24 = res.pkt_fft_snr.get(24.0, 0.0)
    # R / chi-square only count when there are enough non-fixed-GOP cut points.
    # An empty r_scores (no usable cuts) must never be interpreted as "not locked".
    cuts_ok = bool(getattr(res, "r_scores_usable", True)) and res.non_gop_keyframes >= 30

    # Non-HFR check
    if fps < 40.0:
        res.verdict_code = "non_hfr"
        res.verdict_title = f"常规帧率（{fps:.2f} fps，非高帧率）"
        res.verdict_confidence = "高"
        res.verdict_explanation = f"该视频标称帧率为 {fps:.3f} fps，不属于 50 / 59.94 / 60 fps 高帧率视频。"
        return

    # Helper stats from sampled active scenes (use robust majority/median to resist single flash/strobe shots)
    pure_scenes, sym_scenes, mae_sym = _pixel_mae_symmetry(res.scenes)
    n_pure = len(pure_scenes)
    avg_dup_pct = (
        float(np.mean([100.0 * s.dup_lt_005 / max(1, s.n_frames - 1) for s in res.scenes]))
        if res.scenes else 0.0
    )
    max_px_25 = max([max(s.fft_sharp_25, s.fft_hf_25, s.fft_mae_25) for s in res.scenes], default=0.0)
    med_mae_25 = float(np.median([s.fft_mae_25 for s in pure_scenes])) if pure_scenes else 0.0
    mae_ratios = [s.mae_ratio for s in pure_scenes]
    sym_ratios = [s.mae_ratio for s in sym_scenes]
    for s in res.scenes:
        s.hold_kind = _scene_hold_kind(s)
    hold_scenes = [s for s in res.scenes if s.hold_kind]
    n_hold = len(hold_scenes)
    odd_hold = sum(1 for s in hold_scenes if s.hold_kind == "odd")
    even_hold = sum(1 for s in hold_scenes if s.hold_kind == "even")
    pulldown_hold = sum(1 for s in hold_scenes if s.hold_kind == "pulldown")
    px_confirmed = n_hold > 0

    # Case 1: 60 fps family (60.000 and 59.94 = 60000/1001)
    if fps >= 57.0:
        out = f"{fps:g}"
        ntsc_out = _is_ntsc_60(fps)

        # Decoded pixel holds are direct evidence and do not depend on the encoder's
        # keyframe layout (fixed GOP / phase resets / NTSC rates).
        parity_holds = odd_hold + even_hold
        if px_confirmed:
            if pulldown_hold > parity_holds:
                src = 23.976 if ntsc_out else 24.0
            elif parity_holds > pulldown_hold:
                src = 29.97 if ntsc_out else 30.0
            else:
                src = 0.0
            res.suspected_source_fps = src
            res.verdict_code = "dup"
            bits = []
            if parity_holds:
                bits.append(f"奇偶交替保持 {parity_holds} 段（奇位 {odd_hold} / 偶位 {even_hold}）")
            if pulldown_hold:
                bits.append(f"2:3 下拉保持 {pulldown_hold} 段（mod 5 保持槽位）")
            res.verdict_title = (
                f"非原生 {out} fps：像素抽检确认重复帧"
                + (f"（源特征约 {src:g} fps）" if src else "")
            )
            res.verdict_confidence = "高" if n_hold >= 2 else "中–高"
            res.verdict_explanation = (
                f"深度分析解码的 {len(res.scenes)} 段中有 {n_hold} 段出现保持："
                + "；".join(bits)
                + f"。保持帧与前帧的 MAE 中位数 <{HOLD_PIX_MAE:g}，其余帧仍明显运动；"
                "这是直接像素证据，不依赖关键帧网格。"
                f" 抽样段低差异帧平均占比 {avg_dup_pct:.1f}%。"
            )
            res.verdict_caveat = (
                "保持类型按输出帧索引的周期位置判定；若编码中保持相位在片段间翻转，"
                "全局相位指标可能被稀释，应以逐段像素证据为准。"
            )
            return

        phase_reset_25 = False
        grid_25 = grid_24 = grid_30 = False
        source24, source30 = 24.0, 30.0
        if cuts_ok:
            if ntsc_out:
                # At 59.94 only 23.976->59.94 (2.5x) and 29.97->59.94 (2x) land
                # on exact integer-frame grids.  R is still computed in the time
                # domain (non-GOP cut PTS), so it remains valid for 25/24/30 ->
                # 59.94 too; do NOT reuse 60.000's mod 12 / mod 5 / mod 2 gates.
                phase_reset_25 = res.non_gop_keyframes >= 40 and r25_step >= 0.55
                grid_25 = r25 > 0.45 or phase_reset_25
                if r24976 > 0.45 or r24_only > 0.45:
                    grid_24 = True
                    source24 = 23.976 if r24976 >= r24_only else 24.0
                if r2997 > 0.70 or r30_only > 0.70:
                    grid_30 = True
                    source30 = 29.97 if r2997 >= r30_only else 30.0
            else:
                # 25->60 with per-segment phase reset: the global circular mean R(25)
                # can be diluted below 0.45 while the 12-frame residue chain stays
                # locked.  Require both phase-robust signals plus enough cut intervals.
                phase_reset_25 = _has_phase_reset_locked_25(res.non_gop_keyframes, r25_step, chain25)
                grid_25 = (r25 > 0.45 and chi12 > 150) or phase_reset_25
                grid_24 = r24 > 0.45 and chi5 > 120
                source24 = 24.0 if r24_only >= r24976 else 23.976
                grid_30 = r30 > 0.70 and chi2 > 120
                source30 = 30.0 if r30_only >= r2997 else 29.97

        if grid_25:
            is_dup = avg_dup_pct > 25.0
            res.suspected_source_fps = 25.0
            # The cut grid only proves the timeline, not that frames were made.
            # If decoded pixels show no interpolation trace at all, say so.
            sharp_hits_25 = _sharpness_cadence(
                res.scenes, fps=fps, mini_gop=res.mini_gop,
            )[0] if res.scenes else 0
            pixels_say_native = _pixels_contradict_interp(
                res.scenes, pure_scenes, avg_dup_pct, med_mae_25, sharp_hits_25
            )
            if pixels_say_native and not is_dup:
                res.verdict_code = "uncertain"
                res.verdict_title = f"切点锁死 25 fps 网格，但像素无补帧特征（{out} fps，需人工复核）"
                res.verdict_confidence = "中"
                res.verdict_explanation = (
                    f"关键帧切点锁定在 25 fps 网格（R(25)={r25:.4f}，切点 {res.non_gop_keyframes} 个），"
                    f"但深度分析 {len(res.scenes)} 段像素未见任何补帧痕迹："
                    f"低差异重复帧平均 {avg_dup_pct:.1f}%，MAE 的 25 Hz SNR 中位数 {med_mae_25:.2f}x，锐度无 25 Hz 周期。"
                    "这更像“59.94/60 fps 素材在 25 fps 时间线上剪辑导出”，而非真正的补帧；"
                    "切点网格只反映剪辑时间线，不能单独证明画面是插出来的。"
                )
                res.verdict_caveat = (
                    "若为极高质量 AI 补帧且几乎无痕迹，纯统计方法无法排除；"
                    "建议人工抽查高速运动段落的物体边缘是否有拖影或果冻伪影。"
                )
                return
            res.verdict_code = "dup" if is_dup else "interp"
            res.verdict_title = (
                f"非原生 {out} fps：25 fps 重复帧拉升至 {out} fps"
                if is_dup
                else f"非原生 {out} fps：25 fps 插帧（补帧）至 {out} fps"
            )
            parts = []
            if ntsc_out:
                res.verdict_confidence = "高" if (r25 > 0.6 or phase_reset_25) else "中–高"
                if phase_reset_25 and r25 <= 0.45:
                    parts.append(
                        f"非固定 GOP 切点按时间相位检验：R(25)={r25:.4f} 被分段重置稀释，"
                        f"但相邻切点间隔的 25 Hz 相位集中度 R_step(25)={r25_step:.4f}（≥0.55，切点 {res.non_gop_keyframes} 个）。"
                        f"59.94/25={fps / 25.0:.4f} 不是 2.4 的 12 帧整数周期，不使用 mod 12 / 余数链门槛。"
                    )
                else:
                    parts.append(
                        f"非固定 GOP 切点按时间相位锁定在 25 Hz（R(25)={r25:.4f}，随机基线 ≈ {res.r_random_baseline:.3f}，切点 {res.non_gop_keyframes} 个）。"
                        f"59.94/25={fps / 25.0:.4f} 不是 2.4 的 12 帧整数周期，故不套用 60.000 的 mod 12 χ² 门槛。"
                    )
            else:
                res.verdict_confidence = "极高" if (r25 > 0.6 and chi12 > 300) else "高"
                m12 = res.kf_mod_non_gop.get(12, res.kf_mod.get(12, []))
                top_slots = sorted(range(12), key=lambda i: m12[i], reverse=True)[:5] if len(m12) == 12 else []
                top_pct = 100.0 * sum(m12[i] for i in top_slots) / max(1, sum(m12)) if m12 else 0.0
                if phase_reset_25 and not (r25 > 0.45 and chi12 > 150):
                    parts.append(
                        f"关键帧全局相位被分段重置稀释：R(25 fps)={r25:.4f} 未达单相位阈值，"
                        f"但相邻关键帧间隔的 25 Hz 相位集中度 R_step(25)={r25_step:.4f}（随机基线 ≈ {res.r_random_baseline:.3f}），"
                        f"{chain25 * 100:.1f}% 的相邻关键帧间隔符合 25→60 fps 的 12 帧余数链（随机期望约 75.0%），"
                        f"全片 mod 12 卡方 χ²={chi12:.1f}，主槽位集中度 {top_pct:.1f}%。"
                        "这些特征符合按阶段重置相位的 25→60 fps 节奏（60/25 = 2.4）。"
                    )
                    # A 25 -> 60 cadence normally locks one parity, so a uniform
                    # mod 2 here looks contradictory unless the phase reset is
                    # spelled out.
                    if chi2 < 10.0:
                        parts.append(
                            f"注意：本片 mod 2 分布接近均匀（χ²={chi2:.1f}），这是相位在片段间翻转的"
                            "预期结果，不能据此否定 25→60 补帧——判断依据是余数链与 R_step，而非奇偶位锁定。"
                        )
                else:
                    parts.append(
                        f"全片关键帧高度锁定在 25→60 fps 的 12 帧周期（60/25 = 2.4），mod 12 卡方 χ² = {chi12:.1f}，R(25 fps) = {r25:.4f}（随机基线 ≈ {res.r_random_baseline:.3f}），主槽位集中度 {top_pct:.1f}%。"
                    )
            if pkt25 > 3.5:
                harm25 = _gop_harmonic_index(25.0, fps, res.mini_gop)
                if harm25:
                    parts.append(
                        f"数据包大小 FFT 的 25.00 Hz 峰（SNR = {pkt25:.2f}x）与 miniGOP={res.mini_gop} 的"
                        f"第 {harm25} 次谐波重合，属编码器周期，不作为独立源帧率证据。"
                    )
                else:
                    parts.append(f"数据包大小 FFT 在非 GOP 频率 25.00 Hz 存在独立尖峰（SNR = {pkt25:.2f}x）。")
            if res.scenes:
                parts.append(
                    f"抽样 {len(res.scenes)} 段场景平均极低差异重复帧占比 {avg_dup_pct:.1f}%，最高像素 25 Hz SNR = {max_px_25:.2f}x。"
                )
            res.verdict_explanation = " ".join(parts)
            return

        if grid_24:
            res.suspected_source_fps = source24
            is_dup = avg_dup_pct > 25.0
            # _sharpness_cadence probes the stored 25 Hz fields, so it cannot
            # speak for a 24 fps cadence; pass 0 and let the MAE/dup tests decide.
            if not is_dup and _pixels_contradict_interp(
                res.scenes, pure_scenes, avg_dup_pct,
                float(np.median([s.fft_mae_24 for s in pure_scenes])) if pure_scenes else 0.0,
                0,
            ):
                res.verdict_code = "uncertain"
                res.verdict_title = f"切点锁死 {source24:g} fps 网格，但像素无补帧特征（{out} fps，需人工复核）"
                res.verdict_confidence = "中"
                res.verdict_explanation = (
                    f"关键帧切点锁定在 {source24:g} fps 网格（R={max(r24976, r24_only):.4f}，切点 {res.non_gop_keyframes} 个），"
                    f"但深度分析 {len(res.scenes)} 段像素未见补帧痕迹：低差异重复帧平均 {avg_dup_pct:.1f}%，"
                    f"MAE 的 {source24:g} Hz SNR 与锐度周期均未达标。"
                    "更可能是高帧率素材在该帧率时间线上剪辑导出，切点网格只反映剪辑时间线。"
                )
                res.verdict_caveat = (
                    "若为极高质量 AI 补帧且几乎无痕迹，纯统计方法无法排除；建议人工抽查高运动段边缘。"
                )
                return
            res.verdict_code = "dup" if is_dup else "interp"
            res.verdict_title = (
                f"非原生 {out} fps：{source24:g} fps（2:3 下拉/重复帧）拉升至 {out} fps"
                if is_dup
                else f"非原生 {out} fps：{source24:g} fps 插帧（补帧）至 {out} fps"
            )
            if ntsc_out:
                rv = max(r24976, r24_only)
                res.verdict_confidence = "高" if rv > 0.6 else "中–高"
                exact_grid = abs(source24 - 23.976) < 0.02
                if exact_grid:
                    grid_note = (
                        f"非固定 GOP 切点按时间相位锁定在 23.976 Hz（R={rv:.4f}，随机基线 ≈ {res.r_random_baseline:.3f}，切点 {res.non_gop_keyframes} 个）；"
                        f"23.976→59.94 = 2.5×，mod 5 χ² = {chi5:.1f} 为整数帧网格佐证。"
                    )
                else:
                    grid_note = (
                        f"非固定 GOP 切点按时间相位锁定在 24 Hz（R={rv:.4f}，随机基线 ≈ {res.r_random_baseline:.3f}，切点 {res.non_gop_keyframes} 个）；"
                        f"59.94/24={fps / 24.0:.4f}，不是 2.5× 的整数帧网格，故只按时间相位判定，不套用 mod 5 χ² 门槛。"
                    )
                pkt = res.pkt_fft_snr.get(23.976 if exact_grid else 24.0, 0.0)
                res.verdict_explanation = grid_note + f" 数据包 {source24:g} Hz FFT SNR = {pkt:.2f}x。"
            else:
                res.verdict_confidence = "高"
                res.verdict_explanation = (
                    f"关键帧周期锁定在 24→60 fps（60/24 = 2.5），mod 5 卡方 χ² = {chi5:.1f}，R(24 fps) = {r24:.4f}，数据包 24 Hz FFT SNR = {pkt24:.2f}x。"
                )
            return

        if grid_30:
            res.suspected_source_fps = source30
            is_dup = avg_dup_pct > 35.0
            # 29.97 -> 59.94 is a 2x cadence; if it were interpolation or frame
            # doubling the pixels would show a 29.97 Hz rhythm or repeated frames.
            # A 59.94 stream merely *edited* on a 29.97 timeline shows neither.
            if not is_dup and _pixels_contradict_interp(
                res.scenes, pure_scenes, avg_dup_pct,
                float(np.median([s.fft_mae_30 for s in pure_scenes])) if pure_scenes else 0.0,
                0,
            ):
                res.verdict_code = "uncertain"
                res.verdict_title = f"切点锁死 {source30:g} fps 网格，但像素无补帧特征（{out} fps，需人工复核）"
                res.verdict_confidence = "中"
                res.verdict_explanation = (
                    f"关键帧切点锁定在 {source30:g} fps 网格（R={max(r2997, r30_only):.4f}，"
                    f"mod 2 χ²={chi2:.1f}，切点 {res.non_gop_keyframes} 个），"
                    f"但深度分析 {len(res.scenes)} 段像素未见补帧痕迹：低差异重复帧平均 {avg_dup_pct:.1f}%，"
                    f"MAE 的 {source30:g} Hz SNR 与锐度周期均未达标，帧间为连续运动而非 2× 重复。"
                    "这更可能是 59.94 fps 素材在 29.97 fps 时间线上剪辑导出"
                    "（或隔行源反交错后的 59.94p 重编码）——画面本身有 59.94 份不同时刻的内容，"
                    "切点网格只反映剪辑时间线，不能证明画面是插出来的。"
                )
                res.verdict_caveat = (
                    "若为极高质量 AI 补帧或运动补偿反交错，纯统计方法难以区分；"
                    "建议对照原始片源确认是否为 29.97i，或人工抽查高运动段边缘。"
                )
                return
            res.verdict_code = "dup" if is_dup else "interp"
            res.verdict_title = (
                f"非原生 {out} fps：{source30:g} fps 重复帧双倍输出"
                if is_dup
                else f"疑似非原生 {out} fps：{source30:g} fps 补帧至 {out} fps"
            )
            res.verdict_confidence = "中–高"
            if ntsc_out:
                rv = max(r2997, r30_only)
                exact_grid = abs(source30 - 29.97) < 0.02
                if exact_grid:
                    grid_note = (
                        f"非固定 GOP 切点按时间相位锁定在 29.97 Hz（R={rv:.4f}，切点 {res.non_gop_keyframes} 个，随机基线 ≈ {res.r_random_baseline:.3f}）；"
                        f"29.97→59.94 = 2×，mod 2 χ² = {chi2:.1f} 为整数帧网格佐证。"
                    )
                else:
                    grid_note = (
                        f"非固定 GOP 切点按时间相位锁定在 30 Hz（R={rv:.4f}，切点 {res.non_gop_keyframes} 个，随机基线 ≈ {res.r_random_baseline:.3f}）；"
                        f"59.94/30={fps / 30.0:.4f}，不是严格 2× 的整数帧网格，故只按时间相位判定，不套用 mod 2 门槛。"
                    )
                res.verdict_explanation = (
                    grid_note
                    + " 注意：若素材本身是 59.94 fps 但在 30 fps 时间线上剪辑，也可能出现偶数切点，请结合动态段像素分析复核。"
                )
            else:
                res.verdict_explanation = (
                    f"关键帧锁定在 30 fps 网格（mod 2 χ² = {chi2:.1f}，R(30 fps) = {r30:.4f}）。"
                    "注意：若素材本身是 60 fps 但在 30 fps 时间线上剪辑，也会出现偶数切点，请结合动态段像素分析复核。"
                )
            return

        # Active scenes with many near-identical frames are pixel evidence too, even when
        # the spacing is irregular (e.g. 25 -> 59.94 is not an integer-frame grid).
        active_dup_scenes = [
            s for s in res.scenes
            if s.mae_med >= HOLD_PIX_ACTIVE_MAE
            and s.dup_lt_005 >= max(3, int(0.20 * (s.n_frames - 1)))
        ]
        if active_dup_scenes:
            dup_pcts = [100.0 * s.dup_lt_005 / max(1, s.n_frames - 1) for s in active_dup_scenes]
            res.verdict_code = "uncertain"
            res.verdict_title = f"像素抽检发现大量低差异帧，但未确认补帧节奏（{out} fps，需人工复核）"
            res.verdict_confidence = "中"
            res.verdict_explanation = (
                f"抽样 {len(res.scenes)} 段中有 {len(active_dup_scenes)} 段运动场景出现大量低差异帧"
                f"（平均 {float(np.mean(dup_pcts)):.1f}%、最高 {max(dup_pcts):.1f}%），"
                "但奇偶交替 / 5 帧下拉的保持模式不完整，无法判定单一源帧率；"
                "可能是混合节奏、相位翻转或编码平滑，建议逐帧复核。"
            )
            return

        if not cuts_ok:
            fixed_gops = getattr(res, "fixed_gop_intervals", []) or []
            key_note = (
                f"固定 GOP 间隔 {fixed_gops or '未识别'} 帧占绝对多数，非固定 GOP 切点仅 {res.non_gop_keyframes} 个（不足 30 个），"
                "关键帧 R 与 χ² 周期检验无统计效力，未纳入判定；固定 GOP 的关键帧不再回退计入 R。"
            )
            pkt_susp = res.win_heavy_dup_pct >= 10.0 or res.tiny_dup_pct >= 15.0
            clean_px = _clean_pixel_evidence(res.scenes, pure_scenes, mae_sym)
            if clean_px and not pkt_susp and not active_dup_scenes and not px_confirmed:
                # Keyframe phase is unusable, but decoded pixels + packet screen are
                # still evidence: clean active motion, symmetric MAE, no holds.
                res.verdict_code = "native"
                res.verdict_title = f"未发现明显补帧或重复帧特征，倾向原生 {out} fps（关键帧相位证据不足）"
                res.verdict_confidence = "中–高"
                res.verdict_explanation = (
                    key_note
                    + f" 深度分析抽检 {len(res.scenes)} 段像素：低差异重复帧平均 {avg_dup_pct:.1f}%，"
                    f"MAE 偶/奇比 {format_ratio(min(mae_ratios))}–{format_ratio(max(mae_ratios))}，未见像素确认的交替或 2:3 下拉保持；"
                    f"全片 2 秒窗口双侧包筛查重度单侧聚集 {res.win_heavy_dup_pct:.1f}%。综合像素与包筛查证据，倾向原生 {out} fps。"
                )
                res.verdict_caveat = (
                    "关键帧周期证据不足（固定 GOP 占主导），本结论基于抽样像素与包筛查，"
                    "不能完全排除局部补帧；可提高抽样段数或做全片逐帧复核。"
                )
                return
            res.verdict_code = "uncertain"
            res.verdict_title = f"未发现明显重复帧或补帧特征，但关键帧周期证据不足（{out} fps，待复核）"
            res.verdict_confidence = "中" if res.scenes else "低"
            res.verdict_explanation = key_note
            if res.scenes:
                res.verdict_explanation += (
                    f" 抽检 {len(res.scenes)} 段像素：低差异重复帧平均 {avg_dup_pct:.1f}%，"
                    + (
                        f"MAE 偶/奇比 {format_ratio(min(mae_ratios))}–{format_ratio(max(mae_ratios))}，"
                        if mae_ratios else ""
                    )
                    + "未见像素确认的交替或 2:3 下拉保持。"
                )
            else:
                res.verdict_explanation += " 当前为快速分析，未解码像素，不能确认原生。"
            res.verdict_caveat = (
                "固定 GOP 占主导时，关键帧周期不能用于证明原生；结论只表示抽样范围内未发现直接重复帧证据，"
                "不能排除平滑补帧。可提高抽样段数或全片逐帧复核。"
            )
            return

        # A sample made almost entirely of near-identical frames (static CG, a
        # still shot, a paused screen) cannot distinguish native from
        # interpolated: with no motion there is nothing for the cadence tests to
        # measure.  Reporting "native / high" from such a sample is a false
        # positive, so require at least one genuinely active scene.
        if res.scenes and not pure_scenes:
            res.verdict_code = "uncertain"
            res.verdict_title = f"抽样片段几乎全是静止画面，无法判断（{out} fps，建议提高抽样段数）"
            res.verdict_confidence = "低"
            res.verdict_explanation = (
                f"深度分析抽检 {len(res.scenes)} 段，{len(res.scenes)} 段的近零帧差比例均超过 2%"
                f"（平均 {avg_dup_pct:.1f}%，最高 "
                f"{max(100.0 * s.dup_lt_005 / max(1, s.n_frames - 1) for s in res.scenes):.1f}%），"
                "这些片段缺乏帧间运动，无法测量补帧/重复帧节奏。"
                f"关键帧相位也未锁定低帧率网格（R(24)={r24:.3f}，R(25)={r25:.3f}，R(30)={r30:.3f}）。"
            )
            res.verdict_caveat = (
                "静止画面无法区分原生与插帧：插帧在无运动时与原生输出几乎一致。"
                "请提高抽样段数，或手动挑选高运动片段复核。"
            )
            return

        # Fast mode has no pixel evidence, so it can only clear a file when the
        # keyframe phase is genuinely quiet.  A low-rate candidate that sits well
        # above the random baseline (but below the 0.45 gate) is exactly the case
        # where a green "native" verdict would be overreaching.
        near_locked = [
            (hz, val) for hz, val in (
                ("24 fps", r24), ("25 fps", r25), ("30 fps", r30),
            )
            if val >= max(0.25, res.r_random_baseline * 2.2)
        ]
        if not res.scenes and near_locked:
            top_hz, top_val = max(near_locked, key=lambda p: p[1])
            res.verdict_code = "uncertain"
            res.verdict_title = f"快速分析：{top_hz} 相位接近锁定，无法确认原生（请用深度分析）"
            res.verdict_confidence = "低"
            res.verdict_explanation = (
                f"关键帧相位在 {top_hz} 达 R={top_val:.4f}，明显高于随机基线 {res.r_random_baseline:.3f}"
                f"（约 {top_val / max(res.r_random_baseline, 1e-9):.1f} 倍），但未达到 0.45 的判定阈值；"
                f"其余候选：R(24)={r24:.3f}、R(25)={r25:.3f}、R(30)={r30:.3f}。"
                "快速分析仅扫描数据包与关键帧、未解码像素，既不能据此判补帧，也不能确认原生。"
                "请切换到“深度分析”以像素证据复核。"
            )
            res.verdict_caveat = (
                "相位接近阈值但未越过，属于灰区；该素材若含大量静止画面，"
                "快速模式无法区分原生与插帧，必须靠深度分析的像素抽检。"
            )
            return

        res.verdict_code = "native"
        res.verdict_title = f"未发现明显全局补帧特征，符合原生 {out} fps"
        res.verdict_confidence = "高" if res.scenes else "中（建议开启深度像素分析）"
        if ntsc_out:
            res.verdict_explanation = (
                f"非固定 GOP 切点 {res.non_gop_keyframes} 个的时间相位未锁定任何低帧率网格（"
                f"R(23.976)={r24976:.3f}，R(24)={r24_only:.3f}，R(25)={r25:.3f}，"
                f"R(29.97)={r2997:.3f}，R(30)={r30_only:.3f}；随机基线 ≈ {res.r_random_baseline:.3f}）。"
                "59.94 输出按 60000/1001 的时间相位判定，不套用 60.000 的整数帧 mod χ² 门槛。"
            )
        else:
            res.verdict_explanation = (
                f"关键帧未锁定在 24 / 25 / 30 fps 网格上（R(24)={r24:.3f}，R(25)={r25:.3f}，R(30)={r30:.3f}，随机基线 ≈ {res.r_random_baseline:.3f}）。"
            )
        res.verdict_caveat = "纯统计方法无法 100% 排除按镜头重置相位的高质量 AI 插帧，必要时可抽查高速运动边缘。"
        return

    # Case 2: 50fps family (47–53 fps)
    if 47.0 <= fps <= 53.0:
        # Packet asymmetry is a screening signal only.  In deep mode decoded pixel holds are
        # direct evidence: they override the packet proxy both ways.  Any confirmed hold
        # makes the file non-native even if the packet screen under-counts it; conversely,
        # a packet-side false alarm without pixel confirmation is vetoed below.
        pkt_hold_signal = res.win_heavy_dup_pct >= 10.0 or res.tiny_dup_pct >= 15.0
        has_heavy_dup = px_confirmed if res.scenes else pkt_hold_signal
        mostly_dup = res.win_heavy_dup_pct >= 65.0 and (not res.scenes or px_confirmed)
        hold_note = ""
        phase_note = ""
        if px_confirmed:
            if odd_hold and even_hold:
                phase_note = "两种保持相位均被像素抽检命中，直接说明保持奇偶位可在片段间翻转，故全局关键帧 R(25) 与 mod 2 不锁定单一奇偶位属预期现象。"
            else:
                phase_note = f"本样本像素抽检命中{'奇' if odd_hold else '偶'}数帧保持；编码中保持相位可在不同片段间奇偶翻转，因此全局 R(25) 与 mod 2 未必锁定单一奇偶位。"
            hold_note = (
                f" 深度像素实测另有 {n_hold}/{len(res.scenes)} 段出现交替保持（奇数帧保持 {odd_hold} 段、偶数帧保持 {even_hold} 段；"
                f"一侧帧与前帧 MAE 中位数 <{HOLD_PIX_MAE:g}，另一侧仍明显运动），这是直接解码证据而非包大小推断。"
            )

        gop_note = f"检测到编码器 miniGOP = {res.mini_gop}，锐度/高频能量的周期峰需按 GOP 层级剥离。" if res.mini_gop >= 2 else ""

        # Decoded pixel holds outrank every packet-side signal: a duplicated picture
        # can still be carried by a normal-sized reference packet, so the 2 s window
        # screen reports 0% heavy duplication on high-bitrate UHD encodes.  When most
        # sampled scenes hold, the file is a duplicated output regardless of packets.
        if px_confirmed:
            hold_ratio = n_hold / max(1, len(res.scenes))
            # >=80% of the sampled scenes holding means the file is a duplicated
            # output; a lower share stays the existing "hybrid" verdict.
            if hold_ratio >= 0.8:
                parity_scenes = [s for s in hold_scenes if s.hold_kind in ("odd", "even")]
                held_rates = [
                    float(getattr(s, "dup_odd_lt_1p0_rate", 0.0) or 0.0)
                    if s.hold_kind == "odd" else float(getattr(s, "dup_even_lt_1p0_rate", 0.0) or 0.0)
                    for s in parity_scenes
                ]
                held_mae = [s.mae_odd if s.hold_kind == "odd" else s.mae_even for s in parity_scenes]
                act_mae = [s.mae_even if s.hold_kind == "odd" else s.mae_odd for s in parity_scenes]
                # med_pkt_* are stored in bytes; the report speaks in KB.
                held_pkt = [
                    (s.med_pkt_odd if s.hold_kind == "odd" else s.med_pkt_even) / 1000.0
                    for s in parity_scenes
                ]
                act_pkt = [
                    (s.med_pkt_even if s.hold_kind == "odd" else s.med_pkt_odd) / 1000.0
                    for s in parity_scenes
                ]
                share_txt = f"{100.0 * float(np.median(held_rates)):.0f}%" if held_rates else "-"
                res.suspected_source_fps = 25.0
                res.verdict_code = "dup"
                res.verdict_title = "非原生 50 fps：像素确认 25 fps 重复帧输出"
                res.verdict_confidence = "极高" if (hold_ratio >= 0.8 and n_hold >= 4) else "高"
                res.verdict_explanation = (
                    f"深度分析解码的 {len(res.scenes)} 段中有 {n_hold} 段出现交替保持"
                    f"（奇数帧保持 {odd_hold} 段、偶数帧保持 {even_hold} 段）：保持侧帧与前帧的 MAE 中位数"
                    f" {float(np.median(held_mae)):.2f}，运动侧 {float(np.median(act_mae)):.2f}，"
                    f"保持帧占该侧帧数的中位数 {share_txt}（判据：帧差 <{HOLD_PIX_SCREEN_MAE:g}）。"
                    f"关键帧 R(25 fps) = {r25:.4f}（mod 2 χ² = {chi2:.1f}）。"
                    "这是直接解码像素证据，不依赖包大小推断："
                    f"本片保持帧仍由正常码率的参考帧承载（保持侧包中位数 {float(np.median(held_pkt)):.1f} KB、"
                    f"运动侧 {float(np.median(act_pkt)):.1f} KB），远高于 <{res.hold_pkt_thresh}B 的包筛查门槛，"
                    f"所以全片 2 秒窗口包筛查在此类高码率素材上失效（本次判为重度重复段的窗口仅 {res.win_heavy_dup_pct:.1f}%）。"
                    f"{gop_note}"
                )
                res.verdict_caveat = (
                    "保持类型按输出帧索引的周期位置判定；同一素材内保持相位可能在镜头间奇偶翻转，"
                    "全局关键帧奇偶会被稀释，应以逐段像素证据为准。"
                )
                return
        if mostly_dup:
            res.suspected_source_fps = 25.0
            res.verdict_code = "dup"
            res.verdict_title = "非原生 50 fps：大面积 25 fps 重复帧输出"
            res.verdict_confidence = "极高"
            res.verdict_explanation = (
                f"全片 2s 窗口中单侧极小包高度集中（任一侧 <{res.hold_pkt_thresh}B ≥ 70%，另一侧 <10%）的窗口占比高达 {res.win_heavy_dup_pct:.1f}%，"
                f"关键帧 R(25 fps) = {r25:.4f}，mod 2 χ² = {chi2:.1f}，属于典型的 25 fps 重复帧输出。"
                + (f"像素抽检确认 {n_hold}/{len(res.scenes)} 段存在交替保持（奇位 {odd_hold} / 偶位 {even_hold}）。" if px_confirmed else "")
            )
            return

        if has_heavy_dup:
            # One neutral hybrid title regardless of which evidence branch is used.
            # Do not use words such as "含显著重复帧段": segment-share estimates are
            # reported separately and do not decide the headline wording.
            hybrid_title = "混合帧率：原生 50 fps 特征段 + 25 fps 重复帧段"
            if px_confirmed:
                hybrid_confidence = "高" if n_hold >= 2 else "中–高"
            else:
                hybrid_confidence = "中"
            if pure_scenes and mae_sym and med_mae_25 < 2.5:
                res.suspected_source_fps = 25.0
                res.verdict_code = "hybrid"
                res.verdict_title = hybrid_title
                res.verdict_confidence = hybrid_confidence
                outlier_note = ""
                if len(sym_scenes) < n_pure:
                    outlier_note = f"（其余 {n_pure - len(sym_scenes)} 段含闪光/快速转场等离群波动）"
                ratio_lo, ratio_hi = (min(sym_ratios), max(sym_ratios)) if sym_ratios else (min(mae_ratios), max(mae_ratios))
                # A high-bitrate UHD encode carries duplicate pictures in normal-size
                # reference packets, so the <350 B window screen can read ~0% while
                # pixels confirm holds.  Say that explicitly instead of printing a
                # self-contradictory "重复帧段 ≈0.0%" next to "确认 6/6 段保持".
                if px_confirmed and res.win_heavy_dup_pct < 10.0:
                    composition = (
                        f"全片 2s 窗口双侧极小包筛查几乎无命中（重度单侧聚集仅 {res.win_heavy_dup_pct:.1f}%、混合过渡 {res.win_mixed_pct:.1f}%），"
                        "该类高码率素材的重复画面由正常码率的参考帧承载，包筛查失效；"
                        "因此以解码像素为准。"
                    )
                else:
                    composition = (
                        f"混合构成估计（全片 2s 窗口双侧包筛查，段占比非逐帧）：原生高帧特征段 ≈{res.win_active_pct:.1f}%，25 fps 重复帧段 ≈{res.win_heavy_dup_pct:.1f}%，"
                        f"混合过渡段 ≈{res.win_mixed_pct:.1f}%，其他 ≈{res.win_other_pct:.1f}%。"
                    )
                res.verdict_explanation = (
                    composition
                    + f"剔除近零帧差超过 2% 的场景后，剩 {n_pure} 个纯动态场景，其中 {len(sym_scenes)}/{n_pure} 个呈现帧间运动量 MAE 偶/奇对称"
                    f"（{format_ratio(ratio_lo)}–{format_ratio(ratio_hi)}），"
                    f"MAE 的 25 Hz SNR 中位数 {med_mae_25:.2f}x{outlier_note}，符合原生 50 fps 特征。"
                    f"{hold_note}{phase_note}{gop_note}"
                )
                if r25 > 0.7:
                    res.verdict_caveat = (
                        f"全部/绝大多数切点落在同一奇偶位（R(25)={r25:.4f}，χ²={chi2:.1f}），这可能来自 25 fps 时间线剪辑导出，"
                        "也无法 100% 排除极高质量且失败回退为重复帧的自适应 AI 插帧；建议人工抽查高运动纯动态段的边缘细节。"
                    )
                elif px_confirmed:
                    res.verdict_caveat = (
                        "重复帧在编码中可能由前向引用的廉价帧承载、随后紧跟几乎相同的大包原始帧，且保持相位可在镜头/片段间奇偶翻转；"
                        "因此“奇数帧小包比例”或全局 R(25) 未锁定都不能单独排除重复帧，应以逐帧像素实测为准。"
                    )
            else:
                res.suspected_source_fps = 25.0
                res.verdict_code = "hybrid"
                res.verdict_title = hybrid_title
                res.verdict_confidence = hybrid_confidence
                res.verdict_explanation = (
                    f"混合构成估计（全片 2s 窗口双侧包筛查，段占比非逐帧）：25 fps 重复帧段 ≈{res.win_heavy_dup_pct:.1f}%，原生高帧特征段 ≈{res.win_active_pct:.1f}%，"
                    f"混合过渡段 ≈{res.win_mixed_pct:.1f}%，其他 ≈{res.win_other_pct:.1f}%。"
                    f"关键帧 R(25 fps) = {r25:.4f}（mod 2 χ² = {chi2:.1f}）。{hold_note}{gop_note}"
                    + ("" if res.scenes else "当前仅完成包筛查，建议启用“深度分析（含抽样像素）”以逐帧确认。")
                )
                if px_confirmed:
                    res.verdict_caveat = (
                        "重复帧在编码中可能由前向引用的廉价帧承载、随后紧跟几乎相同的大包原始帧，且保持相位可在镜头/片段间奇偶翻转；"
                        "因此“奇数帧小包比例”或全局 R(25) 未锁定都不能单独排除重复帧，应以逐帧像素实测为准。"
                    )
            return

        if r25 > 0.75 and chi2 > 150:
            res.suspected_source_fps = 25.0
            if pure_scenes and mae_sym and med_mae_25 < 2.2:
                res.verdict_code = "uncertain"
                res.verdict_title = "切点锁死 25 fps 网格，但动态帧对称（需人工复核）"
                res.verdict_confidence = "中"
                res.verdict_explanation = (
                    f"关键帧高度集中在单一奇偶位（R(25)={r25:.4f}，mod 2 χ²={chi2:.1f}），但抽样 {n_pure} 段纯动态场景中 {len(sym_scenes)} 段无重复帧且 MAE 偶/奇对称，"
                    f"MAE 25 Hz SNR 中位数 {med_mae_25:.2f}x。可能是“50 fps 素材在 25 fps 时间线剪辑”，也可能是高质量 25→50 插帧。{gop_note}"
                )
            else:
                res.verdict_code = "interp"
                res.verdict_title = "疑似非原生 50 fps：25 fps 补帧至 50 fps"
                # A 25 Hz packet peak on a GOP harmonic is encoder periodicity, not
                # independent source-rate evidence, so it must not raise confidence.
                pkt25_independent = pkt25 > 8.0 and not _gop_harmonic_index(25.0, fps, res.mini_gop)
                res.verdict_confidence = "高" if (med_mae_25 >= 2.5 or pkt25_independent) else "中"
                res.verdict_explanation = (
                    f"关键帧锁定在 25 fps 奇偶网格（R(25)={r25:.4f}，mod 2 χ²={chi2:.1f}），"
                    f"数据包 25 Hz FFT SNR = {pkt25:.2f}x"
                    + (
                        f"（与 miniGOP={res.mini_gop} 谐波重合，不计为独立证据）。"
                        if _gop_harmonic_index(25.0, fps, res.mini_gop)
                        else "。"
                    )
                    + f"{gop_note}"
                )
            return

        # Sharpness cadence: the signature that survives when a smooth 25->50
        # interpolation leaves no holds.  A synthesised frame is slightly softer
        # than a real one, so |Laplacian| energy pulses at the SOURCE rate
        # (25 Hz).  It is only accepted as interpolation evidence when the
        # temporal MAE sequence is symmetric AND the encoder's even/odd offset
        # layer contrast is weak; packet-spectrum ratios above the fundamental
        # no longer waive the harmonic objection by themselves.
        sharp_policy = _sharpness_evidence_policy(
            res.scenes,
            fps=fps,
            mini_gop=res.mini_gop,
            pure_scenes=pure_scenes,
            mae_sym=mae_sym,
        )
        raw_hits = int(sharp_policy["raw_hits"])
        sharp_hits = int(sharp_policy["hits"])
        sharp_snr = float(sharp_policy["raw_snr"])
        sharp_sel = float(sharp_policy["raw_sel"])
        if sharp_hits >= 2:
            pkt25_independent = pkt25 > 8.0 and not sharp_policy["harmonic"]
            clean_mae = bool(sharp_policy["mae_symmetric"])
            res.suspected_source_fps = 25.0
            res.verdict_code = "interp"
            res.verdict_title = "疑似非原生 50 fps：25 fps 插帧（补帧）至 50 fps"
            res.verdict_confidence = "高" if (sharp_hits >= 3 and (pkt25_independent or sharp_snr >= 4.5)) else "中–高"
            miss_n = len(res.scenes) - sharp_hits
            miss_txt = f"；其余 {miss_n} 段未命中" if miss_n > 0 else "；全部抽样段命中"
            parts = [
                f"抽样 {len(res.scenes)} 段中有 {sharp_hits} 段达到 25 Hz 锐度周期判据"
                f"（命中段 SNR 中位数 {sharp_snr:.2f}x、对相邻 24 Hz 探针的选择性中位数 "
                f"{sharp_sel:.1f}×{miss_txt}）"
            ]
            if clean_mae:
                parts.append(
                    f"帧间运动量 MAE 偶/奇对称（纯动态段中位 SNR {med_mae_25:.2f}x）、无像素保持，"
                    "符合平滑插帧而非重复帧：插帧会生成中间帧，因此不产生重复帧，但会留下源帧率的锐度周期"
                )
            if pkt25_independent:
                parts.append(f"数据包 25 Hz FFT 在非 GOP 频率形成独立尖峰（SNR = {pkt25:.2f}x）")
            if res.mini_gop >= 2:
                step = fps / res.mini_gop
                harm25 = int(sharp_policy["harmonic"])
                if harm25:
                    parts.append(
                        f"miniGOP={res.mini_gop} 的谐波间距为 {step:.2f} Hz，25 Hz 恰为第 {harm25} 次谐波；"
                        f"但 even/odd offset 层的包大小中位对比仅 "
                        f"{sharp_policy['layer_packet_contrast']:.2f}×（<{LAYER_PACKET_CONTRAST_STRONG:g}×），"
                        "不足以单独产生该周期；"
                        f"同时 {len(sym_scenes)}/{n_pure} 个纯动态段 MAE 偶/奇对称"
                        f"（中位 SNR {med_mae_25:.2f}x），仍支持平滑插帧而非纯编码器层级"
                    )
                else:
                    parts.append(
                        f"miniGOP={res.mini_gop} 的谐波间距为 {step:.2f} Hz，25 Hz 不落在其谐波上，排除编码器周期解释"
                    )
            res.verdict_explanation = "；".join(parts) + "。"
            res.verdict_caveat = (
                "锐度周期是插帧的间接证据：若素材本身在 25 fps 时间线上剪辑，或编码器对 25 Hz 有周期性 QP 分配，也可能出现类似谱峰；"
                "建议抽查高运动段落的物体边缘是否有拖影或果冻伪影。"
            )
            return

        if raw_hits >= 2 and sharp_policy["evidence_veto"]:
            # A strong even/odd layer contrast + symmetric MAE is the classic
            # encoder QP/B-frame pattern (native-like); the existing flow below
            # already handles the clean-pixel cases.  Everything else with a
            # raw cadence is ambiguous and must NOT fall through to "native".
            clean_layered = (
                bool(sharp_policy["harmonic"])
                and bool(sharp_policy["strong_layer"])
                and bool(sharp_policy["mae_symmetric"])
            )
            if not clean_layered:
                res.verdict_code = "uncertain"
                res.verdict_confidence = "中"
                if sharp_policy["strong_layer"]:
                    res.verdict_title = (
                        f"25 Hz 锐度峰与 miniGOP={res.mini_gop} 编码层级混杂，无法确认插帧（50 fps，需人工复核）"
                    )
                else:
                    res.verdict_title = "25 Hz 锐度峰存在，但帧间运动量不对称，无法确认插帧（50 fps，需人工复核）"
                bits = [
                    f"抽样 {len(res.scenes)} 段中有 {raw_hits} 段在 25 Hz 出现选择性锐度峰"
                    f"（SNR 中位 {sharp_snr:.2f}x、对 24 Hz 选择性 {sharp_sel:.1f}×）"
                ]
                if sharp_policy["harmonic"]:
                    bits.append(
                        f"25 Hz 是 miniGOP={res.mini_gop} 的第 {int(sharp_policy['harmonic'])} 次谐波"
                        + (
                            f"，even/odd offset 层包大小中位对比 {sharp_policy['layer_packet_contrast']:.1f}×，"
                            "强 QP/B 帧层级本身即可产生同样的 25 Hz 交替"
                            if sharp_policy["strong_layer"]
                            else ""
                        )
                    )
                if not sharp_policy["mae_symmetric"]:
                    bits.append(
                        f"但纯动态段仅 {len(sym_scenes)}/{n_pure} 段 MAE 偶/奇对称，"
                        "帧间运动量明显不对称，不符合平滑插帧应有的对称运动特征"
                    )
                bits.append("现有统计无法把插帧与编码层级分开，需人工复核")
                res.verdict_explanation = "；".join(bits) + "。"
                res.verdict_caveat = (
                    "不排除高运动段存在拖影/果冻等可直接辨认的插帧伪影，也不排除原生高帧率叠加了编码层级；"
                    "建议人工抽查高运动画面边缘，或确认片源制作/转播格式。"
                )
                return

        # Fast mode never decodes pixels.  A weak-but-real packet suspicion below the
        # strong alarm gate must not be presented as a confident native verdict.
        fast_weak_suspicion = (
            not res.scenes
            and not pkt_hold_signal
            and (res.win_heavy_dup_pct > 0.0 or res.win_mixed_pct > 0.0 or res.win_hold_candidate_pct > 0.0)
        )
        if fast_weak_suspicion:
            res.verdict_code = "uncertain"
            res.verdict_title = "快速分析：检出疑似单侧极小包窗口，无法确认原生（请用深度分析）"
            res.verdict_confidence = "低"
            res.verdict_explanation = (
                f"全片 2s 窗口双侧包筛查发现重度单侧聚集 {res.win_heavy_dup_pct:.1f}%、混合过渡 {res.win_mixed_pct:.1f}%、"
                f"可供深度分析定向抽检的候选窗口 {res.win_hold_candidate_pct:.1f}%，尚未达到快速模式强报警门槛（重度 ≥10% 或 <200B ≥15%）。"
                "快速分析仅扫描数据包与关键帧、未解码像素，无法区分真实重复帧与编码器小包/GOP 结构，"
                "因此既不能据此判混合，也不能确认原生。请切换到“深度分析”并重新分析。"
            )
            res.verdict_caveat = "快速模式零解码，仅能筛查明显的包大小异常；未触发强报警不等于原生。"
            return

        if not cuts_ok:
            fixed_gops = getattr(res, "fixed_gop_intervals", []) or []
            key_note = (
                f"固定 GOP 间隔 {fixed_gops or '未识别'} 帧占绝对多数，非固定 GOP 切点仅 {res.non_gop_keyframes} 个（不足 30 个），"
                "关键帧 R 与 mod χ² 周期检验无统计效力，未纳入判定；固定 GOP 的关键帧不再回退计入 R。"
            )
            clean_px = _clean_pixel_evidence(res.scenes, pure_scenes, mae_sym)
            if clean_px and not pkt_hold_signal and not px_confirmed:
                res.verdict_code = "native"
                res.verdict_title = "未发现明显补帧或重复帧特征，倾向原生 50 fps（关键帧相位证据不足）"
                res.verdict_confidence = "中–高"
                res.verdict_explanation = (
                    key_note
                    + f" 深度分析抽检 {len(res.scenes)} 段像素未见交替保持，低差异帧平均 {avg_dup_pct:.1f}%，"
                    f"MAE 偶/奇比 {format_ratio(min(mae_ratios))}–{format_ratio(max(mae_ratios))}；"
                    f"全片 2 秒窗口双侧包筛查重度单侧聚集 {res.win_heavy_dup_pct:.1f}%。综合像素与包筛查证据，倾向原生 50 fps。"
                )
                res.verdict_caveat = (
                    "关键帧周期证据不足（固定 GOP 占主导），本结论基于抽样像素与包筛查，"
                    "不能完全排除局部补帧；可提高抽样段数或做全片逐帧复核。"
                )
                return
            res.verdict_code = "uncertain"
            res.verdict_title = "未发现明确重复帧证据，但关键帧周期证据不足（50 fps，待复核）"
            res.verdict_confidence = "中" if res.scenes else "低"
            res.verdict_explanation = key_note + (
                f" 抽检 {len(res.scenes)} 段像素未见交替保持，低差异帧平均 {avg_dup_pct:.1f}%。"
                if res.scenes else " 快速分析未解码像素，不能确认原生。"
            )
            res.verdict_caveat = "固定 GOP 占主导时，关键帧周期不能用于证明原生；请结合逐帧像素检查复核。"
            return

        # Same static-sample guard as the 60 fps branch: a sample without any
        # genuinely active scene cannot separate native from interpolated.
        if res.scenes and not pure_scenes:
            res.verdict_code = "uncertain"
            res.verdict_title = "抽样片段几乎全是静止画面，无法判断（50 fps，建议提高抽样段数）"
            res.verdict_confidence = "低"
            res.verdict_explanation = (
                f"深度分析抽检 {len(res.scenes)} 段，近零帧差比例均超过 2%"
                f"（平均 {avg_dup_pct:.1f}%），这些片段缺乏帧间运动，无法测量补帧/重复帧节奏。"
                f"关键帧也未锁定 25 fps 网格（mod 2 χ² = {chi2:.1f}，R(25 fps) = {r25:.4f}）。"
            )
            res.verdict_caveat = (
                "静止画面无法区分原生与插帧：插帧在无运动时与原生输出几乎一致。"
                "请提高抽样段数，或手动挑选高运动片段复核。"
            )
            return

        # Fast-mode grey zone: 25 fps phase clearly above baseline but below gate.
        if not res.scenes and r25 >= max(0.25, res.r_random_baseline * 2.2):
            res.verdict_code = "uncertain"
            res.verdict_title = "快速分析：25 fps 相位接近锁定，无法确认原生（请用深度分析）"
            res.verdict_confidence = "低"
            res.verdict_explanation = (
                f"关键帧相位在 25 fps 达 R={r25:.4f}，明显高于随机基线 {res.r_random_baseline:.3f}"
                f"（约 {r25 / max(res.r_random_baseline, 1e-9):.1f} 倍），但未达到 0.45 的判定阈值。"
                "快速分析未解码像素，既不能据此判补帧，也不能确认原生；请切换到“深度分析”。"
            )
            res.verdict_caveat = "相位接近阈值但未越过，属于灰区，必须靠深度分析的像素抽检复核。"
            return

        res.verdict_code = "native"
        unconfirmed_pkt = bool(res.scenes and pkt_hold_signal and not px_confirmed)
        if unconfirmed_pkt:
            res.verdict_title = "未获像素确认重复帧，倾向原生 50 fps（包筛查疑似窗口已抽检排除）"
            res.verdict_confidence = "中–高"
            res.verdict_explanation = (
                f"双侧包筛查发现 {res.win_heavy_dup_pct:.1f}% 的 2s 窗口单侧极小包偏多，但定向抽检的 {len(res.scenes)} 段像素均未出现交替保持；"
                f"关键帧也未锁定 25 fps 网格（mod 2 χ² = {chi2:.1f}，R(25 fps) = {r25:.4f}，随机基线 ≈ {res.r_random_baseline:.3f}）。{gop_note}"
            )
        elif not res.scenes:
            res.verdict_title = "快速筛查未见明显包/关键帧异常，倾向原生 50 fps（未做像素验证）"
            res.verdict_confidence = "中"
            res.verdict_explanation = (
                f"全片关键帧未锁定在 25 fps 网格上（mod 2 χ² = {chi2:.1f}，R(25 fps) = {r25:.4f}，随机基线 ≈ {res.r_random_baseline:.3f}），"
                f"双侧包筛查未检出重度单侧聚集或混合过渡窗口。{gop_note}"
                "该结论仅为快速筛查倾向，未解码像素，不能确认原生。"
            )
        else:
            res.verdict_title = "未发现全局补帧或重复帧特征，符合原生 50 fps"
            res.verdict_confidence = "高"
            res.verdict_explanation = (
                f"全片关键帧未锁定在 25 fps 网格上（mod 2 χ² = {chi2:.1f}，R(25 fps) = {r25:.4f}，随机基线 ≈ {res.r_random_baseline:.3f}），"
                f"双侧筛查的重度单侧极小包窗口仅 {res.win_heavy_dup_pct:.1f}%。{gop_note}"
            )
        if res.scenes:
            res.verdict_caveat = "纯统计方法无法 100% 排除按镜头重置相位的高质量 AI 插帧，如需终极确认可肉眼对比高速运动奇偶帧边缘。"
        else:
            res.verdict_caveat = "快速模式未解码像素，只能初筛；高比例极小包、静止/黑场或自适应编码都可能干扰，确认原生请用“深度分析”。"
        return

    res.verdict_code = "uncertain"
    res.verdict_title = f"非典型高帧率（{fps:.2f} fps），请结合图表人工判断"
    res.verdict_confidence = "低"
    res.verdict_explanation = f"标称帧率 {fps:.3f} fps，暂未匹配 50/60 fps 常见补帧规则。"


def analyze_video(
    path: str,
    deep: bool = True,
    n_scenes: int = 6,
    scene_dur_sec: float = 5.0,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> AnalysisResult:
    def report(pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, msg)

    def check_cancel() -> None:
        if cancel_check and cancel_check():
            raise InterruptedError("分析已取消")

    ffprobe = find_binary("ffprobe")
    ffmpeg = find_binary("ffmpeg")
    if not ffprobe:
        raise RuntimeError("未在 PATH 中找到 ffprobe，请先安装 FFmpeg 并加入环境变量。")
    if deep and not ffmpeg:
        raise RuntimeError("深度模式需要 ffmpeg，未在 PATH 中找到。")

    report(5, "阶段 1：读取视频基础元数据…")
    meta = _read_metadata(ffprobe, path)
    fmt = meta.get("format", {})
    vstreams = [s for s in meta.get("streams", []) if s.get("codec_type") == "video"]
    if not vstreams:
        raise RuntimeError("文件中未检测到视频流。")
    vs = vstreams[0]

    r_fps_str = vs.get("r_frame_rate", "0/0")
    avg_fps_str = vs.get("avg_frame_rate", "0/0")
    r_fps_frac = _rate_fraction(r_fps_str)
    r_fps = float(r_fps_frac) if r_fps_frac is not None else parse_frac(r_fps_str)
    avg_fps = parse_frac(avg_fps_str)
    duration = float(fmt.get("duration") or vs.get("duration") or 0.0)
    try:
        container_start_time = float(fmt.get("start_time") or 0.0)
    except (TypeError, ValueError):
        container_start_time = 0.0
    file_size_mb = float(fmt.get("size") or os.path.getsize(path)) / (1024.0 * 1024.0)
    br = float(vs.get("bit_rate") or fmt.get("bit_rate") or 0.0) / 1e6
    width = int(vs.get("width") or 0)
    height = int(vs.get("height") or 0)
    color_info = f"{vs.get('color_space', '-')}/{vs.get('color_transfer', '-')}/{vs.get('color_primaries', '-')}"

    check_cancel()
    report(15, "阶段 2：扫描全片数据包与关键帧（零解码）…")
    pkts_decode = _read_packets(ffprobe, path, cancel_check=cancel_check)
    if len(pkts_decode) < 30:
        raise RuntimeError("视频数据包过少，无法进行分析。")

    mini_gop = _detect_mini_gop(pkts_decode, r_fps if 10 < r_fps < 150 else (avg_fps or 30.0))

    pkts = sorted(pkts_decode, key=lambda x: x[0])
    pts_arr = np.array([p[0] for p in pkts], dtype=np.float64)
    size_arr = np.array([p[2] for p in pkts], dtype=np.float64)
    kf_arr = np.array([p[3] for p in pkts], dtype=bool)
    diffs = np.diff(pts_arr)
    med_dt = float(np.median(diffs)) if len(diffs) else 0.0
    fps_nom = r_fps if 10.0 <= r_fps <= 150.0 else (1.0 / med_dt if med_dt > 0 else 30.0)
    # Snap common nominal rates cleanly for frame index rounding
    for snap in (23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0):
        if abs(fps_nom - snap) < 0.02:
            fps_nom = snap
            break
    is_cfr = bool(len(diffs) > 0 and (np.percentile(diffs, 99) - np.percentile(diffs, 1)) < 0.0025)

    # Frame indices must follow the container's exact rational rate.  Using the
    # rounded 59.94 label instead of 60000/1001 drifts and merges indices after
    # ~500k frames (~2h19m).
    fps_for_frames = float(r_fps_frac) if (r_fps_frac is not None and 10.0 <= r_fps <= 150.0) else fps_nom
    frames = frame_indices_from_pts(pts_arr, fps_for_frames)
    kf_frames = frames[kf_arr]
    kf_pts = pts_arr[kf_arr]
    kf_diffs = np.diff(kf_frames)

    # Identify fixed-GOP intervals (e.g. 300f at 50fps, 250f, 540f, etc.).
    # Any dominant repeated interval counts, not only multiples of 24/25/30.
    fixed_gops = _detect_fixed_gops(kf_diffs)
    fixed_gop_set = set(fixed_gops)
    non_gop_mask = np.array([True] + [int(d) not in fixed_gop_set for d in kf_diffs]) if len(kf_frames) else np.array([], dtype=bool)
    sc_frames = kf_frames[non_gop_mask] if len(kf_frames) else np.array([], dtype=int)
    sc_pts = kf_pts[non_gop_mask] if len(kf_frames) else np.array([], dtype=float)

    kf_mod, kf_chi2 = {}, {}
    kf_mod_ng, kf_chi2_ng = {}, {}
    for m in (2, 3, 4, 5, 6, 8, 10, 12, 24):
        c_all = Counter(int(f) % m for f in kf_frames)
        v_all = [c_all.get(i, 0) for i in range(m)]
        kf_mod[m] = v_all
        kf_chi2[m] = chi_square_uniform(v_all)

        c_ng = Counter(int(f) % m for f in sc_frames)
        v_ng = [c_ng.get(i, 0) for i in range(m)]
        kf_mod_ng[m] = v_ng
        kf_chi2_ng[m] = chi_square_uniform(v_ng)

    m2_seq = [int(f) % 2 for f in kf_frames]
    sw = sum(1 for a, b in zip(m2_seq, m2_seq[1:]) if a != b)
    kf_m2_sw = sw / max(1, len(m2_seq) - 1)

    # Never fall back to all keyframes: a fixed GOP (e.g. 120 frames @ 59.94 =
    # 2.002 s) sits almost exactly on 23.976 Hz / 29.97 Hz grids and would fake
    # R ~ 1.0 for those candidates.  With too few non-GOP cuts, R is unusable.
    r_usable = len(sc_pts) >= 30
    pts_for_r = sc_pts if r_usable else np.array([], dtype=np.float64)
    r_scores = {
        fps_c: float(np.abs(np.mean(np.exp(2j * np.pi * pts_for_r * _candidate_hz(fps_c)))))
        for fps_c in CANDIDATE_FPS
    } if r_usable else {}
    r_rand = 1.0 / math.sqrt(len(sc_pts)) if r_usable else 0.0
    # Constant spacing (regular GOP / regular cuts) gives R_step = 1.0 for every
    # candidate, so it is only reported when the intervals actually vary.
    r_step_usable = r_usable and _step_phase_usable(pts_for_r)
    r_step_scores = _step_phase_scores(pts_for_r) if r_step_usable else {}

    # Time chunks for mod-12 stability
    chunk_step = 20000
    chunk_mod12 = []
    if len(kf_frames):
        for s_f in range(0, int(kf_frames[-1]) + 1, chunk_step):
            sub = [int(f) for f in kf_frames if s_f <= f < s_f + chunk_step]
            if sub:
                c12 = Counter(f % 12 for f in sub)
                chunk_mod12.append((
                    max(0.0, s_f / fps_nom - container_start_time) / 60.0,
                    max(0.0, (s_f + chunk_step) / fps_nom - container_start_time) / 60.0,
                    [c12.get(i, 0) for i in range(12)],
                ))

    # Packet-size FFT (middle up to 40,000 frames)
    report(30, "计算数据包大小 FFT 与 2s 窗口分层…")
    n_total = len(size_arr)
    s_start = min(10000, n_total // 6)
    s_end = min(s_start + 40000, n_total)
    mid_s = size_arr[s_start:s_end] - np.mean(size_arr[s_start:s_end])
    sp = np.abs(np.fft.rfft(mid_s))
    fq = np.fft.rfftfreq(len(mid_s), d=1.0 / fps_nom)
    # Downsample FFT spectrum for smooth UI plotting (max ~450 bins, preserving local peaks!)
    n_bins = min(400, len(sp))
    edges = np.linspace(0, len(sp) - 1, n_bins + 1).astype(int)
    plot_f, plot_a = [], []
    for i in range(n_bins):
        lo, hi = edges[i], max(edges[i] + 1, edges[i + 1])
        seg_max = int(np.argmax(sp[lo:hi])) + lo
        plot_f.append(float(fq[seg_max]))
        plot_a.append(float(sp[seg_max]))
    # Normalize amplitude for plotting
    max_a = max(plot_a) if plot_a else 1.0
    if max_a > 0:
        plot_a = [a / max_a for a in plot_a]

    pkt_fft_snr = {}
    for ft in (5.0, 6.25, 7.5, 10.0, 12.0, 12.5, 15.0, 20.0, 22.5, 23.976, 24.0, 25.0, 29.97, 30.0):
        # Skip probes strictly above Nyquist (30.0 at 59.94 is not a real bin).
        if ft <= fps_nom / 2.0 + 1e-6:
            pkt_fft_snr[ft] = fft_snr(mid_s, fps_nom, ft)

    # At Nyquist the bin alone cannot distinguish a genuine narrow peak from a
    # broadband odd/even term; the neighbouring bins can.  Record the verdict so
    # the report does not throw away a real peak (or trust a fake one).
    nyquist_aggregate = _nyquist_is_broadband_aggregate(mid_s, fps_nom)

    tiny_dup_pct = 100.0 * float(np.sum(size_arr < DUP_PKT_BYTES)) / max(1, n_total)
    tiny_600_pct = 100.0 * float(np.sum(size_arr < 600)) / max(1, n_total)
    tiny_1k_pct = 100.0 * float(np.sum(size_arr < 1000)) / max(1, n_total)

    # 2-second window timeline: two-sided packet asymmetry screening.  A held picture can
    # be encoded as a cheap copy on either parity followed by a large-packet original, so
    # both parities must be inspected.  Stage 3 confirms candidates from decoded pixels.
    win_len = max(20, int(round(2.0 * fps_nom)))
    active_min_bytes = 1000.0 if br < 8.0 else 2000.0
    win_stats: list[tuple[int, float, float, float, float, bool, float, float]] = []
    w_times, w_dup, w_ratio = [], [], []
    n_heavy = n_mixed = n_active = n_candidate = 0
    for i in range(0, n_total - win_len + 1, win_len):
        wf = frames[i:i + win_len]
        ws = size_arr[i:i + win_len]
        ev = ws[wf % 2 == 0]
        od = ws[wf % 2 == 1]
        me = float(np.median(ev)) if len(ev) else 0.0
        mo = float(np.median(od)) if len(od) else 0.0
        even_tiny_pct = 100.0 * float(np.mean(ev < HOLD_PKT_BYTES)) if len(ev) else 0.0
        odd_tiny_pct = 100.0 * float(np.mean(od < HOLD_PKT_BYTES)) if len(od) else 0.0
        category, score, candidate = _classify_packet_window(even_tiny_pct, odd_tiny_pct, me, mo, active_min_bytes)
        if category == "heavy":
            n_heavy += 1
        elif category == "mixed":
            n_mixed += 1
        elif category == "active":
            n_active += 1
        if candidate:
            n_candidate += 1
        rat = me / (mo + 1.0)
        win_stats.append((int(wf[0]), me, mo, rat, score, candidate, even_tiny_pct, odd_tiny_pct))
        # Relative to the container start: absolute PTS on a broadcast TS capture
        # would put the chart's x axis at ~1400 min instead of the clip length.
        w_times.append(max(0.0, float(wf[0]) / fps_nom - container_start_time) / 60.0)
        w_dup.append(score)
        w_ratio.append(min(rat, 50.0))

    nw = max(1, len(win_stats))
    n_other = len(win_stats) - n_heavy - n_mixed - n_active

    res = AnalysisResult(
        path=path,
        file_size_mb=file_size_mb,
        duration_sec=duration,
        codec=str(vs.get("codec_name", "-")).upper(),
        profile=str(vs.get("profile", "-")),
        width=width,
        height=height,
        pix_fmt=str(vs.get("pix_fmt", "-")),
        r_frame_rate=r_fps_str,
        avg_frame_rate=avg_fps_str,
        fps_nom=fps_nom,
        has_b_frames=int(vs.get("has_b_frames") or 0),
        bit_rate_mbps=br,
        color_info=color_info,
        total_packets=n_total,
        pts_diff_med_ms=med_dt * 1000.0,
        is_cfr=is_cfr,
        total_keyframes=len(kf_frames),
        non_gop_keyframes=len(sc_frames),
        fixed_gop_intervals=fixed_gops,
        kf_mod=kf_mod,
        kf_chi2=kf_chi2,
        kf_mod_non_gop=kf_mod_ng,
        kf_chi2_non_gop=kf_chi2_ng,
        kf_m2_switch_rate=kf_m2_sw,
        r_scores=r_scores,
        r_random_baseline=r_rand,
        chunk_mod12=chunk_mod12,
        r_step_scores=r_step_scores,
        r_scores_usable=r_usable,
        kf25_chain_rate=_kf25_chain_rate(sc_frames),
        mini_gop=mini_gop,
        pkt_fft_freqs=plot_f,
        pkt_fft_amps=plot_a,
        pkt_fft_snr=pkt_fft_snr,
        pkt_fft_nyquist_aggregate=nyquist_aggregate,
        tiny_600_pct=tiny_600_pct,
        tiny_1k_pct=tiny_1k_pct,
        win_times_min=w_times,
        win_dup_pct=w_dup,
        win_pkt_ratio=w_ratio,
        win_active_pct=100.0 * n_active / nw,
        win_heavy_dup_pct=100.0 * n_heavy / nw,
        win_mixed_pct=100.0 * n_mixed / nw,
        win_other_pct=100.0 * n_other / nw,
        analysis_mode="deep" if deep else "fast",
        dup_pkt_thresh=DUP_PKT_BYTES,
        tiny_dup_pct=tiny_dup_pct,
        hold_pkt_thresh=HOLD_PKT_BYTES,
        win_hold_candidate_pct=100.0 * n_candidate / nw,
    )

    # Stage 3: Sampled scene pixel forensics
    if deep and ffmpeg and fps_nom >= 40.0:
        pkts_by_f = {int(frames[i]): (int(size_arr[i]), bool(kf_arr[i])) for i in range(n_total)}
        # Scene indices are absolute PTS x fps, so the sample range must share that
        # origin; otherwise every pick lands at the start of the file.
        starts = _select_sample_starts(
            fps_nom,
            duration,
            win_stats,
            n_scenes=n_scenes,
            scene_dur_sec=scene_dur_sec,
            bit_rate_mbps=br,
            frame_offset=int(frames[0]) if len(frames) else 0,
        )

        for idx, f0 in enumerate(starts):
            check_cancel()
            pct = 42 + int(52.0 * idx / max(1, len(starts)))
            report(
                pct,
                f"阶段 3：动态片段像素抽检（{idx + 1}/{len(starts)}）"
                f" · 起始 {max(0.0, f0 / fps_nom - container_start_time) / 60.0:.2f} 分钟…",
            )
            try:
                sc = _analyze_scene_pixels(
                    ffmpeg, path, f0, fps_nom, width, height,
                    kf_frames, pkts_by_f, mini_gop, dur_sec=scene_dur_sec,
                    kf_pts=kf_pts, container_start_time=container_start_time,
                )
                res.scenes.append(sc)
            except Exception:
                # Skip a single failed decode (e.g. near EOF) without failing whole report
                continue

    report(97, "汇总证据并生成结论…")
    _decide_verdict(res)
    report(100, "分析完成")
    return res


def _chart_mod_view(res: AnalysisResult) -> int:
    """Mirror the GUI's automatic mod selection for the report."""
    fps = res.fps_nom
    if 47.0 <= fps <= 53.0:
        return 2
    if fps >= 57.0:
        src = getattr(res, "suspected_source_fps", 0.0) or 0.0
        if abs(src - 24.0) < 0.05:
            return 5  # 24 -> 60 (2.5x) or 23.976 -> 59.94 (2.5x)
        if abs(src - 30.0) < 0.05:
            return 2
        if _is_ntsc_60(fps):
            # No diagnosed source: the most common NTSC cadence grid is 2.5x.
            return 5
        return 12
    return 12


def _chart_observations(res: AnalysisResult) -> list[str]:
    """Summarize what each of the four overview charts shows for this result."""
    obs: list[str] = []

    # 1) keyframe modulo distribution (same view/basis as the GUI chart)
    m = _chart_mod_view(res)
    use_ng = bool(res.fixed_gop_intervals)
    counts = (res.kf_mod_non_gop if use_ng else res.kf_mod).get(m, [])
    chi = (res.kf_chi2_non_gop if use_ng else res.kf_chi2).get(m, 0.0)
    basis = "非固定 GOP 切点" if use_ng else "全部关键帧 / 未检测到固定 GOP"
    if not counts:
        obs.append(f"- **关键帧 mod {m} 分布**：无可用关键帧数据。")
    else:
        n_used = sum(counts)
        if n_used < 30:
            obs.append(
                f"- **关键帧 mod {m} 分布**（{basis}，共 {n_used} 个）：χ² = {chi:.1f}；"
                "样本不足 30 个，χ² 与槽位比例无统计效力。**判读**：关键帧周期证据不足，不据此判原生或补帧。"
            )
        else:
            expected = n_used / len(counts)
            hot = sorted(
                ((i, c) for i, c in enumerate(counts) if c > expected * 1.4),
                key=lambda pair: pair[1],
                reverse=True,
            )
            if hot:
                shown = "、".join(f"槽位 {i}={c}（{c / n_used * 100:.1f}%）" for i, c in hot[:6])
                more = " 等" if len(hot) > 6 else ""
                detail = f"高于均匀期望的槽位：{shown}{more}（均匀期望每槽 {expected:.1f}）"
                if m == 12:
                    hint = "提示 25 fps 网格或 25→60.000 fps 的 12 帧周期（不适用于 59.94 输出），需结合 R 与 FFT 确认。"
                elif m == 5:
                    hint = "提示 24 fps 网格或 24→60 / 23.976→59.94 的 2.5× 周期，需结合 R 与 FFT 确认。"
                elif m == 2:
                    hint = "提示奇偶位锁定（可见于 25→50 / 30→60 / 29.97→59.94 或低帧率时间线），需结合 R 与像素分析确认。"
                else:
                    hint = "提示存在低帧率周期线索，需结合其他指标确认。"
            else:
                detail = f"各槽位接近均匀（均匀期望每槽 {expected:.1f}）"
                hint = "本模数下未见明显低帧率周期锁定。"
            obs.append(
                f"- **关键帧 mod {m} 分布**（{basis}，共 {n_used} 个）：χ² = {chi:.1f}；{detail}。**判读**：{hint}"
            )

    # 2) circular phase concentration R
    r_usable = bool(getattr(res, "r_scores_usable", True)) and bool(res.r_scores)
    if not r_usable:
        n_cut = getattr(res, "non_gop_keyframes", 0)
        obs.append(
            f"- **源帧率相位集中度 R**：不适用——非固定 GOP 切点仅 {n_cut} 个（不足 30 个）。"
            "固定 GOP 关键帧不参与相位统计，否则固定 GOP 周期会混叠成 23.976 / 29.97 Hz 的假锁定。"
            "**判读**：关键帧相位统计无统计效力，本轮不用于判定。"
        )
    else:
        r24 = max(res.r_scores.get(24.0, 0.0), res.r_scores.get(23.976, 0.0))
        r25 = res.r_scores.get(25.0, 0.0)
        r30 = max(res.r_scores.get(30.0, 0.0), res.r_scores.get(29.97, 0.0))
        baseline = max(res.r_random_baseline, 1e-12)
        candidates = [(24.0, r24), (25.0, r25), (30.0, r30)]
        best_hz, best_r = max(candidates, key=lambda pair: pair[1])
        above = [f"{hz:g} fps" for hz, val in candidates if val >= 0.45]
        r_tail = f"{'、'.join(above)} 达到 0.45 阈值" if above else "24 / 25 / 30 fps 均未达到 0.45 阈值"
        r_line = (
            f"- **源帧率相位集中度 R**：23.976/24 fps={r24:.4f}、25 fps={r25:.4f}、29.97/30 fps={r30:.4f}"
            f"（随机基线≈{baseline:.3f}）；最高为 {best_hz:g} fps（约基线的 {best_r / baseline:.1f} 倍）；{r_tail}。"
        )
        # R_step / the 12-frame residue chain describe a 25 -> 60.000 cadence
        # only.  Reporting them for a 50 fps file is meaningless, and quoting a
        # R_step below its own 0.45 gate as "supporting" is simply wrong.
        r_step25 = res.r_step_scores.get(25.0, 0.0)
        ntsc_60 = _is_ntsc_60(res.fps_nom)
        # 25 -> 60.000 cadence only: excludes 59.94 (handled separately above).
        sixty_000 = 57.0 <= res.fps_nom <= 60.5 and not _is_ntsc_60(res.fps_nom)
        phase_reset_used = False
        if res.suspected_source_fps == 25.0 and r25 < 0.45 and r_step25 > 0:
            if ntsc_60 and r_step25 >= 0.55:
                phase_reset_used = True
                r_line += (
                    f" 全局相位可能被分段重置稀释：R_step(25)={r_step25:.4f}"
                    f"（≥0.55 门槛，59.94 输出按时间相位判定，不用 12 帧余数链）。"
                )
            elif sixty_000 and r_step25 >= 0.45:
                phase_reset_used = True
                r_line += (
                    f" 全局相位可能被分段重置稀释：R_step(25)={r_step25:.4f}，"
                    f"25→60 余数链命中率 {res.kf25_chain_rate * 100:.1f}%。"
                )
            elif sixty_000:
                r_line += (
                    f" 相邻切点间隔的 R_step(25)={r_step25:.4f}，"
                    "未达 0.45 的相位重置门槛，不足以支持 25→60 节奏。"
                )
            # 50 fps: R_step has no meaning for a 25->50 cadence, stay silent.
        if above:
            r_hint = f"切点锁定在 {'、'.join(above)} 网格，支持低帧率源或补帧判断。"
        elif phase_reset_used:
            if ntsc_60:
                r_hint = "低帧率全局单相位 R 未达阈值，但 R_step(25) 支持分段相位重置的 25 Hz 节奏（59.94 输出按时间相位判定，不用 12 帧余数链）。"
            else:
                r_hint = "低帧率全局单相位 R 未达阈值，但 R_step 与余数链支持分段相位重置的 25→60 节奏。"
        else:
            r_hint = "低帧率候选均未明显高于基线，未见低帧率网格锁定。"
        r_line += f" **判读**：{r_hint}"
        obs.append(r_line)

    # 3) packet-size FFT
    target = res.suspected_source_fps
    harm_idx = _gop_harmonic_index(target, res.fps_nom, res.mini_gop) if target > 0 else 0
    step = (res.fps_nom / res.mini_gop) if res.mini_gop >= 2 else 0.0
    nyquist = target > 0 and _is_nyquist(target, res.fps_nom)
    nyq_aggregate = bool(getattr(res, "pkt_fft_nyquist_aggregate", False))
    # Build the note from independent facts, because they can hold at the same
    # time (50 fps + miniGOP=16 -> 25 Hz is the 8th harmonic AND the Nyquist bin).
    note_parts: list[str] = []
    if nyquist:
        note_parts.append(
            f"{target:g} Hz 是 {res.fps_nom:g} fps 的**奈奎斯特频率**（最后一个实数 bin）"
            + (
                "，且邻近频段仍处噪声底，说明该值聚合了全部奇偶交替分量、并未隔离窄带，"
                "**此处的高 SNR 不代表存在窄峰**"
                if nyq_aggregate
                else "，但邻近频段呈明显窄峰上升沿，可视为真实周期峰而非宽频聚合"
            )
        )
    if target > 0 and harm_idx:
        note_parts.append(
            f"{target:g} Hz 恰为 miniGOP={res.mini_gop} 的第 {harm_idx} 次谐波"
            f"（谐波间距 {step:.4g} Hz），与橙色虚线重合的紫点线就是它本身，"
            "该峰属编码器 QP 周期，**不构成独立的源帧率证据**"
        )
    elif target > 0 and res.mini_gop >= 2 and not nyquist:
        note_parts.append(
            f"{target:g} Hz 不落在 miniGOP={res.mini_gop} 的谐波上（谐波间距 {step:.4g} Hz），"
            "该峰与编码器周期无关，可作为独立线索"
        )
    harmonic_note = ("；" + "；".join(note_parts)) if note_parts else ""
    if target > 0 and target in res.pkt_fft_snr:
        snr = res.pkt_fft_snr[target]
        level = "高于 3.5x 参考阈值" if snr >= 3.5 else "未达 3.5x 参考阈值"
        fft_prefix = f"高亮源频率 {target:g} Hz，SNR = {snr:.2f}x（{level}）"
        if nyquist and nyq_aggregate:
            fft_hint = (
                f"{target:g} Hz 落在奈奎斯特 bin，读数受奇偶交替总量驱动，"
                "**不作为该源帧率的独立证据**；橙色虚线只是标记待验证频率，不代表图上测到窄峰。"
                "判定应以关键帧 mod、R 与像素锐度周期为准。"
            )
        elif nyquist:
            fft_hint = (
                f"{target:g} Hz 位于奈奎斯特 bin，但邻频有清晰上升沿，"
                "判定为真实窄峰，对该源周期构成支持。"
            )
        elif harm_idx:
            fft_hint = (
                f"{target:g} Hz 与 GOP 谐波重合，SNR 再高也只是编码器周期被放大，"
                "FFT 对该源帧率判定**无独立支撑**，应以关键帧 mod、R 与像素抽检为准。"
            )
        elif snr >= 3.5:
            fft_hint = f"在 {target:g} Hz 形成有效峰，对该源周期构成一定支持。"
        else:
            fft_hint = "未形成显著独立峰，FFT 对该判定的支撑有限。"
    else:
        fft_prefix = "未锁定低帧率源，无高亮源频率"
        fft_hint = "无高亮源频率可作证据。"
    obs.append(
        f"- **数据包大小 FFT 频谱**：{fft_prefix}；miniGOP={res.mini_gop or '未知'}{harmonic_note}"
        "（紫色谐波是编码器周期，不作为源帧率证据）；其余频点 SNR 见第 2 节。"
        f"**判读**：{fft_hint}"
    )

    # 4) 2-second small-packet timeline (two-sided packet screening, pixel-confirmed in deep mode)
    max_win = max(res.win_dup_pct) if res.win_dup_pct else 0.0
    if res.win_heavy_dup_pct >= 65.0:
        timeline_hint = "全片多数窗口呈单侧极小包高度集中，提示典型的 25 fps → 50 fps 重复帧输出。"
    elif res.win_heavy_dup_pct >= 10.0:
        timeline_hint = "存在一定比例的单侧极小包聚集窗口，提示混合帧率或部分重复帧，需结合像素实测判断。"
    else:
        timeline_hint = "未见大规模单侧极小包聚集；该图是数据包筛查，不能单独替代像素分析或排除非奇偶交替节奏（如 2:3 的 5 帧下拉）。"
    n_hold = sum(1 for s in res.scenes if s.hold_kind)
    if res.scenes:
        n_odd = sum(1 for s in res.scenes if s.hold_kind == "odd")
        n_even = sum(1 for s in res.scenes if s.hold_kind == "even")
        n_pd = sum(1 for s in res.scenes if s.hold_kind == "pulldown")
        hold_detail = f"奇数帧 {n_odd} 段、偶数帧 {n_even} 段"
        if n_pd:
            hold_detail += f"、2:3 下拉 {n_pd} 段"
        hold_obs = (
            f" 深度像素实测确认 {n_hold}/{len(res.scenes)} 段重复保持（{hold_detail}）。"
        )
    else:
        hold_obs = ""
    obs.append(
        f"- **全片 2s 窗口双侧极小包筛查**（任一侧 <{res.hold_pkt_thresh}B 且另一侧不同时偏低）："
        f"混合构成段占比估计：绿色原生高帧特征段 ≈{res.win_active_pct:.1f}%、黄色混合过渡段 ≈{res.win_mixed_pct:.1f}%、"
        f"红色 25 fps 重复帧段 ≈{res.win_heavy_dup_pct:.1f}%、其他 ≈{res.win_other_pct:.1f}%（非逐帧真值）；"
        f"最大单窗单侧聚集占比 {max_win:.1f}%，抽检候选窗口占比 {res.win_hold_candidate_pct:.1f}%。{hold_obs}**判读**：{timeline_hint}"
    )
    return obs


def _scene_evidence_series(res: AnalysisResult) -> dict:
    """Per-scene sharpness/HF SNR series behind the pixel-evidence chart.

    Shared by the GUI chart and the written 判读 (Markdown + HTML) so a red bar
    always means the same hit test the verdict counted: source probe >= 3.5x
    and >= 1.8x the neighbouring probe, after the shared evidence policy
    (harmonic / strong offset layer / MAE asymmetry) has approved it.
    """
    scenes = list(getattr(res, "scenes", None) or [])
    src = float(getattr(res, "suspected_source_fps", 0.0) or 25.0)
    if abs(src - 24.0) < 0.5:
        rival, src_field, rival_field = 25.0, "24", "25"
    elif abs(src - 30.0) < 0.5:
        rival, src_field, rival_field = 25.0, "30", "25"
    else:
        rival, src_field, rival_field = 24.0, "25", "24"

    fps_nom = float(getattr(res, "fps_nom", 0.0) or 0.0)
    mini_gop = int(getattr(res, "mini_gop", 0) or 0)
    # The chart only describes the 25 Hz (smooth-interpolation) evidence path.
    # Other suspected source rates still show raw 25 Hz vs 24 Hz bars but are
    # not governed by this gate.
    if abs(src - 25.0) < 0.5:
        policy = _sharpness_evidence_policy(scenes, fps=fps_nom, mini_gop=mini_gop)
        harmonic = int(policy["harmonic"])
        evidence_veto = bool(policy["evidence_veto"])
        veto_note = str(policy["veto_note"])
        mae_symmetric = bool(policy["mae_symmetric"])
        layer_ratio = float(policy["layer_packet_contrast"])
        strong_layer = bool(policy["strong_layer"])
    else:
        harmonic = 0
        evidence_veto = False
        veto_note = ""
        mae_symmetric = True
        layer_ratio = 1.0
        strong_layer = False
    harmonic_veto = bool(harmonic and evidence_veto)

    labels: list[str] = []
    src_vals: list[float] = []
    rival_vals: list[float] = []
    hits: list[bool] = []
    for s in scenes:
        mm, ss = divmod(int(s.start_sec), 60)
        labels.append(f"{mm:02d}:{ss:02d}")
        sv = max(
            float(getattr(s, f"fft_sharp_{src_field}", 0.0) or 0.0),
            float(getattr(s, f"fft_hf_{src_field}", 0.0) or 0.0),
        )
        rv = max(
            float(getattr(s, f"fft_sharp_{rival_field}", 0.0) or 0.0),
            float(getattr(s, f"fft_hf_{rival_field}", 0.0) or 0.0),
            float(getattr(s, "fft_sharp_30", 0.0) or 0.0) if src_field == "25" else 0.0,
        )
        src_vals.append(sv)
        rival_vals.append(rv)
        hits.append(
            (not evidence_veto)
            and sv >= SCENE_EVIDENCE_THRESHOLD
            and sv >= rv * SCENE_EVIDENCE_SELECTIVITY
        )
    return {
        "labels": labels,
        "src_vals": src_vals,
        "rival_vals": rival_vals,
        "hits": hits,
        "src_hz": src,
        "rival_hz": rival,
        "threshold": SCENE_EVIDENCE_THRESHOLD,
        "selectivity": SCENE_EVIDENCE_SELECTIVITY,
        "evidence_veto": evidence_veto,
        "harmonic_veto": harmonic_veto,
        "harmonic_relaxed": bool(harmonic and not evidence_veto),
        "mae_symmetric": mae_symmetric,
        "layer_packet_contrast": layer_ratio,
        "strong_layer": strong_layer,
        "veto_note": veto_note,
    }


def _scene_evidence_observations(res: AnalysisResult) -> list[str]:
    """Visible 判读 text for the 抽样场景像素证据 chart (Markdown + HTML)."""
    ev = _scene_evidence_series(res)
    labels = ev["labels"]
    if not labels:
        return []
    src_vals, rival_vals, hits = ev["src_vals"], ev["rival_vals"], ev["hits"]
    n = len(labels)
    n_hit = sum(1 for h in hits if h)
    src_hz, rival_hz = ev["src_hz"], ev["rival_hz"]
    thr, sel = ev["threshold"], ev["selectivity"]

    guide = (
        f"- **抽样场景像素证据图**：每段两根柱——彩色柱是源帧率探针 {src_hz:g} Hz 的 SNR"
        f"（空间锐度与高频能量取较大者），灰柱是相邻探针 {rival_hz:g} Hz 的 SNR；"
        f"黄虚线为 {thr:g}x 阈值。**红柱 = 命中**（≥ {thr:g}x 且 ≥ 灰柱 {sel:g}×），"
        f"**蓝柱 = 未命中**（低于阈值，或过阈值但未拉开选择性差距，后者柱顶有橙色点线），"
        "柱顶“↑”表示实际值超出纵轴被截断。"
    )

    hit_detail = "、".join(
        f"{lab}（{src_vals[i]:.2f}x vs {rival_vals[i]:.2f}x）"
        for i, lab in enumerate(labels)
        if hits[i]
    )
    below: list[str] = []
    unselective: list[str] = []
    for i, lab in enumerate(labels):
        if hits[i] or ev["evidence_veto"]:
            continue
        sv, rv = src_vals[i], rival_vals[i]
        if sv < thr:
            below.append(f"{lab}（{sv:.2f}x）")
        else:
            unselective.append(f"{lab}（{sv:.2f}x vs {rv:.2f}x，仅 {sv / max(rv, 1e-9):.2f}×）")
    miss_bits: list[str] = []
    if below:
        miss_bits.append(f"低于 {thr:g}x：{'、'.join(below)}")
    if unselective:
        miss_bits.append(f"过阈值但选择性不足（< 灰柱 {sel:g}×）：{'、'.join(unselective)}")

    data = f"- **本例**：{n} 段中 {n_hit} 段命中"
    if hit_detail:
        data += f"：{hit_detail}"
    if miss_bits:
        data += "；未命中——" + "；".join(miss_bits)
    data += "。"

    if ev["evidence_veto"]:
        data = f"- **本例**：{n} 段均被排除，不纳入命中统计。"
        judge = (
            f"**判读**：{ev['veto_note']}，本图不提供可靠的插帧锐度周期证据。"
        )
    elif abs(src_hz - 25.0) < 0.5:
        if n_hit >= 2:
            if ev.get("harmonic_relaxed"):
                judge = (
                    "**判读**：达到“≥ 2 段命中”的锐度周期判据。25 Hz 虽与 miniGOP 谐波重合，"
                    f"但 even/odd offset 层的包大小对比仅 {ev.get('layer_packet_contrast', 1.0):.2f}×，"
                    "且抽样段 MAE 偶/奇对称，保留为平滑插帧的间接证据；"
                    "不能单独证明帧由插值生成，需人工复核高运动段边缘。"
                )
            else:
                judge = (
                    "**判读**：达到“≥ 2 段命中”的锐度周期判据。锐度周期是 25 fps 插帧的间接证据，"
                    "不能单独证明帧由插值生成；需结合 MAE、重复帧与关键帧相位，并人工复核高运动段边缘。"
                )
        elif n_hit == 1:
            judge = "**判读**：仅 1 段命中，未达“≥ 2 段命中”门槛，本图不构成插帧的锐度周期证据。"
        else:
            judge = "**判读**：0 段命中，未见 25 Hz 选择性锐度周期，本图不提供插帧的锐度周期证据。"
    else:
        judge = (
            f"**判读**：本图仅展示 {src_hz:g} Hz 与相邻探针的 SNR 对比；"
            "该源帧率分支不以此图命中与否为判据，结论见结论卡与其余判读。"
        )
    return [guide, data + judge]


def _scene_observations(res: AnalysisResult) -> list[str]:
    """Summarize and interpret the sampled-scene pixel analysis."""
    if not res.scenes:
        return []
    scenes = res.scenes
    n = len(scenes)
    dup_pcts = [100.0 * s.dup_lt_005 / max(1, s.n_frames - 1) for s in scenes]
    avg_dup = float(np.mean(dup_pcts))
    mae_ratios = [s.mae_ratio for s in scenes]
    sym_count = sum(1 for r in mae_ratios if 0.85 <= r <= 1.15)
    hz = res.suspected_source_fps or 25.0
    fft_vals = [s.fft_at(hz) for s in scenes]
    med_mae = float(np.median([v[0] for v in fft_vals]))
    med_sharp = float(np.median([v[1] for v in fft_vals]))
    med_hf = float(np.median([v[2] for v in fft_vals]))
    holds = [s for s in scenes if s.hold_kind]
    odd_holds = sum(1 for s in holds if s.hold_kind == "odd")
    even_holds = sum(1 for s in holds if s.hold_kind == "even")
    pd_holds = sum(1 for s in holds if s.hold_kind == "pulldown")

    if avg_dup >= 25.0:
        dup_hint = "重复帧占比较高，支持含大量重复帧的判断。"
    elif avg_dup >= 5.0:
        dup_hint = "部分场景含重复帧，需结合逐段计数与其他指标判断。"
    else:
        dup_hint = "重复帧很少，未见大面积直接重复帧。"
    if sym_count >= max(1, math.ceil(n * 0.6)):
        sym_hint = (
            f"{sym_count}/{n} 段 MAE 偶/奇比在 0.85–1.15，运动量整体对称，"
            "符合连续均匀运动（原生与平滑插帧均可能）。"
        )
    else:
        sym_hint = (
            f"仅 {sym_count}/{n} 段 MAE 偶/奇比在 0.85–1.15，存在运动量不对称，"
            "需排查重复帧、转场/频闪或节奏不匀。"
        )
    if med_mae >= 2.5:
        fft_hint = (
            f"全部 {n} 段像素 FFT：{hz:g} Hz 的 MAE SNR 中位数 {med_mae:.2f}x（≥ 2.5x），有明显谱峰，"
            "提示存在该频率节奏，需排除转场/频闪。"
        )
    else:
        fft_hint = (
            f"全部 {n} 段像素 FFT：{hz:g} Hz 的 MAE SNR 中位数 {med_mae:.2f}x（< 2.5x），"
            "无明显谱峰，未见稳定运动节奏。"
        )
    return [
        f"- **汇总**：{n} 个抽样场景，近零帧差平均 {avg_dup:.1f}%"
        f"（范围 {min(dup_pcts):.1f}%–{max(dup_pcts):.1f}%）；"
        f"MAE 偶/奇比 {format_ratio(min(mae_ratios))}–{format_ratio(max(mae_ratios))}；"
        f"像素确认重复保持 {len(holds)}/{n} 段（奇数帧保持 {odd_holds}、偶数帧保持 {even_holds}"
        + (f"、2:3 下拉保持 {pd_holds}" if pd_holds else "")
        + "）。",
        f"- **判读**：{dup_hint}{sym_hint}{fft_hint}"
        f"（锐度/HF FFT 中位数 {med_sharp:.2f}x / {med_hf:.2f}x，"
        "受 miniGOP QP 周期影响，仅作辅助。）",
    ]


def format_markdown_report(res: AnalysisResult) -> str:
    """Format analysis result into a clean Markdown report (always includes the real filename)."""
    label = os.path.basename(res.path) or "未命名视频"
    lines = [
        "# 高帧率视频分析报告",
        label,
        "",
        f"## 结论：{res.verdict_title}",
        f"- **置信度**：{res.verdict_confidence}",
        f"- **说明**：{res.verdict_explanation}",
    ]
    if res.verdict_caveat:
        lines.append(f"- **严谨提示**：{res.verdict_caveat}")

    r_usable = bool(getattr(res, "r_scores_usable", True)) and bool(res.r_scores)
    if r_usable:
        r_summary = (
            f"- 圆周相位集中度 `R`（随机基线 ≈ `{res.r_random_baseline:.3f}`）："
            + "，".join(
                f"`{k:g}fps={v:.4f}`"
                for k, v in res.r_scores.items()
                if k in (23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0)
            )
        )
    else:
        r_summary = (
            f"- 圆周相位集中度 `R`：不适用（非固定 GOP 切点仅 `{res.non_gop_keyframes}` 个，不足 30 个；"
            "固定 GOP 不计入，避免编码周期混叠）。"
        )
    # R_step and the 12-frame residue chain only describe a 25 -> 60.000 cadence.
    # Printing them for 50 fps (or 59.94) invites reading a 25->60 metric as
    # evidence about a 25->50 file, which is meaningless.
    phase_line = ""
    if 57.0 <= res.fps_nom <= 60.5 and not _is_ntsc_60(res.fps_nom):
        step25 = f"{res.r_step_scores.get(25.0, 0.0):.4f}" if getattr(res, "r_step_scores", None) else "不适用"
        phase_line = (
            f"- 相位重置稳健指标：相邻非 GOP 关键帧间隔 `R_step(25)`=`{step25}`；"
            f"`25→60` 余数链命中率 `{res.kf25_chain_rate * 100:.1f}%`（随机期望 ≈ `75.0%`）"
        )

    lines += [
        "",
        "## 1. 基础规格",
        f"- 编码：`{res.codec} {res.profile}` / `{res.pix_fmt}` / `{res.color_info}`",
        f"- 分辨率 / 帧率：`{res.width}×{res.height}` / `{res.fps_nom:.3f} fps`（`r={res.r_frame_rate}`, `avg={res.avg_frame_rate}`, `{'CFR' if res.is_cfr else 'VFR'}`）",
        f"- 时长 / 体积 / 码率：`{res.duration_sec/60:.2f} min` / `{res.file_size_mb:.2f} MB` / `{res.bit_rate_mbps:.2f} Mbps`",
        f"- GOP 结构：`has_b_frames={res.has_b_frames}`，推断 `miniGOP={res.mini_gop or '未知'}`，固定 GOP 间隔 `{res.fixed_gop_intervals or '无'}`",
        "",
        "## 2. 全片关键帧与数据包特征",
        f"- 总数据包 `{res.total_packets}` | 总关键帧 `{res.total_keyframes}`（非固定 GOP 切点 `{res.non_gop_keyframes}`）",
        f"- 关键帧 `mod 2`：`{res.kf_mod_non_gop.get(2, res.kf_mod.get(2))}`（`χ²={res.kf_chi2_non_gop.get(2, res.kf_chi2.get(2)):.1f}`，奇偶翻转率 `{res.kf_m2_switch_rate*100:.1f}%`）",
        f"- 关键帧 `mod 12`：`{res.kf_mod_non_gop.get(12, res.kf_mod.get(12))}`（`χ²={res.kf_chi2_non_gop.get(12, res.kf_chi2.get(12)):.1f}`）",
        f"- 关键帧 `mod 5`：`{res.kf_mod_non_gop.get(5, res.kf_mod.get(5))}`（`χ²={res.kf_chi2_non_gop.get(5, res.kf_chi2.get(5)):.1f}`）",
        r_summary,
        *([phase_line] if phase_line else []),
        f"- 包大小 FFT SNR：" + "，".join(f"`{k:g}Hz={v:.2f}x`" for k, v in sorted(res.pkt_fft_snr.items())),
        f"- 混合构成估计（2 秒窗口双侧包筛查的段占比，非逐帧真值）：原生高帧特征段 ≈ `{res.win_active_pct:.1f}%` | 25 fps 重复帧段 ≈ `{res.win_heavy_dup_pct:.1f}%` | 混合过渡段 ≈ `{res.win_mixed_pct:.1f}%` | 其他 ≈ `{res.win_other_pct:.1f}%`；定向抽检候选窗口占比 `{res.win_hold_candidate_pct:.1f}%`",
        f"- 极小包占比：`<{res.dup_pkt_thresh}B` `{res.tiny_dup_pct:.1f}%`，`<600B` `{res.tiny_600_pct:.1f}%`，`<1KB` `{res.tiny_1k_pct:.1f}%`",
    ]

    lines += ["", "## 3. 图表观测", *_chart_observations(res)]

    if res.scenes:
        scene_hz = res.suspected_source_fps or 25.0
        hz = f"{scene_hz:g}"
        lines += [
            "",
            "## 4. 动态片段像素抽检",
        ]
        evidence_obs = _scene_evidence_observations(res)
        if evidence_obs:
            lines += ["", "### 抽样场景像素证据", "", *evidence_obs]
        lines += [
            "",
            f"| 时间点 | 近零帧差 (`<0.05`) | 包大小偶/奇比 | `MAE` 偶/奇比 | `Lap diff` 偶/奇比 | `Lin-res` 偶/奇比 | `MAE {hz}Hz` | 锐度偶/奇比 | 锐度 `{hz}Hz` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for s in res.scenes:
            mm, ss = divmod(int(s.start_sec), 60)
            fft_mae, fft_sharp, _fft_hf = s.fft_at(scene_hz)
            lines.append(
                f"| `{mm:02d}:{ss:02d}` | `{s.dup_lt_005}/{s.n_frames-1}` | `{s.pkt_ratio:.2f}x` | "
                f"`{format_ratio(s.mae_ratio)}` | `{format_ratio(s.lap_diff_ratio)}` | `{format_ratio(s.lin_res_ratio)}` | "
                f"`{fft_mae:.2f}x` | `{format_ratio(s.sharp_ratio)}` | `{fft_sharp:.2f}x` |"
            )
        lines += ["", *_scene_observations(res)]

    return "\n".join(lines) + "\n"
