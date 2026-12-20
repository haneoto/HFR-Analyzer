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
from typing import Callable, Optional

import numpy as np

# Prevent console windows from flashing on Windows when spawning ffmpeg/ffprobe
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

CANDIDATE_FPS = [23.976, 24.0, 24.975, 25.0, 25.025, 29.97, 30.0, 50.0, 59.94, 60.0]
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


def chi_square_uniform(counts: list[int]) -> float:
    total = sum(counts)
    k = len(counts)
    if total == 0 or k == 0:
        return 0.0
    exp = total / k
    return sum((c - exp) ** 2 / exp for c in counts)


def fft_snr(sig: np.ndarray, fs: float, target_hz: float) -> float:
    """Compute local FFT SNR around target_hz (handles Nyquist bin properly)."""
    if len(sig) < 16 or target_hz <= 0 or target_hz > fs / 2.0 + 1e-6:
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
    """
    dt = np.diff(np.asarray(pts, dtype=np.float64))
    if len(dt) == 0:
        return {fps_c: 0.0 for fps_c in CANDIDATE_FPS}
    return {
        fps_c: float(abs(np.mean(np.exp(2j * np.pi * fps_c * dt))))
        for fps_c in CANDIDATE_FPS
    }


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
    hold_kind: str = ""  # "", "even" or "odd": parity of frames that hold the previous picture

    def fft_at(self, hz: float) -> tuple[float, float, float]:
        """Return (MAE, sharpness, HF-energy) FFT SNR at the diagnosed source rate."""
        if abs(hz - 24.0) < 0.01:
            return self.fft_mae_24, self.fft_sharp_24, self.fft_hf_24
        if abs(hz - 30.0) < 0.01:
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
    """Estimate miniGOP B-pyramid size from decode-order PTS jumps right after a keyframe."""
    if not pkts_decode:
        return 0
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
    even_hold = (
        s.mae_ratio <= 0.30
        and s.zero_even_rate >= 0.10
        and s.mae_odd >= HOLD_PIX_ACTIVE_MAE
        and s.zero_odd_rate < 0.15
    )
    if even_hold:
        return "even"
    odd_hold = (
        s.mae_ratio >= 3.0
        and s.zero_odd_rate >= 0.10
        and s.mae_even >= HOLD_PIX_ACTIVE_MAE
        and s.zero_even_rate < 0.15
    )
    if odd_hold:
        return "odd"
    return ""


def _select_sample_starts(
    fps_nom: float,
    duration_sec: float,
    win_stats: list[tuple[int, float, float, float, float, bool, float, float]],
    n_scenes: int,
    scene_dur_sec: float,
    bit_rate_mbps: float = 10.0,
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
    lo_f = int(min(120.0, duration_sec * 0.08) * fps_nom)
    hi_f = int(max(lo_f / fps_nom + scene_dur_sec, duration_sec - min(120.0, duration_sec * 0.08) - scene_dur_sec) * fps_nom)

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
    dur_sec: float = 5.0,
) -> SceneResult:
    cw = min(640, (width // 2) * 2)
    ch = min(360, (height // 2) * 2)
    if cw < 64 or ch < 64:
        cw, ch = max(16, (width // 2) * 2), max(16, (height // 2) * 2)

    # Locate nearest preceding keyframe for exact frame-aligned seek
    idx_le = np.searchsorted(kf_frames, f0, side="right") - 1
    kf_f = int(kf_frames[idx_le]) if idx_le >= 0 else 0
    kf_t = kf_f / fps_nom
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
    raw = subprocess.check_output(cmd, creationflags=_CREATE_NO_WINDOW)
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
    valid_d = diff < 20.0
    if not np.any(valid_d):
        valid_d = np.ones_like(diff, dtype=bool)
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
    gop_m = mini_gop if mini_gop in (2, 4, 8) else 8
    last_kf = kf_f
    offs = []
    for i in range(n):
        if pflags[i]:
            last_kf = int(fidx[i])
        offs.append((int(fidx[i]) - last_kf) % gop_m)
    offs_arr = np.array(offs)
    gop_bd = []
    for o in range(gop_m):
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
    return SceneResult(
        start_sec=f0 / fps_nom,
        frame_start=int(f0),
        n_frames=n,
        n_keyframes=sum(pflags),
        dup_lt_005=int(np.sum(diff < 0.05)),
        dup_lt_020=int(np.sum(diff < 0.20)),
        zero_even_rate=zero_even_rate,
        zero_odd_rate=zero_odd_rate,
        med_pkt_even=sz_ev,
        med_pkt_odd=sz_od,
        pkt_ratio=sz_ev / (sz_od + 1.0),
        mae_med=float(np.median(diff)),
        mae_even=mae_ev_m,
        mae_odd=mae_od_m,
        mae_ratio=mae_ev_m / (mae_od_m + 1e-9),
        lap_diff_ratio=ld_ev_m / (ld_od_m + 1e-9),
        lin_res_ratio=lr_ev_m / (lr_od_m + 1e-9),
        sharp_even=sh_ev,
        sharp_odd=sh_od,
        sharp_ratio=sh_ev / (sh_od + 1e-9),
        hf_even=hf_ev,
        hf_odd=hf_od,
        hf_ratio=hf_ev / (hf_od + 1e-9),
        fft_sharp_25=fft_snr(sharp, fps_nom, 25.0),
        fft_hf_25=fft_snr(hf, fps_nom, 25.0),
        fft_mae_25=fft_snr(diff_clip, fps_nom, 25.0),
        fft_sharp_24=fft_snr(sharp, fps_nom, 24.0),
        fft_hf_24=fft_snr(hf, fps_nom, 24.0),
        fft_mae_24=fft_snr(diff_clip, fps_nom, 24.0),
        fft_sharp_30=fft_snr(sharp, fps_nom, 30.0),
        fft_hf_30=fft_snr(hf, fps_nom, 30.0),
        fft_mae_30=fft_snr(diff_clip, fps_nom, 30.0),
        gop_breakdown=gop_bd,
    )


def _decide_verdict(res: AnalysisResult) -> None:
    fps = res.fps_nom
    res.suspected_source_fps = 0.0
    r25 = res.r_scores.get(25.0, 0.0)
    r25_step = res.r_step_scores.get(25.0, 0.0)
    chain25 = res.kf25_chain_rate
    r24 = max(res.r_scores.get(24.0, 0.0), res.r_scores.get(23.976, 0.0))
    r30 = max(res.r_scores.get(30.0, 0.0), res.r_scores.get(29.97, 0.0))
    chi12 = res.kf_chi2_non_gop.get(12, res.kf_chi2.get(12, 0.0))
    chi5 = res.kf_chi2_non_gop.get(5, res.kf_chi2.get(5, 0.0))
    chi2 = res.kf_chi2_non_gop.get(2, res.kf_chi2.get(2, 0.0))
    pkt25 = res.pkt_fft_snr.get(25.0, 0.0)
    pkt24 = res.pkt_fft_snr.get(24.0, 0.0)
    # 25->60 with per-segment phase reset: the global circular mean R(25) can
    # be diluted below 0.45 even though the 12-frame residue chain stays
    # locked.  Require both phase-robust signals plus enough cut intervals so
    # short/random native-60 videos cannot pass by chance.
    phase_reset_25 = _has_phase_reset_locked_25(res.non_gop_keyframes, r25_step, chain25)
    locked_25 = (r25 > 0.45 and chi12 > 150) or phase_reset_25

    # Non-HFR check
    if fps < 40.0:
        res.verdict_code = "non_hfr"
        res.verdict_title = f"常规帧率（{fps:.2f} fps，非高帧率）"
        res.verdict_confidence = "高"
        res.verdict_explanation = f"该视频标称帧率为 {fps:.3f} fps，不属于 50/60 fps 高帧率视频。"
        return

    # Helper stats from sampled active scenes (use robust majority/median to resist single flash/strobe shots)
    pure_scenes = [s for s in res.scenes if s.dup_lt_005 <= max(2, int(s.n_frames * 0.02))]
    n_pure = len(pure_scenes)
    avg_dup_pct = (
        float(np.mean([100.0 * s.dup_lt_005 / max(1, s.n_frames - 1) for s in res.scenes]))
        if res.scenes else 0.0
    )
    max_px_25 = max([max(s.fft_sharp_25, s.fft_hf_25, s.fft_mae_25) for s in res.scenes], default=0.0)
    med_mae_25 = float(np.median([s.fft_mae_25 for s in pure_scenes])) if pure_scenes else 0.0
    sym_scenes = [s for s in pure_scenes if 0.85 <= s.mae_ratio <= 1.15 and s.fft_mae_25 < 2.5]
    mae_ratios = [s.mae_ratio for s in pure_scenes]
    sym_ratios = [s.mae_ratio for s in sym_scenes]
    mae_sym = (n_pure >= 2 and len(sym_scenes) >= max(2, math.ceil(n_pure * 0.6))) or (
        n_pure == 1 and len(sym_scenes) == 1
    )
    for s in res.scenes:
        s.hold_kind = _scene_hold_kind(s)
    hold_scenes = [s for s in res.scenes if s.hold_kind]
    n_hold = len(hold_scenes)
    odd_hold = sum(1 for s in hold_scenes if s.hold_kind == "odd")
    even_hold = sum(1 for s in hold_scenes if s.hold_kind == "even")
    px_confirmed = n_hold > 0

    # Case 1: 60fps family
    if fps >= 57.0:
        if locked_25:
            is_dup = avg_dup_pct > 25.0
            res.suspected_source_fps = 25.0
            res.verdict_code = "dup" if is_dup else "interp"
            res.verdict_title = (
                "非原生 60 fps：25 fps 重复帧拉升至 60 fps"
                if is_dup
                else "非原生 60 fps：25 fps 插帧（补帧）至 60 fps"
            )
            res.verdict_confidence = "极高" if (r25 > 0.6 and chi12 > 300) else "高"
            m12 = res.kf_mod_non_gop.get(12, res.kf_mod.get(12, []))
            top_slots = sorted(range(12), key=lambda i: m12[i], reverse=True)[:5] if len(m12) == 12 else []
            top_pct = 100.0 * sum(m12[i] for i in top_slots) / max(1, sum(m12)) if m12 else 0.0
            if phase_reset_25 and not (r25 > 0.45 and chi12 > 150):
                parts = [
                    f"关键帧全局相位被分段重置稀释：R(25 fps)={r25:.4f} 未达单相位阈值，"
                    f"但相邻关键帧间隔的 25 Hz 相位集中度 R_step(25)={r25_step:.4f}（随机基线 ≈ {res.r_random_baseline:.3f}），"
                    f"{chain25 * 100:.1f}% 的相邻关键帧间隔符合 25→60 fps 的 12 帧余数链（随机期望约 75.0%），"
                    f"全片 mod 12 卡方 χ²={chi12:.1f}，主槽位集中度 {top_pct:.1f}%。"
                    "这些特征符合按阶段重置相位的 25→60 fps 节奏（60/25 = 2.4）。"
                ]
            else:
                parts = [
                    f"全片关键帧高度锁定在 25→60 fps 的 12 帧周期（60/25 = 2.4），mod 12 卡方 χ² = {chi12:.1f}，R(25 fps) = {r25:.4f}（随机基线 ≈ {res.r_random_baseline:.3f}），主槽位集中度 {top_pct:.1f}%。"
                ]
            if pkt25 > 3.5:
                parts.append(f"数据包大小 FFT 在非 GOP 频率 25.00 Hz 存在独立尖峰（SNR = {pkt25:.2f}x）。")
            if res.scenes:
                parts.append(
                    f"抽样 {len(res.scenes)} 段场景平均极低差异重复帧占比 {avg_dup_pct:.1f}%，最高像素 25 Hz SNR = {max_px_25:.2f}x。"
                )
            res.verdict_explanation = " ".join(parts)
            return

        if r24 > 0.45 and chi5 > 120:
            res.suspected_source_fps = 24.0
            res.verdict_code = "dup" if avg_dup_pct > 25.0 else "interp"
            res.verdict_title = (
                "非原生 60 fps：24 fps（2:3 下拉/重复帧）拉升至 60 fps"
                if avg_dup_pct > 25.0
                else "非原生 60 fps：24 fps 插帧（补帧）至 60 fps"
            )
            res.verdict_confidence = "高"
            res.verdict_explanation = (
                f"关键帧周期锁定在 24→60 fps（60/24 = 2.5），mod 5 卡方 χ² = {chi5:.1f}，R(24 fps) = {r24:.4f}，数据包 24 Hz FFT SNR = {pkt24:.2f}x。"
            )
            return

        if r30 > 0.70 and chi2 > 120:
            res.suspected_source_fps = 30.0
            res.verdict_code = "dup" if avg_dup_pct > 35.0 else "interp"
            res.verdict_title = (
                "非原生 60 fps：30 fps 重复帧双倍输出"
                if avg_dup_pct > 35.0
                else "疑似非原生 60 fps：30 fps 补帧至 60 fps"
            )
            res.verdict_confidence = "中–高"
            res.verdict_explanation = (
                f"关键帧锁定在 30 fps 网格（mod 2 χ² = {chi2:.1f}，R(30 fps) = {r30:.4f}）。"
                "注意：若素材本身是 60 fps 但在 30 fps 时间线上剪辑，也会出现偶数切点，请结合动态段像素分析复核。"
            )
            return

        res.verdict_code = "native"
        res.verdict_title = "未发现明显全局补帧特征，符合原生 60 fps"
        res.verdict_confidence = "高" if res.scenes else "中（建议开启深度像素分析）"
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
                res.verdict_explanation = (
                    f"混合构成估计（全片 2s 窗口双侧包筛查，段占比非逐帧）：原生高帧特征段 ≈{res.win_active_pct:.1f}%，25 fps 重复帧段 ≈{res.win_heavy_dup_pct:.1f}%，"
                    f"混合过渡段 ≈{res.win_mixed_pct:.1f}%，其他 ≈{res.win_other_pct:.1f}%。"
                    f"筛除重复帧后的 {n_pure} 个纯动态场景中，{len(sym_scenes)}/{n_pure} 个呈现帧间运动量 MAE 偶/奇对称（{ratio_lo:.3f}–{ratio_hi:.3f}），"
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
                res.verdict_confidence = "高" if (med_mae_25 >= 2.5 or pkt25 > 8.0) else "中"
                res.verdict_explanation = (
                    f"关键帧锁定在 25 fps 奇偶网格（R(25)={r25:.4f}，mod 2 χ²={chi2:.1f}），数据包 25 Hz FFT SNR = {pkt25:.2f}x。{gop_note}"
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
    r_fps = parse_frac(r_fps_str)
    avg_fps = parse_frac(avg_fps_str)
    duration = float(fmt.get("duration") or vs.get("duration") or 0.0)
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

    frames = np.round(pts_arr * fps_nom).astype(int)
    kf_frames = frames[kf_arr]
    kf_pts = pts_arr[kf_arr]
    kf_diffs = np.diff(kf_frames)

    # Identify fixed-GOP intervals (e.g. 300f at 50fps, 250f, 540f, etc.)
    gop_counts = Counter(int(d) for d in kf_diffs)
    fixed_gops = sorted(
        k for k, v in gop_counts.items()
        if v >= max(15, int(len(kf_diffs) * 0.08)) and (k % 24 == 0 or k % 25 == 0 or k % 30 == 0)
    )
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

    pts_for_r = sc_pts if len(sc_pts) >= 30 else kf_pts
    r_scores = {
        fps_c: float(np.abs(np.mean(np.exp(2j * np.pi * pts_for_r * fps_c)))) if len(pts_for_r) else 0.0
        for fps_c in CANDIDATE_FPS
    }
    r_rand = 1.0 / math.sqrt(max(1, len(pts_for_r)))

    # Time chunks for mod-12 stability
    chunk_step = 20000
    chunk_mod12 = []
    if len(kf_frames):
        for s_f in range(0, int(kf_frames[-1]) + 1, chunk_step):
            sub = [int(f) for f in kf_frames if s_f <= f < s_f + chunk_step]
            if sub:
                c12 = Counter(f % 12 for f in sub)
                chunk_mod12.append((
                    s_f / fps_nom / 60.0,
                    (s_f + chunk_step) / fps_nom / 60.0,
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
    for ft in (5.0, 6.25, 7.5, 10.0, 12.0, 12.5, 15.0, 20.0, 22.5, 24.0, 25.0, 29.97, 30.0):
        if ft <= fps_nom / 2.0 + 0.05:
            pkt_fft_snr[ft] = fft_snr(mid_s, fps_nom, ft)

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
        w_times.append(float(wf[0]) / fps_nom / 60.0)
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
        r_step_scores=_step_phase_scores(pts_for_r),
        kf25_chain_rate=_kf25_chain_rate(sc_frames),
        mini_gop=mini_gop,
        pkt_fft_freqs=plot_f,
        pkt_fft_amps=plot_a,
        pkt_fft_snr=pkt_fft_snr,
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
        starts = _select_sample_starts(fps_nom, duration, win_stats, n_scenes=n_scenes, scene_dur_sec=scene_dur_sec, bit_rate_mbps=br)
        for idx, f0 in enumerate(starts):
            check_cancel()
            pct = 42 + int(52.0 * idx / max(1, len(starts)))
            report(
                pct,
                f"阶段 3：动态片段像素抽检（{idx + 1}/{len(starts)}）"
                f" · 起始 {f0 / fps_nom / 60.0:.2f} 分钟…",
            )
            try:
                sc = _analyze_scene_pixels(
                    ffmpeg, path, f0, fps_nom, width, height,
                    kf_frames, pkts_by_f, mini_gop, dur_sec=scene_dur_sec,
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
        src = res.suspected_source_fps
        if abs(src - 24.0) < 0.01:
            return 5
        if abs(src - 30.0) < 0.01:
            return 2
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
    if counts:
        n_used = sum(counts)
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
                hint = "提示 25 fps 网格或 25→60 的 12 帧周期，需结合 R 与 FFT 确认。"
            elif m == 5:
                hint = "提示 24 fps 网格或 24→60 的周期，需结合 R 与 FFT 确认。"
            elif m == 2:
                hint = "提示奇偶位锁定（可见于 25→50 / 30→60 或低帧率时间线），需结合 R 与像素分析确认。"
            else:
                hint = "提示存在低帧率周期线索，需结合其他指标确认。"
        else:
            detail = f"各槽位接近均匀（均匀期望每槽 {expected:.1f}）"
            hint = "本模数下未见明显低帧率周期锁定。"
        obs.append(
            f"- **关键帧 mod {m} 分布**（{basis}，共 {n_used} 个）：χ² = {chi:.1f}；{detail}。**判读**：{hint}"
        )
    else:
        obs.append(f"- **关键帧 mod {m} 分布**：无可用关键帧数据。")

    # 2) circular phase concentration R
    r24 = max(res.r_scores.get(24.0, 0.0), res.r_scores.get(23.976, 0.0))
    r25 = res.r_scores.get(25.0, 0.0)
    r30 = max(res.r_scores.get(30.0, 0.0), res.r_scores.get(29.97, 0.0))
    baseline = max(res.r_random_baseline, 1e-12)
    candidates = [(24.0, r24), (25.0, r25), (30.0, r30)]
    best_hz, best_r = max(candidates, key=lambda pair: pair[1])
    above = [f"{hz:g} fps" for hz, val in candidates if val >= 0.45]
    r_tail = f"{'、'.join(above)} 达到 0.45 阈值" if above else "24 / 25 / 30 fps 均未达到 0.45 阈值"
    r_line = (
        f"- **源帧率相位集中度 R**：24 fps={r24:.4f}、25 fps={r25:.4f}、30 fps={r30:.4f}"
        f"（随机基线≈{baseline:.3f}）；最高为 {best_hz:g} fps（约基线的 {best_r / baseline:.1f} 倍）；{r_tail}。"
    )
    phase_reset_used = False
    if res.suspected_source_fps == 25.0 and r25 < 0.45 and res.r_step_scores.get(25.0, 0.0) > 0:
        phase_reset_used = True
        r_line += (
            f" 全局相位可能被分段重置稀释：R_step(25)={res.r_step_scores[25.0]:.4f}，"
            f"25→60 余数链命中率 {res.kf25_chain_rate * 100:.1f}%。"
        )
    if above:
        r_hint = f"切点锁定在 {'、'.join(above)} 网格，支持低帧率源或补帧判断。"
    elif phase_reset_used:
        r_hint = "低帧率全局单相位 R 未达阈值，但 R_step 与余数链支持分段相位重置的 25→60 节奏。"
    else:
        r_hint = "低帧率候选均未明显高于基线，未见低帧率网格锁定。"
    r_line += f" **判读**：{r_hint}"
    obs.append(r_line)

    # 3) packet-size FFT
    target = res.suspected_source_fps
    if target > 0 and target in res.pkt_fft_snr:
        snr = res.pkt_fft_snr[target]
        level = "高于 3.5x 参考阈值" if snr >= 3.5 else "未达 3.5x 参考阈值"
        fft_prefix = f"高亮源频率 {target:g} Hz，SNR = {snr:.2f}x（{level}）"
        if snr >= 3.5:
            fft_hint = f"在 {target:g} Hz 形成有效峰，对该源周期构成一定支持。"
        else:
            fft_hint = "未形成显著独立峰，FFT 对该判定的支撑有限。"
    else:
        fft_prefix = "未锁定低帧率源，无高亮源频率"
        fft_hint = "无高亮源频率可作证据。"
    obs.append(
        f"- **数据包大小 FFT 频谱**：{fft_prefix}；miniGOP={res.mini_gop or '未知'}"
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
        timeline_hint = "未见大规模单侧极小包聚集；该图是数据包筛查，不能单独替代像素分析或排除非奇偶交替节奏。"
    n_hold = sum(1 for s in res.scenes if s.hold_kind)
    hold_obs = (
        f" 深度像素实测确认 {n_hold}/{len(res.scenes)} 段交替保持（奇数帧 {sum(1 for s in res.scenes if s.hold_kind == 'odd')} 段、偶数帧 {sum(1 for s in res.scenes if s.hold_kind == 'even')} 段）。"
        if res.scenes else ""
    )
    obs.append(
        f"- **全片 2s 窗口双侧极小包筛查**（任一侧 <{res.hold_pkt_thresh}B 且另一侧不同时偏低）："
        f"混合构成段占比估计：绿色原生高帧特征段 ≈{res.win_active_pct:.1f}%、黄色混合过渡段 ≈{res.win_mixed_pct:.1f}%、"
        f"红色 25 fps 重复帧段 ≈{res.win_heavy_dup_pct:.1f}%、其他 ≈{res.win_other_pct:.1f}%（非逐帧真值）；"
        f"最大单窗单侧聚集占比 {max_win:.1f}%，抽检候选窗口占比 {res.win_hold_candidate_pct:.1f}%。{hold_obs}**判读**：{timeline_hint}"
    )
    return obs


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
            f"像素 FFT：{hz:g} Hz 的 MAE SNR 中位数 {med_mae:.2f}x（≥ 2.5x），有明显谱峰，"
            "提示存在该频率节奏，需排除转场/频闪。"
        )
    else:
        fft_hint = (
            f"像素 FFT：{hz:g} Hz 的 MAE SNR 中位数 {med_mae:.2f}x（< 2.5x），"
            "无明显谱峰，未见稳定运动节奏。"
        )
    return [
        f"- **汇总**：{n} 个抽样场景，低差异重复帧平均 {avg_dup:.1f}%"
        f"（范围 {min(dup_pcts):.1f}%–{max(dup_pcts):.1f}%）；"
        f"MAE 偶/奇比 {min(mae_ratios):.3f}–{max(mae_ratios):.3f}；"
        f"像素确认交替保持 {len(holds)}/{n} 段（奇数帧保持 {odd_holds}、偶数帧保持 {even_holds}）。",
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
        f"- 圆周相位集中度 `R`（随机基线 ≈ `{res.r_random_baseline:.3f}`）："
        + "，".join(f"`{k:g}fps={v:.4f}`" for k, v in res.r_scores.items() if k in (23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 60.0)),
        f"- 相位重置稳健指标：相邻非 GOP 关键帧间隔 `R_step(25)`=`{res.r_step_scores.get(25.0, 0.0):.4f}`；`25→60` 余数链命中率 `{res.kf25_chain_rate * 100:.1f}%`（随机期望 ≈ `75.0%`）",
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
            f"| 时间点 | 重复帧 (`<0.05`) | 包大小偶/奇比 | `MAE` 偶/奇比 | `Lap diff` 偶/奇比 | `Lin-res` 偶/奇比 | `MAE {hz}Hz` | 锐度偶/奇比 | 锐度 `{hz}Hz` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for s in res.scenes:
            mm, ss = divmod(int(s.start_sec), 60)
            fft_mae, fft_sharp, _fft_hf = s.fft_at(scene_hz)
            lines.append(
                f"| `{mm:02d}:{ss:02d}` | `{s.dup_lt_005}/{s.n_frames-1}` | `{s.pkt_ratio:.2f}x` | "
                f"`{s.mae_ratio:.3f}` | `{s.lap_diff_ratio:.3f}` | `{s.lin_res_ratio:.3f}` | "
                f"`{fft_mae:.2f}x` | `{s.sharp_ratio:.3f}` | `{fft_sharp:.2f}x` |"
            )
        lines += ["", *_scene_observations(res)]

    return "\n".join(lines) + "\n"
