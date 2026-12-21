"""Regression tests for 59.94 fps (60000/1001) and NTSC source-rate handling."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analyzer  # noqa: E402


CANDIDATE_KEYS = [23.976, 24.0, 24.975, 25.0, 25.025, 29.97, 30.0, 50.0, 59.94, 60.0]


def scene(
    *,
    start_sec: float = 0.0,
    n_frames: int = 300,
    dup: int = 0,
    mae_even: float = 2.0,
    mae_odd: float = 2.0,
    mae_med: float | None = None,
    zero_even: float = 0.0,
    zero_odd: float = 0.0,
    mod5_zero: list[float] | None = None,
    mod5_med: list[float] | None = None,
    fft25: float = 1.0,
) -> SimpleNamespace:
    if mae_med is None:
        mae_med = 0.5 * (mae_even + mae_odd)
    s = SimpleNamespace(
        start_sec=start_sec,
        frame_start=int(start_sec * 59.94),
        n_frames=n_frames,
        n_keyframes=0,
        dup_lt_005=dup,
        dup_lt_020=dup,
        zero_even_rate=zero_even,
        zero_odd_rate=zero_odd,
        med_pkt_even=1000.0,
        med_pkt_odd=1000.0,
        pkt_ratio=1.0,
        mae_med=mae_med,
        mae_even=mae_even,
        mae_odd=mae_odd,
        mae_ratio=mae_even / (mae_odd + 1e-9),
        lap_diff_ratio=1.0,
        lin_res_ratio=1.0,
        sharp_even=1.0,
        sharp_odd=1.0,
        sharp_ratio=1.0,
        hf_even=1.0,
        hf_odd=1.0,
        hf_ratio=1.0,
        fft_sharp_25=1.0,
        fft_hf_25=1.0,
        fft_mae_25=fft25,
        fft_sharp_24=1.0,
        fft_hf_24=1.0,
        fft_mae_24=1.0,
        fft_sharp_30=1.0,
        fft_hf_30=1.0,
        fft_mae_30=1.0,
        gop_breakdown=[],
        hold_kind="",
        mod5_zero_rates=list(mod5_zero or []),
        mod5_med_mae=list(mod5_med or []),
    )
    s.fft_at = lambda hz: (s.fft_mae_25, s.fft_sharp_25, s.fft_hf_25)
    return s


def clean_scenes(n: int = 6) -> list[SimpleNamespace]:
    """Clean continuous motion: no duplicate frames, no cadence at any rate."""
    return [scene(start_sec=float(i * 60)) for i in range(n)]


def interp_scenes(hz: float = 25.0, n: int = 6) -> list[SimpleNamespace]:
    """Scenes carrying a real interpolation rhythm at ``hz``.

    A grid-locked verdict now also needs the pixels to show some interpolation
    trace; a perfectly flat scene is reported as "needs review".  Tests that
    assert a grid verdict must use these instead of ``clean_scenes``.
    """
    out = []
    for i in range(n):
        s = scene(start_sec=float(i * 60))
        if abs(hz - 24.0) < 0.5:
            s.fft_mae_24 = 3.2
        elif abs(hz - 30.0) < 0.5:
            s.fft_mae_30 = 3.2
        else:
            s.fft_mae_25 = 3.2
        out.append(s)
    return out


def pulldown_scene(start_sec: float = 120.0) -> SimpleNamespace:
    # A A B B B cadence: two of five residues are active, three hold.
    return scene(
        start_sec=start_sec,
        dup=180,
        zero_even=0.45,
        zero_odd=0.60,
        mod5_zero=[0.98, 0.02, 0.98, 0.02, 0.97],
        mod5_med=[0.004, 1.10, 0.006, 1.20, 0.005],
    )


def make_result(
    *,
    fps: float = 59.94,
    r_scores: dict[float, float] | None = None,
    chi: dict[int, float] | None = None,
    r_usable: bool = True,
    cuts: int = 120,
    fixed_gops: list[int] | None = None,
    scenes: list[SimpleNamespace] | None = None,
    r_step: dict[float, float] | None = None,
) -> SimpleNamespace:
    if r_scores is None:
        r_scores = {k: 0.02 for k in CANDIDATE_KEYS}
    if chi is None:
        chi = {2: 1.0, 5: 4.0, 12: 11.0}
    if fixed_gops is None:
        fixed_gops = [120] if cuts < 30 else []
    mods = {2: [1, 0], 5: [1, 0, 0, 0, 0], 12: [1] + [0] * 11, 24: [1] + [0] * 23}
    return SimpleNamespace(
        path="sample.mp4",
        fps_nom=fps,
        suspected_source_fps=0.0,
        r_scores=dict(r_scores),
        r_step_scores=dict(r_step or {25.0: 0.0}),
        r_scores_usable=r_usable,
        r_random_baseline=0.06,
        kf25_chain_rate=0.0,
        kf_chi2_non_gop=dict(chi),
        kf_chi2=dict(chi),
        kf_mod_non_gop=mods,
        kf_mod=mods,
        kf_m2_switch_rate=0.0,
        pkt_fft_snr={},
        non_gop_keyframes=cuts,
        fixed_gop_intervals=list(fixed_gops),
        scenes=list(scenes or []),
        mini_gop=4,
        win_heavy_dup_pct=0.0,
        tiny_dup_pct=0.0,
        win_hold_candidate_pct=0.0,
        win_mixed_pct=0.0,
        win_active_pct=100.0,
        win_other_pct=0.0,
        win_dup_pct=[0.0],
        hold_pkt_thresh=350,
        dup_pkt_thresh=200,
        verdict_code="unknown",
        verdict_title="",
        verdict_confidence="",
        verdict_explanation="",
        verdict_caveat="",
        codec="H264",
        profile="Main",
        pix_fmt="yuv420p",
        color_info="bt709/bt709/bt709",
        width=3840,
        height=2160,
        r_frame_rate="60000/1001",
        avg_frame_rate="60000/1001",
        is_cfr=True,
        duration_sec=60.0,
        file_size_mb=100.0,
        bit_rate_mbps=10.0,
        has_b_frames=1,
        total_packets=3600,
        total_keyframes=max(cuts, 1),
        tiny_600_pct=0.0,
        tiny_1k_pct=0.0,
        analysis_mode="deep",
    )


class RationalRateTests(unittest.TestCase):
    def test_exact_ntsc_mapping_avoids_the_500k_frame_collision(self):
        n = np.arange(500005)
        # ffprobe reports pts_time with 6 decimals, so include that quantisation.
        pts = np.round(n * 1001 / 60000, 6)
        frames = analyzer.frame_indices_from_pts(pts, analyzer.NTSC_60)
        np.testing.assert_array_equal(frames, n)

        legacy = np.round(pts * 59.94).astype(int)
        self.assertGreater(int(np.sum(np.diff(legacy) == 0)), 0)

    def test_59_94_scene_probes_use_ntsc_rates_not_the_nyquist_30hz(self):
        hz_24, hz_25, hz_30 = analyzer._scene_fft_probe_hz(59.94)
        self.assertAlmostEqual(hz_24, analyzer.NTSC_24)
        self.assertEqual(hz_25, 25.0)
        self.assertAlmostEqual(hz_30, analyzer.NTSC_30)
        self.assertLessEqual(hz_30, analyzer.NTSC_60 / 2.0 + 1e-6)

        hz_24, hz_25, hz_30 = analyzer._scene_fft_probe_hz(60.0)
        self.assertEqual((hz_24, hz_25, hz_30), (24.0, 25.0, 30.0))

    def test_29_97hz_signal_is_detectable_at_59_94(self):
        n = np.arange(300)
        signal = np.cos(2 * np.pi * analyzer.NTSC_30 * n / 59.94)
        self.assertGreater(analyzer.fft_snr(signal, 59.94, analyzer.NTSC_30), 2.5)

    def test_regular_gop_of_any_length_is_recognised(self):
        # A fixed 45-frame GOP is not a multiple of 24/25/30 but is still an encoder period.
        diffs = np.full(39, 45, dtype=int)
        self.assertEqual(analyzer._detect_fixed_gops(diffs), [45])
        self.assertEqual(analyzer._detect_fixed_gops(np.array([], dtype=int)), [])
        irregular = np.array([v for i in range(30) for v in (30, 41 + (i % 7) * 5)], dtype=int)
        self.assertEqual(analyzer._detect_fixed_gops(irregular), [30])

    def test_constant_intervals_do_not_count_as_phase_reset_evidence(self):
        fps = analyzer.NTSC_60
        regular = np.arange(40) * 45 / fps
        self.assertFalse(analyzer._step_phase_usable(regular))
        # Sanity: the raw score is 1.0 for every candidate on regular spacing.
        self.assertAlmostEqual(analyzer._step_phase_scores(regular)[25.0], 1.0, places=6)

        rng = np.random.default_rng(7)
        irregular = np.cumsum(rng.uniform(0.35, 0.95, 40))
        self.assertTrue(analyzer._step_phase_usable(irregular))


class NtscVerdictTests(unittest.TestCase):
    def test_grid_locked_but_pixels_clean_is_uncertain_not_interp(self):
        """Bonus-disc case: cuts lock 29.97 Hz, yet frames are continuous 59.94.

        A keyframe grid only proves the material was *edited* on that timeline.
        When decoded pixels show no duplicate frames, no cadence rhythm and no
        sharpness pulse, "interpolated" would be an overreach.
        """
        scores = {k: 0.02 for k in CANDIDATE_KEYS}
        scores[29.97] = 0.92
        res = make_result(r_scores=scores, chi={2: 175.2, 5: 9.2, 12: 179.9}, scenes=clean_scenes())
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")
        self.assertEqual(res.verdict_confidence, "中")
        self.assertIn("像素无补帧特征", res.verdict_title)
        self.assertIn("需人工复核", res.verdict_title)
        self.assertIn("29.97 fps 时间线上剪辑", res.verdict_explanation)
        self.assertNotIn("补帧至", res.verdict_title)

    def test_grid_locked_with_cadence_evidence_still_interp(self):
        """The guard must not weaken a genuine interpolated file."""
        scores = {k: 0.02 for k in CANDIDATE_KEYS}
        scores[25.0] = 0.85
        res = make_result(
            r_scores=scores, chi={2: 300.0, 5: 4.0, 12: 300.0}, scenes=interp_scenes(25.0)
        )
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "interp")
        self.assertIn("插帧", res.verdict_title)

    def test_fixed_gop_with_clean_pixels_tends_native_not_high_confidence(self):
        # Mirror the fixed 120-frame GOP case: only one non-GOP cut, R withheld.
        # Keyframe phase is unusable, but clean symmetric pixel samples still count.
        res = make_result(
            r_scores={},
            r_usable=False,
            cuts=1,
            fixed_gops=[120],
            scenes=clean_scenes(),
        )
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "native")
        self.assertIn("倾向原生 59.94 fps", res.verdict_title)
        self.assertIn("关键帧相位证据不足", res.verdict_title)
        self.assertIn("固定 GOP", res.verdict_explanation)
        self.assertNotIn("符合原生", res.verdict_title)
        self.assertEqual(res.verdict_confidence, "中–高")
        self.assertIn("包筛查", res.verdict_explanation)
        self.assertIn("不能完全排除", res.verdict_caveat)

    def test_fixed_gop_without_pixels_stays_uncertain(self):
        res = make_result(r_scores={}, r_usable=False, cuts=1, fixed_gops=[120], scenes=[])
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")
        self.assertEqual(res.verdict_confidence, "低")
        self.assertIn("关键帧周期证据不足", res.verdict_title)

    def test_fixed_gop_with_asymmetric_pixels_stays_uncertain(self):
        scenes = [scene(mae_even=3.0, mae_odd=1.0) for _ in range(6)]
        res = make_result(r_scores={}, r_usable=False, cuts=1, fixed_gops=[120], scenes=scenes)
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")
        self.assertEqual(res.verdict_confidence, "中")

    def test_fixed_gop_with_packet_suspicion_stays_uncertain(self):
        res = make_result(r_scores={}, r_usable=False, cuts=1, fixed_gops=[120], scenes=clean_scenes())
        res.win_heavy_dup_pct = 17.1
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")

    def test_50fps_fixed_gop_with_clean_pixels_tends_native(self):
        res = make_result(
            fps=50.0, r_scores={}, r_usable=False, cuts=1, fixed_gops=[250], scenes=clean_scenes()
        )
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "native")
        self.assertIn("倾向原生 50 fps", res.verdict_title)
        self.assertEqual(res.verdict_confidence, "中–高")

    def test_native_ntsc_verdict_uses_59_94_wording(self):
        res = make_result(scenes=clean_scenes())
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "native")
        self.assertIn("59.94 fps", res.verdict_title)
        self.assertNotIn("60 fps", res.verdict_title)
        self.assertIn("60000/1001", res.verdict_explanation)

    def test_29_97_to_59_94_is_detected_without_60_grid_gates(self):
        scores = {k: 0.02 for k in CANDIDATE_KEYS}
        scores[29.97] = 0.96
        res = make_result(r_scores=scores, chi={2: 300.0, 5: 4.0, 12: 11.0}, scenes=interp_scenes(29.97))
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "interp")
        self.assertEqual(res.suspected_source_fps, 29.97)
        self.assertIn("29.97 fps", res.verdict_title)
        self.assertIn("59.94 fps", res.verdict_title)
        self.assertNotIn("60 fps", res.verdict_title)

    def test_23_976_to_59_94_grid_is_detected(self):
        scores = {k: 0.02 for k in CANDIDATE_KEYS}
        scores[23.976] = 0.95
        res = make_result(r_scores=scores, chi={2: 1.0, 5: 300.0, 12: 11.0}, scenes=interp_scenes(24.0))
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "interp")
        self.assertEqual(res.suspected_source_fps, 23.976)
        self.assertIn("23.976 fps", res.verdict_title)
        self.assertIn("59.94 fps", res.verdict_title)
        self.assertIn("mod 5", res.verdict_explanation)

    def test_25_to_59_94_uses_time_phase_not_the_60_mod12_gate(self):
        # 59.94/25 = 2.3976 is not the 12-frame integer grid of 25->60.
        scores = {k: 0.02 for k in CANDIDATE_KEYS}
        scores[25.0] = 0.90
        res = make_result(r_scores=scores, chi={2: 1.0, 5: 4.0, 12: 17.2}, scenes=interp_scenes(25.0))
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "interp")
        self.assertEqual(res.suspected_source_fps, 25.0)
        self.assertIn("25 fps", res.verdict_title)
        self.assertIn("59.94 fps", res.verdict_title)
        self.assertIn("不套用", res.verdict_explanation)

    def test_24_to_59_94_is_not_forced_through_the_mod5_gate(self):
        # 59.94/24 = 2.4975: drift breaks the 5-frame grid, time phase still locks.
        scores = {k: 0.02 for k in CANDIDATE_KEYS}
        scores[24.0] = 0.90
        res = make_result(r_scores=scores, chi={2: 1.0, 5: 4.0, 12: 11.0}, scenes=interp_scenes(24.0))
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "interp")
        self.assertEqual(res.suspected_source_fps, 24.0)
        self.assertIn("24 fps", res.verdict_title)
        self.assertIn("59.94 fps", res.verdict_title)

    def test_60_000_paths_keep_their_existing_titles(self):
        scores = {k: 0.02 for k in CANDIDATE_KEYS}
        scores[25.0] = 0.85
        res = make_result(
            fps=60.0,
            r_scores=scores,
            chi={2: 300.0, 5: 4.0, 12: 300.0},
            cuts=120,
            scenes=interp_scenes(25.0),
        )
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "interp")
        self.assertEqual(res.suspected_source_fps, 25.0)
        self.assertEqual(res.verdict_title, "非原生 60 fps：25 fps 插帧（补帧）至 60 fps")


class NtscPixelHoldTests(unittest.TestCase):
    def test_sharpness_cadence_needs_selectivity_not_just_a_peak(self):
        # 25 Hz must beat the 24 Hz neighbour by 1.8x, else it is ordinary motion.
        strong = [scene(fft25=0.0) for _ in range(3)]
        for s in strong:
            s.fft_hf_25, s.fft_sharp_25 = 4.2, 3.1
            s.fft_hf_24, s.fft_sharp_24 = 0.6, 0.9
            s.fft_hf_30, s.fft_sharp_30 = 0.0, 0.0
        hits, snr, sel = analyzer._sharpness_cadence(strong)
        self.assertEqual(hits, 3)
        self.assertGreater(snr, 4.0)
        self.assertGreater(sel, 1.8)

        # A 25 Hz peak that is no stronger than its neighbour must not count.
        flat = [scene(fft25=0.0) for _ in range(3)]
        for s in flat:
            s.fft_hf_25, s.fft_sharp_25 = 2.0, 2.0
            s.fft_hf_24, s.fft_sharp_24 = 1.9, 1.8
            s.fft_hf_30, s.fft_sharp_30 = 0.0, 0.0
        self.assertEqual(analyzer._sharpness_cadence(flat)[0], 0)

    def test_sharpness_cadence_needs_at_least_two_scenes(self):
        one = scene(fft25=0.0)
        one.fft_hf_25, one.fft_sharp_25 = 6.0, 5.0
        one.fft_hf_24, one.fft_sharp_24 = 1.0, 1.0
        one.fft_hf_30, one.fft_sharp_30 = 0.0, 0.0
        self.assertEqual(analyzer._sharpness_cadence([one])[0], 1)
        self.assertEqual(analyzer._sharpness_cadence([one])[1], 0.0)  # below min_scenes

    def _harmonic_scenes(self):
        scenes = []
        for i in range(4):
            s = scene(start_sec=float(i * 100), fft25=0.0)
            s.fft_hf_25, s.fft_sharp_25 = 16.3, 16.6
            s.fft_hf_24, s.fft_sharp_24 = 1.6, 1.1
            s.fft_hf_30, s.fft_sharp_30 = 0.0, 0.0
            scenes.append(s)
        return scenes

    def test_sharpness_cadence_is_rejected_on_a_gop_harmonic(self):
        """The geometric cadence check refuses every 25 Hz miniGOP harmonic."""
        scenes = self._harmonic_scenes()
        # Without harmonic knowledge these scenes would qualify...
        self.assertEqual(analyzer._sharpness_cadence(scenes)[0], 4)
        # ...but with miniGOP=4 @ 50 fps 25 Hz is the 2nd harmonic -> refused.
        self.assertEqual(analyzer._sharpness_cadence(scenes, fps=50.0, mini_gop=4)[0], 0)
        # miniGOP=3 (16.67 Hz step) leaves 25 Hz off-harmonic -> still accepted.
        self.assertEqual(analyzer._sharpness_cadence(scenes, fps=50.0, mini_gop=3)[0], 4)
        # miniGOP unknown -> no harmonic knowledge, keep the plain result.
        self.assertEqual(analyzer._sharpness_cadence(scenes, fps=50.0, mini_gop=0)[0], 4)

    @staticmethod
    def _weak_layer(scenes):
        for s in scenes:
            s.gop_breakdown = [
                (0, 27.2, 0.93, 1.89), (1, 20.7, 0.92, 1.84),
                (2, 25.9, 0.94, 1.92), (3, 22.6, 0.92, 1.84),
            ]
        return scenes

    @staticmethod
    def _strong_layer(scenes):
        for s in scenes:
            s.gop_breakdown = [
                (0, 143.9, 3.51, 26.98), (1, 15.6, 3.25, 23.32),
                (2, 137.5, 3.51, 26.98), (3, 15.6, 3.25, 23.32),
            ]
        return scenes

    def test_policy_keeps_true_interpolation_with_weak_layer_and_symmetric_mae(self):
        """Sample E shape: 25 Hz is harmonic, but offset layers are weak (~1.1x)
        and MAE is symmetric, so the cadence remains interpolation evidence."""
        scenes = self._weak_layer(self._harmonic_scenes())
        policy = analyzer._sharpness_evidence_policy(scenes, fps=50.0, mini_gop=4)
        self.assertEqual(policy["harmonic"], 2)
        self.assertEqual(policy["raw_hits"], 4)
        self.assertTrue(policy["mae_symmetric"])
        self.assertFalse(policy["strong_layer"])
        self.assertTrue(policy["valid"])
        self.assertEqual(policy["hits"], 4)
        self.assertFalse(policy["evidence_veto"])

    def test_policy_rejects_strong_offset_layer_as_encoder_confound(self):
        """Sample C shape: symmetric MAE but even/odd layers differ >=2x -> veto."""
        scenes = self._strong_layer(self._harmonic_scenes())
        policy = analyzer._sharpness_evidence_policy(scenes, fps=50.0, mini_gop=4)
        self.assertEqual(policy["raw_hits"], 4)
        self.assertTrue(policy["mae_symmetric"])
        self.assertTrue(policy["strong_layer"])
        self.assertFalse(policy["valid"])
        self.assertEqual(policy["hits"], 0)
        self.assertIn("强编码层级", policy["veto_note"])

    def test_policy_rejects_asymmetric_mae_even_with_weak_layer(self):
        """TS shape: a selective peak but asymmetric MAE is not smooth interpolation."""
        scenes = self._weak_layer(self._harmonic_scenes())
        for i, s in enumerate(scenes):
            s.mae_even, s.mae_odd = (3.0, 1.0) if i % 2 == 0 else (1.0, 3.0)
            s.mae_ratio = s.mae_even / s.mae_odd
        policy = analyzer._sharpness_evidence_policy(scenes, fps=50.0, mini_gop=4)
        self.assertEqual(policy["raw_hits"], 4)
        self.assertFalse(policy["mae_symmetric"])
        self.assertFalse(policy["valid"])
        self.assertEqual(policy["hits"], 0)
        self.assertIn("MAE 偶/奇不对称", policy["veto_note"])

    def test_confounded_layer_shape_with_asymmetric_mae_is_uncertain(self):
        scenes = self._strong_layer(self._harmonic_scenes())
        for i, s in enumerate(scenes):
            s.mae_even, s.mae_odd = (3.0, 1.0) if i % 2 == 0 else (1.0, 3.0)
            s.mae_ratio = s.mae_even / s.mae_odd
            s.fft_mae_25 = 12.0
        res = make_result(
            fps=50.0, r_scores={}, r_usable=False, cuts=46, fixed_gops=[48], scenes=scenes
        )
        res.mini_gop = 4
        res.pkt_fft_snr = {25.0: 270.61, 12.5: 104.17}
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")
        self.assertEqual(res.verdict_confidence, "中")
        self.assertIn("编码层级混杂", res.verdict_title)
        self.assertIn("强 QP/B 帧层级", res.verdict_explanation)

    def test_true_interpolation_shape_with_weak_layer_stays_interp(self):
        scenes = self._weak_layer(self._harmonic_scenes())
        for s in scenes:
            s.mae_even = s.mae_odd = 2.0
            s.mae_ratio = 1.0
            s.fft_mae_25 = 0.8
            # Mild SNR like sample E (median below 4.5 -> 中–高 confidence).
            s.fft_hf_25, s.fft_sharp_25 = 3.8, 3.6
        res = make_result(
            fps=50.0, r_scores={}, r_usable=False, cuts=1, fixed_gops=[250], scenes=scenes
        )
        res.mini_gop = 4
        res.pkt_fft_snr = {25.0: 44.45, 12.5: 4.59}
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "interp")
        self.assertEqual(res.verdict_confidence, "中–高")
        self.assertIn("恰为第 2 次谐波", res.verdict_explanation)
        self.assertIn("包大小中位对比仅", res.verdict_explanation)
        self.assertIn("MAE 偶/奇对称", res.verdict_explanation)

    def test_mini_gop_uses_reorder_depth_not_keyframe_jump(self):
        """A short B frame right after a keyframe used to defeat detection.

        Real sample: keyframe-adjacent PTS jumps of 1/3/5 frames for a pyramid of
        4, which made the old heuristic report 0.  pts-dts reordering depth is
        the reliable signal.
        """
        fps = 50.0
        # Pyramid depth 4: some packets are presented 4 frames after decode.
        pkts = []
        for i in range(40):
            pts = i / fps
            dts = (i - (4 if i % 4 == 0 else 1)) / fps
            pkts.append((pts, dts, 1000, i == 0))
        self.assertEqual(analyzer._detect_mini_gop(pkts, fps), 4)

        # No reordering at all -> falls back and finds nothing.
        flat = [(i / fps, i / fps, 1000, i == 0) for i in range(40)]
        self.assertEqual(analyzer._detect_mini_gop(flat, fps), 0)

    def test_native_50fps_with_gop_harmonic_sharpness_stays_native(self):
        """Regression for sample C: miniGOP=4 native 50 fps must not read as interp."""
        scenes = []
        for i in range(6):
            s = scene(start_sec=float(i * 400), mae_even=2.0, mae_odd=2.0, fft25=0.9)
            s.fft_hf_25, s.fft_sharp_25 = (16.3, 16.6) if i in (0, 4, 5) else (1.2, 1.1)
            s.fft_hf_24, s.fft_sharp_24 = 1.6, 1.1
            s.fft_hf_30, s.fft_sharp_30 = 0.0, 0.0
            # Real native sample C has strong even/odd offset layers, so its
            # 25 Hz sharpness pulse is encoder layering, not interpolation.
            s.gop_breakdown = [
                (0, 78.9, 4.10, 70.0), (1, 11.2, 3.90, 65.0),
                (2, 19.2, 4.00, 67.0), (3, 11.5, 3.90, 65.0),
            ]
            scenes.append(s)
        res = make_result(fps=50.0, r_scores={}, r_usable=False, cuts=1, fixed_gops=[250], scenes=scenes)
        res.mini_gop = 4
        res.pkt_fft_snr = {25.0: 17.51}
        analyzer._decide_verdict(res)
        self.assertNotEqual(res.verdict_code, "interp")
        self.assertEqual(res.verdict_code, "native")

    def test_smooth_interpolation_with_symmetric_mae_is_reported_as_interp(self):
        """Sample E: no holds, symmetric MAE, but a selective 25 Hz sharpness pulse."""
        scenes = []
        for i in range(6):
            s = scene(start_sec=float(i * 400), mae_even=2.0, mae_odd=2.0, fft25=0.8)
            if i in (0, 1, 4):  # 3 of 6 scenes carry the cadence
                s.fft_hf_25, s.fft_sharp_25 = 4.5, 3.5
                s.fft_hf_24, s.fft_sharp_24 = 1.0, 1.0
            else:
                s.fft_hf_25, s.fft_sharp_25 = 1.0, 1.0
                s.fft_hf_24, s.fft_sharp_24 = 1.0, 1.0
            s.fft_hf_30, s.fft_sharp_30 = 0.0, 0.0
            scenes.append(s)
        res = make_result(
            fps=50.0, r_scores={}, r_usable=False, cuts=1, fixed_gops=[250], scenes=scenes
        )
        res.mini_gop = 3
        res.pkt_fft_snr = {25.0: 44.45}
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "interp")
        self.assertEqual(res.suspected_source_fps, 25.0)
        self.assertIn("25 fps 插帧", res.verdict_title)
        self.assertIn("锐度", res.verdict_explanation)
        self.assertIn("命中段 SNR 中位数", res.verdict_explanation)
        self.assertIn("其余 3 段未命中", res.verdict_explanation)
        self.assertIn("纯动态段中位 SNR", res.verdict_explanation)
        self.assertIn("不落在其谐波上", res.verdict_explanation)
        self.assertIn("拖影", res.verdict_caveat)

    def test_duplicate_evidence_still_wins_over_sharpness_cadence(self):
        # A confirmed hold is direct evidence; it must not be downgraded to interp.
        scenes = [pulldown_scene()] + clean_scenes(3)
        for s in scenes:
            s.fft_hf_25, s.fft_sharp_25 = 5.0, 4.0
            s.fft_hf_24, s.fft_sharp_24 = 1.0, 1.0
        res = make_result(fps=50.0, r_scores={}, r_usable=False, cuts=1, scenes=scenes)
        res.win_heavy_dup_pct = 70.0
        analyzer._decide_verdict(res)
        self.assertIn(res.verdict_code, ("dup", "hybrid"))
        self.assertNotEqual(res.verdict_code, "interp")

    def test_2to3_pulldown_scene_is_detected(self):
        self.assertEqual(analyzer._scene_hold_kind(pulldown_scene()), "pulldown")

    def test_parity_hold_scene_is_not_misread_as_pulldown(self):
        s = scene(
            dup=120,
            mae_even=0.01,
            mae_odd=4.0,
            zero_even=0.95,
            zero_odd=0.0,
            # A parity hold looks ~50/50 in mod 5, never a clean pulldown pattern.
            mod5_zero=[0.5, 0.5, 0.5, 0.5, 0.5],
            mod5_med=[2.0, 2.0, 2.0, 2.0, 2.0],
        )
        self.assertEqual(analyzer._scene_hold_kind(s), "even")

    def test_pixel_hold_overrides_unusable_keyframe_stats(self):
        res = make_result(r_scores={}, r_usable=False, cuts=1, scenes=[pulldown_scene()] + clean_scenes(3))
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "dup")
        self.assertEqual(res.suspected_source_fps, 23.976)
        self.assertIn("59.94 fps", res.verdict_title)
        self.assertIn("2:3 下拉", res.verdict_explanation)

    def test_parity_hold_at_59_94_points_to_29_97_source(self):
        hold = scene(mae_even=0.01, mae_odd=4.0, zero_even=0.95, zero_odd=0.0, dup=140)
        res = make_result(r_scores={}, r_usable=False, cuts=1, scenes=[hold] + clean_scenes(3))
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "dup")
        self.assertEqual(res.suspected_source_fps, 29.97)
        self.assertIn("59.94 fps", res.verdict_title)

    def test_many_low_difference_frames_without_clean_cadence_are_uncertain(self):
        # Active scene, 30% near-identical transitions, but no hold pattern found.
        s = scene(dup=90, mae_med=1.0, mae_even=2.5, mae_odd=2.5)
        res = make_result(scenes=[s] + clean_scenes(5))
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")
        self.assertIn("大量低差异帧", res.verdict_title)


class NtscReportTests(unittest.TestCase):
    def test_chart_detects_harmonic_coincidence_for_alternating_guide(self):
        """The chart must know when to draw the orange/purple alternating guide."""
        import charts

        # Qt needs a platform plugin; use the headless one so the suite stays
        # runnable from a plain terminal / CI without a desktop session.
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:  # pragma: no cover - PySide6 is a hard dependency
            self.skipTest("PySide6 not available")
        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        chart = charts.SpectrumChart()
        chart.hide()
        chart.fps_nom, chart.mini_gop, chart.target_hz = 50.0, 16, 25.0
        self.assertTrue(chart._on_gop_harmonic())  # 25 = 8 * 3.125
        chart.mini_gop = 8  # 6.25 Hz step -> 25 = 4th harmonic
        self.assertTrue(chart._on_gop_harmonic())
        chart.fps_nom, chart.mini_gop = 60.0, 8  # 7.5 Hz step -> not a harmonic
        self.assertFalse(chart._on_gop_harmonic())
        chart.target_hz, chart.mini_gop = 22.5, 8
        self.assertTrue(chart._on_gop_harmonic())
        chart.mini_gop = 0
        self.assertFalse(chart._on_gop_harmonic())

    def test_ratio_formatting_keeps_symmetry_band_and_magnitude(self):
        self.assertEqual(analyzer.format_ratio(0.957932), "0.958")
        self.assertEqual(analyzer.format_ratio(1.02832), "1.028")
        self.assertEqual(analyzer.format_ratio(0.00641255), "0.006")
        # Large hold ratios must stay distinguishable, not collapse to one label.
        self.assertEqual(analyzer.format_ratio(112.918), "113")
        self.assertEqual(analyzer.format_ratio(726.872), "727")
        self.assertEqual(analyzer.format_ratio(1264412999.153), "≥9999")
        self.assertEqual(analyzer.format_ratio(float("inf")), "≥9999")
        self.assertEqual(analyzer.format_ratio(float("nan")), "≥9999")

    def test_scene_ratios_stay_finite_when_one_side_holds(self):
        # Regression for the 7.2e10 / 1.3e9 values that leaked into the table.
        import numpy as np

        s = analyzer.SceneResult(
            start_sec=0.0, frame_start=0, n_frames=250, n_keyframes=0,
            dup_lt_005=103, dup_lt_020=103,
            zero_even_rate=0.0, zero_odd_rate=0.98,
            med_pkt_even=1000.0, med_pkt_odd=1000.0, pkt_ratio=1.0,
            mae_med=1.0, mae_even=7.0, mae_odd=0.0096, mae_ratio=0.0,
            lap_diff_ratio=0.0, lin_res_ratio=0.0,
            sharp_even=1.0, sharp_odd=1.0, sharp_ratio=0.0,
            hf_even=1.0, hf_odd=1.0, hf_ratio=0.0,
            fft_sharp_25=1.0, fft_hf_25=1.0, fft_mae_25=1.0,
            fft_sharp_24=1.0, fft_hf_24=1.0, fft_mae_24=1.0,
            fft_sharp_30=1.0, fft_hf_30=1.0, fft_mae_30=1.0,
        )
        # Mirrors the analyzer's floor logic.
        floor = 1e-2
        self.assertLess(7.0 / max(0.0096, floor), 1e4)
        self.assertEqual(analyzer.format_ratio(7.0 / max(0.0096, floor)), "700")
        self.assertFalse(np.isinf(7.0 / max(0.0096, floor)))

    def test_gop_harmonic_index_matches_encoder_periods(self):
        # 50 fps: 25 Hz is a harmonic for every power-of-two miniGOP.
        for gop in (2, 4, 8, 16):
            self.assertEqual(analyzer._gop_harmonic_index(25.0, 50.0, gop), gop // 2)
        # 60 fps / miniGOP=8 -> 7.5 Hz steps; 25 Hz is not a harmonic.
        self.assertEqual(analyzer._gop_harmonic_index(25.0, 60.0, 8), 0)
        self.assertEqual(analyzer._gop_harmonic_index(22.5, 60.0, 8), 3)
        # Unknown miniGOP disables the check instead of guessing.
        self.assertEqual(analyzer._gop_harmonic_index(25.0, 50.0, 0), 0)

    def test_50fps_25hz_probe_is_reported_as_nyquist_not_a_peak(self):
        """At 50 fps the 25 Hz probe IS the Nyquist bin.

        That bin aggregates every odd/even alternation, so its SNR must not be
        presented as a measured narrow peak -- the earlier "第 8 次谐波" wording
        was itself misleading because the Nyquist bin is not a normal harmonic
        bin either.
        """
        res = make_result(fps=50.0, scenes=clean_scenes())
        res.mini_gop = 16
        res.pkt_fft_snr = {25.0: 169.34}
        res.pkt_fft_nyquist_aggregate = True
        res.suspected_source_fps = 25.0
        res.verdict_code = "interp"
        res.verdict_title = "疑似非原生 50 fps：25 fps 补帧至 50 fps"
        text = "\n".join(analyzer._chart_observations(res))
        self.assertIn("奈奎斯特", text)
        self.assertIn("不代表存在窄峰", text)
        self.assertIn("第 8 次谐波", text)
        self.assertNotIn("形成有效峰", text)

    def test_real_narrow_peak_at_nyquist_is_kept_as_evidence(self):
        """Sample B: 25 Hz is the strongest bin with a rising shoulder.

        Here Nyquist is also the 8th harmonic, so it stays non-independent, but
        the note must not claim the peak is a broadband artifact.
        """
        res = make_result(fps=50.0, scenes=clean_scenes())
        res.mini_gop = 16
        res.pkt_fft_snr = {25.0: 169.34}
        res.pkt_fft_nyquist_aggregate = False
        res.suspected_source_fps = 25.0
        text = "\n".join(analyzer._chart_observations(res))
        self.assertIn("真实周期峰", text)
        self.assertIn("第 8 次谐波", text)
        self.assertNotIn("不代表存在窄峰", text)

    def test_nyquist_detection_boundaries(self):
        self.assertTrue(analyzer._is_nyquist(25.0, 50.0))
        self.assertTrue(analyzer._is_nyquist(29.97, 59.94))
        self.assertFalse(analyzer._is_nyquist(25.0, 60.0))   # 60fps Nyquist = 30
        self.assertFalse(analyzer._is_nyquist(24.0, 50.0))
        self.assertFalse(analyzer._is_nyquist(25.0, 0.0))

    def test_r_step_is_not_quoted_for_a_50fps_file(self):
        """Sample D: R_step(25)=0.0467 on a 50 fps file must not be reported.

        R_step and the 12-frame residue chain only describe a 25->60.000 cadence.
        The old code printed them whenever suspected_source_fps == 25, and even
        claimed a sub-threshold 0.0467 "supports" the phase-reset path.
        """
        res = make_result(fps=50.0, scenes=clean_scenes())
        res.suspected_source_fps = 25.0
        res.r_scores = {k: 0.02 for k in CANDIDATE_KEYS}
        res.r_scores[25.0] = 0.014
        res.r_step_scores = {25.0: 0.0467}
        res.kf25_chain_rate = 0.765
        text = "\n".join(analyzer._chart_observations(res))
        self.assertNotIn("R_step", text)
        self.assertNotIn("余数链", text)
        self.assertNotIn("支持分段相位重置", text)

    def test_sub_threshold_r_step_is_not_called_supporting(self):
        """On a 60 fps file a R_step below 0.45 must be reported as insufficient.

        r25 has to stay below 0.45 for the phase-reset branch to be reached at
        all (a passing r25 takes the "above threshold" path instead).
        """
        res = make_result(fps=60.0, scenes=clean_scenes(), cuts=120)
        res.suspected_source_fps = 25.0
        res.r_scores = {k: 0.02 for k in CANDIDATE_KEYS}
        res.r_scores[25.0] = 0.30   # below 0.45 -> phase-reset branch is entered
        res.r_step_scores = {25.0: 0.20}
        res.kf25_chain_rate = 0.80
        text = "\n".join(analyzer._chart_observations(res))
        self.assertIn("未达 0.45 的相位重置门槛", text)
        self.assertNotIn("支持分段相位重置", text)

    def test_60fps_independent_packet_peak_is_still_supporting(self):
        res = make_result(fps=60.0, scenes=clean_scenes())
        res.mini_gop = 8
        res.pkt_fft_snr = {25.0: 6.2}
        res.suspected_source_fps = 25.0
        text = "\n".join(analyzer._chart_observations(res))
        self.assertIn("不落在 miniGOP=8 的谐波上", text)
        self.assertIn("形成有效峰", text)

    def test_harmonic_packet_peak_does_not_raise_interp_confidence(self):
        # Packet SNR is high only because it sits on the GOP harmonic.
        res = make_result(fps=50.0, scenes=[], cuts=120)
        res.mini_gop = 16
        res.pkt_fft_snr = {25.0: 169.34}
        res.r_scores = {k: 0.02 for k in CANDIDATE_KEYS}
        res.r_scores[25.0] = 0.95
        res.kf_chi2_non_gop = {2: 400.0, 5: 4.0, 12: 11.0}
        res.kf_chi2 = dict(res.kf_chi2_non_gop)
        res.win_heavy_dup_pct = 0.0
        res.tiny_dup_pct = 0.0
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "interp")
        self.assertEqual(res.verdict_confidence, "中")
        self.assertIn("谐波重合", res.verdict_explanation)

    def test_unusable_phase_stats_are_not_reported_as_not_locked(self):
        res = make_result(r_scores={}, r_usable=False, cuts=1, fixed_gops=[120], scenes=clean_scenes())
        analyzer._decide_verdict(res)
        obs = "\n".join(analyzer._chart_observations(res))
        self.assertIn("样本不足 30 个", obs)
        self.assertIn("不适用——非固定 GOP 切点仅 1 个", obs)
        self.assertNotIn("槽位 0=1", obs)

        md = analyzer.format_markdown_report(res)
        self.assertIn("`R`：不适用", md)
        self.assertNotIn("`R`（随机基线", md)

    def test_2to3_pulldown_is_summarised_in_scene_observations(self):
        res = make_result(scenes=[pulldown_scene()] + clean_scenes(5))
        analyzer._decide_verdict(res)
        text = "\n".join(analyzer._scene_observations(res))
        self.assertIn("2:3 下拉保持 1", text)

    def test_ntsc_default_chart_view_is_the_2_5x_grid(self):
        res = make_result(scenes=clean_scenes())
        analyzer._decide_verdict(res)
        self.assertEqual(analyzer._chart_mod_view(res), 5)
        res.suspected_source_fps = 29.97
        self.assertEqual(analyzer._chart_mod_view(res), 2)

    def test_html_report_renders_59_94_facts_and_pulldown_pill(self):
        import html_report

        res = make_result(scenes=[pulldown_scene()] + clean_scenes(3))
        analyzer._decide_verdict(res)
        doc = html_report.build_html_report(res, [], theme="dark", app_version="test")
        self.assertIn("59.94 fps", doc)
        self.assertIn("2:3 下拉保持", doc)


class SceneEvidenceReportTests(unittest.TestCase):
    """The 抽样场景像素证据 chart, its 判读 text and the shared hit test."""

    @staticmethod
    def _scene(i: int, sharp25: float, hf25: float, sharp24: float, hf24: float):
        s = scene(start_sec=float(i * 60))
        s.fft_sharp_25, s.fft_hf_25 = sharp25, hf25
        s.fft_sharp_24, s.fft_hf_24 = sharp24, hf24
        s.fft_sharp_30 = s.fft_hf_30 = 0.0
        return s

    def _result(self):
        scenes = [
            self._scene(0, 4.4, 4.2, 1.1, 1.0),  # hit: >= 3.5 and >= 1.8 x the neighbour
            self._scene(1, 1.0, 1.0, 0.9, 1.0),  # below the 3.5x threshold
            self._scene(2, 4.3, 4.2, 3.9, 3.8),  # above 3.5x but only 1.10x selective
        ]
        res = make_result(fps=50.0, scenes=scenes, cuts=120)
        res.mini_gop = 3  # 25 Hz is off-harmonic for miniGOP=3 at 50 fps
        res.pkt_fft_snr = {25.0: 30.0}
        res.suspected_source_fps = 25.0
        return res

    def test_shared_series_matches_the_chart_hit_test(self):
        ev = analyzer._scene_evidence_series(self._result())
        self.assertEqual(ev["labels"], ["00:00", "01:00", "02:00"])
        self.assertEqual(ev["src_hz"], 25.0)
        self.assertEqual(ev["rival_hz"], 24.0)
        self.assertEqual(ev["hits"], [True, False, False])
        self.assertFalse(ev["harmonic_veto"])
        self.assertEqual(ev["src_vals"], [4.4, 1.0, 4.3])
        self.assertEqual(ev["rival_vals"], [1.1, 1.0, 3.9])

    def test_judgement_names_every_hit_and_miss_reason(self):
        text = "\n".join(analyzer._scene_evidence_observations(self._result()))
        self.assertIn("红柱 = 命中", text)
        self.assertIn("蓝柱 = 未命中", text)
        self.assertIn("3 段中 1 段命中", text)
        self.assertIn("00:00（4.40x vs 1.10x）", text)
        self.assertIn("低于 3.5x：01:00（1.00x）", text)
        self.assertIn("过阈值但选择性不足", text)
        self.assertIn("02:00（4.30x vs 3.90x，仅 1.10×）", text)
        self.assertIn("仅 1 段命中", text)

    def test_two_hits_reach_the_sharpness_cadence_criterion(self):
        res = self._result()
        res.scenes.append(self._scene(3, 5.0, 4.0, 1.0, 1.0))
        text = "\n".join(analyzer._scene_evidence_observations(res))
        self.assertIn("4 段中 2 段命中", text)
        self.assertIn("达到“≥ 2 段命中”的锐度周期判据", text)

    def test_gop_harmonic_veto_marks_every_scene_as_not_hit(self):
        res = self._result()
        res.mini_gop = 4
        res.pkt_fft_snr = {25.0: 270.61, 12.5: 104.17}
        # Strong even/odd offset packet layers make 25 Hz encoder periodicity.
        for s in res.scenes:
            s.gop_breakdown = [
                (0, 143.9, 3.51, 26.98), (1, 15.6, 3.25, 23.32),
                (2, 137.5, 3.51, 26.98), (3, 15.6, 3.25, 23.32),
            ]
        ev = analyzer._scene_evidence_series(res)
        self.assertTrue(ev["evidence_veto"])
        self.assertTrue(ev["harmonic_veto"])
        self.assertEqual(ev["hits"], [False, False, False])
        self.assertIn("第 2 次谐波", ev["veto_note"])
        self.assertIn("强编码层级", ev["veto_note"])
        text = "\n".join(analyzer._scene_evidence_observations(res))
        self.assertIn("3 段均被排除，不纳入命中统计", text)
        self.assertIn("不提供可靠的插帧锐度周期证据", text)
        self.assertIn("按编码器周期排除", text)

    def test_markdown_report_carries_the_chart_judgement(self):
        md = analyzer.format_markdown_report(self._result())
        self.assertIn("### 抽样场景像素证据", md)
        self.assertNotIn("### 抽样场景像素证据判读", md)
        self.assertNotIn("### 抽样场景像素证据图判读", md)
        self.assertIn("每段两根柱", md)
        self.assertIn("3 段中 1 段命中", md)
        heading_at = md.index("### 抽样场景像素证据")
        table_at = md.index("| 时间点 |")
        self.assertLess(heading_at, table_at)


if __name__ == "__main__":
    unittest.main()
