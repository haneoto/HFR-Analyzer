"""Regression tests for two-sided packet screening and pixel-confirmed frame holds.

Some encodes can carry the cheap copy on the even parity while the following large
packet is the repeated original.  The old odd-only <200 B statistic missed half of them
(or more when the hold parity flipped between segments).
"""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analyzer  # noqa: E402


def scene(
    *,
    start_sec: float = 0.0,
    dup: int = 0,
    mae_even: float = 2.0,
    mae_odd: float = 2.0,
    zero_even: float = 0.0,
    zero_odd: float = 0.0,
    fft_mae_25: float = 1.0,
    dup_even: float = 0.0,
    dup_odd: float = 0.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        start_sec=start_sec,
        frame_start=int(start_sec * 50),
        n_frames=250,
        n_keyframes=0,
        dup_lt_005=dup,
        dup_lt_020=dup,
        zero_even_rate=zero_even,
        zero_odd_rate=zero_odd,
        dup_even_lt_1p0_rate=dup_even,
        dup_odd_lt_1p0_rate=dup_odd,
        mae_even=mae_even,
        mae_odd=mae_odd,
        mae_ratio=mae_even / (mae_odd + 1e-9),
        med_pkt_even=1000.0,
        med_pkt_odd=1000.0,
        pkt_ratio=1.0,
        lap_diff_ratio=1.0,
        lin_res_ratio=1.0,
        sharp_ratio=1.0,
        hf_ratio=1.0,
        fft_mae_25=fft_mae_25,
        fft_sharp_25=1.0,
        fft_hf_25=1.0,
        fft_mae_24=1.0,
        fft_sharp_24=1.0,
        fft_hf_24=1.0,
        fft_mae_30=1.0,
        fft_sharp_30=1.0,
        fft_hf_30=1.0,
        hold_kind="",
    )


def five_zero_scene(start_sec: float = 100.0) -> SimpleNamespace:
    """A clean active control scene: every consecutive frame changes and parity is symmetric."""
    return scene(start_sec=start_sec, mae_even=3.0, mae_odd=3.0, zero_even=0.0, zero_odd=0.0)


def odd_hold_scene(start_sec: float = 120.0) -> SimpleNamespace:
    # Around 02:00: odd frames repeat the cheap copy shown at the preceding even frame.
    return scene(start_sec=start_sec, dup=123, mae_even=11.349, mae_odd=0.003, zero_even=0.0, zero_odd=0.984, fft_mae_25=10.8)


def even_hold_scene(start_sec: float = 1948.0) -> SimpleNamespace:
    # Around 32:28: phase is flipped; even frames hold, odd frames advance.
    return scene(start_sec=start_sec, dup=117, mae_even=0.0001, mae_odd=5.0, zero_even=0.944, zero_odd=0.0, fft_mae_25=12.7)


def make_result(scenes: list[SimpleNamespace], *, heavy_pct: float = 17.1, tiny_pct: float = 5.3) -> SimpleNamespace:
    return SimpleNamespace(
        fps_nom=50.0,
        suspected_source_fps=0.0,
        r_scores={25.0: 0.0233, 50.0: 1.0},
        r_step_scores={25.0: 0.0467, 50.0: 1.0},
        kf25_chain_rate=0.758,
        kf_chi2_non_gop={2: 0.4},
        kf_chi2={2: 0.4},
        pkt_fft_snr={25.0: 17.16},
        non_gop_keyframes=729,
        r_random_baseline=0.037,
        scenes=scenes,
        mini_gop=4,
        win_heavy_dup_pct=heavy_pct,
        win_mixed_pct=13.0,
        win_active_pct=65.0,
        win_other_pct=5.0,
        win_hold_candidate_pct=22.8,
        tiny_dup_pct=tiny_pct,
        hold_pkt_thresh=350,
        dup_pkt_thresh=200,
        verdict_code="unknown",
        verdict_title="",
        verdict_confidence="",
        verdict_explanation="",
        verdict_caveat="",
    )


class PacketScreeningTests(unittest.TestCase):
    def test_even_cheap_copy_followed_by_large_original_is_heavy(self):
        # t=120s: even packets <350B ~88%, odd packets large ~0%.
        category, score, candidate = analyzer._classify_packet_window(88.0, 0.0, 258.0, 26829.0, 2000.0)
        self.assertEqual((category, score, candidate), ("heavy", 88.0, True))

    def test_odd_cheap_copy_is_heavy_as_well(self):
        # t=140s: phase flipped, odd packets tiny ~92%, even packets large.
        category, score, candidate = analyzer._classify_packet_window(0.0, 92.0, 33882.0, 227.5, 2000.0)
        self.assertEqual((category, score, candidate), ("heavy", 92.0, True))

    def test_symmetric_clean_window_is_active(self):
        category, score, candidate = analyzer._classify_packet_window(0.0, 0.0, 9777.0, 9900.0, 2000.0)
        self.assertEqual((category, score, candidate), ("active", 0.0, False))

    def test_static_both_tiny_is_not_flagged_as_duplication(self):
        category, score, candidate = analyzer._classify_packet_window(90.0, 92.0, 150.0, 150.0, 2000.0)
        self.assertEqual((category, score, candidate), ("other", 0.0, False))

    def test_partial_one_sided_cluster_is_mixed_candidate(self):
        # t=300s partial hold: 60% of even packets are cheap, odd side carries payload.
        category, score, candidate = analyzer._classify_packet_window(60.0, 0.0, 570.0, 7332.0, 2000.0)
        self.assertEqual((category, score, candidate), ("mixed", 60.0, True))


class SceneHoldTests(unittest.TestCase):
    def test_detects_odd_frame_hold(self):
        self.assertEqual(analyzer._scene_hold_kind(odd_hold_scene()), "odd")

    def test_detects_even_frame_hold(self):
        self.assertEqual(analyzer._scene_hold_kind(even_hold_scene()), "even")

    def test_clean_symmetric_scene_is_not_hold(self):
        self.assertEqual(analyzer._scene_hold_kind(five_zero_scene()), "")

    def test_static_scene_with_both_parities_zero_is_not_duplication(self):
        s = scene(mae_even=0.008, mae_odd=0.006, zero_even=0.98, zero_odd=0.96)
        self.assertEqual(analyzer._scene_hold_kind(s), "")

    def test_low_motion_native_scene_is_not_hold(self):
        s = scene(mae_even=0.03, mae_odd=0.08, zero_even=0.50, zero_odd=0.10)
        self.assertEqual(analyzer._scene_hold_kind(s), "")

    def test_lossy_duplicate_parity_is_detected_without_bit_exact_frames(self):
        # HEVC Main10 broadcast encode: a duplicated picture sits 0.02-0.20 MAE away
        # from its predecessor, so the 0.05 near-zero rate stays far below 10%.
        s = scene(mae_even=2.85, mae_odd=0.08, dup_even=0.22, dup_odd=1.0)
        self.assertEqual(analyzer._scene_hold_kind(s), "odd")
        flipped = scene(mae_even=0.09, mae_odd=3.19, dup_even=1.0, dup_odd=0.05)
        self.assertEqual(analyzer._scene_hold_kind(flipped), "even")

    def test_lossy_duplicate_on_both_parities_is_not_a_parity_hold(self):
        # A static shot is near-identical on both sides and must stay unclassified.
        s = scene(mae_even=0.06, mae_odd=0.07, dup_even=0.98, dup_odd=0.97)
        self.assertEqual(analyzer._scene_hold_kind(s), "")


class VerdictRegressionTests(unittest.TestCase):
    def test_lossy_holds_with_clean_packets_are_a_duplicate_output(self):
        # UHD broadcast encode: duplicated pictures ride on normal-size reference
        # packets, so the <350 B window screen reports 0% while every sampled scene
        # holds.  Pixel evidence must outrank the packet screen.
        scenes = [
            scene(start_sec=t, mae_even=2.85, mae_odd=0.08, dup_even=0.22, dup_odd=1.0, fft_mae_25=8.0)
            for t in (17.6, 49.6, 81.6, 113.6, 145.6, 177.6)
        ]
        res = make_result(scenes, heavy_pct=0.0, tiny_pct=0.0)
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "dup")
        self.assertEqual(res.verdict_confidence, "极高")
        self.assertIn("像素确认 25 fps 重复帧输出", res.verdict_title)
        self.assertIn("6 段中有 6 段出现交替保持", res.verdict_explanation)
        self.assertIn("包筛查", res.verdict_explanation)

    def test_pixel_confirmed_holds_override_low_packet_share(self):
        # Below the packet-screen 10% gate, yet 4/6 decoded scenes are unambiguous holds.
        scenes = [
            odd_hold_scene(1280.0),
            even_hold_scene(240.0),
            even_hold_scene(2214.0),
            odd_hold_scene(2450.0),
            five_zero_scene(120.0),
            scene(start_sec=2500.0, mae_even=2.774, mae_odd=2.592, fft_mae_25=2.9),
        ]
        res = make_result(scenes, heavy_pct=7.7, tiny_pct=2.5)
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "hybrid")
        self.assertEqual(res.verdict_confidence, "高")
        self.assertEqual(res.verdict_title, "混合帧率：原生 50 fps 特征段 + 25 fps 重复帧段")
        self.assertIn("4/6", res.verdict_explanation)
        self.assertIn("奇数帧保持 2 段、偶数帧保持 2 段", res.verdict_explanation)
        self.assertNotEqual(res.verdict_title, "未发现全局补帧或重复帧特征，符合原生 50 fps")

    def test_mixed_file_with_flipped_hold_phase_is_not_native(self):
        # Packet summary matches a misjudged sample (heavy 17.1% new proxy, tiny 5.3%),
        # global R(25)/mod-2 stay random because both hold phases are present.
        scenes = [
            odd_hold_scene(120.0),
            even_hold_scene(1948.0),
            five_zero_scene(134.0),
            five_zero_scene(2652.0),
        ]
        res = make_result(scenes)
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "hybrid")
        self.assertEqual(res.verdict_title, "混合帧率：原生 50 fps 特征段 + 25 fps 重复帧段")
        self.assertEqual(res.suspected_source_fps, 25.0)
        self.assertEqual(res.verdict_confidence, "高")
        self.assertIn("奇数帧保持 1 段", res.verdict_explanation)
        self.assertIn("偶数帧保持 1 段", res.verdict_explanation)
        self.assertIn("混合构成估计", res.verdict_explanation)
        self.assertIn("原生高帧特征段 ≈65.0%", res.verdict_explanation)
        self.assertIn("25 fps 重复帧段 ≈17.1%", res.verdict_explanation)
        self.assertIn("混合过渡段 ≈13.0%", res.verdict_explanation)
        self.assertIn("其他 ≈5.0%", res.verdict_explanation)
        self.assertIn("保持", res.verdict_caveat)

    def test_packet_false_alarm_vetoed_by_clean_pixel_samples(self):
        scenes = [five_zero_scene(t) for t in (100.0, 500.0, 900.0, 1300.0)]
        res = make_result(scenes, heavy_pct=17.1, tiny_pct=5.3)
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "native")
        self.assertIn("未获像素确认", res.verdict_title)
        self.assertEqual(res.verdict_confidence, "中–高")

    def test_fast_mode_reports_packet_suspicion_as_provisional_hybrid(self):
        res = make_result([], heavy_pct=17.1, tiny_pct=5.3)
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "hybrid")
        self.assertEqual(res.verdict_title, "混合帧率：原生 50 fps 特征段 + 25 fps 重复帧段")
        self.assertEqual(res.verdict_confidence, "中")
        self.assertIn("仅完成包筛查", res.verdict_explanation)

    def test_fast_mode_weak_suspicion_is_not_native(self):
        # Mirror the episode-2 fast-screen numbers: below the 10% strong-alarm gate,
        # but real one-sided clusters exist and pixels were never decoded.
        res = make_result([], heavy_pct=7.7, tiny_pct=2.5)
        res.win_mixed_pct = 7.8
        res.win_hold_candidate_pct = 11.0
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")
        self.assertEqual(res.verdict_confidence, "低")
        self.assertIn("无法确认原生", res.verdict_title)
        self.assertIn("深度分析", res.verdict_explanation)
        self.assertNotEqual(res.verdict_code, "native")

    def test_fast_mode_clean_packets_is_only_tentative_native(self):
        res = make_result([], heavy_pct=0.0, tiny_pct=0.0)
        res.win_mixed_pct = 0.0
        res.win_hold_candidate_pct = 0.0
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "native")
        self.assertEqual(res.verdict_confidence, "中")
        self.assertIn("未做像素验证", res.verdict_title)


if __name__ == "__main__":
    unittest.main()
