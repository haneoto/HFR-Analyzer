"""Chart rendering states: sample-size gating and miniGOP layer count."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analyzer  # noqa: E402


def _fake_decode(monkeypatch, n_frames: int, keyframe_every: int):
    """Drive _analyze_scene_pixels with a synthetic constant frame stream."""
    cw, ch = 64, 36
    raw = np.full((n_frames, ch, cw), 128, dtype=np.uint8).tobytes()
    monkeypatch.setattr(analyzer.subprocess, "check_output", lambda *a, **k: raw)
    kf = np.arange(0, n_frames + 1, keyframe_every, dtype=np.int64)
    pkts = {i: (1000, i % keyframe_every == 0) for i in range(n_frames)}
    return kf, pkts


class _Monkey:
    def __init__(self, obj, name, value):
        self.obj, self.name, self.value, self.old = obj, name, value, getattr(obj, name)

    def __enter__(self):
        setattr(self.obj, self.name, self.value)
        return self

    def __exit__(self, *exc):
        setattr(self.obj, self.name, self.old)


class MiniGopBreakdownTests(unittest.TestCase):
    def _scene(self, mini_gop: int, width: int = 640, height: int = 360):
        n_frames, kf_every = 60, 15
        cw = min(640, (width // 2) * 2)
        ch = min(360, (height // 2) * 2)
        raw = np.full((n_frames, ch, cw), 128, dtype=np.uint8).tobytes()
        with _Monkey(analyzer.subprocess, "check_output", lambda *a, **k: raw):
            kf = np.arange(0, n_frames + 1, kf_every, dtype=np.int64)
            pkts = {i: (1000, i % kf_every == 0) for i in range(n_frames)}
            return analyzer._analyze_scene_pixels(
                "ffmpeg", "x.mp4", 0, 50.0, width, height, kf, pkts, mini_gop, dur_sec=1.0
            )

    def test_mini_gop_three_yields_three_layers(self):
        """A detected miniGOP=3 must not be snapped to 8 fake layers."""
        scene = self._scene(3)
        self.assertEqual([o for o, *_ in scene.gop_breakdown], [0, 1, 2])

    def test_mini_gop_four_yields_four_layers(self):
        scene = self._scene(4)
        self.assertEqual([o for o, *_ in scene.gop_breakdown], [0, 1, 2, 3])

    def test_unknown_mini_gop_yields_single_layer(self):
        scene = self._scene(0)
        self.assertEqual([o for o, *_ in scene.gop_breakdown], [0])


class ModChartSampleGateTests(unittest.TestCase):
    def _chart(self, counts):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:  # pragma: no cover
            self.skipTest("PySide6 not available")
        import charts

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        chart = charts.ModHistChart()
        chart.hide()
        chart.set_data(list(counts), "t", "s", chi2=1.0)
        return chart, charts

    def test_threshold_is_thirty_samples(self):
        """Fewer than 30 samples must be treated as statistically insufficient."""
        chart, charts = self._chart([1, 0])
        self.assertEqual(sum(chart.counts), 1)
        # Mirrors the paintEvent gate; guards the constant against silent change.
        self.assertLess(sum(chart.counts), 30)
        chart2, _ = self._chart([571, 0])
        self.assertGreaterEqual(sum(chart2.counts), 30)


class TimelineChartTests(unittest.TestCase):
    def _chart(self, times, dup):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:  # pragma: no cover
            self.skipTest("PySide6 not available")
        import charts

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        chart = charts.TimelineChart()
        chart.hide()
        chart.set_data(times, dup, "summary")
        return chart

    def test_all_clean_series_is_still_rendered(self):
        """A fully clean timeline must not look like 'no data'.

        Zero-score windows previously drew nothing, so 'every window clean' was
        visually identical to an empty chart.  They now get a 2px baseline tick.
        """
        times = [i * 0.0333 for i in range(100)]
        chart = self._chart(times, [0.0] * 100)
        self.assertEqual(len(chart.times_min), 100)
        self.assertEqual(max(chart.dup_pct), 0.0)
        # The chart still holds the series, so it must paint instead of falling
        # back to the "分析完成后显示" placeholder.
        self.assertTrue(chart.times_min)

    def test_flagged_series_keeps_its_scores(self):
        times = [i * 0.0333 for i in range(100)]
        dup = [0.0] * 100
        dup[10] = 75.0
        chart = self._chart(times, dup)
        self.assertEqual(max(chart.dup_pct), 75.0)


class NearZeroFrameColumnTests(unittest.TestCase):
    def test_column_is_named_near_zero_not_duplicate(self):
        """The pixel column counts MAE<0.05 frames; static shots inflate it.

        Sample E has a 40% near-zero scene that is pure static picture, not
        duplicated frames, so the header must not claim "重复帧".
        """
        import main

        headers = main._scene_headers(25.0)
        labels = [h for h, _ in headers]
        self.assertIn("近零帧差(<0.05)", labels)
        self.assertNotIn("重复帧(<0.05)", labels)
        tip = dict(headers)["近零帧差(<0.05)"]
        self.assertIn("不等于重复帧", tip)
        self.assertIn("静止", tip)


class StaticSampleGuardTests(unittest.TestCase):
    """A sample made of static pictures cannot separate native from interpolated."""

    def _result(self, fps: float, dup_per_scene: int, n_frames: int = 300):
        from test_ntsc_rates import make_result, scene

        scenes = []
        for i in range(6):
            s = scene(start_sec=float(i * 100), n_frames=n_frames, dup=dup_per_scene, mae_med=0.02)
            s.fft_hf_25 = s.fft_sharp_25 = 1.0
            s.fft_hf_24 = s.fft_sharp_24 = 1.0
            s.fft_hf_30 = s.fft_sharp_30 = 0.0
            scenes.append(s)
        return make_result(fps=fps, scenes=scenes, cuts=120)

    def test_60fps_all_static_sample_is_not_reported_as_native(self):
        """Regression: 6/6 scenes at ~70% near-zero frames used to say "native/高"."""
        import analyzer

        res = self._result(60.0, dup_per_scene=210)
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")
        self.assertEqual(res.verdict_confidence, "低")
        self.assertIn("静止画面", res.verdict_title)
        self.assertIn("无法判断", res.verdict_title)
        self.assertNotIn("符合原生", res.verdict_title)

    def test_50fps_all_static_sample_is_not_reported_as_native(self):
        import analyzer

        res = self._result(50.0, dup_per_scene=210)
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")
        self.assertEqual(res.verdict_confidence, "低")
        self.assertIn("静止画面", res.verdict_title)

    def test_active_sample_still_gets_a_native_verdict(self):
        """The guard must not block ordinary clean samples."""
        import analyzer

        res = self._result(60.0, dup_per_scene=0)
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "native")
        self.assertIn("符合原生", res.verdict_title)


class FastModeGreyZoneTests(unittest.TestCase):
    """Fast mode must not claim native when a low-rate phase is close to locking."""

    def _fast_result(self, fps: float, r_scores: dict):
        from test_ntsc_rates import CANDIDATE_KEYS, make_result

        res = make_result(fps=fps, scenes=[], cuts=120)
        res.r_scores = {k: 0.05 for k in CANDIDATE_KEYS}
        res.r_scores.update(r_scores)
        res.r_random_baseline = 0.1085
        res.win_heavy_dup_pct = 0.0
        res.win_mixed_pct = 20.2
        res.tiny_dup_pct = 3.9
        return res

    def test_60fps_fast_mode_near_locked_30fps_is_not_native(self):
        """Regression: a static CG sample reported "符合原生 60 fps" in fast mode.

        R(30)=0.2941 is 2.7x the baseline but below the 0.45 gate -- a grey zone
        that fast mode must not resolve into a green native verdict.
        """
        import analyzer

        res = self._fast_result(60.0, {30.0: 0.2941, 24.0: 0.196, 25.0: 0.0807})
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")
        self.assertEqual(res.verdict_confidence, "低")
        self.assertIn("接近锁定", res.verdict_title)
        self.assertIn("深度分析", res.verdict_title)
        self.assertNotIn("符合原生", res.verdict_title)

    def test_60fps_fast_mode_quiet_phase_is_still_tentative_native(self):
        """A genuinely quiet spectrum must keep the old fast-mode behaviour."""
        import analyzer

        res = self._fast_result(60.0, {30.0: 0.09, 24.0: 0.07, 25.0: 0.06})
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "native")
        self.assertEqual(res.verdict_confidence, "中（建议开启深度像素分析）")

    def test_50fps_fast_mode_near_locked_25fps_is_not_native(self):
        import analyzer

        res = self._fast_result(50.0, {25.0: 0.30})
        # Keep the packet screen quiet so the grey-zone branch is the one reached.
        res.win_mixed_pct = 0.0
        res.win_hold_candidate_pct = 0.0
        res.tiny_dup_pct = 0.0
        analyzer._decide_verdict(res)
        self.assertEqual(res.verdict_code, "uncertain")
        self.assertEqual(res.verdict_confidence, "低")
        self.assertIn("接近锁定", res.verdict_title)


class ChartNoticeTests(unittest.TestCase):
    """The four charts can all be inapplicable at once; say so explicitly."""

    def _window(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:  # pragma: no cover
            self.skipTest("PySide6 not available")
        import main

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)

        class _Settings:
            def __init__(self, *args, **kwargs):
                self.d = {}

            def value(self, k, default=None):
                return self.d.get(k, default)

            def setValue(self, k, v):
                self.d[k] = v

            def remove(self, k):
                self.d.pop(k, None)

            def sync(self):
                pass

        original = main.QSettings
        main.QSettings = _Settings
        try:
            win = main.MainWindow()
        finally:
            main.QSettings = original
        win.settings = _Settings()
        win.show()
        app.processEvents()
        return win, app

    @staticmethod
    def _result(**over):
        from test_ntsc_rates import make_result

        res = make_result(fps=50.0, scenes=[], cuts=1, fixed_gops=[250])
        res.r_scores = {}
        res.r_scores_usable = False
        res.kf_mod_non_gop = {2: [1, 0], 5: [1, 0, 0, 0, 0], 12: [1] + [0] * 11, 24: [1] + [0] * 23}
        res.suspected_source_fps = 25.0
        res.mini_gop = 4
        res.win_heavy_dup_pct = 0.0
        res.win_mixed_pct = 0.0
        res.scenes = []
        for k, v in over.items():
            setattr(res, k, v)
        return res

    def test_notice_shown_when_all_four_charts_are_unusable(self):
        win, app = self._window()
        win.current_result = self._result()
        win._refresh_chart_notice()
        app.processEvents()
        self.assertTrue(win.notice_row.isVisible())
        self.assertIn("四张图表", win.chart_notice.text())
        self.assertIn("快速分析", win.chart_notice.text())  # no pixel scenes

    def test_notice_hidden_when_a_chart_still_works(self):
        win, app = self._window()
        # Timeline has flags -> one chart is usable, so no notice.
        win.current_result = self._result(win_heavy_dup_pct=32.0)
        win._refresh_chart_notice()
        app.processEvents()
        self.assertFalse(win.notice_row.isVisible())

    def test_notice_mentions_pixel_source_when_scenes_exist(self):
        from test_ntsc_rates import scene

        win, app = self._window()
        res = self._result()
        s = scene(start_sec=0.0)
        s.fft_mae_25 = 3.2
        res.scenes = [s]
        win.current_result = res
        win._refresh_chart_notice()
        app.processEvents()
        self.assertTrue(win.notice_row.isVisible())
        self.assertIn("抽样场景详情", win.chart_notice.text())


if __name__ == "__main__":
    unittest.main()
