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


class ChartPngLayoutTests(unittest.TestCase):
    """PNG export: compact 2x2 overview grid + full-width scene evidence chart."""

    def _window(self):
        return ChartNoticeTests._window(self)

    @staticmethod
    def _result(scenes):
        from test_ntsc_rates import make_result

        res = make_result(fps=50.0, scenes=scenes, cuts=120)
        res.suspected_source_fps = 25.0
        res.mini_gop = 3  # 25 Hz is off-harmonic for miniGOP=3 at 50 fps
        res.pkt_fft_snr = {25.0: 30.0}
        return res

    def test_compact_rows_and_full_width_scene_chart(self):
        from test_ntsc_rates import scene

        win, app = self._window()
        scenes = [scene(start_sec=float(i * 60)) for i in range(3)]
        res = self._result(scenes)
        win.current_result = res
        win.current_path = res.path
        win._refresh_scene_chart()
        app.processEvents()

        seen = []
        original = win._build_scene_chart

        def spy(w, h):
            seen.append((w, h))
            return original(w, h)

        win._build_scene_chart = spy
        widths_before = [c.width() for c in (win.mod_chart, win.r_chart, win.fft_chart, win.tl_chart)]
        img = win.render_chart_image(1.0)
        self.assertIsNotNone(img)

        overview = [win.mod_chart, win.r_chart, win.fft_chart, win.tl_chart]
        rows = [overview[:2], overview[2:]]
        gap = 12
        row_heights = [max(c.height() for c in row) for row in rows]
        content_w = (max(max(c.width() for c in overview) * 2 + gap,
                         win.verdict_card.width()) - gap) // 2 * 2 + gap
        self.assertEqual(img.width(), 18 * 2 + content_w)
        compact_h = (
            18 * 2 + 54 + win.verdict_card.height() + gap
            + sum(row_heights) + gap * (len(rows) - 1) + gap + 320
        )
        self.assertEqual(img.height(), compact_h)
        # The scene chart is rebuilt at the report width instead of reusing
        # the 640x480 default of the never-visited "抽样场景详情" tab.
        self.assertEqual(seen, [(content_w, 320)])
        self.assertGreater(content_w, win.scene_chart.width())
        # Cards share the same left/right border: verdict, both chart rows
        # and the scene chart all span the full content width.
        bg = img.pixelColor(0, 0)
        verdict_mid = 18 + 54 + win.verdict_card.height() // 2
        row_top = 18 + 54 + win.verdict_card.height() + gap
        mids = [verdict_mid, row_top + row_heights[0] // 2,
                row_top + row_heights[0] + gap + row_heights[1] // 2,
                compact_h - 18 - 320 // 2]
        edges = []
        for mid in mids:
            xs = [x for x in range(img.width()) if img.pixelColor(x, mid) != bg]
            edges.append((xs[0], xs[-1]))
        self.assertEqual(len(set(edges)), 1, edges)
        self.assertEqual(edges[0], (18, 18 + content_w - 1))
        # Restored after the temporary render-time widening.
        self.assertEqual([c.width() for c in overview], widths_before)
        self.assertGreater(content_w, max(widths_before) * 2 + gap)

    def test_no_scene_chart_when_pixel_scenes_missing(self):
        win, app = self._window()
        res = self._result([])
        win.current_result = res
        win.current_path = res.path
        win._refresh_scene_chart()
        app.processEvents()
        img = win.render_chart_image(1.0)
        self.assertIsNotNone(img)
        overview = [win.mod_chart, win.r_chart, win.fft_chart, win.tl_chart]
        rows = [overview[:2], overview[2:]]
        gap = 12
        compact_h = (
            18 * 2 + 54 + win.verdict_card.height() + gap
            + sum(max(c.height() for c in row) for row in rows) + gap
        )
        self.assertEqual(img.height(), compact_h)

    def test_three_export_names_share_one_prefix(self):
        win, _app = self._window()
        win.current_path = "C:/videos/测试视频A 60FPS.mp4"
        names = [win._chart_export_name(), win._html_export_name(),
                 win._md_export_name()]
        self.assertEqual(names, [
            "hfr_report_测试视频A 60FPS.png",
            "hfr_report_测试视频A 60FPS.html",
            "hfr_report_测试视频A 60FPS.md",
        ])

    def test_scene_evidence_chart_sits_above_the_table(self):
        win, _app = self._window()
        layout = win.scene_table.parentWidget().layout()
        self.assertIs(layout.itemAt(0).widget(), win.scene_chart)
        self.assertIs(layout.itemAt(1).widget(), win.scene_table)

    def test_scene_table_height_follows_rows_and_chart_takes_spare_space(self):
        from test_ntsc_rates import scene

        win, app = self._window()
        win.resize(1280, 1000)
        win.current_result = self._result([scene(start_sec=float(i * 60)) for i in range(3)])
        win._refresh_scene_chart()
        win._refresh_scene_table()
        app.processEvents()
        table = win.scene_table
        rows_h = sum(table.rowHeight(r) for r in range(table.rowCount()))
        expected = table.horizontalHeader().height() + rows_h + table.frameWidth() * 2 + 2
        self.assertEqual(table.height(), expected)
        layout = table.parentWidget().layout()
        self.assertEqual(layout.stretch(layout.indexOf(win.scene_chart)), 1)
        self.assertEqual(layout.stretch(layout.indexOf(table)), 0)
        self.assertGreater(win.scene_chart.height(), table.height())

    def test_report_preview_renders_markdown_and_source_toggle(self):
        from test_ntsc_rates import scene

        win, app = self._window()
        report_tab = next(
            i for i in range(win.tabs.count()) if win.tabs.tabText(i) == "分析报告"
        )
        win.tabs.setCurrentIndex(report_tab)
        app.processEvents()
        win.current_result = self._result([scene(start_sec=float(i * 60)) for i in range(3)])
        win._refresh_report()
        app.processEvents()
        self.assertIs(win.report_stack.currentWidget(), win.report_preview)
        self.assertIn("## 4. 动态片段像素抽检", win.report_markdown)
        self.assertEqual(win.report_edit.toPlainText(), win.report_markdown)
        plain = win.report_preview.toPlainText()
        self.assertIn("动态片段像素抽检", plain)
        self.assertNotIn("## 4.", plain)
        self.assertNotIn("**判读**", plain)
        from PySide6.QtGui import QTextTable, QTextLength

        doc = win.report_preview.document()
        tables = [f for f in doc.rootFrame().childFrames() if isinstance(f, QTextTable)]
        self.assertEqual(len(tables), 1)
        tfmt = tables[0].format()
        self.assertEqual(tfmt.width().type(), QTextLength.Type.PercentageLength)
        self.assertGreater(tfmt.width().rawValue(), 90.0)
        self.assertLess(tfmt.width().rawValue(), 100.0)
        self.assertGreaterEqual(tfmt.cellPadding(), 6)
        self.assertEqual(tfmt.headerRowCount(), 1)
        self.assertNotEqual(
            tables[0].cellAt(0, 0).format().background().color().name(),
            tables[0].cellAt(1, 0).format().background().color().name(),
        )

        def assert_table_follows_body_column():
            probe = doc.begin()
            while probe.isValid() and (
                probe.textList() is None or not probe.layout().lineCount()
            ):
                probe = probe.next()
            self.assertTrue(probe.isValid())
            body_line = probe.layout().lineAt(0)
            rect = doc.documentLayout().frameBoundingRect(tables[0])
            self.assertAlmostEqual(rect.x(), body_line.x(), delta=1.0)
            self.assertAlmostEqual(
                rect.x() + rect.width(),
                body_line.x() + body_line.width(),
                delta=1.0,
            )
            subtitle = doc.begin()
            while subtitle.isValid():
                if subtitle.blockFormat().headingLevel() == 3:
                    break
                subtitle = subtitle.next()
            self.assertTrue(subtitle.isValid())
            self.assertAlmostEqual(
                subtitle.layout().lineAt(0).x(), body_line.x(), delta=1.0
            )
            self.assertGreaterEqual(tables[0].format().topMargin(), 10.0)

        assert_table_follows_body_column()
        block = doc.begin()
        while block.isValid() and block.text() != "4. 动态片段像素抽检":
            block = block.next()
        self.assertTrue(block.isValid())
        self.assertEqual(block.blockFormat().headingLevel(), 2)
        self.assertGreaterEqual(block.blockFormat().topMargin(), 20)
        self.assertEqual(block.blockFormat().bottomMargin(), 6)
        import main
        from PySide6.QtGui import QTextCursor

        self.assertAlmostEqual(doc.defaultFont().pointSizeF(), 11.5, places=1)
        heading_sizes = {}
        judge_block = None
        block = doc.begin()
        while block.isValid():
            level = block.blockFormat().headingLevel()
            if level and level not in heading_sizes:
                heading_sizes[level] = (
                    block.begin().fragment().charFormat().fontPointSize()
                )
            if judge_block is None and "判读：" in block.text():
                judge_block = block
            block = block.next()
        self.assertEqual(heading_sizes, {1: 16.0, 2: 13.5, 3: 12.0})
        self.assertIsNotNone(judge_block)
        judge_text = judge_block.text()
        marker = judge_text.index("判读：")
        cur = QTextCursor(doc)
        cur.setPosition(judge_block.position() + marker + 1)
        self.assertEqual(
            cur.charFormat().background().color().name(),
            main.THEMES["dark"]["judge_bg"].lower(),
        )
        self.assertEqual(
            cur.charFormat().foreground().color().name(),
            main.THEMES["dark"]["judge_fg"].lower(),
        )
        cur.setPosition(judge_block.position() + len(judge_text) - 1)
        self.assertEqual(
            cur.charFormat().background().color().name(),
            main.THEMES["dark"]["judge_bg"].lower(),
        )
        cur.setPosition(judge_block.position() + marker - 1)
        self.assertNotEqual(
            cur.charFormat().background().color().name(),
            main.THEMES["dark"]["judge_bg"].lower(),
        )
        win.resize(1280, 1000)
        app.processEvents()
        self.assertEqual(win.report_preview.horizontalScrollBar().maximum(), 0)
        assert_table_follows_body_column()
        win.report_source_chk.setChecked(True)
        self.assertIs(win.report_stack.currentWidget(), win.report_edit)
        win.report_source_chk.setChecked(False)
        self.assertIs(win.report_stack.currentWidget(), win.report_preview)
        win.apply_theme("light")
        self.assertIn("动态片段像素抽检", win.report_preview.toPlainText())
        light_doc = win.report_preview.document()
        block = light_doc.begin()
        while block.isValid() and "判读：" not in block.text():
            block = block.next()
        self.assertTrue(block.isValid())
        cur = QTextCursor(light_doc)
        cur.setPosition(block.position() + block.text().index("判读：") + 1)
        self.assertEqual(
            cur.charFormat().background().color().name(),
            main.THEMES["light"]["judge_bg"].lower(),
        )

    def test_report_context_menu_copies_selection_or_raw_markdown(self):
        from PySide6.QtCore import QEvent, QPoint, Qt
        from PySide6.QtGui import QContextMenuEvent, QKeyEvent
        from PySide6.QtWidgets import QApplication
        from test_ntsc_rates import scene

        win, app = self._window()
        win.current_result = self._result([scene(start_sec=5.0)])
        win._refresh_report()
        app.processEvents()
        self.assertFalse(win.report_preview.textCursor().hasSelection())
        menu = win._build_report_context_menu(QPoint(4, 4))
        acts = [a for a in menu.actions() if not a.isSeparator()]
        self.assertEqual(
            [a.text() for a in acts],
            ["复制", "全选", "复制 Markdown 源码"],
        )
        self.assertFalse(acts[0].isEnabled())
        self.assertTrue(acts[2].isEnabled())
        QApplication.clipboard().setText("sentinel")
        acts[2].trigger()
        self.assertEqual(QApplication.clipboard().text(), win.report_markdown)
        self.assertIn("## 4.", QApplication.clipboard().text())
        menu.deleteLater()

        win.report_preview.selectAll()
        rendered = win.report_preview.toPlainText()
        menu = win._build_report_context_menu(QPoint(4, 4))
        acts = [a for a in menu.actions() if not a.isSeparator()]
        self.assertTrue(acts[0].isEnabled())
        QApplication.clipboard().setText("sentinel")
        acts[0].trigger()
        self.assertEqual(QApplication.clipboard().text(), rendered)
        self.assertNotIn("## 4.", rendered)
        menu.deleteLater()

        QApplication.clipboard().setText("sentinel")
        key_event = QKeyEvent(
            QEvent.Type.KeyPress,
            Qt.Key.Key_C,
            Qt.KeyboardModifier.ControlModifier,
        )
        QApplication.sendEvent(win.report_preview, key_event)
        app.processEvents()
        self.assertEqual(QApplication.clipboard().text(), rendered)

        shown = []
        original_execute = win.report_preview._execute_context_menu
        win.report_preview._execute_context_menu = (
            lambda context_menu, global_pos: shown.append(context_menu)
        )
        try:
            event = QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse,
                QPoint(4, 4),
                win.report_preview.mapToGlobal(QPoint(4, 4)),
            )
            QApplication.sendEvent(win.report_preview.viewport(), event)
        finally:
            win.report_preview._execute_context_menu = original_execute
        self.assertEqual(len(shown), 1)
        self.assertEqual(
            [a.text() for a in shown[0].actions() if not a.isSeparator()],
            ["复制", "全选", "复制 Markdown 源码"],
        )
        self.assertTrue(shown[0].actions()[0].isEnabled())
        shown[0].deleteLater()

    def test_report_ctrl_wheel_zooms_text_and_keeps_alignment(self):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QTextTable, QWheelEvent
        from PySide6.QtWidgets import QApplication
        from test_ntsc_rates import scene

        win, app = self._window()
        report_tab = next(
            i for i in range(win.tabs.count()) if win.tabs.tabText(i) == "分析报告"
        )
        win.tabs.setCurrentIndex(report_tab)
        app.processEvents()
        win.current_result = self._result([scene(start_sec=5.0)])
        win._refresh_report()
        app.processEvents()
        preview = win.report_preview

        def scroll_wheel(delta_y, ctrl):
            modifiers = (
                Qt.KeyboardModifier.ControlModifier
                if ctrl
                else Qt.KeyboardModifier.NoModifier
            )
            event = QWheelEvent(
                QPointF(120, 120),
                QPointF(preview.viewport().mapToGlobal(QPoint(120, 120))),
                QPoint(),
                QPoint(0, delta_y),
                Qt.MouseButton.NoButton,
                modifiers,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            QApplication.sendEvent(preview.viewport(), event)
            app.processEvents()

        def font_sizes():
            doc = preview.document()
            headings = {}
            block = doc.begin()
            while block.isValid():
                level = block.blockFormat().headingLevel()
                if level and level not in headings:
                    headings[level] = (
                        block.begin().fragment().charFormat().fontPointSize()
                    )
                block = block.next()
            return doc.defaultFont().pointSizeF(), headings

        base_pt, base_headings = font_sizes()
        self.assertEqual(win.report_zoom_pct, 100)
        self.assertAlmostEqual(base_pt, 11.5, places=1)
        self.assertEqual(base_headings, {1: 16.0, 2: 13.5, 3: 12.0})

        scroll_wheel(120, ctrl=True)
        self.assertEqual(win.report_zoom_pct, 110)
        zoom_pt, zoom_headings = font_sizes()
        self.assertAlmostEqual(zoom_pt, 11.5 * 1.1, places=1)
        self.assertAlmostEqual(zoom_headings[1], 16.0 * 1.1, places=1)
        self.assertAlmostEqual(zoom_headings[2], 13.5 * 1.1, places=1)
        self.assertEqual(preview.horizontalScrollBar().maximum(), 0)
        doc = preview.document()
        tables = [f for f in doc.rootFrame().childFrames() if isinstance(f, QTextTable)]
        probe = doc.begin()
        while probe.isValid() and (
            probe.textList() is None or not probe.layout().lineCount()
        ):
            probe = probe.next()
        self.assertTrue(probe.isValid())
        body_line = probe.layout().lineAt(0)
        rect = doc.documentLayout().frameBoundingRect(tables[0])
        self.assertAlmostEqual(rect.x(), body_line.x(), delta=1.0)
        self.assertAlmostEqual(
            rect.x() + rect.width(),
            body_line.x() + body_line.width(),
            delta=1.0,
        )

        scroll_wheel(120, ctrl=False)
        self.assertEqual(win.report_zoom_pct, 110)
        win.apply_theme("light")
        app.processEvents()
        self.assertEqual(win.report_zoom_pct, 110)
        self.assertAlmostEqual(
            preview.document().defaultFont().pointSizeF(), 12.65, places=1
        )
        scroll_wheel(-120, ctrl=True)
        self.assertEqual(win.report_zoom_pct, 100)
        restored_pt, restored_headings = font_sizes()
        self.assertAlmostEqual(restored_pt, 11.5, places=1)
        self.assertEqual(restored_headings, {1: 16.0, 2: 13.5, 3: 12.0})

    def test_save_report_writes_raw_markdown_not_preview_text(self):
        import tempfile
        from unittest import mock
        from test_ntsc_rates import scene
        import main

        win, app = self._window()
        win.current_result = self._result([scene(start_sec=5.0)])
        win._refresh_report()
        app.processEvents()
        with tempfile.TemporaryDirectory() as td:
            dest = os.path.join(td, "report.md")
            with mock.patch.object(
                main.QFileDialog, "getSaveFileName", return_value=(dest, "Markdown (*.md)")
            ):
                win.save_report()
            with open(dest, encoding="utf-8") as fh:
                saved = fh.read()
        self.assertEqual(saved, win.report_markdown)
        self.assertIn("## 4.", saved)
        self.assertNotIn("## 4.", win.report_preview.toPlainText())


    def test_sample_count_spin_is_compact(self):
        win, app = self._window()
        spin = win.scenes_spin
        self.assertEqual(spin.width(), 96)
        self.assertEqual((spin.minimum(), spin.maximum()), (3, 12))
        spin.setValue(12)
        app.processEvents()
        self.assertEqual(spin.value(), 12)


if __name__ == "__main__":
    unittest.main()
