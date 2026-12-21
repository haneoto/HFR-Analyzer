"""Unit tests for the standalone HTML report renderer."""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import html_report  # noqa: E402


class _Scene:
    start_sec = 1280.0
    hold_kind = "odd"
    dup_lt_005 = 99
    n_frames = 250
    mae_ratio = 925.954
    lap_diff_ratio = 83.729
    lin_res_ratio = 1.0
    sharp_ratio = 0.98

    def fft_at(self, hz):
        return 7.35, 0.12, 0.15


class HtmlReportTests(unittest.TestCase):
    def _result(self):
        return SimpleNamespace(
            path=r"C:\videos\Show.S01E02.1080p.mkv",
            verdict_code="hybrid",
            verdict_title="混合帧率：原生 50 fps 特征段 + 25 fps 重复帧段",
            verdict_confidence="高",
            verdict_explanation='说明 <tag> & "quote"',
            verdict_caveat="提示文字",
            width=1920, height=1080, fps_nom=50.0, is_cfr=True,
            bit_rate_mbps=9.12, duration_sec=2626.5, file_size_mb=2854.6,
            codec="HEVC", profile="Main 10", pix_fmt="yuv420p10le",
            color_info="bt709/bt709/bt709", mini_gop=4,
            total_keyframes=643, total_packets=131326, non_gop_keyframes=643,
            win_active_pct=81.8, win_mixed_pct=7.8, win_heavy_dup_pct=7.7,
            win_other_pct=2.7, suspected_source_fps=25.0,
            scenes=[_Scene()],
        )

    def test_inline_markdown_escapes_html_and_formats(self):
        out = html_report._inline_md("**粗体** `<tag>` & x")
        self.assertIn("<strong>粗体</strong>", out)
        self.assertIn("<code>&lt;tag&gt;</code>", out)
        self.assertIn("&amp; x", out)

    def test_chart_tip_becomes_safe_multiline_plain_text(self):
        tip = html_report._tip_plain("<b>图表说明</b><br>• &lt;10% 且 &amp; 更多<i>注</i>")
        self.assertEqual(tip.splitlines()[0], "图表说明")
        self.assertIn("<10% 且 & 更多注", tip)
        self.assertNotIn("<b>", tip)

    def test_hybrid_html_contains_filename_charts_and_sections(self):
        old_chart = html_report._chart_observations
        old_scene = html_report._scene_observations
        html_report._chart_observations = lambda res: ["- **依据** `code` <b>。**判读**：结果 & 高亮"]
        html_report._scene_observations = lambda res: ["- **抽检汇总** 测试"]
        try:
            doc = html_report.build_html_report(
                self._result(),
                [
                    ("图表一", b"\x89PNG-one", "<b>图表说明</b><br>• &lt;10%"),
                    ("图表二", b"\x89PNG-two"),
                ],
                theme="dark",
                verdict_style=("#29280c", "#aab332", "#d4d84a"),
        app_version="1.0.5",
                generated_at=datetime(2026, 12, 20, 8, 30, tzinfo=timezone(timedelta(hours=8))),
            )
        finally:
            html_report._chart_observations = old_chart
            html_report._scene_observations = old_scene

        self.assertTrue(doc.startswith("<!DOCTYPE html>"))
        self.assertIn('lang="zh-CN"', doc)
        self.assertIn("Show.S01E02.1080p.mkv", doc)
        self.assertNotIn("样本视频", doc)
        self.assertEqual(doc.count("data:image/png;base64,"), 2)
        self.assertIn("混合构成估计", doc)
        self.assertIn("原生高帧特征段", doc)
        self.assertIn("≈81.8%", doc)
        self.assertIn("25 fps 重复帧段", doc)
        self.assertIn("--vbg:#29280c", doc)
        self.assertIn("border-left:3px solid #58a6ff", doc)
        self.assertIn("background:#132338", doc)
        self.assertIn("color:#79c0ff", doc)
        self.assertIn('data-tip="图表说明', doc)
        self.assertIn("• &lt;10%", doc)
        self.assertIn("悬停图片查看说明", doc)
        self.assertIn("<strong>依据</strong>", doc)
        self.assertIn("<code>code</code> &lt;b&gt;", doc)
        self.assertIn('class="judgement"', doc)
        self.assertIn('<span class="judgement-tag">判读</span>', doc)
        self.assertIn('<span class="judgement-text">结果 &amp; 高亮</span>', doc)
        self.assertIn("奇数帧保持", doc)
        self.assertIn("动态片段像素抽检", doc)
        self.assertIn('data-tip="抽样场景在视频中的起始位置', doc)
        self.assertIn('data-tip="偶、奇帧相对前后帧线性平均的残差之比', doc)
        self.assertIn('data-tip="miniGOP：编码器迷你 GOP', doc)
        self.assertIn('data-tip="数据包总量：全片视频流数据包', doc)
        self.assertIn(".fact[data-tip]{cursor:help;", doc)
        self.assertIn(">低差异帧 (&lt;0.05)</th>", doc)
        self.assertIn("th[data-tip]{cursor:help;", doc)
        self.assertNotIn(' title="', doc)
        self.assertIn('id="hfr-tooltip"', doc)
        self.assertIn("font-size:15px;line-height:1.65", doc)
        self.assertIn("getAttribute(\"data-tip\")", doc)
        self.assertIn("&lt;tag&gt; &amp; &quot;quote&quot;", doc)
        self.assertNotIn("<tag>", doc)
        self.assertEqual(doc.count("v1.0.5"), 1)
        self.assertIn("<footer><span>HFR Analyzer v1.0.5</span></footer>", doc)
        self.assertNotIn('class="version"', doc)
        self.assertNotIn("本地离线生成", doc)
        self.assertNotIn("四张图表已内嵌", doc)
        self.assertNotIn("现场渲染并内嵌", doc)

    def test_scene_chart_sits_above_table_in_scene_section_with_judgement(self):
        old_chart = html_report._chart_observations
        old_scene = html_report._scene_observations
        html_report._chart_observations = lambda res: ["- 图表判读"]
        html_report._scene_observations = lambda res: ["- 抽检汇总 测试"]
        try:
            doc = html_report.build_html_report(
                self._result(),
                [
                    ("图表一", b"\x89PNG-one"),
                    ("图表二", b"\x89PNG-two"),
                    ("图表三", b"\x89PNG-three"),
                    ("图表四", b"\x89PNG-four"),
                ],
                theme="dark",
                app_version="test",
                scene_chart=("抽样场景像素证据", b"\x89PNG-scene", "<b>柱义</b>"),
            )
        finally:
            html_report._chart_observations = old_chart
            html_report._scene_observations = old_scene

        self.assertEqual(doc.count("data:image/png;base64,"), 5)
        grid_start = doc.index('<div class="charts-grid">')
        grid_end = doc.index("</section>", grid_start)
        grid = doc[grid_start:grid_end]
        self.assertEqual(grid.count("<figure>"), 4)
        self.assertNotIn("抽样场景像素证据", grid)

        scene_start = doc.index("<h2>动态片段像素抽检</h2>")
        scene_end = doc.index("</section>", scene_start)
        scene_html = doc[scene_start:scene_end]
        self.assertNotIn("charts-grid", scene_html)
        self.assertIn("<h3>抽样场景像素证据</h3>", scene_html)
        self.assertNotIn("抽样场景像素证据判读", scene_html)
        self.assertNotIn("抽样场景像素证据图判读", scene_html)
        self.assertIn(
            '<figcaption><span><span class="fig-no">图 5</span>抽样场景像素证据</span>',
            scene_html,
        )
        self.assertEqual(scene_html.count("<figure>"), 1)
        self.assertIn('data-tip="柱义"', scene_html)
        fig_at = scene_html.index("<figure>")
        table_at = scene_html.index('<div class="table-wrap">')
        self.assertLess(fig_at, table_at)
        self.assertLess(scene_html.index("本例"), table_at)
        self.assertLess(table_at, scene_html.index("抽检汇总 测试"))
        self.assertGreater(scene_html.index("本例"), fig_at)
        self.assertIn('<span class="judgement-tag">判读</span>', scene_html[fig_at:])
        self.assertIn(".scene-evidence figure{margin-top:4px;box-shadow:none;}", doc)


if __name__ == "__main__":
    unittest.main()
