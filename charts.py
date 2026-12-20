"""Lightweight anti-aliased QPainter chart widgets for HFR analysis."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QToolTip, QWidget


THEME_PALETTES = {
    "dark": {
        "bg_card": QColor("#161b22"),
        "border": QColor("#30363d"),
        "text_pri": QColor("#e6edf3"),
        "text_mut": QColor("#8b949e"),
        "grid": QColor("#21262d"),
        "zero_bar": QColor("#30363d"),
        "accent_blue": QColor("#58a6ff"),
        "accent_green": QColor("#3fb950"),
        "accent_orange": QColor("#f0883e"),
        "accent_red": QColor("#f85149"),
        "accent_yellow": QColor("#d29922"),
        "accent_purple": QColor("#bc8cff"),
        "fft_fill_rgb": (88, 166, 255),
    },
    "light": {
        "bg_card": QColor("#ffffff"),
        "border": QColor("#d0d7de"),
        "text_pri": QColor("#1f2328"),
        "text_mut": QColor("#57606a"),
        "grid": QColor("#eaeef2"),
        "zero_bar": QColor("#d0d7de"),
        "accent_blue": QColor("#0969da"),
        "accent_green": QColor("#1a7f37"),
        "accent_orange": QColor("#bc4c00"),
        "accent_red": QColor("#cf222e"),
        "accent_yellow": QColor("#9a6700"),
        "accent_purple": QColor("#8250df"),
        "fft_fill_rgb": (9, 105, 218),
    },
}

_current_theme = "dark"


def set_chart_theme(theme: str) -> None:
    global _current_theme
    _current_theme = theme if theme in THEME_PALETTES else "dark"


def get_palette() -> dict:
    return THEME_PALETTES[_current_theme]


def _draw_card_frame(
    p: QPainter,
    rect: QRectF,
    title: str,
    subtitle: str = "",
    show_help: bool = False,
) -> tuple[QRectF, QRectF]:
    pal = get_palette()
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setPen(QPen(pal["border"], 1))
    p.setBrush(pal["bg_card"])
    p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)

    title_font = QFont("Microsoft YaHei UI", 10, QFont.DemiBold)
    p.setFont(title_font)
    p.setPen(pal["text_pri"])
    title_rect = QRectF(rect.left() + 14, rect.top() + 10, rect.width() - 28, 22)
    p.drawText(title_rect, Qt.AlignLeft | Qt.AlignVCenter, title)

    fm = QFontMetricsF(title_font)
    text_w = fm.horizontalAdvance(title)
    hit_w = text_w + 8.0
    if show_help:
        cx = rect.left() + 14 + text_w + 13
        cy = rect.top() + 21
        r = 7.0
        p.setPen(QPen(pal["text_mut"], 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(cx, cy), r, r)
        q_font = QFont("Microsoft YaHei UI", 7, QFont.Bold)
        p.setFont(q_font)
        p.drawText(QRectF(cx - r, cy - r, r * 2, r * 2), Qt.AlignCenter, "?")
        hit_w = text_w + 26.0

    hit_rect = QRectF(rect.left() + 10, rect.top() + 6, min(rect.width() - 20, hit_w), 28)

    if subtitle:
        sub_font = QFont("Microsoft YaHei UI", 8)
        p.setFont(sub_font)
        p.setPen(pal["text_mut"])
        # Keep the subtitle in the space the title (and its ? icon) leaves free.
        sub_left = rect.left() + 14 + hit_w + 12
        sub_rect = QRectF(sub_left, rect.top() + 10, max(0.0, rect.right() - 14 - sub_left), 22)
        if sub_rect.width() > 4:
            shown = QFontMetricsF(sub_font).elidedText(subtitle, Qt.ElideRight, sub_rect.width())
            p.drawText(sub_rect, Qt.AlignRight | Qt.AlignVCenter, shown)

    plot = QRectF(rect.left() + 42, rect.top() + 40, max(10.0, rect.width() - 58), max(10.0, rect.height() - 68))
    return plot, hit_rect


class _BaseChart(QWidget):
    """Base chart widget with title hover tooltip support."""

    title_tip: str = ""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(185)
        self._title_hit_rect = QRectF()
        self.hide_help_icon = False

    def event(self, event) -> bool:
        if event.type() == QEvent.ToolTip and self.title_tip:
            pos = event.pos()
            if self._title_hit_rect.contains(QPointF(pos)):
                QToolTip.showText(event.globalPos(), self.title_tip, self, self._title_hit_rect.toRect())
                return True
            QToolTip.hideText()
            event.ignore()
            return True
        return super().event(event)


class ModHistChart(_BaseChart):
    """Bar chart of keyframe modulo distribution."""

    title_tip = (
        "黄虚线 = 随机均匀期望；χ² 越高，分布越偏离随机。<br>"
        "• <b>集中在少数槽位</b> → 存在低帧率源或低帧率时间线痕迹。<br>"
        "• <b>接近均匀</b> → 当前模数下无周期锁定，不能单凭此图判原生。"
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.counts: list[int] = []
        self.title = "关键帧周期分布"
        self.subtitle = ""
        self.chi2 = 0.0

    def set_data(self, counts: list[int], title: str, subtitle: str = "", chi2: float = 0.0) -> None:
        self.counts = list(counts)
        self.title = title
        self.subtitle = subtitle
        self.chi2 = chi2
        self.title_tip = self._tooltip_for_mod(len(self.counts)) if self.counts else type(self).title_tip
        self.update()

    @staticmethod
    def _tooltip_for_mod(m: int) -> str:
        current = {
            12: "当前 <b>mod 12</b> 对应 <b>25 fps → 60 fps</b>（60/25=2.4）：看 12 个槽位是否集中在 5 个槽位。",
            5: "当前 <b>mod 5</b> 对应 <b>24 fps → 60 fps</b>（60/24=2.5）：看 5 个槽位是否集中在少数槽位。",
            2: "当前 <b>mod 2</b> 对应 <b>25 fps → 50 fps / 30 fps → 60 fps</b>：看是否集中在单一奇偶位。",
        }.get(m, f"当前 <b>mod {m}</b> 为额外对照视图。")
        return (
            ModHistChart.title_tip
            + "<br><br>"
            + current
            + "<br>对应关系：25 fps → 60 fps 看 mod 12；24 fps → 60 fps 看 mod 5；25 fps → 50 fps / 30 fps → 60 fps 看 mod 2。"
        )

    def paintEvent(self, event) -> None:
        pal = get_palette()
        p = QPainter(self)
        plot, self._title_hit_rect = _draw_card_frame(
            p, QRectF(self.rect()), self.title, self.subtitle, show_help=not self.hide_help_icon
        )
        if not self.counts:
            p.setPen(pal["text_mut"])
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(plot, Qt.AlignCenter, "分析完成后显示")
            return

        n = len(self.counts)
        total = sum(self.counts)
        exp = total / max(1, n)
        max_v = max(max(self.counts), exp * 1.4, 1.0) * 1.12

        # Horizontal grid
        p.setFont(QFont("Consolas", 8))
        for i in range(4):
            y = plot.bottom() - plot.height() * (i / 3.0)
            p.setPen(QPen(pal["grid"], 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(pal["text_mut"])
            val = max_v * (i / 3.0)
            p.drawText(QRectF(4, y - 8, 34, 16), Qt.AlignRight | Qt.AlignVCenter, f"{int(round(val))}")

        # Bars
        slot_w = plot.width() / n
        bar_w = max(4.0, slot_w * 0.62)
        hi_color = pal["accent_orange"] if self.chi2 > 120 else pal["accent_green"]
        for i, v in enumerate(self.counts):
            x = plot.left() + i * slot_w + (slot_w - bar_w) / 2.0
            h = (v / max_v) * plot.height()
            y = plot.bottom() - h
            color = hi_color if v > exp * 1.4 else (pal["zero_bar"] if v == 0 else pal["accent_blue"])
            if self.chi2 <= 120:
                color = pal["accent_green"]
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            if h > 0:
                p.drawRoundedRect(QRectF(x, y, bar_w, h), 3, 3)

            # Value label above bar if space allows
            if slot_w >= 24 or v > 0:
                p.setPen(pal["text_pri"] if v > 0 else pal["text_mut"])
                p.drawText(QRectF(plot.left() + i * slot_w, max(plot.top() - 14, y - 16), slot_w, 14), Qt.AlignCenter, str(v))
            # X label
            p.setPen(pal["text_mut"])
            p.drawText(QRectF(plot.left() + i * slot_w, plot.bottom() + 4, slot_w, 16), Qt.AlignCenter, str(i))

        # Expected uniform line
        exp_y = plot.bottom() - (exp / max_v) * plot.height()
        dash_pen = QPen(pal["accent_yellow"], 1.2, Qt.DashLine)
        p.setPen(dash_pen)
        p.drawLine(QPointF(plot.left(), exp_y), QPointF(plot.right(), exp_y))


class RScoresChart(_BaseChart):
    """Horizontal bar chart of circular phase concentration R(fps)."""

    title_tip = (
        "切点时间锁定在候选帧率网格上的程度：<b>0 = 随机，1 = 完全锁定</b>；黄线为随机基线。<br>"
        "• <b>低帧率候选（24 / 25 / 30 fps）明显高于基线（标红 ≥0.45）</b> → 该低帧率网格或补帧线索。<br>"
        "• <b>都贴近基线</b> → 未发现低帧率周期锁定。<br>"
        "<i>注：同容器帧率项接近 1 属正常，如 50 fps 视频的 R(50)。</i>"
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.items: list[tuple[str, float]] = []
        self.baseline = 0.04

    def set_data(self, r_scores: dict[float, float], baseline: float) -> None:
        keys = [23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 60.0]
        self.items = [(f"{k:g} fps", float(r_scores.get(k, 0.0))) for k in keys if k in r_scores]
        self.baseline = baseline
        self.update()

    def paintEvent(self, event) -> None:
        pal = get_palette()
        p = QPainter(self)
        rect = QRectF(self.rect())
        _, self._title_hit_rect = _draw_card_frame(
            p, rect, "源帧率相位集中度 R", f"随机基线 ≈ {self.baseline:.3f}", show_help=not self.hide_help_icon
        )
        plot = QRectF(80, 40, max(10.0, rect.width() - 140), max(10.0, rect.height() - 52))
        if not self.items:
            p.setPen(pal["text_mut"])
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(plot, Qt.AlignCenter, "分析完成后显示")
            return

        # Vertical grid
        p.setFont(QFont("Consolas", 8))
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = plot.left() + plot.width() * t
            p.setPen(QPen(pal["grid"], 1))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

        row_h = plot.height() / len(self.items)
        bar_h = min(15.0, max(8.0, row_h * 0.58))
        for i, (label, val) in enumerate(self.items):
            cy = plot.top() + i * row_h + row_h / 2.0
            p.setPen(pal["text_mut"])
            p.drawText(QRectF(8, cy - 9, 66, 18), Qt.AlignRight | Qt.AlignVCenter, label)

            w = max(0.0, min(1.0, val)) * plot.width()
            is_sub = label.startswith(("23.", "24", "25", "29.", "30"))
            col = pal["accent_red"] if (is_sub and val >= 0.45) else (pal["accent_yellow"] if (is_sub and val >= 0.20) else pal["accent_blue"])
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            if w > 0:
                p.drawRoundedRect(QRectF(plot.left(), cy - bar_h / 2.0, w, bar_h), 3, 3)

            p.setPen(pal["text_pri"] if val >= 0.2 else pal["text_mut"])
            p.drawText(QRectF(plot.right() + 6, cy - 9, 48, 18), Qt.AlignLeft | Qt.AlignVCenter, f"{val:.4f}")

        # Baseline marker
        bx = plot.left() + min(1.0, self.baseline) * plot.width()
        p.setPen(QPen(pal["accent_yellow"], 1.2, Qt.DashLine))
        p.drawLine(QPointF(bx, plot.top()), QPointF(bx, plot.bottom()))


class SpectrumChart(_BaseChart):
    """Packet-size FFT spectrum with miniGOP harmonic markers and source-rate highlight."""

    title_tip = (
        "横轴为频率（Hz）；峰值表示帧大小的周期性波动。<br>"
        "• <b>紫点线</b>：编码器 miniGOP 的谐波，正常，<b>不算补帧</b>（如 50 fps / miniGOP=8 → 6.25 / 12.5 / 25 Hz）。<br>"
        "• <b>橙虚线</b>：当前怀疑的源频率；在非 GOP 频率处出现独立尖峰，支持该周期来源。"
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.freqs: list[float] = []
        self.amps: list[float] = []
        self.fps_nom = 60.0
        self.mini_gop = 0
        self.snr = 0.0
        self.target_hz = 0.0

    def set_data(
        self,
        freqs: list[float],
        amps: list[float],
        fps_nom: float,
        mini_gop: int,
        snr: float,
        target_hz: float = 0.0,
    ) -> None:
        self.freqs = list(freqs)
        self.amps = list(amps)
        self.fps_nom = fps_nom
        self.mini_gop = mini_gop
        self.snr = snr
        self.target_hz = target_hz
        self.update()

    def paintEvent(self, event) -> None:
        pal = get_palette()
        p = QPainter(self)
        if self.target_hz > 0:
            sub = f"{self.target_hz:g} Hz SNR = {self.snr:.2f}x"
        else:
            sub = "未锁定低帧率源"
        if self.mini_gop:
            sub += f"  |  miniGOP={self.mini_gop}"
        plot, self._title_hit_rect = _draw_card_frame(
            p, QRectF(self.rect()), "数据包大小 FFT 频谱", sub, show_help=not self.hide_help_icon
        )
        if not self.freqs or len(self.freqs) < 2:
            p.setPen(pal["text_mut"])
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(plot, Qt.AlignCenter, "分析完成后显示")
            return

        max_f = max(self.freqs[-1], self.fps_nom / 2.0, 1.0)
        p.setFont(QFont("Consolas", 8))

        # Horizontal grid
        for i in range(4):
            y = plot.bottom() - plot.height() * (i / 3.0)
            p.setPen(QPen(pal["grid"], 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))

        # X ticks
        step = 5.0
        f = 0.0
        while f <= max_f + 0.01:
            x = plot.left() + (f / max_f) * plot.width()
            p.setPen(QPen(pal["grid"], 1))
            p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            p.setPen(pal["text_mut"])
            p.drawText(QRectF(x - 18, plot.bottom() + 4, 36, 16), Qt.AlignCenter, f"{f:g}")
            f += step

        # GOP harmonic dashed guides
        if self.mini_gop >= 2:
            h_f = self.fps_nom / self.mini_gop
            k = 1
            while h_f * k <= max_f + 0.01:
                x = plot.left() + (h_f * k / max_f) * plot.width()
                p.setPen(QPen(pal["accent_purple"], 1.0, Qt.DotLine))
                p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
                k += 1

        # Suspected source-rate marker (25 Hz for 25->60, 24 Hz for 24->60, ...)
        target_x = None
        if 0.0 < self.target_hz <= max_f + 0.05:
            target_x = plot.left() + min(1.0, self.target_hz / max_f) * plot.width()
            p.setPen(QPen(pal["accent_orange"], 1.4, Qt.DashLine))
            p.drawLine(QPointF(target_x, plot.top()), QPointF(target_x, plot.bottom()))

        # Spectrum curve (skip DC bin 0 for cleaner scale)
        path = QPainterPath()
        fill = QPainterPath()
        start_idx = 1 if len(self.freqs) > 2 else 0
        max_non_dc = max(self.amps[start_idx:], default=1.0) or 1.0
        for idx in range(start_idx, len(self.freqs)):
            x = plot.left() + (self.freqs[idx] / max_f) * plot.width()
            y = plot.bottom() - (self.amps[idx] / max_non_dc) * plot.height() * 0.94
            if idx == start_idx:
                path.moveTo(x, y)
                fill.moveTo(x, plot.bottom())
                fill.lineTo(x, y)
            else:
                path.lineTo(x, y)
                fill.lineTo(x, y)
        fill.lineTo(plot.left() + (self.freqs[-1] / max_f) * plot.width(), plot.bottom())
        fill.closeSubpath()

        fr, fg, fb = pal["fft_fill_rgb"]
        grad = QLinearGradient(0, plot.top(), 0, plot.bottom())
        grad.setColorAt(0.0, QColor(fr, fg, fb, 90))
        grad.setColorAt(1.0, QColor(fr, fg, fb, 8))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawPath(fill)

        p.setPen(QPen(pal["accent_blue"], 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

        # Label the highlighted frequency inside the plot so it cannot collide
        # with the card subtitle; draw it after the curve so it stays readable.
        if target_x is not None:
            lx = min(max(target_x - 26, plot.left() + 2), plot.right() - 54)
            label_rect = QRectF(lx, plot.top() + 4, 52, 15)
            p.setPen(Qt.NoPen)
            p.setBrush(pal["bg_card"])
            p.drawRoundedRect(label_rect, 3, 3)
            p.setPen(pal["accent_orange"])
            p.setFont(QFont("Consolas", 8))
            p.drawText(label_rect, Qt.AlignCenter, f"{self.target_hz:g}Hz")


class TimelineChart(_BaseChart):
    """Whole-episode 2s window two-sided tiny-packet asymmetry timeline."""

    title_tip = (
        "每 2 秒窗口分别统计<b>偶数帧与奇数帧</b>中极小包的占比，检测<b>任一侧</b>是否出现单侧极小包高度集中（重复画面可能由廉价拷贝帧承载，奇偶相位可随片段翻转）。<br>"
        "• <b>绿色（&lt;10%）</b>：未见单侧极小包聚集（包大小只是筛查信号，不等同于原生判定）。<br>"
        "• <b>黄色（10%–70%）</b>：单侧混合过渡。<br>"
        "• <b>红色（≥70%）</b>：一侧 ≥70% 而另一侧 &lt;10%，重度单侧聚集，提示 25 fps → 50 fps 重复帧；深度分析模式由解码像素实测确认。<br>"
        "• 两侧同时大量极小包多为静止/黑场，归入“其他”，不计作重复。<br>"
        "<i>注：24→60、25→60 等非简单保持节奏不能只看此图，应结合对应 mod、R 与 FFT。</i>"
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.times_min: list[float] = []
        self.dup_pct: list[float] = []
        self.summary = ""
        self.thresh_bytes = 350

    def set_data(self, times_min: list[float], dup_pct: list[float], summary: str = "", thresh_bytes: int = 350) -> None:
        self.times_min = list(times_min)
        self.dup_pct = list(dup_pct)
        self.summary = summary
        self.thresh_bytes = thresh_bytes
        self.update()

    def paintEvent(self, event) -> None:
        pal = get_palette()
        p = QPainter(self)
        plot, self._title_hit_rect = _draw_card_frame(
            p, QRectF(self.rect()), f"单侧极小包聚集（双侧<{self.thresh_bytes}B）", self.summary,
            show_help=not self.hide_help_icon,
        )
        if not self.times_min:
            p.setPen(pal["text_mut"])
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(plot, Qt.AlignCenter, "分析完成后显示")
            return

        p.setFont(QFont("Consolas", 8))
        for pct in (0, 25, 50, 75, 100):
            y = plot.bottom() - plot.height() * (pct / 100.0)
            p.setPen(QPen(pal["grid"], 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(pal["text_mut"])
            p.drawText(QRectF(2, y - 8, 36, 16), Qt.AlignRight | Qt.AlignVCenter, f"{pct}%")

        max_t = max(self.times_min[-1], 1.0)
        n_ticks = 6
        for i in range(n_ticks + 1):
            t = max_t * (i / n_ticks)
            x = plot.left() + (t / max_t) * plot.width()
            p.setPen(pal["text_mut"])
            p.drawText(QRectF(x - 20, plot.bottom() + 4, 40, 16), Qt.AlignCenter, f"{t:.0f}m")

        # Draw vertical thin bars colored by dup level
        n = len(self.times_min)
        bw = max(1.0, plot.width() / max(1, n))
        for t, d in zip(self.times_min, self.dup_pct):
            x = plot.left() + (t / max_t) * plot.width()
            h = max(1.0 if d > 0 else 0.0, (d / 100.0) * plot.height())
            col = pal["accent_red"] if d >= 70 else (pal["accent_yellow"] if d >= 10 else pal["accent_green"])
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            if h > 0:
                p.drawRect(QRectF(x, plot.bottom() - h, bw, h))

        # 70% threshold line
        y70 = plot.bottom() - 0.70 * plot.height()
        p.setPen(QPen(pal["accent_red"], 1.0, Qt.DashLine))
        p.drawLine(QPointF(plot.left(), y70), QPointF(plot.right(), y70))
