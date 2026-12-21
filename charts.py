"""Lightweight anti-aliased QPainter chart widgets for HFR analysis."""

from __future__ import annotations

import bisect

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
                # QToolTip elides long plain text; wrapping it in a fixed-width
                # rich-text block makes it wrap instead of getting cut off.
                QToolTip.showText(
                    event.globalPos(), self._wrapped_tip(), self, self._title_hit_rect.toRect()
                )
                return True
            QToolTip.hideText()
            event.ignore()
            return True
        return super().event(event)

    def _wrapped_tip(self) -> str:
        tip = self.title_tip or ""
        if tip.lstrip().startswith("<div"):
            return tip
        return f'<div style="max-width:560px; white-space:normal;">{tip}</div>'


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
            12: "当前 <b>mod 12</b> 对应 <b>25 fps → 60.000 fps</b>（60/25=2.4）：看 12 个槽位是否集中在 5 个槽位。59.94 输出不适用这个整数帧网格。",
            5: "当前 <b>mod 5</b> 对应 <b>24 fps → 60 fps</b> 或 <b>23.976 fps → 59.94 fps</b>（均为 2.5×）：看 5 个槽位是否集中在少数槽位。",
            2: "当前 <b>mod 2</b> 对应 <b>25 fps → 50 fps / 30 fps → 60 fps / 29.97 fps → 59.94 fps</b>：看是否集中在单一奇偶位。",
        }.get(m, f"当前 <b>mod {m}</b> 为额外对照视图。")
        return (
            ModHistChart.title_tip
            + "<br><br>"
            + current
            + "<br>对应关系：25→60.000 看 mod 12；24→60 与 23.976→59.94 看 mod 5；25→50、30→60 与 29.97→59.94 看 mod 2。"
            + "<br><i>非固定 GOP 切点不足 30 个时，χ² 与槽位分布没有统计效力，不能据此判原生或补帧。</i>"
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
        # Fewer than 30 samples cannot support a chi-square verdict: paint the
        # bars neutral instead of green ("looks fine") or orange ("locked").
        insufficient = total < 30

        # Horizontal grid
        p.setFont(QFont("Consolas", 8))
        for i in range(4):
            y = plot.bottom() - plot.height() * (i / 3.0)
            p.setPen(QPen(pal["grid"], 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(pal["text_mut"])
            val = max_v * (i / 3.0)
            # With tiny counts (e.g. a single cut point) integer rounding prints
            # "1 / 1 / 1 / 0", which looks broken; keep one decimal instead.
            label = f"{val:.1f}" if total < 10 else f"{int(round(val))}"
            p.drawText(QRectF(4, y - 8, 34, 16), Qt.AlignRight | Qt.AlignVCenter, label)

        # Bars
        slot_w = plot.width() / n
        bar_w = max(4.0, slot_w * 0.62)
        hi_color = pal["accent_orange"] if self.chi2 > 120 else pal["accent_green"]
        for i, v in enumerate(self.counts):
            x = plot.left() + i * slot_w + (slot_w - bar_w) / 2.0
            h = (v / max_v) * plot.height()
            y = plot.bottom() - h
            color = hi_color if v > exp * 1.4 else (pal["zero_bar"] if v == 0 else pal["accent_blue"])
            if insufficient:
                color = pal["accent_blue"] if v > 0 else pal["zero_bar"]
            elif self.chi2 <= 120:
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
        "• <b>低帧率候选（23.976 / 24 / 25 / 29.97 / 30 fps）明显高于基线（标红 ≥0.45）</b> → 该低帧率网格或补帧线索。<br>"
        "• <b>都贴近基线</b> → 未发现低帧率周期锁定。<br>"
        "<i>注：同容器帧率项接近 1 属正常（如 50 fps 的 R(50)、59.94 fps 的 R(59.94)）；"
        "R 只用非固定 GOP 切点计算，固定 GOP 周期不参与，切点不足 30 个时整图不适用。</i>"
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.items: list[tuple[str, float]] = []
        # 0.0 means "not analysed yet"; a real baseline is always > 0.
        self.baseline = 0.0
        self.valid = True
        self.note = ""

    def set_data(
        self,
        r_scores: dict[float, float],
        baseline: float,
        valid: bool = True,
        note: str = "",
    ) -> None:
        keys = [23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0]
        self.items = [(f"{k:g} fps", float(r_scores.get(k, 0.0))) for k in keys if k in r_scores]
        self.baseline = baseline
        self.valid = valid
        self.note = note
        self.update()

    def paintEvent(self, event) -> None:
        pal = get_palette()
        p = QPainter(self)
        rect = QRectF(self.rect())
        # The baseline is 1/sqrt(N) of the cut points, so it only exists once a
        # real analysis produced cut points; showing a placeholder would read as
        # a measurement.
        sub = f"随机基线 ≈ {self.baseline:.3f}" if self.baseline > 0 else ""
        _, self._title_hit_rect = _draw_card_frame(
            p, rect, "源帧率相位集中度 R", sub, show_help=not self.hide_help_icon
        )
        plot = QRectF(80, 40, max(10.0, rect.width() - 140), max(10.0, rect.height() - 52))
        if not self.items:
            p.setPen(pal["text_mut"])
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(plot, Qt.AlignCenter, self.note or "分析完成后显示")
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
        "• <b>橙虚线</b>：当前怀疑的源频率；在非 GOP 频率处出现独立尖峰，支持该周期来源。<br>"
        "• <b>橙紫交替</b>的虚线表示橙线与紫线重合（如 50 fps 下 miniGOP=2/4/8/16 的谐波都落在 25 Hz）："
        "该峰只是编码器周期，<b>不构成独立的源帧率证据</b>。<br>"
        "• <b>灰色点线（奈奎斯特）</b>：目标频率正好落在采样率的 Nyquist bin（如 50 fps 的 25 Hz）。"
        "该 bin 聚合全部奇偶交替分量、不隔离窄带，<b>此处的高 SNR 不代表测到窄峰</b>，只是标记待验证频率；"
        "此时右上角不再显示 SNR，改为标注“SNR 不计入证据”。"
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.freqs: list[float] = []
        self.amps: list[float] = []
        self.fps_nom = 60.0
        self.mini_gop = 0
        self.snr = 0.0
        self.target_hz = 0.0
        self.nyquist_aggregate = False

    def set_data(
        self,
        freqs: list[float],
        amps: list[float],
        fps_nom: float,
        mini_gop: int,
        snr: float,
        target_hz: float = 0.0,
        nyquist_aggregate: bool = False,
    ) -> None:
        self.freqs = list(freqs)
        self.amps = list(amps)
        self.fps_nom = fps_nom
        self.mini_gop = mini_gop
        self.snr = snr
        self.target_hz = target_hz
        self.nyquist_aggregate = nyquist_aggregate
        self.update()

    def _amp_at(self, hz: float) -> float:
        """Interpolate the plotted spectrum at hz so guides can stop at the curve."""
        if not self.freqs:
            return 0.0
        if hz <= self.freqs[0]:
            return self.amps[0]
        if hz >= self.freqs[-1]:
            return self.amps[-1]
        i = bisect.bisect_left(self.freqs, hz)
        x0, x1 = self.freqs[i - 1], self.freqs[i]
        if x1 <= x0:
            return self.amps[i - 1]
        t = (hz - x0) / (x1 - x0)
        return self.amps[i - 1] + (self.amps[i] - self.amps[i - 1]) * t

    def paintEvent(self, event) -> None:
        pal = get_palette()
        p = QPainter(self)
        analysed = bool(self.freqs)
        if self.target_hz > 0 and self._is_nyquist_target() and self.nyquist_aggregate:
            # A Nyquist-bin reading is not a measured peak, so present it as a
            # caveat rather than an SNR score the user might trust.
            sub = f"{self.target_hz:g} Hz 为奈奎斯特 bin（非窄峰，SNR 不计入证据）"
        elif self.target_hz > 0 and self._is_nyquist_target():
            sub = f"{self.target_hz:g} Hz SNR = {self.snr:.2f}x（奈奎斯特 bin，邻频有窄峰肩部）"
        elif self.target_hz > 0:
            sub = f"{self.target_hz:g} Hz SNR = {self.snr:.2f}x"
        elif analysed:
            # Real result, but no low-rate source was diagnosed.
            sub = "未锁定低帧率源"
        else:
            # Nothing analysed yet: "未锁定" would read as a verdict.
            sub = ""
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

        p.setPen(QPen(pal["accent_blue"], 2.0))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

        # Guides are drawn over the fill but stop at the curve so the peak itself
        # stays unobstructed; they are also semi-transparent to keep the curve
        # dominant where the two overlap.
        def curve_y(hz: float) -> float:
            amp = self._amp_at(hz)
            return plot.bottom() - (amp / max_non_dc) * plot.height() * 0.94

        # Where the two guides coincide (common: 50 fps with miniGOP=2/4/8/16
        # puts a harmonic exactly on 25 Hz) neither line can be drawn over the
        # other: a dashed line over a dashed line just hides one of them.  The
        # coincidence is drawn as ONE line that alternates orange and purple
        # dashes, so both meanings stay visible in a single stroke.
        target_x = None
        if 0.0 < self.target_hz <= max_f + 0.05:
            target_x = plot.left() + min(1.0, self.target_hz / max_f) * plot.width()

        coincides = self._on_gop_harmonic()
        if self.mini_gop >= 2:
            h_f = self.fps_nom / self.mini_gop
            k = 1
            while h_f * k <= max_f + 0.01:
                hz = h_f * k
                # The coinciding bin is painted by the alternating stroke below.
                if coincides and abs(hz - self.target_hz) < 0.02:
                    k += 1
                    continue
                x = plot.left() + (hz / max_f) * plot.width()
                pen = QPen(pal["accent_purple"], 1.0, Qt.DotLine)
                pen.setColor(QColor(pal["accent_purple"].red(), pal["accent_purple"].green(),
                                    pal["accent_purple"].blue(), 130))
                p.setPen(pen)
                p.drawLine(QPointF(x, plot.top()), QPointF(x, curve_y(hz)))
                k += 1

        if target_x is not None:
            y_end = curve_y(self.target_hz)
            if coincides:
                self._draw_alternating_guide(p, pal, target_x, plot.top(), y_end)
            elif self._is_nyquist_target():
                # Nyquist bin aggregates all odd/even alternation; marking it with
                # the same dashed style as a measured peak would be misleading.
                pen = QPen(pal["text_mut"], 1.2, Qt.DotLine)
                pen.setColor(QColor(pal["text_mut"].red(), pal["text_mut"].green(),
                                    pal["text_mut"].blue(), 190))
                p.setPen(pen)
                p.drawLine(QPointF(target_x, plot.top()), QPointF(target_x, y_end))
            else:
                pen = QPen(pal["accent_orange"], 1.4, Qt.DashLine)
                pen.setColor(QColor(pal["accent_orange"].red(), pal["accent_orange"].green(),
                                    pal["accent_orange"].blue(), 200))
                p.setPen(pen)
                p.drawLine(QPointF(target_x, plot.top()), QPointF(target_x, y_end))

        # Label the highlighted frequency inside the plot so it cannot collide
        # with the card subtitle; draw it after the curve so it stays readable.
        if target_x is not None:
            text = f"{self.target_hz:g}Hz"
            # A coinciding harmonic is drawn as the alternating orange/purple
            # guide, so it keeps the orange label even when it also happens to be
            # the Nyquist bin (50 fps + miniGOP=2).  Only a *plain* Nyquist marker
            # switches to the muted colour.
            nyquist_only = self._is_nyquist_target() and not coincides
            if coincides:
                text += "（GOP谐波）"
            elif self._is_nyquist_target():
                text += "（奈奎斯特）"
            p.setFont(QFont("Consolas", 8))
            label_w = max(52.0, QFontMetricsF(QFont("Microsoft YaHei UI", 8)).horizontalAdvance(text) + 12.0)
            lx = min(max(target_x - label_w / 2.0, plot.left() + 2), plot.right() - label_w - 2)
            label_rect = QRectF(lx, plot.top() + 4, label_w, 15)
            p.setPen(Qt.NoPen)
            p.setBrush(pal["bg_card"])
            p.drawRoundedRect(label_rect, 3, 3)
            # The label must match its line: orange means "suspected source rate",
            # grey means "Nyquist bin, reading not usable as evidence".
            p.setPen(pal["text_mut"] if nyquist_only else pal["accent_orange"])
            p.drawText(label_rect, Qt.AlignCenter, text)

    def _is_nyquist_target(self) -> bool:
        """True when the highlighted frequency is this clip's Nyquist bin."""
        return self.fps_nom > 0 and abs(self.target_hz - self.fps_nom / 2.0) <= 0.05

    def _on_gop_harmonic(self) -> bool:
        """True when the highlighted frequency sits on a miniGOP harmonic."""
        if self.mini_gop < 2 or self.fps_nom <= 0 or self.target_hz <= 0:
            return False
        step = self.fps_nom / float(self.mini_gop)
        tol = min(0.6, step * 0.5)
        k = round(self.target_hz / step)
        return k >= 1 and abs(self.target_hz - k * step) <= tol

    @staticmethod
    def _draw_alternating_guide(p: QPainter, pal: dict, x: float, y0: float, y1: float,
                                dash: float = 5.0, gap: float = 3.0) -> None:
        """Draw one vertical guide whose dashes alternate orange / purple.

        Used where the suspected source frequency lands exactly on a miniGOP
        harmonic: the stroke then means "both", instead of stacking two dashed
        lines that hide each other.
        """
        orange = QColor(pal["accent_orange"])
        orange.setAlpha(230)
        purple = QColor(pal["accent_purple"])
        purple.setAlpha(230)
        y = y0
        idx = 0
        while y < y1:
            y_next = min(y + dash, y1)
            pen = QPen(orange if idx % 2 == 0 else purple, 1.4)
            p.setPen(pen)
            p.drawLine(QPointF(x, y), QPointF(x, y_next))
            y = y_next + gap
            idx += 1


class TimelineChart(_BaseChart):
    """Whole-episode 2s window two-sided tiny-packet asymmetry timeline."""

    title_tip = (
        "每 2 秒窗口分别统计<b>偶数帧与奇数帧</b>中极小包的占比，检测<b>任一侧</b>是否出现单侧极小包高度集中（重复画面可能由廉价拷贝帧承载，奇偶相位可随片段翻转）。<br>"
        "• <b>绿色（&lt;10%）</b>：未见单侧极小包聚集（包大小只是筛查信号，不等同于原生判定）。<br>"
        "• <b>黄色（10%–70%）</b>：单侧混合过渡。<br>"
        "• <b>红色（≥70%）</b>：一侧 ≥70% 而另一侧 &lt;10%，重度单侧聚集，提示 25 fps → 50 fps 重复帧；深度分析模式由解码像素实测确认。<br>"
        "• 两侧同时大量极小包多为静止/黑场，归入“其他”，不计作重复。<br>"
        "<i>注：24→60、25→60 等非简单保持节奏，以及 23.976→59.94 的 5 帧 2:3 下拉，不能只看此图，"
        "应结合对应 mod、R 与逐段像素保持模式。</i>"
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
        # A clean window scores 0, which used to draw nothing at all and made
        # "every window clean" indistinguishable from "no data".  Give zero
        # windows a 1px baseline tick in the clean colour instead.
        clean_baseline = 2.0
        for t, d in zip(self.times_min, self.dup_pct):
            x = plot.left() + (t / max_t) * plot.width()
            col = pal["accent_red"] if d >= 70 else (pal["accent_yellow"] if d >= 10 else pal["accent_green"])
            h = max(clean_baseline, (d / 100.0) * plot.height()) if d > 0 else clean_baseline
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRect(QRectF(x, plot.bottom() - h, bw, h))

        # When nothing was flagged, say so explicitly instead of leaving the
        # plot area looking empty/broken.
        if not any(d > 0 for d in self.dup_pct):
            p.setPen(pal["text_mut"])
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(
                QRectF(plot.left(), plot.top(), plot.width(), plot.height() * 0.5),
                Qt.AlignCenter,
                f"全片 {n} 个 2 秒窗口均无单侧极小包聚集",
            )

        # 70% threshold line
        y70 = plot.bottom() - 0.70 * plot.height()
        p.setPen(QPen(pal["accent_red"], 1.0, Qt.DashLine))
        p.drawLine(QPointF(plot.left(), y70), QPointF(plot.right(), y70))


class SceneEvidenceChart(_BaseChart):
    """Per-scene pixel cadence evidence: source rate vs its nearest rival.

    This is the chart the verdict actually leans on for smooth interpolation.
    Each sampled scene gets two bars -- the SNR at the diagnosed source rate and
    at the neighbouring probe -- plus the 3.5x threshold.  A bar pair that looks
    equally tall is exactly the "looks like a peak but is not selective" case the
    verdict rejects, which no single-column table can show.
    """

    title_tip = (
        "每个抽样场景两根柱：<b>源帧率探针</b>（如 25 Hz）与<b>相邻探针</b>（如 24 Hz）的 SNR。<br>"
        "• <b>虚线</b>为 3.5x 参考阈值；只有源探针越过阈值<b>且明显高于相邻探针</b>（默认 1.8×）才算命中。<br>"
        "• <b>两根柱一样高</b> → 该谱峰不具选择性，多半是普通运动或编码器周期，判定会排除它。<br>"
        "• <b>颜色</b>：<b>红 = 命中</b>（同时越过阈值与选择性检验），<b>蓝 = 未命中</b>"
        "（可能低于阈值，也可能过阈值但不具选择性），灰 = 相邻探针。<br>"
        "• 命中段数就是结论里“N 段锁定 X Hz”的来源。"
    )

    def tooltip_text(self) -> str:
        """Title tooltip, extended with the veto reason when one applies."""
        base = type(self).title_tip
        if self.veto_note:
            return base + f"<br><br><b>本例全部排除</b>：{self.veto_note}。"
        return base

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.labels: list[str] = []
        self.src_vals: list[float] = []
        self.rival_vals: list[float] = []
        self.hits: list[bool] = []
        self.src_hz = 25.0
        self.rival_hz = 24.0
        self.threshold = 3.5
        self.veto_note = ""
        # Two bars per scene need more vertical room than a single-series chart.
        self.setMinimumHeight(240)

    def set_data(
        self,
        labels: list[str],
        src_vals: list[float],
        rival_vals: list[float],
        hits: list[bool],
        src_hz: float = 25.0,
        rival_hz: float = 24.0,
        threshold: float = 3.5,
    ) -> None:
        self.labels = list(labels)
        self.src_vals = list(src_vals)
        self.rival_vals = list(rival_vals)
        self.hits = list(hits)
        self.src_hz = src_hz
        self.rival_hz = rival_hz
        self.threshold = threshold
        self.title_tip = self.tooltip_text()
        self.update()

    def paintEvent(self, event) -> None:
        pal = get_palette()
        p = QPainter(self)
        n_hit = sum(1 for h in self.hits if h)
        if self.labels and self.veto_note:
            sub = "全部排除：源探针落在 GOP 谐波上（详见图表说明）"
        elif self.labels:
            sub = f"{self.src_hz:g} Hz 命中 {n_hit}/{len(self.labels)} 段"
        else:
            sub = ""
        plot, self._title_hit_rect = _draw_card_frame(
            p, QRectF(self.rect()), "抽样场景像素证据", sub, show_help=not self.hide_help_icon
        )
        if not self.labels:
            p.setPen(pal["text_mut"])
            p.setFont(QFont("Microsoft YaHei UI", 9))
            p.drawText(plot, Qt.AlignCenter, "分析完成后显示")
            return

        # The legend gets its own row above the plot: inside the plot it
        # collided with the "6↑" clipped-value label once the chart was laid
        # out at the report's full width.
        plot.setTop(plot.top() + 14.0)

        # Linear scale, because the whole point is judging 3.98 against 3.40 --
        # any compressive scale blurs exactly the comparison that matters.  A
        # rare 80x spike is clipped at the top and labelled with its real value.
        raw_peak = max(max(self.src_vals, default=0.0), max(self.rival_vals, default=0.0), self.threshold)
        vals = sorted(v for v in list(self.src_vals) + list(self.rival_vals) if v > 0)
        # Fit the bulk of the data; a lone outlier should not own the axis.
        bulk = vals[-2] if len(vals) >= 3 else (vals[-1] if vals else 0.0)
        max_v = max(bulk, self.threshold * 1.35) * 1.12
        def _scaled(v: float) -> float:
            return max(v, 0.0)
        p.setFont(QFont("Consolas", 8))
        for i in range(4):
            y = plot.bottom() - plot.height() * (i / 3.0)
            p.setPen(QPen(pal["grid"], 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(pal["text_mut"])
            tick = max_v * (i / 3.0)
            p.drawText(QRectF(2, y - 8, 36, 16), Qt.AlignRight | Qt.AlignVCenter,
                       f"{tick:.0f}")

        n = len(self.labels)
        slot_w = plot.width() / n
        pair_w = min(slot_w * 0.62, 46.0)
        bar_w = max(3.0, pair_w / 2.0 - 1.0)

        # Threshold line first so bars stay on top of it.
        ty = plot.bottom() - (_scaled(self.threshold) / max_v) * plot.height()
        p.setPen(QPen(pal["accent_yellow"], 1.2, Qt.DashLine))
        p.drawLine(QPointF(plot.left(), ty), QPointF(plot.right(), ty))

        for i, label in enumerate(self.labels):
            cx = plot.left() + i * slot_w + slot_w / 2.0
            for j, (val, color) in enumerate((
                (self.src_vals[i], pal["accent_red"] if self.hits[i] else pal["accent_blue"]),
                (self.rival_vals[i], pal["text_mut"]),
            )):
                # Clamp to the plot so an outlier cannot draw outside the card.
                h = min((_scaled(val) / max_v) * plot.height(), plot.height())
                x = cx - pair_w / 2.0 + j * (bar_w + 2.0)
                if h > 0:
                    p.setPen(Qt.NoPen)
                    p.setBrush(color)
                    p.drawRoundedRect(QRectF(x, plot.bottom() - h, bar_w, h), 2, 2)
                if val > max_v:
                    # Print the real value so clipping is obvious, not misleading.
                    p.setPen(pal["text_pri"])
                    p.drawText(QRectF(x - 14, plot.top() + 1, bar_w + 28, 13),
                               Qt.AlignCenter, f"{val:.0f}↑")

            # A source bar above the threshold that still failed the selectivity
            # test is the most misread case; mark it so "blue" is not taken as
            # "below threshold".
            if (not self.hits[i]) and self.src_vals[i] >= self.threshold:
                p.setPen(QPen(pal["accent_orange"], 1.0, Qt.DotLine))
                p.setBrush(Qt.NoBrush)
                top_y = plot.bottom() - min(
                    (_scaled(self.src_vals[i]) / max_v) * plot.height(), plot.height()
                )
                p.drawLine(QPointF(cx - pair_w / 2.0 - 1, top_y - 2),
                           QPointF(cx - pair_w / 2.0 + bar_w + 1, top_y - 2))
            p.setPen(pal["text_pri"] if self.hits[i] else pal["text_mut"])
            p.drawText(QRectF(cx - slot_w / 2.0, plot.bottom() + 4, slot_w, 16),
                       Qt.AlignCenter, label)

        # Legend in its own row so it cannot collide with the card subtitle,
        # the clipped-value label or the bars.
        p.setFont(QFont("Microsoft YaHei UI", 7))
        lx = plot.left() + 4
        ly = plot.top() - 18
        # The source bar switches colour with the hit test, so the legend must
        # spell out both states -- otherwise "red" reads as "above threshold"
        # when it actually means "passed both the threshold and the selectivity
        # test".
        for text, color in ((f"{self.src_hz:g} Hz 命中", pal["accent_red"]),
                            (f"{self.src_hz:g} Hz 未命中", pal["accent_blue"]),
                            (f"{self.rival_hz:g} Hz", pal["text_mut"])):
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            p.drawRect(QRectF(lx, ly + 3, 7, 7))
            p.setPen(pal["text_mut"])
            p.drawText(QRectF(lx + 11, ly - 2, 92, 16), Qt.AlignLeft | Qt.AlignVCenter, text)
            lx += 100
