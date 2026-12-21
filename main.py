"""PySide6 GUI application for drag-and-drop HFR video forensics."""

from __future__ import annotations

import os
import sys
import traceback
import ctypes
import math

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPoint, QPointF, QRectF, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QTextCharFormat,
    QTextCursor,
    QTextFormat,
    QTextLength,
    QTextTable,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

import analyzer
from analyzer import AnalysisResult, analyze_video, format_markdown_report, format_ratio
from charts import ModHistChart, RScoresChart, SceneEvidenceChart, SpectrumChart, TimelineChart, set_chart_theme
from html_report import THEMES, build_html_report

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".ts", ".m2ts", ".avi", ".webm", ".flv", ".wmv"}
APP_VERSION = "1.0.5"
ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "hfr_analyzer.ico")
EXPORT_PREFIX = "hfr_report_"
ASSET_DIR = os.path.dirname(ICON_PATH).replace("\\", "/")


class _KeepForegroundDelegate(QStyledItemDelegate):
    """Keep per-cell warning colors visible on selected table rows."""

    def initStyleOption(self, option, index) -> None:
        super().initStyleOption(option, index)
        if option.state & QStyle.StateFlag.State_Selected:
            fg = index.data(Qt.ItemDataRole.ForegroundRole)
            if isinstance(fg, QBrush):
                option.palette.setBrush(QPalette.ColorRole.HighlightedText, fg)
            elif isinstance(fg, QColor):
                option.palette.setBrush(QPalette.ColorRole.HighlightedText, fg)


def _best_mod_view(res: AnalysisResult) -> int:
    """Pick the keyframe-period view matching the diagnosed source cadence."""
    fps = res.fps_nom
    if 47.0 <= fps <= 53.0:
        return 2  # 25->50 / 30->60 parity, or 25fps duplicates
    if fps >= 57.0:
        src = res.suspected_source_fps or 0.0
        if abs(src - 24.0) < 0.05:
            return 5  # 24->60 / 23.976->59.94: 2.5x
        if abs(src - 30.0) < 0.05:
            return 2  # 30->60 / 29.97->59.94: 2x
        if abs(fps - 59.94) < 0.02:
            return 5  # NTSC 60 family: default to the 23.976->59.94 2.5x grid
        # 25->60 uses 60/25 = 2.4 -> 12-frame cycle; also the default when
        # the result is native/uncertain and no source cadence was diagnosed.
        return 12
    return 12


def _as_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _meta_tooltip(text: str) -> str:
    """Larger rich-text tooltip for the metadata strip labels only."""
    return '<div style="font-size:15px;">' + text.replace("\n", "<br>") + "</div>"


def _theme_toggle_icon(theme: str) -> QIcon:
    """Draw a crisp moon (dark theme) or sun (light theme) toggle icon."""
    color = QColor("#e6edf3" if theme == "dark" else "#1f2328")
    icon = QIcon()
    for size in (24, 32, 40, 48, 64, 96, 128):
        pm = QPixmap(size, size)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing, True)
        s = size / 64.0
        if theme == "dark":
            outer = QPainterPath()
            outer.addEllipse(QRectF(9 * s, 13 * s, 40 * s, 40 * s))
            cut = QPainterPath()
            cut.addEllipse(QRectF(21 * s, 5 * s, 36 * s, 36 * s))
            p.fillPath(outer.subtracted(cut), color)
        else:
            p.setPen(Qt.NoPen)
            p.setBrush(color)
            p.drawEllipse(QRectF(21 * s, 21 * s, 22 * s, 22 * s))
            p.setPen(QPen(color, 5 * s, Qt.SolidLine, Qt.RoundCap))
            for k in range(8):
                a = k * math.pi / 4
                p.drawLine(
                    QPointF(32 * s + 17 * s * math.cos(a), 32 * s + 17 * s * math.sin(a)),
                    QPointF(32 * s + 25 * s * math.cos(a), 32 * s + 25 * s * math.sin(a)),
                )
        p.end()
        icon.addPixmap(pm)
    return icon


def _pin_toggle_icon(theme: str, pinned: bool) -> QIcon:
    """Draw a 'pin to top' symbol: up arrow below a horizontal top bar."""
    if pinned:
        color = QColor("#58a6ff" if theme == "dark" else "#0969da")
    else:
        color = QColor("#8b949e" if theme == "dark" else "#57606a")
    icon = QIcon()
    for size in (24, 32, 40, 48, 64, 96, 128):
        pm = QPixmap(size, size)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing, True)
        s = size / 64.0
        p.scale(s, s)
        pen = QPen(color, 7.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        # Top stop bar, long vertical shaft, and symmetric up-arrow head.
        p.drawLine(QPointF(13.0, 11.0), QPointF(51.0, 11.0))
        p.drawLine(QPointF(32.0, 54.0), QPointF(32.0, 23.0))
        p.drawPolyline([QPointF(16.0, 38.0), QPointF(32.0, 22.0), QPointF(48.0, 38.0)])
        p.end()
        icon.addPixmap(pm)
    return icon


def _scene_headers(hz: float) -> list[tuple[str, str]]:
    """Column labels and hover tips for the sampled-scene table at source rate hz."""
    h = f"{hz:g}"
    return [
        ("时间点", "抽样场景在视频中的起始位置（mm:ss），每段约 5 秒。"),
        ("近零帧差(<0.05)", "相邻两帧灰度平均差 MAE &lt; 0.05 的帧数，<b>不等于重复帧</b>。<br>"
         "• <b>0 或极少</b>：连续运动。<br>"
         "• <b>偏高（标红）</b>：可能是重复帧，也可能只是<b>静止/低运动画面</b>——"
         "静止画面会连续出现几十帧近零差，此时需看奇偶比与保持判定是否为“交替”模式。"),
        ("包偶/奇比", "偶数帧与奇数帧数据包中位大小之比。<br>受 B 帧金字塔（miniGOP）影响正常也会在 2–6x，<b>单独偏高不等于补帧</b>。"),
        ("MAE 偶/奇比", "<b>核心指标：</b>偶/奇帧间运动量（平均绝对差）之比。<br>• <b>接近 1.00（0.85–1.15）</b>：运动均匀对称，符合原生高帧率。<br>• <b>显著偏离（标橙）</b>：可能含重复帧或闪光转场。"),
        ("Lap diff 比", "偶/奇帧间高频（拉普拉斯）变化量之比。<br>用于剔除平滑光影变化，<b>接近 1.00</b> 表示高频细节帧间节奏对称。"),
        ("Lin-res 比", "偶/奇帧相对于前后帧线性平均的残差比。<br>• <b>在 1.0 附近波动</b>：无线性插值偏向。<br>• <b>系统性偏离</b>：某奇偶帧更接近前后帧混合/插值。"),
        (f"MAE {h}Hz", f"帧间运动量序列在 {h} Hz 的 FFT 频谱信噪比。<br>• <b>&lt; 2.5x</b>：无明显 {h} Hz 运动节奏。<br>• <b>≥ 2.5x（标橙）</b>：存在重复帧、补帧节奏或频闪转场。"),
        ("锐度偶/奇比", "偶/奇帧空间锐度（Laplacian 方差）中位数之比。<br>受编码器 miniGOP QP 分配影响，偶/奇差 2%–8% 属常见编码现象，需结合下方 miniGOP 分层判断。"),
        (f"锐度 {h}Hz", f"空间锐度序列在 {h} Hz 的 FFT 频谱信噪比。<br><b>注意：</b>编码器 miniGOP=4/8/16 自身会造成很高峰值（可达 10–40x），<b>不能单独据此判为补帧</b>。"),
        (f"HF {h}Hz", f"高频能量（mean|Laplacian|）在 {h} Hz 的 FFT 信噪比。<br>同样受 miniGOP QP 周期影响，须与 <b>MAE 偶/奇比</b>、<b>MAE {h}Hz</b> 交叉判断。"),
    ]


DARK_QSS = """
QMainWindow {
    background-color: #0d1117;
}
QWidget {
    color: #e6edf3;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QWidget#centralWidget, QWidget#tabPage, QScrollArea, QWidget#scrollContent {
    background-color: #0d1117;
    border: none;
}
QLabel, QCheckBox {
    background-color: transparent;
}
QLabel#chartNotice {
    background-color: #1f1a0a;
    border: 1px solid #9e6a03;
    border-radius: 8px;
    padding: 8px 12px;
    color: #d29922;
    font-size: 12px;
}
QPushButton#noticeJumpBtn {
    background-color: #21262d;
    border: 1px solid #9e6a03;
    border-radius: 6px;
    padding: 5px 10px;
    color: #d29922;
    font-size: 12px;
}
QPushButton#noticeJumpBtn:hover {
    background-color: #30363d;
}
QCheckBox {
    spacing: 7px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    background-color: #0d1117;
    border: 1px solid #6e7681;
    border-radius: 4px;
}
QCheckBox::indicator:hover {
    border-color: #58a6ff;
}
QCheckBox::indicator:checked {
    background-color: #238636;
    border-color: #3fb950;
    image: url(__ASSET_DIR__/check.png);
}
QFrame#dropZone {
    background-color: #161b22;
    border: 2px dashed #30363d;
    border-radius: 12px;
}
QFrame#dropZone[dragging="true"] {
    background-color: #162438;
    border: 2px dashed #58a6ff;
}
QFrame#metaInline {
    background-color: transparent;
    border: none;
}
QFrame#verdictCard, QFrame#gopBox {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
}
QPushButton {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 14px;
    color: #e6edf3;
}
QPushButton:hover {
    background-color: #30363d;
    border-color: #8b949e;
}
QPushButton:disabled {
    color: #484f58;
    background-color: #161b22;
    border-color: #21262d;
}
QPushButton#primaryBtn {
    background-color: #238636;
    border-color: #2ea043;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: #2ea043;
}
QPushButton#primaryBtn:disabled {
    background-color: #1f4b2c;
    border-color: #1f4b2c;
    color: #8b949e;
}
QPushButton#themeBtn, QPushButton#pinBtn {
    padding: 0px;
    border-radius: 8px;
}
QPushButton#pinBtn:checked {
    background-color: #1f3a5f;
    border-color: #58a6ff;
}
QPushButton#pinBtn:checked:hover {
    background-color: #264b73;
    border-color: #79c0ff;
}
QComboBox, QSpinBox {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 10px;
    color: #e6edf3;
}
QSpinBox {
    padding-left: 14px;
    padding-right: 30px;
}
QSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 26px;
    background-color: #1c2430;
    border-left: 1px solid #30363d;
    border-bottom: 1px solid #30363d;
    border-top-right-radius: 6px;
}
QSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 26px;
    background-color: #1c2430;
    border-left: 1px solid #30363d;
    border-bottom-right-radius: 6px;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background-color: #30363d;
}
QSpinBox::up-button:pressed, QSpinBox::down-button:pressed {
    background-color: #1f3a5f;
}
QSpinBox::up-arrow {
    image: url(__ASSET_DIR__/spin_up.png);
    width: 10px;
    height: 10px;
}
QSpinBox::down-arrow {
    image: url(__ASSET_DIR__/spin_down.png);
    width: 10px;
    height: 10px;
}
QComboBox {
    padding-right: 30px;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 26px;
    border: none;
    background: transparent;
}
QComboBox::down-arrow {
    image: url(__ASSET_DIR__/combo_arrow.png);
    width: 12px;
    height: 12px;
}
QComboBox QAbstractItemView {
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
    outline: 0;
    selection-background-color: #1f3a5f;
    selection-color: #e6edf3;
}
QComboBox QAbstractItemView::item {
    padding: 5px 10px;
    min-height: 24px;
    background-color: #161b22;
    color: #e6edf3;
}
QComboBox QAbstractItemView::item:selected,
QComboBox QAbstractItemView::item:hover {
    background-color: #1f3a5f;
    color: #58a6ff;
}
QProgressBar {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 5px;
    height: 10px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #58a6ff;
    border-radius: 4px;
}
QTabWidget::pane {
    border: 1px solid #30363d;
    border-radius: 8px;
    background-color: #0d1117;
    top: -1px;
}
QTabBar::tab {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 16px;
    margin-right: 4px;
    color: #8b949e;
}
QTabBar::tab:selected {
    background-color: #0d1117;
    color: #e6edf3;
    font-weight: 600;
}
QTableWidget {
    background-color: #0d1117;
    gridline-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 8px;
    alternate-background-color: #161b22;
    selection-background-color: #1f3a5f;
    outline: 0;
}
QTableWidget::item {
    padding: 4px 6px;
    border: none;
}
QTableWidget::item:selected {
    background-color: #1f3a5f;
}
QTableCornerButton::section, QHeaderView {
    background-color: #161b22;
    border: none;
}
QHeaderView::section {
    background-color: #161b22;
    color: #8b949e;
    border: none;
    border-bottom: 1px solid #30363d;
    padding: 7px 6px;
    font-weight: 600;
}
QScrollBar:vertical {
    background-color: #0d1117;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background-color: #30363d;
    border-radius: 5px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background-color: #484f58;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background-color: #0d1117;
    height: 10px;
    margin: 0;
}
QScrollBar::handle:horizontal {
    background-color: #30363d;
    border-radius: 5px;
    min-width: 24px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}
QPlainTextEdit {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 10px;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 14px;
}
QToolTip {
    background-color: #1c2128;
    color: #e6edf3;
    border: 1px solid #444c56;
    border-radius: 6px;
    padding: 7px 10px;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 14px;
}
"""

LIGHT_QSS = """
QMainWindow {
    background-color: #f6f8fa;
}
QWidget {
    color: #1f2328;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QWidget#centralWidget, QWidget#tabPage, QScrollArea, QWidget#scrollContent {
    background-color: #f6f8fa;
    border: none;
}
QLabel, QCheckBox {
    background-color: transparent;
}
QLabel#chartNotice {
    background-color: #fff8c5;
    border: 1px solid #d4a72c;
    border-radius: 8px;
    padding: 8px 12px;
    color: #7d4e00;
    font-size: 12px;
}
QPushButton#noticeJumpBtn {
    background-color: #ffffff;
    border: 1px solid #d4a72c;
    border-radius: 6px;
    padding: 5px 10px;
    color: #7d4e00;
    font-size: 12px;
}
QPushButton#noticeJumpBtn:hover {
    background-color: #fff8c5;
}
QCheckBox {
    spacing: 7px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    background-color: #ffffff;
    border: 1px solid #8c959f;
    border-radius: 4px;
}
QCheckBox::indicator:hover {
    border-color: #0969da;
}
QCheckBox::indicator:checked {
    background-color: #1f883d;
    border-color: #1a7f37;
    image: url(__ASSET_DIR__/check.png);
}
QFrame#dropZone {
    background-color: #ffffff;
    border: 2px dashed #afb8c1;
    border-radius: 12px;
}
QFrame#dropZone[dragging="true"] {
    background-color: #ddf4ff;
    border: 2px dashed #0969da;
}
QFrame#metaInline {
    background-color: transparent;
    border: none;
}
QFrame#verdictCard, QFrame#gopBox {
    background-color: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 10px;
}
QPushButton {
    background-color: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 6px 14px;
    color: #1f2328;
}
QPushButton:hover {
    background-color: #eaeef2;
    border-color: #8c959f;
}
QPushButton:disabled {
    color: #8c959f;
    background-color: #f6f8fa;
    border-color: #d8dee4;
}
QPushButton#primaryBtn {
    background-color: #1f883d;
    border-color: #1a7f37;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: #1a7f37;
}
QPushButton#primaryBtn:disabled {
    background-color: #94d3a2;
    border-color: #94d3a2;
    color: #ffffff;
}
QPushButton#themeBtn, QPushButton#pinBtn {
    padding: 0px;
    border-radius: 8px;
}
QPushButton#pinBtn:checked {
    background-color: #ddf4ff;
    border-color: #0969da;
}
QPushButton#pinBtn:checked:hover {
    background-color: #b6e3ff;
    border-color: #0550ae;
}
QComboBox, QSpinBox {
    background-color: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 5px 10px;
    color: #1f2328;
}
QSpinBox {
    padding-left: 14px;
    padding-right: 30px;
}
QSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 26px;
    background-color: #f6f8fa;
    border-left: 1px solid #d0d7de;
    border-bottom: 1px solid #d0d7de;
    border-top-right-radius: 6px;
}
QSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 26px;
    background-color: #f6f8fa;
    border-left: 1px solid #d0d7de;
    border-bottom-right-radius: 6px;
}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background-color: #eaeef2;
}
QSpinBox::up-button:pressed, QSpinBox::down-button:pressed {
    background-color: #ddf4ff;
}
QSpinBox::up-arrow {
    image: url(__ASSET_DIR__/spin_up_light.png);
    width: 10px;
    height: 10px;
}
QSpinBox::down-arrow {
    image: url(__ASSET_DIR__/spin_down_light.png);
    width: 10px;
    height: 10px;
}
QComboBox {
    padding-right: 30px;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 26px;
    border: none;
    background: transparent;
}
QComboBox::down-arrow {
    image: url(__ASSET_DIR__/combo_arrow_light.png);
    width: 12px;
    height: 12px;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    outline: 0;
    selection-background-color: #ddf4ff;
    selection-color: #0969da;
}
QComboBox QAbstractItemView::item {
    padding: 5px 10px;
    min-height: 24px;
    background-color: #ffffff;
    color: #1f2328;
}
QComboBox QAbstractItemView::item:selected,
QComboBox QAbstractItemView::item:hover {
    background-color: #ddf4ff;
    color: #0969da;
}
QProgressBar {
    background-color: #eaeef2;
    border: 1px solid #d0d7de;
    border-radius: 5px;
    height: 10px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #0969da;
    border-radius: 4px;
}
QTabWidget::pane {
    border: 1px solid #d0d7de;
    border-radius: 8px;
    background-color: #f6f8fa;
    top: -1px;
}
QTabBar::tab {
    background-color: #eaeef2;
    border: 1px solid #d0d7de;
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 7px 16px;
    margin-right: 4px;
    color: #57606a;
}
QTabBar::tab:selected {
    background-color: #ffffff;
    color: #1f2328;
    font-weight: 600;
}
QTableWidget {
    background-color: #ffffff;
    gridline-color: #eaeef2;
    border: 1px solid #d0d7de;
    border-radius: 8px;
    alternate-background-color: #f6f8fa;
    color: #1f2328;
    selection-background-color: #ddf4ff;
    outline: 0;
}
QTableWidget::item {
    padding: 4px 6px;
    border: none;
}
QTableWidget::item:selected {
    background-color: #ddf4ff;
}
QTableCornerButton::section, QHeaderView {
    background-color: #f6f8fa;
    border: none;
}
QHeaderView::section {
    background-color: #f6f8fa;
    color: #57606a;
    border: none;
    border-bottom: 1px solid #d0d7de;
    padding: 7px 6px;
    font-weight: 600;
}
QScrollBar:vertical {
    background-color: #f6f8fa;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background-color: #afb8c1;
    border-radius: 5px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background-color: #8c959f;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background-color: #f6f8fa;
    height: 10px;
    margin: 0;
}
QScrollBar::handle:horizontal {
    background-color: #afb8c1;
    border-radius: 5px;
    min-width: 24px;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}
QPlainTextEdit {
    background-color: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 8px;
    padding: 10px;
    color: #1f2328;
    font-family: "Consolas", "Microsoft YaHei UI", monospace;
    font-size: 14px;
}
QToolTip {
    background-color: #ffffff;
    color: #1f2328;
    border: 1px solid #d0d7de;
    border-radius: 6px;
    padding: 7px 10px;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 14px;
}
"""

UI_COLORS = {
    "dark": {
        "muted": "#8b949e",
        "desc": "#c9d1d9",
        "caveat": "#d29922",
        "dup_fg": "#f85149",
        "warn_fg": "#f0883e",
    },
    "light": {
        "muted": "#57606a",
        "desc": "#24292f",
        "caveat": "#9a6700",
        "dup_fg": "#cf222e",
        "warn_fg": "#bc4c00",
    },
}

VERDICT_STYLES_DARK = {
    "native": ("#0f2d1b", "#3fb950", "#3fb950"),
    "interp": ("#331618", "#f85149", "#f85149"),
    "hybrid": ("#29280c", "#aab332", "#d4d84a"),
    "dup": ("#311d11", "#f0883e", "#f0883e"),
    "non_hfr": ("#132338", "#58a6ff", "#58a6ff"),
    "uncertain": ("#211b33", "#bc8cff", "#bc8cff"),
    "unknown": ("#161b22", "#30363d", "#8b949e"),
}

VERDICT_STYLES_LIGHT = {
    "native": ("#dafbe1", "#1a7f37", "#116329"),
    "interp": ("#ffebe9", "#cf222e", "#a40e26"),
    "hybrid": ("#f7f7d2", "#8b971b", "#5c680d"),
    "dup": ("#fff1e5", "#bc4c00", "#953800"),
    "non_hfr": ("#ddf4ff", "#0969da", "#0550ae"),
    "uncertain": ("#fbefff", "#8250df", "#6639ba"),
    "unknown": ("#ffffff", "#d0d7de", "#57606a"),
}

VERDICT_STYLES = {
    "dark": VERDICT_STYLES_DARK,
    "light": VERDICT_STYLES_LIGHT,
}


class AnalysisWorker(QThread):
    progress = Signal(int, str)
    finished_ok = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        path: str,
        deep: bool,
        n_scenes: int,
    ) -> None:
        super().__init__()
        self.path = path
        self.deep = deep
        self.n_scenes = n_scenes
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            res = analyze_video(
                self.path,
                deep=self.deep,
                n_scenes=self.n_scenes,
                scene_dur_sec=5.0,
                progress_cb=lambda p, m: self.progress.emit(p, m),
                cancel_check=lambda: self._cancel,
            )
            if self._cancel:
                self.cancelled.emit()
            else:
                self.finished_ok.emit(res)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(f"{exc}\n\n{traceback.format_exc(limit=3)}")


class DropZone(QFrame):
    file_dropped = Signal(str)
    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(68)
        self.setCursor(Qt.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 9, 16, 9)
        lay.setSpacing(3)

        self.main_lbl = QLabel("将视频文件拖入窗口任意位置，或点击此处选择文件")
        self.main_lbl.setAlignment(Qt.AlignCenter)
        self.main_lbl.setStyleSheet("background-color: transparent; font-size: 15px; font-weight: 600;")
        self.main_lbl.setAttribute(Qt.WA_TransparentForMouseEvents)

        self.sub_lbl = QLabel("支持 MP4 / MKV / MOV / TS / M2TS / AVI / WEBM / FLV / WMV")
        self.sub_lbl.setAlignment(Qt.AlignCenter)
        self.sub_lbl.setStyleSheet("background-color: transparent; color: #8b949e; font-size: 11px;")
        self.sub_lbl.setAttribute(Qt.WA_TransparentForMouseEvents)

        lay.addWidget(self.main_lbl)
        lay.addWidget(self.sub_lbl)

    def _set_dragging(self, active: bool) -> None:
        self.setProperty("dragging", "true" if active else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and os.path.splitext(url.toLocalFile())[1].lower() in VIDEO_EXTS:
                    event.acceptProposedAction()
                    self._set_dragging(True)
                    return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._set_dragging(False)

    def dropEvent(self, event: QDropEvent) -> None:
        self._set_dragging(False)
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                if os.path.splitext(path)[1].lower() in VIDEO_EXTS:
                    self.file_dropped.emit(path)
                    event.acceptProposedAction()
                    return
        event.ignore()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit()


class _ReportBrowser(QTextBrowser):
    """Reading view with an in-app Chinese context menu."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.menu_builder = None
        self.zoom_step = None

    def wheelEvent(self, event) -> None:
        if (
            self.zoom_step is not None
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            delta = event.angleDelta().y()
            if not delta:
                delta = event.pixelDelta().y()
            if delta:
                self.zoom_step(1 if delta > 0 else -1)
                event.accept()
                return
        super().wheelEvent(event)

    def contextMenuEvent(self, event) -> None:
        builder = self.menu_builder
        if builder is None:
            super().contextMenuEvent(event)
            return
        menu = builder(event.pos())
        self._execute_context_menu(menu, event.globalPos())
        event.accept()

    def _execute_context_menu(self, menu, global_pos) -> None:
        menu.exec(global_pos)
        menu.deleteLater()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"高帧率视频分析工具 (HFR Analyzer) v{APP_VERSION}")
        self.setWindowIcon(QIcon(ICON_PATH))
        self.setMinimumSize(940, 680)
        self.setAcceptDrops(True)

        self.current_path: str | None = None
        self.current_result: AnalysisResult | None = None
        self.worker: AnalysisWorker | None = None
        self.settings = QSettings("HFRAnalyzer", "UI")
        # Old opt-out was removed: exports always include the real filename.
        self.settings.remove("chart_include_filename")
        saved_theme = str(self.settings.value("theme", "dark"))
        self.current_theme = saved_theme if saved_theme in ("dark", "light") else "dark"
        self.always_on_top = _as_bool(self.settings.value("window_always_on_top", False), False)

        self._build_ui()
        self._restore_analysis_preferences()
        self._apply_always_on_top(self.always_on_top, persist=False)
        self.apply_theme(self.current_theme)
        self._restore_window_geometry()

    def _restore_window_geometry(self) -> None:
        geom = self.settings.value("geometry")
        if geom is not None and self.restoreGeometry(geom):
            return
        # Safe default large enough to show all 4 charts without clipping
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            w = min(1180, max(940, avail.width() - 60))
            h = min(960, max(680, avail.height() - 60))
            self.resize(w, h)
            self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)
        else:
            self.resize(1180, 960)

    def closeEvent(self, event) -> None:
        self.settings.setValue("geometry", self.saveGeometry())
        self.settings.setValue("window_always_on_top", bool(self.always_on_top))
        self.settings.sync()
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(1500)
        super().closeEvent(event)

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("centralWidget")
        self.setCentralWidget(root)
        main = QVBoxLayout(root)
        main.setContentsMargins(14, 10, 14, 10)
        main.setSpacing(8)

        # 1. Drop zone
        self.drop_zone = DropZone()
        self.drop_zone.file_dropped.connect(self.start_analysis)
        self.drop_zone.clicked.connect(self.browse_video)
        main.addWidget(self.drop_zone)

        # 2. Controls row
        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)

        ctrl.addWidget(QLabel("模式:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("深度分析（全片数据包扫描 + 动态片段像素抽检）", True)
        self.mode_combo.addItem("快速分析（仅全片数据包与关键帧）", False)
        self._mode_tips = [
            "深度分析：扫描全片每个视频数据包（时间戳、大小、关键帧标记），"
            "并抽样解码若干纯动态片段做像素级检查。\n"
            "用于区分原生高帧率、插帧/补帧、重复帧与混合帧率；需要解码片段，耗时取决于片段数量和机器性能。",
            "快速分析：只扫描全片视频数据包和关键帧，不解码画面。\n"
            "速度更快，可看关键帧周期、相位与包大小规律，但缺少像素级证据。",
        ]
        for i, tip in enumerate(self._mode_tips):
            self.mode_combo.setItemData(i, tip, Qt.ToolTipRole)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self._update_mode_tooltip()
        ctrl.addWidget(self.mode_combo)

        ctrl.addWidget(QLabel("抽样段数:"))
        self.scenes_spin = QSpinBox()
        self.scenes_spin.setRange(3, 12)
        self.scenes_spin.setValue(6)
        self.scenes_spin.setSuffix(" 段")
        self.scenes_spin.setPrefix("  ")
        self.scenes_spin.setFixedWidth(96)
        self.scenes_spin.valueChanged.connect(self._on_scenes_changed)
        ctrl.addWidget(self.scenes_spin)

        ctrl.addStretch(1)

        self.reanalyze_btn = QPushButton("重新分析")
        self.reanalyze_btn.setObjectName("primaryBtn")
        self.reanalyze_btn.setEnabled(False)
        self.reanalyze_btn.clicked.connect(lambda: self.current_path and self.start_analysis(self.current_path))
        ctrl.addWidget(self.reanalyze_btn)

        self.cancel_btn = QPushButton("取消")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_analysis)
        ctrl.addWidget(self.cancel_btn)

        self.theme_btn = QPushButton()
        self.theme_btn.setObjectName("themeBtn")
        self.theme_btn.setFixedSize(34, 34)
        self.theme_btn.setIconSize(QSize(20, 20))
        self.theme_btn.setCursor(Qt.PointingHandCursor)
        self.theme_btn.setAccessibleName("切换主题")
        self.theme_btn.clicked.connect(self._toggle_theme)
        ctrl.addWidget(self.theme_btn)

        self.pin_btn = QPushButton()
        self.pin_btn.setObjectName("pinBtn")
        self.pin_btn.setFixedSize(34, 34)
        self.pin_btn.setIconSize(QSize(20, 20))
        self.pin_btn.setCursor(Qt.PointingHandCursor)
        self.pin_btn.setCheckable(True)
        self.pin_btn.setChecked(self.always_on_top)
        self.pin_btn.setAccessibleName("切换窗口置顶")
        self.pin_btn.clicked.connect(self._on_pin_clicked)
        self._update_pin_button()
        ctrl.addWidget(self.pin_btn)

        main.addLayout(ctrl)

        # 3. Verdict card with integrated progress row
        self.verdict_card = QFrame()
        self.verdict_card.setObjectName("verdictCard")
        vlay = QVBoxLayout(self.verdict_card)
        vlay.setContentsMargins(18, 14, 18, 14)
        vlay.setSpacing(6)

        top_v = QHBoxLayout()
        top_v.setSpacing(10)
        self.verdict_title_lbl = QLabel("等待分析")
        self.verdict_title_lbl.setWordWrap(True)
        self.verdict_badge = QLabel("")
        self.verdict_badge.setVisible(False)
        top_v.addWidget(self.verdict_title_lbl, 1)
        top_v.addWidget(self.verdict_badge, 0, Qt.AlignRight | Qt.AlignVCenter)
        vlay.addLayout(top_v)

        self.verdict_desc_lbl = QLabel("拖入 50 / 59.94 / 60 fps 视频后，程序将自动执行全片数据包扫描、关键帧周期检验、miniGOP 解耦与动态片段像素抽检。")
        self.verdict_desc_lbl.setWordWrap(True)
        vlay.addWidget(self.verdict_desc_lbl)

        self.verdict_caveat_lbl = QLabel("")
        self.verdict_caveat_lbl.setWordWrap(True)
        self.verdict_caveat_lbl.setVisible(False)
        vlay.addWidget(self.verdict_caveat_lbl)

        prog_col = QVBoxLayout()
        prog_col.setSpacing(4)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)
        self.status_lbl = QLabel("就绪：等待拖入视频")
        self.status_lbl.setStyleSheet("background-color: transparent; color: #8b949e; font-size: 12px;")
        self.status_lbl.setWordWrap(True)
        prog_col.addWidget(self.status_lbl)
        prog_col.addWidget(self.progress_bar)
        vlay.addLayout(prog_col)
        main.addWidget(self.verdict_card)

        # 4. Metadata strip
        self.meta_bar = QFrame()
        self.meta_bar.setObjectName("metaInline")
        mlay = QHBoxLayout(self.meta_bar)
        mlay.setContentsMargins(0, 0, 0, 0)
        mlay.setSpacing(0)
        mlay.addStretch(1)
        meta_style = "color: #8b949e; font-family: 'Consolas', 'Microsoft YaHei UI'; font-size: 13px;"
        self.meta_lbl = QLabel("分辨率: -   |   帧率: -   |   码率: -   |   编码: -   |   ")
        self.meta_lbl.setStyleSheet(meta_style)
        mlay.addWidget(self.meta_lbl)
        self.meta_gop_lbl = QLabel("miniGOP: -   |   ")
        self.meta_gop_lbl.setStyleSheet(meta_style)
        self.meta_gop_lbl.setToolTip(_meta_tooltip(
            "编码器 B 帧金字塔的小周期长度（由解码顺序的 PTS 跳变推断）。\n"
            "它用于剥离编码器的码率 / 锐度周期。"
        ))
        mlay.addWidget(self.meta_gop_lbl)
        self.meta_kf_lbl = QLabel("关键帧: -   |   ")
        self.meta_kf_lbl.setStyleSheet(meta_style)
        self.meta_kf_lbl.setToolTip(_meta_tooltip(
            "关键帧：全片 HEVC 关键帧总数。\n"
            "切点：剔除固定间隔 GOP 关键帧后，用作镜头切点近似的关键帧数；关键帧周期与 R 基于这些切点统计。"
        ))
        mlay.addWidget(self.meta_kf_lbl)
        self.meta_dup_lbl = QLabel("<200B小包: -")
        self.meta_dup_lbl.setStyleSheet(meta_style)
        self.meta_dup_lbl.setToolTip(_meta_tooltip(
            "全片所有视频数据包（偶、奇帧一起统计）中小于 200B 的占比，是原始小包盘点量。\n"
            "它不做奇偶单侧不对称筛选，也不使用 350B 阈值。\n"
            "HEVC 重复帧常表现为约 50–200B 的极小包；但 200B 以上也可能出现廉价拷贝帧（实测约 200–310B）。\n"
            "最终是否重复以深度分析的像素实测为准。"
        ))
        mlay.addWidget(self.meta_dup_lbl)
        mlay.addStretch(1)
        self._meta_labels = (self.meta_lbl, self.meta_gop_lbl, self.meta_kf_lbl, self.meta_dup_lbl)
        self.drop_zone.layout().addWidget(self.meta_bar)

        # 5. Tabs
        self.tabs = QTabWidget()
        main.addWidget(self.tabs, 1)

        # Tab 1: Charts overview
        tab_charts = QWidget()
        tab_charts.setObjectName("tabPage")
        ct_lay = QVBoxLayout(tab_charts)
        ct_lay.setContentsMargins(10, 8, 10, 10)
        ct_lay.setSpacing(8)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll_content = QWidget()
        scroll_content.setObjectName("scrollContent")
        grid = QGridLayout(scroll_content)
        grid.setContentsMargins(0, 0, 4, 0)
        grid.setSpacing(10)
        self.mod_chart = ModHistChart()
        self.r_chart = RScoresChart()
        self.fft_chart = SpectrumChart()
        self.tl_chart = TimelineChart()
        # Shown when none of the four charts can support the verdict, so the user
        # is not left staring at four "not applicable" panels.
        self.chart_notice = QLabel("")
        self.chart_notice.setWordWrap(True)
        self.chart_notice.setVisible(False)
        self.chart_notice.setObjectName("chartNotice")
        self.chart_notice.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        # Rich text so the jump can live inline as a link; a separate button row
        # kept collapsing the label to zero height inside this grid.
        self.chart_notice.setTextFormat(Qt.RichText)
        self.chart_notice.setOpenExternalLinks(False)
        self.chart_notice.linkActivated.connect(self._on_notice_link)
        self.chart_notice.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.notice_row = self.chart_notice
        self.notice_row.setVisible(False)
        grid.addWidget(self.notice_row, 0, 0, 1, 2)
        grid.addWidget(self.mod_chart, 1, 0)
        grid.addWidget(self.r_chart, 1, 1)
        grid.addWidget(self.fft_chart, 2, 0)
        grid.addWidget(self.tl_chart, 2, 1)
        grid.setRowStretch(1, 1)
        grid.setRowStretch(2, 1)
        # The notice wraps to 2-3 lines; give the row a floor so the grid cannot
        # squeeze it to a single clipped line.
        self.chart_notice.setMinimumHeight(56)
        scroll.setWidget(scroll_content)
        ct_lay.addWidget(scroll, 1)
        self.tabs.addTab(tab_charts, "图表总览")

        # Tab 2: Sampled scenes table
        tab_scenes = QWidget()
        tab_scenes.setObjectName("tabPage")
        slay = QVBoxLayout(tab_scenes)
        slay.setContentsMargins(10, 10, 10, 10)
        slay.setSpacing(8)

        # Per-scene cadence evidence is the at-a-glance summary of the table
        # below: the verdict's "N 段锁定 X Hz" claim comes from these probes.
        self.scene_chart = SceneEvidenceChart()
        self.scene_chart.setMinimumHeight(190)
        # Spare tab height goes to the chart; the table below is sized to its
        # rows instead of being stretched into a large empty box.
        slay.addWidget(self.scene_chart, 1)

        self.scene_table = QTableWidget(0, 10)
        self.scene_table.setItemDelegate(_KeepForegroundDelegate(self.scene_table))
        self.scene_table.setAlternatingRowColors(True)
        self.scene_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.scene_table.setSelectionMode(QTableWidget.SingleSelection)
        self.scene_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.scene_table.setShowGrid(True)
        self.scene_table.setFocusPolicy(Qt.NoFocus)
        self.scene_table.verticalHeader().setVisible(False)
        self.scene_table.verticalHeader().setDefaultSectionSize(34)
        scene_headers = _scene_headers(25.0)
        self.scene_table.setHorizontalHeaderLabels([h for h, _ in scene_headers])
        for col, (_, tip) in enumerate(scene_headers):
            hdr_item = self.scene_table.horizontalHeaderItem(col)
            if hdr_item is not None:
                hdr_item.setToolTip(tip)
        self.scene_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.scene_table.itemSelectionChanged.connect(self._on_scene_selected)
        slay.addWidget(self.scene_table, 0)

        gop_box = QFrame()
        gop_box.setObjectName("gopBox")
        gop_tip = (
            "按帧号相对最近关键帧的偏移 <code>off = (f - last_kf) % miniGOP</code> 分组统计：<br>"
            "• <b>编码器 QP 规律</b>：码率与锐度按参考层级递减（如 off=0 &gt; 4 &gt; 2,6 &gt; 1,3,5,7），<br>"
            "　且奇偶差异随关键帧奇偶翻转 → <b>属于正常压缩差异，不是补帧</b>。<br>"
            "• <b>插帧规律</b>：同一参考层级内仍出现系统性锐度/高频差。"
        )
        gop_box.setToolTip(gop_tip)
        glay = QVBoxLayout(gop_box)
        glay.setContentsMargins(12, 8, 12, 8)
        self.gop_detail_lbl = QLabel("选中表格中的某一行，查看该场景按 miniGOP 偏移分层的包大小 / 高频能量 / 锐度分布。")
        self.gop_detail_lbl.setWordWrap(True)
        self.gop_detail_lbl.setToolTip(gop_tip)
        self.gop_detail_lbl.setStyleSheet("color: #8b949e; font-family: 'Consolas', 'Microsoft YaHei UI'; font-size: 12px;")
        glay.addWidget(self.gop_detail_lbl)
        slay.addWidget(gop_box)
        scene_tab_idx = self.tabs.addTab(tab_scenes, "抽样场景详情")
        self.tabs.setTabToolTip(
            scene_tab_idx,
            "从全片筛选纯动态非重复帧段抽样做像素级分析。<br>"
            "悬停各列<b>表头</b>或底部 <b>miniGOP 分层框</b>可查看每项指标的判读方法。"
        )

        # Tab 3: Markdown report
        tab_rep = QWidget()
        tab_rep.setObjectName("tabPage")
        rlay = QVBoxLayout(tab_rep)
        rlay.setContentsMargins(10, 10, 10, 10)
        rlay.setSpacing(8)

        rbar = QHBoxLayout()
        self.report_source_chk = QCheckBox("显示 Markdown 源码")
        self.report_source_chk.setToolTip("勾选查看 Markdown 源码；取消勾选回到排版阅读视图")
        self.report_source_chk.toggled.connect(self._toggle_report_source)
        rbar.addWidget(self.report_source_chk)
        rbar.addStretch(1)

        self.export_html_btn = QPushButton("导出 HTML")
        self.export_html_btn.setEnabled(False)
        self.export_html_btn.setToolTip("导出图文并茂的 HTML 报告：结论卡、构成比例、四张总览图、像素抽检表，以及通栏的抽样场景像素证据图与判读")
        self.export_html_btn.clicked.connect(self.save_html_report)
        rbar.addWidget(self.export_html_btn)

        self.export_chart_btn = QPushButton("导出 PNG")
        self.export_chart_btn.setEnabled(False)
        self.export_html_btn.setEnabled(False)
        self.export_chart_btn.setToolTip("导出 PNG 图表：将结论卡、四张总览图与抽样场景像素证据图合成一张 PNG 图片（3 倍分辨率）")
        self.export_chart_btn.clicked.connect(self.save_chart_image)
        rbar.addWidget(self.export_chart_btn)
        save_btn = QPushButton("导出 Markdown")
        save_btn.clicked.connect(self.save_report)
        rbar.addWidget(save_btn)
        rlay.addLayout(rbar)

        # Default to a rendered reading view; the raw Markdown remains one
        # check box away for copying or debugging.
        self.report_stack = QStackedWidget()
        self.report_preview = _ReportBrowser()
        self.report_preview.setObjectName("reportPreview")
        self.report_preview.setReadOnly(True)
        self.report_preview.setOpenExternalLinks(False)
        self.report_preview.menu_builder = self._build_report_context_menu
        self.report_preview.zoom_step = self._zoom_report
        self.report_stack.addWidget(self.report_preview)
        self.report_edit = QPlainTextEdit()
        self.report_edit.setReadOnly(True)
        self.report_stack.addWidget(self.report_edit)
        rlay.addWidget(self.report_stack, 1)
        self.report_markdown = ""
        self.report_zoom_pct = 100
        self._report_scroll_restore_pending = False
        self._report_scroll_restore_ratio = 0.0
        self.tabs.addTab(tab_rep, "分析报告")
        self.tabs.currentChanged.connect(self._on_report_tab_changed)

    # Allow dropping anywhere on the main window as well
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        self.drop_zone.dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.drop_zone.dropEvent(event)

    def browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.mkv *.mov *.ts *.m2ts *.avi *.webm *.flv *.wmv);;所有文件 (*.*)",
        )
        if path:
            self.start_analysis(path)

    def _clear_results(self) -> None:
        self.current_result = None
        self.export_chart_btn.setEnabled(False)
        self._apply_verdict_style("unknown")
        self.verdict_title_lbl.setText("正在分析…")
        self.verdict_badge.setText("")
        self.verdict_badge.setVisible(False)
        self.verdict_desc_lbl.setText("")
        self.verdict_desc_lbl.setVisible(False)
        self.verdict_caveat_lbl.setText("")
        self.verdict_caveat_lbl.setVisible(False)
        self.meta_lbl.setText("分辨率: -   |   帧率: -   |   码率: -   |   编码: -   |   ")
        self.meta_gop_lbl.setText("miniGOP: -   |   ")
        self.meta_kf_lbl.setText("关键帧: -   |   ")
        self.meta_dup_lbl.setText("<200B小包: -")

        self.mod_chart.set_data([], "关键帧周期分布", "", chi2=0.0)
        self.r_chart.set_data({}, 0.0)
        self.fft_chart.set_data([], [], 60.0, 0, 0.0)
        self.scene_chart.set_data([], [], [], [])
        self.notice_row.setVisible(False)
        self.tl_chart.set_data([], [], "")

        self.scene_table.setRowCount(0)
        self.gop_detail_lbl.setText("分析完成后，选中表格中的某一行即可查看该场景按 miniGOP 偏移分层的分布。")
        self.report_markdown = ""
        self.report_edit.clear()
        self.report_preview.clear()

    def start_analysis(self, path: str) -> None:
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "提示", "当前正在分析中，请等待完成或先点击取消。")
            return
        if not os.path.isfile(path):
            QMessageBox.warning(self, "错误", f"文件不存在：{path}")
            return

        self.current_path = path
        self._clear_results()
        self.drop_zone.main_lbl.setText(f"当前文件：{os.path.basename(path)}")
        self.drop_zone.sub_lbl.setText("")
        self.drop_zone.sub_lbl.setVisible(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(2)
        self.status_lbl.setVisible(True)
        self.status_lbl.setText("准备开始…")
        self.cancel_btn.setEnabled(True)
        self.reanalyze_btn.setEnabled(False)

        deep = bool(self.mode_combo.currentData())
        n_scenes = int(self.scenes_spin.value())
        self.worker = AnalysisWorker(path, deep=deep, n_scenes=n_scenes)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.start()

    def cancel_analysis(self) -> None:
        if self.worker and self.worker.isRunning():
            self.status_lbl.setText("正在取消…")
            self.worker.cancel()

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.status_lbl.setText(msg)

    def _on_cancelled(self) -> None:
        self.cancel_btn.setEnabled(False)
        self.reanalyze_btn.setEnabled(bool(self.current_path))
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.status_lbl.setText("已取消")

    def _on_failed(self, err: str) -> None:
        self.cancel_btn.setEnabled(False)
        self.reanalyze_btn.setEnabled(bool(self.current_path))
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.status_lbl.setText("分析失败")
        QMessageBox.critical(self, "分析出错", err)

    def _restore_analysis_preferences(self) -> None:
        saved_mode = str(self.settings.value("analysis_mode", "deep")).strip().lower()
        self.mode_combo.setCurrentIndex(1 if saved_mode == "fast" else 0)
        raw_scenes = self.settings.value("scenes_count", 6)
        try:
            n_scenes = int(raw_scenes)
        except (TypeError, ValueError):
            n_scenes = 6
        self.scenes_spin.setValue(max(self.scenes_spin.minimum(), min(self.scenes_spin.maximum(), n_scenes)))

    def _on_mode_changed(self, index: int) -> None:
        self._update_mode_tooltip()
        mode = "deep" if bool(self.mode_combo.itemData(index)) else "fast"
        self.settings.setValue("analysis_mode", mode)
        self.settings.sync()

    def _on_scenes_changed(self, value: int) -> None:
        self.settings.setValue("scenes_count", int(value))
        self.settings.sync()

    def _on_pin_clicked(self, checked: bool) -> None:
        self._apply_always_on_top(bool(checked), persist=True)

    def _apply_always_on_top(self, enabled: bool, persist: bool = True) -> None:
        enabled = bool(enabled)
        was_visible = self.isVisible()
        has_flag = bool(self.windowFlags() & Qt.WindowStaysOnTopHint)
        self.always_on_top = enabled
        if has_flag != enabled:
            self.setWindowFlag(Qt.WindowStaysOnTopHint, enabled)
            if was_visible:
                self.show()
        if enabled and was_visible:
            self.raise_()
        self._update_pin_button()
        if persist:
            self.settings.setValue("window_always_on_top", enabled)
            self.settings.sync()

    def _update_pin_button(self) -> None:
        if not hasattr(self, "pin_btn"):
            return
        self.pin_btn.setIcon(_pin_toggle_icon(self.current_theme, self.always_on_top))
        self.pin_btn.setChecked(self.always_on_top)
        if self.always_on_top:
            self.pin_btn.setToolTip("窗口置顶：已开启 · 点击取消置顶")
        else:
            self.pin_btn.setToolTip("窗口置顶：已关闭 · 点击让窗口始终显示在最前")

    def _toggle_theme(self) -> None:
        self.apply_theme("light" if self.current_theme == "dark" else "dark")

    def _update_mode_tooltip(self) -> None:
        idx = self.mode_combo.currentIndex()
        if 0 <= idx < len(self._mode_tips):
            self.mode_combo.setToolTip(self._mode_tips[idx])

    def apply_theme(self, theme: str) -> None:
        if theme not in ("dark", "light"):
            theme = "dark"
        self.current_theme = theme
        self.settings.setValue("theme", theme)
        if hasattr(self, "theme_btn"):
            self.theme_btn.setIcon(_theme_toggle_icon(theme))
            current = "深色" if theme == "dark" else "浅色"
            other = "浅色" if theme == "dark" else "深色"
            self.theme_btn.setToolTip(f"当前：{current}主题 · 点击切换到{other}主题")
        self._update_pin_button()

        app = QApplication.instance()
        if app is not None:
            app.setPalette(_build_palette(theme))
            qss = LIGHT_QSS if theme == "light" else DARK_QSS
            app.setStyleSheet(qss.replace("__ASSET_DIR__", ASSET_DIR))

        c = UI_COLORS[theme]
        self.drop_zone.main_lbl.setStyleSheet("background-color: transparent; font-size: 15px; font-weight: 600;")
        self.drop_zone.sub_lbl.setStyleSheet(f"background-color: transparent; color: {c['muted']}; font-size: 11px;")
        self.status_lbl.setStyleSheet(f"background-color: transparent; color: {c['muted']}; font-size: 12px;")
        self.verdict_desc_lbl.setStyleSheet(f"background-color: transparent; color: {c['desc']}; font-size: 14px;")
        self.verdict_caveat_lbl.setStyleSheet(f"background-color: transparent; color: {c['caveat']}; font-size: 12px;")
        meta_style = f"background-color: transparent; color: {c['muted']}; font-family: 'Consolas', 'Microsoft YaHei UI'; font-size: 13px;"
        for lbl in self._meta_labels:
            lbl.setStyleSheet(meta_style)
        self.gop_detail_lbl.setStyleSheet(f"background-color: transparent; color: {c['muted']}; font-family: 'Consolas', 'Microsoft YaHei UI'; font-size: 12px;")

        # Refresh verdict card colors
        self._apply_verdict_style(self.current_result.verdict_code if self.current_result else "unknown")

        # Refresh chart palettes and repaint
        set_chart_theme(theme)
        for chart in (self.mod_chart, self.r_chart, self.fft_chart, self.tl_chart):
            chart.update()

        # Refresh scene table highlight colors if populated
        if self.current_result and self.current_result.scenes:
            sel_row = -1
            sel_rows = self.scene_table.selectionModel().selectedRows()
            if sel_rows:
                sel_row = sel_rows[0].row()
            self._refresh_scene_table()
            if 0 <= sel_row < self.scene_table.rowCount():
                self.scene_table.selectRow(sel_row)

        if hasattr(self, "report_preview"):
            self._render_report_preview()

    def _apply_verdict_style(self, code: str) -> None:
        styles = VERDICT_STYLES[self.current_theme]
        bg, border, fg = styles.get(code, styles["unknown"])
        if code == "unknown" and self.current_result is None:
            self.verdict_card.setStyleSheet("")
            self.verdict_title_lbl.setStyleSheet("background-color: transparent; font-size: 16px; font-weight: 700;")
            self.verdict_badge.setVisible(False)
            return
        self.verdict_card.setStyleSheet(
            f"QFrame#verdictCard {{ background-color: {bg}; border: 1px solid {border}; border-radius: 10px; }}"
        )
        self.verdict_title_lbl.setStyleSheet(
            f"background-color: transparent; color: {fg}; font-size: 16px; font-weight: 700;"
        )
        self.verdict_badge.setStyleSheet(
            f"background-color: transparent; color: {fg}; border: 1px solid {border}; "
            "border-radius: 7px; padding: 4px 12px; font-size: 14px; font-weight: 600;"
        )
        if code in ("hybrid", "interp", "dup"):
            caveat_color = fg
        else:
            caveat_color = UI_COLORS[self.current_theme]["caveat"]
        self.verdict_caveat_lbl.setStyleSheet(
            f"background-color: transparent; color: {caveat_color}; font-size: 12px;"
        )
        self.verdict_badge.setVisible(True)

    def _on_finished(self, res: AnalysisResult) -> None:
        self.current_result = res
        self.export_chart_btn.setEnabled(True)
        self.export_html_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.reanalyze_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)
        self.status_lbl.setText("分析完成")
        self.status_lbl.setVisible(False)
        self.drop_zone.sub_lbl.setVisible(False)

        # Update verdict banner
        self._apply_verdict_style(res.verdict_code)
        self.verdict_title_lbl.setText(res.verdict_title)
        self.verdict_badge.setText(f"置信度：{res.verdict_confidence}")
        self.verdict_desc_lbl.setText(res.verdict_explanation)
        self.verdict_desc_lbl.setVisible(True)
        if res.verdict_caveat:
            self.verdict_caveat_lbl.setText(f"提示：{res.verdict_caveat}")
            self.verdict_caveat_lbl.setVisible(True)
        else:
            self.verdict_caveat_lbl.setVisible(False)

        # Metadata bar
        cfr_txt = "CFR" if res.is_cfr else "VFR"
        gop_txt = str(res.mini_gop) if res.mini_gop else "未知"
        self.meta_lbl.setText(
            f"{res.width}×{res.height}  |  {res.fps_nom:g} fps ({cfr_txt})  |  "
            f"{res.bit_rate_mbps:.2f} Mbps  |  {res.codec} {res.pix_fmt}  |  "
        )
        self.meta_gop_lbl.setText(f"miniGOP={gop_txt}  |  ")
        self.meta_kf_lbl.setText(f"关键帧={res.total_keyframes} (切点={res.non_gop_keyframes})  |  ")
        self.meta_dup_lbl.setText(f"<{res.dup_pkt_thresh}B小包={res.tiny_dup_pct:.1f}%")

        self._refresh_mod_chart()
        r_usable = bool(getattr(res, "r_scores_usable", True)) and bool(res.r_scores)
        self.r_chart.set_data(
            res.r_scores,
            res.r_random_baseline,
            valid=r_usable,
            note="固定 GOP 占主导\n非固定切点不足 30 个\n相位统计不适用",
        )
        fft_target_hz = res.suspected_source_fps
        self.fft_chart.set_data(
            res.pkt_fft_freqs, res.pkt_fft_amps, res.fps_nom,
            res.mini_gop,
            res.pkt_fft_snr.get(fft_target_hz, 0.0) if fft_target_hz else 0.0,
            fft_target_hz,
            getattr(res, "pkt_fft_nyquist_aggregate", False),
        )
        tl_sub = (
            f"干净{round(res.win_active_pct)}%·混合{round(res.win_mixed_pct)}%·重度{round(res.win_heavy_dup_pct)}%"
        )
        self.tl_chart.set_data(res.win_times_min, res.win_dup_pct, tl_sub, thresh_bytes=res.hold_pkt_thresh)

        self._refresh_chart_notice()
        self._refresh_scene_chart()
        self._refresh_scene_table()
        self._refresh_report()

    def _refresh_mod_chart(self) -> None:
        res = self.current_result
        if not res:
            return
        m = _best_mod_view(res)
        use_ng = bool(res.fixed_gop_intervals)
        counts = (res.kf_mod_non_gop if use_ng else res.kf_mod).get(m, [])
        chi2 = (res.kf_chi2_non_gop if use_ng else res.kf_chi2).get(m, 0.0)
        tag = "非固定GOP切点" if use_ng else "全部关键帧"
        sub = f"χ² = {chi2:.1f}"
        if sum(counts) < 30:
            sub += f" · 仅 {sum(counts)} 个样本，统计不足"
        self.mod_chart.set_data(counts, f"关键帧 mod {m} 分布（{tag}）", sub, chi2=chi2)

    def _refresh_scene_chart(self) -> None:
        """Feed the per-scene cadence chart from the same maths the verdict uses.

        The verdict claims "N 段锁定 X Hz，对相邻探针的选择性 M×"; those two
        numbers must be visible somewhere or the claim cannot be checked.
        """
        res = self.current_result
        if not res or not res.scenes:
            self.scene_chart.veto_note = ""
            self.scene_chart.set_data([], [], [], [])
            return
        # One shared series: the chart, the Markdown report and the HTML report
        # must all apply the same hit test and the same harmonic veto.
        ev = analyzer._scene_evidence_series(res)
        self.scene_chart.veto_note = ev["veto_note"]
        self.scene_chart.set_data(
            ev["labels"], ev["src_vals"], ev["rival_vals"], ev["hits"],
            src_hz=ev["src_hz"], rival_hz=ev["rival_hz"],
        )

    def _refresh_chart_notice(self) -> None:
        """Warn when none of the four charts can support the verdict.

        A fixed-GOP file with almost no non-GOP cuts, plus a Nyquist-only packet
        probe and a clean timeline, leaves all four panels "not applicable".
        Without this line the user sees four empty charts and no explanation of
        where the conclusion actually came from.
        """
        res = self.current_result
        if not res:
            self.notice_row.setVisible(False)
            return
        mod_counts = (res.kf_mod_non_gop if res.fixed_gop_intervals else res.kf_mod).get(
            _best_mod_view(res), []
        )
        mod_ok = sum(mod_counts) >= 30
        r_ok = bool(getattr(res, "r_scores_usable", True)) and bool(res.r_scores)
        target = res.suspected_source_fps
        fft_ok = bool(target) and not (
            abs(target - res.fps_nom / 2.0) <= 0.05
            or analyzer._gop_harmonic_index(target, res.fps_nom, res.mini_gop)
        )
        tl_ok = res.win_heavy_dup_pct >= 10.0 or res.win_mixed_pct >= 10.0

        unusable = [name for name, ok in (
            ("关键帧周期", mod_ok), ("相位集中度 R", r_ok),
            ("数据包 FFT", fft_ok), ("极小包时间轴", tl_ok),
        ) if not ok]
        if len(unusable) < 4:
            self.notice_row.setVisible(False)
            return

        has_pixels = bool(res.scenes)
        self.chart_notice.setText(
            "⚠ 本页四张图表对本片均不提供判定依据："
            "关键帧非固定切点不足 30 个（无法做周期检验）、固定 GOP 使相位统计失效、"
            "数据包 FFT 的源频率探针落在 Nyquist bin 或 GOP 谐波上（读数不可用）、包筛查未见单侧聚集。"
            + (
                "当前结论来自<a href='scenes' style='color:#d29922;'>“抽样场景详情”页</a>："
                "其中的“抽样场景像素证据”图（源帧率探针与相邻探针的 SNR 对比）"
                "与下方表格的逐段锐度周期、帧间运动量。"
                if has_pixels else
                "当前为快速分析，未解码像素；请切换到“深度分析”获取像素证据。"
            )
        )
        self.notice_row.setVisible(True)

    def _on_notice_link(self, target: str) -> None:
        """Jump to the tab the notice points at."""
        if target == "scenes":
            self.tabs.setCurrentIndex(1)

    def _apply_scene_headers(self, hz: float) -> None:
        headers = _scene_headers(hz)
        self.scene_table.setHorizontalHeaderLabels([h for h, _ in headers])
        for col, (_, tip) in enumerate(headers):
            hdr_item = self.scene_table.horizontalHeaderItem(col)
            if hdr_item is not None:
                hdr_item.setToolTip(tip)

    def _refresh_scene_table(self) -> None:
        res = self.current_result
        scene_hz = res.suspected_source_fps if res and res.suspected_source_fps > 0 else 25.0
        self._apply_scene_headers(scene_hz)
        self.scene_table.setRowCount(0)
        self._fit_scene_table_height()
        if not res or not res.scenes:
            self.gop_detail_lbl.setText("未运行深度像素分析（或未检测到足够动态场景）。")
            return
        self.scene_table.setRowCount(len(res.scenes))
        for r, s in enumerate(res.scenes):
            mm, ss = divmod(int(s.start_sec), 60)
            fft_mae, fft_sharp, fft_hf = s.fft_at(scene_hz)
            vals = [
                f"{mm:02d}:{ss:02d}",
                f"{s.dup_lt_005}/{s.n_frames - 1}",
                f"{s.pkt_ratio:.2f}x",
                format_ratio(s.mae_ratio),
                format_ratio(s.lap_diff_ratio),
                format_ratio(s.lin_res_ratio),
                f"{fft_mae:.2f}x",
                format_ratio(s.sharp_ratio),
                f"{fft_sharp:.2f}x",
                f"{fft_hf:.2f}x",
            ]
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignCenter)
                c_pal = UI_COLORS[self.current_theme]
                if c == 1 and s.dup_lt_005 > 5:
                    item.setForeground(QColor(c_pal["dup_fg"]))
                elif c == 6 and fft_mae >= 2.5:
                    item.setForeground(QColor(c_pal["warn_fg"]))
                elif c == 3 and (s.mae_ratio < 0.85 or s.mae_ratio > 1.15):
                    item.setForeground(QColor(c_pal["warn_fg"]))
                self.scene_table.setItem(r, c, item)
        self.scene_table.selectRow(0)
        self._fit_scene_table_height()

    def _fit_scene_table_height(self) -> None:
        """Size the table to its rows so the chart can take the spare height."""
        t = self.scene_table
        rows_h = sum(t.rowHeight(r) for r in range(t.rowCount()))
        t.setFixedHeight(t.horizontalHeader().height() + rows_h + t.frameWidth() * 2 + 2)

    def _on_scene_selected(self) -> None:
        res = self.current_result
        if not res or not res.scenes:
            return
        rows = self.scene_table.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if idx < 0 or idx >= len(res.scenes):
            return
        s = res.scenes[idx]
        mm, ss = divmod(int(s.start_sec), 60)
        parts = [f"off={o}: {kb:5.1f}KB / HF={hf:.3f} / 锐度={sh:.2f}" for o, kb, hf, sh in s.gop_breakdown]
        grouped = ["   |   ".join(parts[i:i + 4]) for i in range(0, len(parts), 4)]
        self.gop_detail_lbl.setText(
            f"场景 {mm:02d}:{ss:02d}（帧 {s.frame_start}, 关键帧数={s.n_keyframes}, MAE中位={s.mae_med:.3f}）\n"
            + "\n".join(grouped)
        )

    def _toggle_report_source(self, show_source: bool) -> None:
        self.report_stack.setCurrentWidget(
            self.report_edit if show_source else self.report_preview
        )

    def _render_report_preview(self) -> None:
        """Render the Markdown source in a theme-matched read-only browser."""
        if self.current_theme == "dark":
            bg, border = "#161b22", "#30363d"
        else:
            bg, border = "#ffffff", "#d0d7de"
        self.report_preview.setStyleSheet(
            "QTextBrowser#reportPreview {"
            f" background-color: {bg}; border: 1px solid {border};"
            " border-radius: 8px; padding: 10px; }"
        )
        font = QFont("Microsoft YaHei UI")
        font.setPointSizeF(11.5 * self.report_zoom_pct / 100.0)
        self.report_preview.document().setDefaultFont(font)
        self.report_preview.setMarkdown(self.report_markdown)
        self._style_report_document()

    def _style_report_document(self) -> None:
        """Add heading rhythm and readable table chrome to the Qt rich text."""
        doc = self.report_preview.document()
        dark = self.current_theme == "dark"
        palette = THEMES[self.current_theme]
        zoom = self.report_zoom_pct / 100.0
        accent = QColor(palette["judge_border"])
        border = QColor(palette["border"])
        header_bg = QColor("#1f2937" if dark else "#eaeef2")
        header_fg = QColor(palette["text"])
        judge_bg = QColor(palette["judge_bg"])
        judge_fg = QColor(palette["judge_fg"])
        band_a = QColor("#161b22" if dark else "#ffffff")
        band_b = QColor("#1b212b" if dark else "#f6f8fa")

        for frame in doc.rootFrame().childFrames():
            if not isinstance(frame, QTextTable):
                continue
            tfmt = frame.format()
            tfmt.setWidth(QTextLength(QTextLength.Type.PercentageLength, 99.5))
            tfmt.setCellPadding(7)
            tfmt.setBorder(1)
            tfmt.setBorderBrush(border)
            tfmt.setHeaderRowCount(1)
            tfmt.setTopMargin(14.0)
            frame.setFormat(tfmt)
            for c in range(frame.columns()):
                cell = frame.cellAt(0, c)
                cf = cell.format()
                cf.setBackground(header_bg)
                cf.setForeground(header_fg)
                cf.setFontWeight(QFont.Weight.Bold)
                cell.setFormat(cf)
            for r in range(1, frame.rows()):
                for c in range(frame.columns()):
                    cell = frame.cellAt(r, c)
                    cf = cell.format()
                    cf.setBackground(band_a if r % 2 else band_b)
                    cell.setFormat(cf)

        cur = QTextCursor(doc)
        block = doc.begin()
        while block.isValid():
            bf = block.blockFormat()
            level = bf.headingLevel()
            if level:
                bf.setTopMargin({1: 4, 2: 26, 3: 13}.get(level, 10))
                bf.setBottomMargin({1: 8, 2: 6, 3: 4}.get(level, 4))
                cur.setPosition(block.position())
                cur.setBlockFormat(bf)
                # Markdown headings carry a relative FontSizeAdjustment; it
                # would defeat a merged point size, so clear it first and set
                # an absolute size on each heading fragment instead.
                spans = []
                it = block.begin()
                while not it.atEnd():
                    fr = it.fragment()
                    spans.append((fr.position(), fr.length(), fr.charFormat()))
                    it += 1
                size = {1: 16.0, 2: 13.5, 3: 12.0}.get(level, 11.5) * zoom
                for pos, length, cf in spans:
                    cf.clearProperty(QTextFormat.Property.FontSizeAdjustment)
                    cf.setFontPointSize(size)
                    cf.setFontWeight(QFont.Weight.Bold)
                    if level >= 2:
                        cf.setForeground(accent)
                    cur.setPosition(pos)
                    cur.setPosition(pos + length, QTextCursor.MoveMode.KeepAnchor)
                    cur.setCharFormat(cf)
            else:
                text = block.text()
                marker = text.find("判读：")
                if marker >= 0:
                    cur.setPosition(block.position() + marker)
                    cur.setPosition(
                        block.position() + len(text), QTextCursor.MoveMode.KeepAnchor
                    )
                    jf = QTextCharFormat()
                    jf.setForeground(judge_fg)
                    jf.setBackground(judge_bg)
                    jf.setFontWeight(QFont.Weight.DemiBold)
                    cur.mergeCharFormat(jf)
            block = block.next()
        self._align_report_tables()

    def _align_report_tables(self) -> None:
        """Align subtitles and tables with the list body text column."""
        doc = self.report_preview.document()
        body_line = None
        block = doc.begin()
        while block.isValid():
            if block.textList() is not None and block.layout().lineCount():
                line = block.layout().lineAt(0)
                if line.width() > 0:
                    body_line = line
                    break
            block = block.next()
        if body_line is None:
            return
        body_left = body_line.x()
        body_width = body_line.width()
        # The level-3 evidence subtitle sits inside section 4, between text
        # blocks; indent it to the same text column as the items and table.
        block = doc.begin()
        while block.isValid():
            bf = block.blockFormat()
            if bf.headingLevel() == 3 and abs(bf.leftMargin() - body_left) > 0.01:
                bf.setLeftMargin(body_left)
                cur = QTextCursor(doc)
                cur.setPosition(block.position())
                cur.setBlockFormat(bf)
            block = block.next()
        tables = [
            frame
            for frame in doc.rootFrame().childFrames()
            if isinstance(frame, QTextTable)
        ]
        available = doc.textWidth() - 2 * doc.documentMargin()
        if not tables or available <= 0:
            return
        width_pct = body_width * 100.0 / available
        for frame in tables:
            tfmt = frame.format()
            tfmt.setWidth(QTextLength(QTextLength.Type.PercentageLength, width_pct))
            frame.setFormat(tfmt)
            for _ in range(3):
                frame_rect = doc.documentLayout().frameBoundingRect(frame)
                delta = body_left - frame_rect.x()
                if abs(delta) < 0.25:
                    break
                tfmt.setLeftMargin(max(0.0, tfmt.leftMargin() + delta))
                frame.setFormat(tfmt)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if getattr(self, "report_markdown", "") and hasattr(self, "report_preview"):
            self._align_report_tables()

    def _zoom_report(self, direction: int) -> None:
        new_pct = max(70, min(200, self.report_zoom_pct + direction * 10))
        if new_pct == self.report_zoom_pct:
            return
        if not self._report_scroll_restore_pending:
            bar = self.report_preview.verticalScrollBar()
            self._report_scroll_restore_ratio = (
                bar.value() / bar.maximum() if bar.maximum() else 0.0
            )
            self._report_scroll_restore_pending = True
            QTimer.singleShot(0, self._restore_report_scroll)
        self.report_zoom_pct = new_pct
        self._render_report_preview()

    def _restore_report_scroll(self) -> None:
        self._report_scroll_restore_pending = False
        bar = self.report_preview.verticalScrollBar()
        if bar.maximum():
            bar.setValue(round(self._report_scroll_restore_ratio * bar.maximum()))

    def _on_report_tab_changed(self, _index: int) -> None:
        # The report is rendered while its tab is hidden. Its text column is
        # only measurable after the tab layout is shown, so align on the next
        # event-loop turn (after the stacked widget has resized the page).
        if getattr(self, "report_markdown", ""):
            QTimer.singleShot(0, self._align_report_tables)

    def _build_report_context_menu(self, _pos: QPoint) -> QMenu:
        browser = self.report_preview
        menu = QMenu(browser)
        copy_text_act = menu.addAction("复制")
        copy_text_act.setEnabled(browser.textCursor().hasSelection())
        copy_text_act.triggered.connect(browser.copy)
        select_act = menu.addAction("全选")
        select_act.triggered.connect(browser.selectAll)
        menu.addSeparator()
        copy_source_act = menu.addAction("复制 Markdown 源码")
        copy_source_act.setEnabled(bool(self.report_markdown))
        copy_source_act.triggered.connect(self._copy_report_source)
        return menu

    def _copy_report_source(self) -> None:
        if self.report_markdown:
            QApplication.clipboard().setText(self.report_markdown)
            self.status_lbl.setText("已复制 Markdown 源码")

    def _refresh_report(self) -> None:
        if not self.current_result:
            return
        txt = format_markdown_report(self.current_result)
        self.report_markdown = txt
        self.report_edit.setPlainText(txt)
        self._render_report_preview()

    def save_report(self) -> None:
        txt = self.report_markdown
        if not txt:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 Markdown 报告",
            self._export_default_path(self._md_export_name()),
            "Markdown (*.md)",
        )
        if path:
            if not path.lower().endswith((".md", ".markdown")):
                path += ".md"
            with open(path, "w", encoding="utf-8") as f:
                f.write(txt)
            self._remember_export_path(path)
            self.status_lbl.setText(f"已导出：{os.path.basename(path)}")

    def _export_stem(self) -> str:
        """Sanitized real video stem used for default export file names (never anonymized)."""
        if self.current_path:
            stem = os.path.splitext(os.path.basename(self.current_path))[0]
        elif self.current_result and self.current_result.path:
            stem = os.path.splitext(os.path.basename(self.current_result.path))[0]
        else:
            stem = "report"
        safe = "".join("_" if c in '<>:"/\\|?*' else c for c in stem).strip()
        return safe or "report"

    def _chart_export_name(self) -> str:
        """Default file name always embeds the real video stem."""
        return f"{EXPORT_PREFIX}{self._export_stem()}.png"

    def _html_export_name(self) -> str:
        return f"{EXPORT_PREFIX}{self._export_stem()}.html"

    def _md_export_name(self) -> str:
        return f"{EXPORT_PREFIX}{self._export_stem()}.md"

    def _last_export_dir(self) -> str:
        """Directory used the last time a report/chart was exported.

        Returns an empty string when nothing was exported yet or the remembered
        folder has since disappeared (e.g. an unplugged drive), so the dialog
        falls back to the platform default instead of a dead path.
        """
        saved = str(self.settings.value("last_export_dir", "") or "").strip()
        return saved if saved and os.path.isdir(saved) else ""

    def _export_default_path(self, filename: str) -> str:
        """Full default path for an export dialog, reusing the last directory."""
        folder = self._last_export_dir()
        return os.path.join(folder, filename) if folder else filename

    def _remember_export_path(self, path: str) -> None:
        """Persist the directory of a successful export for the next dialog."""
        folder = os.path.dirname(os.path.abspath(path))
        if not folder or not os.path.isdir(folder):
            return
        if folder == self._last_export_dir():
            return
        self.settings.setValue("last_export_dir", folder)
        self.settings.sync()

    def _widget_png(self, widget, scale: float = 2.0) -> bytes:
        """Render a widget to PNG bytes at high DPI without writing a temporary file."""
        w, h = max(1, widget.width()), max(1, widget.height())
        img = QImage(int(round(w * scale)), int(round(h * scale)), QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        painter = QPainter(img)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.scale(scale, scale)
        widget.render(painter, QPoint(0, 0))
        painter.end()
        data = QByteArray()
        buf = QBuffer(data)
        if not buf.open(QIODevice.WriteOnly):
            return b""
        ok = img.save(buf, "PNG")
        buf.close()
        return bytes(data) if ok else b""

    def build_html_export(self) -> str:
        """Build the complete standalone HTML report for the current result."""
        res = self.current_result
        if res is None:
            return ""
        chart_specs = [
            (f"关键帧 mod {_best_mod_view(res)} 分布", self.mod_chart),
            ("源帧率相位集中度 R", self.r_chart),
            ("数据包大小 FFT 频谱", self.fft_chart),
            ("全片 2s 窗口单侧极小包聚集", self.tl_chart),
        ]
        payloads = [self._chart_payload(caption, chart) for caption, chart in chart_specs]
        # The scene chart is not a small tile in 图表总览: it goes full width at
        # the bottom of 动态片段像素抽检, next to its 判读.
        scene_payload = self._scene_chart_payload() if res.scenes else None
        style = VERDICT_STYLES[self.current_theme].get(res.verdict_code, VERDICT_STYLES[self.current_theme]["unknown"])
        return build_html_report(
            res,
            payloads,
            theme=self.current_theme,
            verdict_style=style,
            app_version=APP_VERSION,
            scene_chart=scene_payload,
        )

    def _chart_payload(self, caption: str, chart) -> tuple:
        """Render one chart for the HTML report as (caption, png, tip)."""
        # HTML already has a larger custom hover bubble, so omit the raster ? badge.
        prev_hide = getattr(chart, "hide_help_icon", None)
        if prev_hide is not None:
            chart.hide_help_icon = True
        try:
            png = self._widget_png(chart, 2.0)
        finally:
            if prev_hide is not None:
                chart.hide_help_icon = prev_hide
                chart.update()
        return (caption, png, getattr(chart, "title_tip", ""))

    def _build_scene_chart(self, width: int, height: int) -> SceneEvidenceChart:
        """Detached scene-evidence chart laid out at a requested size.

        The live widget belongs to the "抽样场景详情" tab.  Until that tab has
        been shown its layout is not applied and it can still sit at a
        640x480 default, so neither the HTML nor the PNG exporter should reuse
        its size (or paint its raster) directly.  Both build a fresh chart
        with the same series, veto note and theme instead.
        """
        live = self.scene_chart
        chart = SceneEvidenceChart()
        chart.hide_help_icon = True
        chart.veto_note = live.veto_note
        chart.set_data(
            live.labels, live.src_vals, live.rival_vals, live.hits,
            src_hz=live.src_hz, rival_hz=live.rival_hz, threshold=live.threshold,
        )
        chart.resize(width, height)
        return chart

    def _scene_chart_payload(self) -> tuple:
        """Render a dedicated full-width 抽样场景像素证据 PNG for the HTML report."""
        chart = self._build_scene_chart(1090, 320)
        tip = getattr(chart, "title_tip", "")
        try:
            png = self._widget_png(chart, 2.0)
        finally:
            chart.deleteLater()
        return ("抽样场景像素证据", png, tip)

    def save_html_report(self) -> None:
        if self.current_result is None:
            QMessageBox.information(self, "提示", "请先完成分析，再导出 HTML 报告。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 HTML 报告",
            self._export_default_path(self._html_export_name()),
            "HTML 网页 (*.html)",
        )
        if not path:
            return
        if not path.lower().endswith((".html", ".htm")):
            path += ".html"
        try:
            html_text = self.build_html_export()
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(html_text)
        except OSError as exc:
            QMessageBox.warning(self, "错误", f"HTML 报告保存失败：{exc}")
            return
        self._remember_export_path(path)
        self.status_lbl.setText(f"已导出 HTML：{os.path.basename(path)}")

    @staticmethod
    def _paint_chart(p: QPainter, chart, x: float, y: float) -> None:
        p.save()
        p.translate(int(x), int(y))
        prev_hide = getattr(chart, "hide_help_icon", None)
        if prev_hide is not None:
            chart.hide_help_icon = True
        try:
            chart.render(p, QPoint(0, 0))
        finally:
            if prev_hide is not None:
                chart.hide_help_icon = prev_hide
        p.restore()

    def render_chart_image(self, scale: float = 3.0) -> QImage | None:
        """Compose the verdict card, a compact 2x2 overview grid and the scene chart.

        Row heights follow the actual pair of charts instead of one global
        maximum, and the scene-evidence chart is re-laid out at the report
        width as a full-width footer.  The live scene chart belongs to the
        "抽样场景详情" tab; until that tab is visited its layout is not applied
        and it can still be 640x480, which used to create huge empty rows.
        """
        res = self.current_result
        if not res:
            return None
        overview = [self.mod_chart, self.r_chart, self.fft_chart, self.tl_chart]
        if not all(c.width() > 0 and c.height() > 0 for c in overview):
            return None

        gap = 12
        pad = 18
        header_h = 54
        rows = [overview[i:i + 2] for i in range(0, len(overview), 2)]
        row_heights = [max(c.height() for c in row) for row in rows]
        verdict_w = self.verdict_card.width()
        verdict_h = self.verdict_card.height()
        # Make the two-column grid exactly as wide as the verdict card so
        # every border shares the same left/right edge.  The live charts are
        # narrower than half the verdict card, so widen them for the render
        # only and restore their widget sizes afterwards.
        content_w = max(max(c.width() for c in overview) * 2 + gap, verdict_w)
        cell_w = (content_w - gap) // 2
        content_w = cell_w * 2 + gap

        scene_h = 320
        scene_chart = (
            self._build_scene_chart(content_w, scene_h) if res.scenes else None
        )
        logical_w = pad * 2 + content_w
        logical_h = (
            pad * 2 + header_h + verdict_h + gap
            + sum(row_heights) + gap * (len(rows) - 1)
            + (gap + scene_h if scene_chart is not None else 0)
        )

        img = QImage(int(logical_w * scale), int(logical_h * scale), QImage.Format_ARGB32)
        bg = QColor("#0d1117" if self.current_theme == "dark" else "#f6f8fa")
        img.fill(bg)

        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.scale(scale, scale)
        try:
            pal = UI_COLORS[self.current_theme]
            p.setPen(QColor("#e6edf3" if self.current_theme == "dark" else "#1f2328"))
            p.setFont(QFont("Microsoft YaHei UI", 15, QFont.Bold))
            p.drawText(
                QRectF(pad, pad, logical_w - pad * 2, 26),
                Qt.AlignLeft | Qt.AlignVCenter,
                "HFR Analyzer 分析结果",
            )
            p.setPen(QColor(pal["muted"]))
            p.setFont(QFont("Microsoft YaHei UI", 10))
            if self.current_path:
                subtitle = os.path.basename(self.current_path)
            elif res.path:
                subtitle = os.path.basename(res.path)
            else:
                subtitle = ""
            if subtitle:
                subtitle = p.fontMetrics().elidedText(subtitle, Qt.ElideMiddle, int(logical_w - pad * 2))
                p.drawText(
                    QRectF(pad, pad + 28, logical_w - pad * 2, 18),
                    Qt.AlignLeft | Qt.AlignVCenter,
                    subtitle,
                )

            vy = pad + header_h
            p.save()
            p.translate(int(pad + (content_w - verdict_w) / 2), int(vy))
            self.verdict_card.render(p, QPoint(0, 0))
            p.restore()

            y = vy + verdict_h + gap
            old_sizes = [(chart, chart.size()) for chart in overview]
            try:
                for chart in overview:
                    chart.resize(cell_w, chart.height())
                for row, row_h in zip(rows, row_heights):
                    x = pad
                    for chart in row:
                        self._paint_chart(p, chart, x, y)
                        x += cell_w + gap
                    y += row_h + gap
                if scene_chart is not None:
                    self._paint_chart(p, scene_chart, pad, y)
            finally:
                for chart, size in old_sizes:
                    chart.resize(size)
        finally:
            if scene_chart is not None:
                scene_chart.deleteLater()
            p.end()
        return img

    def save_chart_image(self) -> None:
        img = self.render_chart_image()
        if img is None:
            QMessageBox.information(self, "提示", "请先完成分析，再导出 PNG。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出 PNG 图表",
            self._export_default_path(self._chart_export_name()),
            "PNG 图片 (*.png)",
        )
        if not path:
            return
        if img.save(path, "PNG"):
            self._remember_export_path(path)
            self.status_lbl.setText(f"已导出 PNG：{os.path.basename(path)}")
        else:
            QMessageBox.warning(self, "错误", "图表保存失败，请检查目标路径是否可写。")


def _build_palette(theme: str) -> QPalette:
    pal = QPalette()
    if theme == "light":
        pal.setColor(QPalette.Window, QColor("#f6f8fa"))
        pal.setColor(QPalette.WindowText, QColor("#1f2328"))
        pal.setColor(QPalette.Base, QColor("#ffffff"))
        pal.setColor(QPalette.AlternateBase, QColor("#f6f8fa"))
        pal.setColor(QPalette.Text, QColor("#1f2328"))
        pal.setColor(QPalette.Button, QColor("#ffffff"))
        pal.setColor(QPalette.ButtonText, QColor("#1f2328"))
        pal.setColor(QPalette.Highlight, QColor("#ddf4ff"))
        pal.setColor(QPalette.HighlightedText, QColor("#0550ae"))
        pal.setColor(QPalette.PlaceholderText, QColor("#57606a"))
    else:
        pal.setColor(QPalette.Window, QColor("#0d1117"))
        pal.setColor(QPalette.WindowText, QColor("#e6edf3"))
        pal.setColor(QPalette.Base, QColor("#161b22"))
        pal.setColor(QPalette.AlternateBase, QColor("#0d1117"))
        pal.setColor(QPalette.Text, QColor("#e6edf3"))
        pal.setColor(QPalette.Button, QColor("#21262d"))
        pal.setColor(QPalette.ButtonText, QColor("#e6edf3"))
        pal.setColor(QPalette.Highlight, QColor("#1f3a5f"))
        pal.setColor(QPalette.HighlightedText, QColor("#e6edf3"))
        pal.setColor(QPalette.PlaceholderText, QColor("#8b949e"))
    return pal


def main() -> None:
    if os.name == "nt":
        try:
            # Give the app its own taskbar identity so Windows uses the custom icon
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("HFRAnalyzer.UI.App")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(ICON_PATH))
    app.setStyle("Fusion")
    app.setPalette(_build_palette("dark"))
    app.setStyleSheet(DARK_QSS.replace("__ASSET_DIR__", ASSET_DIR))
    win = MainWindow()
    win.show()
    # Allow passing a video path directly via CLI arg (e.g., drag onto .bat)
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        win.start_analysis(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
