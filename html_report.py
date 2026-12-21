"""Self-contained HTML report renderer for HFR Analyzer."""

from __future__ import annotations

import base64
import html
import os
import re
from datetime import datetime
from typing import Sequence

from analyzer import (
    AnalysisResult,
    _chart_observations,
    _scene_evidence_observations,
    _scene_observations,
    format_ratio,
)


THEMES = {
    "dark": {
        "bg": "#0d1117",
        "card": "#161b22",
        "soft": "#21262d",
        "border": "#30363d",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "desc": "#c9d1d9",
        "code_bg": "#21262d",
        "code_fg": "#f0f6fc",
        "table_head": "#1c2430",
        "row_alt": "#0f141b",
        "green": "#3fb950",
        "yellow": "#d29922",
        "orange": "#f0883e",
        "amber": "#d29922",
        "gray": "#8b949e",
        "judge_bg": "#132338",
        "judge_border": "#58a6ff",
        "judge_fg": "#79c0ff",
        "shadow": "0 14px 34px rgba(0,0,0,.28)",
    },
    "light": {
        "bg": "#f6f8fa",
        "card": "#ffffff",
        "soft": "#f6f8fa",
        "border": "#d0d7de",
        "text": "#1f2328",
        "muted": "#57606a",
        "desc": "#24292f",
        "code_bg": "#f6f8fa",
        "code_fg": "#0550ae",
        "table_head": "#f6f8fa",
        "row_alt": "#fbfcfd",
        "green": "#1a7f37",
        "yellow": "#9a6700",
        "orange": "#bc4c00",
        "amber": "#9a6700",
        "gray": "#57606a",
        "judge_bg": "#ddf4ff",
        "judge_border": "#0969da",
        "judge_fg": "#0550ae",
        "shadow": "0 12px 28px rgba(31,35,40,.10)",
    },
}

_TOOLTIP_SCRIPT = r"""
<div id="hfr-tooltip" class="floating-tip" role="tooltip" aria-hidden="true"></div>
<script>
(function () {
  var tip = document.getElementById("hfr-tooltip");
  if (!tip) return;
  var active = null;
  function place(x, y) {
    var gap = 18, pad = 12;
    var w = tip.offsetWidth, h = tip.offsetHeight;
    var left = x + gap, top = y + gap;
    if (left + w > window.innerWidth - pad) left = x - w - gap;
    if (top + h > window.innerHeight - pad) top = y - h - gap;
    left = Math.max(pad, Math.min(left, window.innerWidth - w - pad));
    top = Math.max(pad, Math.min(top, window.innerHeight - h - pad));
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }
  function show(el, x, y) {
    active = el;
    tip.textContent = el.getAttribute("data-tip") || "";
    tip.classList.add("show");
    tip.setAttribute("aria-hidden", "false");
    place(x, y);
  }
  function hide() {
    active = null;
    tip.classList.remove("show");
    tip.setAttribute("aria-hidden", "true");
  }
  document.addEventListener("mouseover", function (e) {
    var el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (el) { show(el, e.clientX, e.clientY); }
    else if (active) { hide(); }
  });
  document.addEventListener("mousemove", function (e) {
    if (active) { place(e.clientX, e.clientY); }
  });
  document.addEventListener("mouseout", function (e) {
    if (active && !active.contains(e.relatedTarget)) { hide(); }
  });
  document.addEventListener("scroll", function () { if (active) hide(); }, true);
})();
</script>
"""


def _inline_md(text: str) -> str:
    """Convert the small Markdown subset used by analyzer observations to safe HTML."""
    s = html.escape(str(text))
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    return s


def _bullets(items: Sequence[str]) -> str:
    out = []
    for item in items:
        text = str(item).lstrip("- ").strip()
        m = re.search(r"\*\*判读\*\*\s*[：:]\s*", text)
        if m:
            basis = text[:m.start()].strip()
            verdict = text[m.end():].strip()
            basis_html = _inline_md(basis) if basis else ""
            out.append(
                '<li class="judge-item">'
                f'{basis_html}<div class="judgement"><span class="judgement-tag">判读</span>'
                f'<span class="judgement-text">{_inline_md(verdict)}</span></div></li>'
            )
        else:
            out.append(f"<li>{_inline_md(text)}</li>")
    return "\n".join(out)


def _tip_plain(tip: str) -> str:
    """Convert rich-text hover tips to multi-line plain text for the custom tooltip bubble."""
    s = re.sub(r"(?i)<br\s*/?>", "\n", str(tip or ""))
    s = re.sub(r"(?i)</(?:p|div|li|ul|ol|h[1-6])>", "\n", s)
    s = re.sub(r"(?s)<[^>]+>", "", s)
    s = html.unescape(s)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in s.splitlines()]
    return "\n".join(line for line in lines if line)


def _fmt_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    return f"{total // 60}分{total % 60:02d}秒"


def build_html_report(
    res: AnalysisResult,
    charts: Sequence[tuple],
    *,
    theme: str = "dark",
    verdict_style: tuple[str, str, str] | None = None,
    app_version: str = "",
    generated_at: datetime | None = None,
    scene_chart: tuple | None = None,
) -> str:
    """Build one standalone HTML document. Chart payloads are PNG bytes embedded as data URIs."""
    p = THEMES.get(theme, THEMES["dark"])
    code = res.verdict_code or "unknown"
    vbg, vborder, vfg = verdict_style or (p["card"], p["border"], p["text"])
    caveat_color = vfg if code in ("hybrid", "interp", "dup") else p["amber"]
    filename = os.path.basename(res.path) or "未命名视频"
    stamp = (generated_at or datetime.now().astimezone()).strftime("%Y-%m-%d %H:%M:%S %z")
    cfr = "CFR" if res.is_cfr else "VFR"
    codec = f"{res.codec} {res.profile}".strip()
    fps = f"{res.fps_nom:g} fps · {cfr}"

    facts = [
        ("分辨率", f"{res.width}×{res.height}", ""),
        ("标称帧率", fps, ""),
        ("平均码率", f"{res.bit_rate_mbps:.2f} Mbps", ""),
        ("时长 / 体积", f"{_fmt_duration(res.duration_sec)} · {res.file_size_mb:.0f} MB", ""),
        ("视频编码", codec, ""),
        ("像素格式 / 色彩", f"{res.pix_fmt} · {res.color_info}", ""),
        (
            "编码结构",
            f"miniGOP={res.mini_gop or '未知'} · 关键帧 {res.total_keyframes}",
            "miniGOP：编码器迷你 GOP（B 帧金字塔）周期长度，用于剥离编码器自身的码率 / 锐度周期；关键帧：全片视频关键帧总数，包含固定 GOP 关键帧与切点关键帧。",
        ),
        (
            "数据包总量",
            f"{res.total_packets:,} · 切点 {res.non_gop_keyframes}",
            "数据包总量：全片视频流数据包（帧）数量；切点：剔除固定间隔 GOP 关键帧后，用于近似镜头切点并参与关键帧周期 / 相位统计的关键帧数。未识别到固定 GOP 时，切点数等于全部关键帧数。",
        ),
    ]
    def _fact_card(item: tuple[str, str, str]) -> str:
        k, v, tip = item
        tip_attr = f' data-tip="{html.escape(tip, quote=True)}"' if tip else ""
        return (
            f'<div class="fact"{tip_attr}><div class="fact-k">{html.escape(k)}</div>'
            f'<div class="fact-v">{html.escape(v)}</div></div>'
        )

    fact_cards = "\n".join(_fact_card(item) for item in facts)

    verdict_block = (
        f'<section class="verdict" style="--vbg:{vbg};--vb:{vborder};--vf:{vfg}">'
        f'<div class="verdict-head"><h2>{html.escape(res.verdict_title)}</h2>'
        f'<span class="confidence">置信度：{html.escape(res.verdict_confidence)}</span></div>'
        f'<p class="verdict-desc">{html.escape(res.verdict_explanation)}</p>'
        + (
            f'<p class="caveat" style="color:{caveat_color}"><strong>提示：</strong>{html.escape(res.verdict_caveat)}</p>'
            if res.verdict_caveat
            else ""
        )
        + "</section>"
    )

    composition_block = ""
    if code == "hybrid":
        parts = [
            ("原生高帧特征段", float(res.win_active_pct), p["green"], "包筛查干净、帧间连续对称的动态段"),
            ("混合过渡段", float(res.win_mixed_pct), p["yellow"], "存在部分单侧极小包集中的窗口"),
            ("25 fps 重复帧段", float(res.win_heavy_dup_pct), p["orange"], "一侧高度集中为极小包的重度单侧聚集段"),
            ("其他", float(res.win_other_pct), p["gray"], "静止/黑场、低运动或包形态不适合判断的窗口"),
        ]
        bars, legend = [], []
        for label, val, color, desc in parts:
            val = max(0.0, min(100.0, val))
            if val > 0:
                txt = f"{val:.0f}%" if val >= 8 else ""
                bars.append(
                    f'<div class="seg" style="width:{val:.2f}%;background:{color}" data-tip="{html.escape(label)} ≈ {val:.1f}%。{html.escape(desc)}">{txt}</div>'
                )
            legend.append(
                f'<div class="legend-item"><span class="dot" style="background:{color}"></span>'
                f'<div><div class="legend-label">{html.escape(label)} <b>≈{val:.1f}%</b></div>'
                f'<div class="legend-desc">{html.escape(desc)}</div></div></div>'
            )
        composition_block = (
            '<section class="card"><div class="section-head"><h2>混合构成估计</h2>'
            '<span class="note">全片 2s 窗口包筛查的段占比 · 非逐帧真值</span></div>'
            f'<div class="stackbar">{"".join(bars)}</div>'
            f'<div class="legend">{"".join(legend)}</div>'
            '<p class="fineprint">深度像素抽检的确认段数属于定向抽样证据，因优先抽检疑似窗口，不等同于全片比例；精确逐帧比例需全片解码判别。</p>'
            "</section>"
        )

    def _figure_html(idx: int, item: tuple) -> str:
        caption, png = item[0], item[1]
        tip_text = _tip_plain(item[2]) if len(item) > 2 else ""
        tip_attr = f' data-tip="{html.escape(tip_text, quote=True)}"' if tip_text else ""
        b64 = base64.b64encode(png).decode("ascii")
        return (
            f'<figure><img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}"{tip_attr}>'
            f'<figcaption><span><span class="fig-no">图 {idx}</span>{html.escape(caption)}</span>'
            '<span class="tip-hint">悬停图片查看说明</span></figcaption></figure>'
        )

    figures = [_figure_html(idx, item) for idx, item in enumerate(charts, 1)]
    charts_block = (
        '<section class="section"><div class="section-head"><h2>图表总览</h2></div>'
        f'<div class="charts-grid">{"".join(figures)}</div></section>'
    )

    observations = _chart_observations(res)
    obs_block = (
        '<section class="card"><div class="section-head"><h2>关键帧、相位与数据包判读</h2></div>'
        f'<ul class="obs">{_bullets(observations)}</ul></section>'
    )

    scene_block = ""
    if res.scenes:
        hz = f"{res.suspected_source_fps or 25.0:g}"
        scene_headers = [
            ("时间点", "抽样场景在视频中的起始位置（mm:ss），每段约 5 秒。"),
            ("像素判定", "深度分析解码场景后判定的保持类型：奇数帧保持 / 偶数帧保持表示确认存在交替重复；2:3 下拉保持表示 5 帧周期中多个模 5 槽位保持（23.976→59.94 常见）；未确认保持表示该段未达到保持阈值。"),
            ("低差异帧 (<0.05)", "该场景中相邻帧灰度平均差 MAE < 0.05 的帧差数量 / 总帧差数量，不等于重复帧。数值偏高（如约一半）可能是交替保持，也可能只是静止/低运动画面（静止画面会连续几十帧近零差）；需结合偶/奇差异与保持判定区分。"),
            ("MAE 偶/奇比", "偶数帧与奇数帧（作为后一帧）相对前一帧的平均绝对差之比。接近 1（约 0.85–1.15）表示奇偶运动量对称；显著偏小或偏大提示某一奇偶位置几乎保持前帧。"),
            ("Lap diff 比", "偶、奇帧间高频拉普拉斯（Laplacian）变化量之比。接近 1 表示高频细节的帧间节奏对称；该指标受转场、闪光和压缩影响，仅作辅助。"),
            ("Lin-res 比", "偶、奇帧相对前后帧线性平均的残差之比。接近 1 表明没有系统的线性混合或插值偏向；显著偏离仅作线索，需排除闪光、频闪等干扰。"),
            ("MAE SNR", f"帧间运动量 MAE 序列在疑似源频率 {hz} Hz 的 FFT 信噪比。SNR 越高说明该频率节奏越明显；达到 2.5x 及以上可能来自重复帧、补帧节奏或频闪，需结合像素判定与偶/奇比解读。"),
            ("锐度偶/奇比", "偶、奇帧空间锐度（拉普拉斯方差）中位数之比。受编码器 miniGOP QP 分层影响，偶/奇差 2%–8% 可能属于正常编码现象，需结合其他指标判断。"),
            ("锐度 SNR", f"空间锐度序列在疑似源频率 {hz} Hz 的 FFT 信噪比。编码器 miniGOP 自身会产生明显周期峰，不能单独作为补帧依据，应结合像素判定、MAE 偶/奇比等综合解读。"),
        ]
        header_html = "".join(
            f'<th data-tip="{html.escape(tip, quote=True)}">{html.escape(label)}</th>' for label, tip in scene_headers
        )
        rows = []
        for s in res.scenes:
            mm, ss = divmod(int(s.start_sec), 60)
            fft_mae, fft_sharp, _ = s.fft_at(float(res.suspected_source_fps or 25.0))
            kind = getattr(s, "hold_kind", "")
            if kind == "odd":
                pill = '<span class="pill hold">奇数帧保持</span>'
            elif kind == "even":
                pill = '<span class="pill hold">偶数帧保持</span>'
            elif kind == "pulldown":
                pill = '<span class="pill hold">2:3 下拉保持</span>'
            else:
                pill = '<span class="pill clean">未确认保持</span>'
            rows.append(
                "<tr>"
                f"<td><b>{mm:02d}:{ss:02d}</b></td><td>{pill}</td>"
                f"<td>{s.dup_lt_005}/{s.n_frames - 1}</td>"
                f"<td>{format_ratio(s.mae_ratio)}</td><td>{format_ratio(s.lap_diff_ratio)}</td><td>{format_ratio(s.lin_res_ratio)}</td>"
                f"<td>{fft_mae:.2f}x</td><td>{format_ratio(s.sharp_ratio)}</td><td>{fft_sharp:.2f}x</td>"
                "</tr>"
            )
        scene_obs = _scene_observations(res)
        evidence_obs = _scene_evidence_observations(res)
        evidence_block = ""
        if scene_chart or evidence_obs:
            evidence_figure = _figure_html(len(charts) + 1, scene_chart) if scene_chart else ""
            evidence_block = (
                '<div class="scene-evidence">'
                '<div class="subhead"><h3>抽样场景像素证据</h3>'
                '<span class="note">源帧率探针 vs 相邻探针 · 逐段 SNR</span></div>'
                f'{evidence_figure}'
                f'<ul class="obs small">{_bullets(evidence_obs)}</ul>'
                '</div>'
            )
        scene_block = (
            '<section class="card"><div class="section-head"><h2>动态片段像素抽检</h2>'
            f'<span class="note">{len(res.scenes)} 段 · 源频率 {html.escape(hz)} Hz</span></div>'
            f'{evidence_block}'
            '<div class="table-wrap"><table><thead><tr>'
            f"{header_html}"
            "</tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div>"
            f'<ul class="obs small">{_bullets(scene_obs)}</ul>'
            "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HFR Analyzer 报告 · {html.escape(filename)}</title>
<style>
:root{{color-scheme:{theme};}}
*{{box-sizing:border-box;}}
body{{margin:0;background:{p['bg']};color:{p['text']};font-family:"Segoe UI","Microsoft YaHei UI","PingFang SC","Noto Sans CJK SC",sans-serif;line-height:1.65;}}
.wrap{{max-width:1180px;margin:0 auto;padding:34px 24px 42px;}}
.top{{display:flex;justify-content:space-between;align-items:flex-start;gap:24px;margin-bottom:20px;}}
.eyebrow{{font-size:12px;letter-spacing:.16em;font-weight:700;color:{p['muted']};margin-bottom:6px;}}
h1{{font-size:25px;line-height:1.35;margin:0;word-break:break-all;}}
.meta{{color:{p['muted']};font-size:13px;margin-top:8px;}}
.verdict{{background:var(--vbg);border:1px solid var(--vb);border-radius:14px;padding:20px 22px;box-shadow:{p['shadow']};}}
.verdict-head{{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;}}
.verdict h2{{margin:0;color:var(--vf);font-size:21px;line-height:1.4;}}
.confidence{{flex:none;color:var(--vf);border:1px solid var(--vb);border-radius:9px;padding:4px 12px;font-weight:600;font-size:13px;}}
.verdict-desc{{margin:12px 0 0;color:{p['desc']};font-size:14px;}}
.caveat{{margin:10px 0 0;font-size:12.5px;}}
.facts{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:16px;}}
.fact,.card{{background:{p['card']};border:1px solid {p['border']};border-radius:12px;}}
.fact{{padding:12px 14px;min-width:0;}}
.fact[data-tip]{{cursor:help;}}
.fact[data-tip]:hover{{border-color:{p['judge_border']};}}
.fact[data-tip] .fact-k{{text-decoration:underline dotted;text-decoration-thickness:1px;text-underline-offset:4px;}}
.fact-k{{font-size:11.5px;color:{p['muted']};margin-bottom:3px;}}
.fact-v{{font-size:13.5px;font-weight:600;word-break:break-word;}}
.card{{padding:18px 20px;margin-top:16px;box-shadow:{p['shadow']};}}
.section{{margin-top:24px;}}
.section-head{{display:flex;justify-content:space-between;align-items:baseline;gap:14px;margin-bottom:10px;}}
.section-head h2{{margin:0;font-size:17px;}}
.note{{font-size:12px;color:{p['muted']};}}
.stackbar{{display:flex;height:30px;border-radius:8px;overflow:hidden;background:{p['soft']};border:1px solid {p['border']};}}
.seg{{display:flex;align-items:center;justify-content:center;min-width:0;color:#fff;font-size:11px;font-weight:700;text-shadow:0 1px 2px rgba(0,0,0,.35);}}
.seg[data-tip]{{cursor:help;}}
.legend{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 20px;margin-top:14px;}}
.legend-item{{display:flex;gap:10px;align-items:flex-start;}}
.dot{{width:11px;height:11px;border-radius:50%;margin-top:6px;flex:none;}}
.legend-label b{{margin-left:5px;}}
.legend-desc{{font-size:12px;color:{p['muted']};}}
.fineprint{{font-size:12px;color:{p['muted']};margin:12px 0 0;}}
.charts-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;}}
 .scene-evidence{{margin-top:4px;margin-bottom:14px;}}
.subhead{{display:flex;justify-content:space-between;align-items:baseline;gap:14px;margin-bottom:8px;}}
.subhead h3{{margin:0;font-size:15px;}}
.scene-evidence figure{{margin-top:4px;box-shadow:none;}}
figure{{margin:0;background:{p['card']};border:1px solid {p['border']};border-radius:12px;overflow:hidden;box-shadow:{p['shadow']};}}
figure img{{display:block;width:100%;height:auto;}}
figcaption{{padding:9px 12px;border-top:1px solid {p['border']};color:{p['muted']};font-size:12px;display:flex;justify-content:space-between;align-items:center;gap:12px;}}
.fig-no{{display:inline-block;margin-right:8px;color:{p['text']};font-weight:700;}}
.tip-hint{{color:{p['muted']};font-size:11px;white-space:nowrap;opacity:.85;}}
.obs{{margin:6px 0 0;padding-left:20px;color:{p['desc']};font-size:13.5px;}}
.obs li{{margin:7px 0;}}
.obs.small{{font-size:12.5px;}}
.judgement{{display:flex;align-items:flex-start;gap:8px;margin-top:5px;padding:6px 10px;border-left:3px solid {p['judge_border']};border-radius:0 7px 7px 0;background:{p['judge_bg']};color:{p['judge_fg']};font-weight:600;line-height:1.55;}}
.judgement-tag{{flex:none;border:1px solid {p['judge_border']};border-radius:999px;padding:0 7px;font-size:11px;line-height:18px;margin-top:1px;color:{p['judge_fg']};}}
.judgement-text{{min-width:0;}}
code{{background:{p['code_bg']};color:{p['code_fg']};padding:1px 5px;border-radius:4px;font-family:Consolas,"Cascadia Mono",monospace;font-size:.92em;}}
 .scene-evidence + .table-wrap{{margin-top:14px;}}
 .table-wrap{{overflow-x:auto;}}
table{{width:100%;border-collapse:collapse;font-size:12.5px;min-width:820px;}}
th{{text-align:left;color:{p['muted']};font-weight:600;background:{p['table_head']};padding:8px 10px;border-bottom:1px solid {p['border']};white-space:nowrap;}}
th[data-tip]{{cursor:help;text-decoration:underline dotted;text-decoration-thickness:1px;text-underline-offset:4px;}}
th[data-tip]:hover{{color:{p['text']};}}
figure img[data-tip]{{cursor:help;}}
.floating-tip{{position:fixed;z-index:9999;display:none;max-width:min(560px,calc(100vw - 24px));padding:12px 15px;background:{p['card']};color:{p['text']};border:1px solid {p['judge_border']};border-left:4px solid {p['judge_border']};border-radius:10px;box-shadow:{p['shadow']};font-size:15px;line-height:1.65;font-weight:500;white-space:pre-line;overflow-wrap:anywhere;pointer-events:none;}}
.floating-tip.show{{display:block;}}
td{{padding:8px 10px;border-bottom:1px solid {p['border']};white-space:nowrap;}}
tbody tr:nth-child(even){{background:{p['row_alt']};}}
.pill{{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11.5px;font-weight:600;}}
.pill.hold{{background:var(--vbg);color:var(--vf);border:1px solid var(--vb);}}
.pill.clean{{background:{p['soft']};color:{p['muted']};border:1px solid {p['border']};}}
footer{{margin-top:24px;padding-top:14px;border-top:1px solid {p['border']};display:flex;justify-content:flex-end;gap:16px;color:{p['muted']};font-size:12px;}}
@media(max-width:840px){{.facts{{grid-template-columns:repeat(2,minmax(0,1fr));}}.charts-grid{{grid-template-columns:1fr;}}.verdict-head{{display:block;}}.confidence{{display:inline-block;margin-top:10px;}}}}
@media(max-width:540px){{.facts,.legend{{grid-template-columns:1fr;}}.wrap{{padding:22px 14px 30px;}}footer{{display:block;text-align:right;}}}}
@media print{{body{{-webkit-print-color-adjust:exact;print-color-adjust:exact;}}.wrap{{max-width:none;padding:0;}}.card,.fact,figure,.verdict{{box-shadow:none;break-inside:avoid;}}}}
</style>
</head>
<body style="--vbg:{vbg};--vb:{vborder};--vf:{vfg}">
<div class="wrap">
<header class="top">
  <div><div class="eyebrow">HFR ANALYZER · 高帧率视频分析报告</div><h1>{html.escape(filename)}</h1>
  <div class="meta">生成时间：{html.escape(stamp)}</div></div>
</header>
{verdict_block}
<section class="facts">{fact_cards}</section>
{composition_block}
{charts_block}
{obs_block}
{scene_block}
<footer><span>HFR Analyzer v{html.escape(app_version or "-")}</span></footer>
</div>
{_TOOLTIP_SCRIPT}
</body>
</html>
"""
