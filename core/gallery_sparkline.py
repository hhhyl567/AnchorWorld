"""gallery_sparkline —— 把 baseline 历史轨迹画成 gallery 卡片可嵌入的小 SVG。

Build25 加。补 [[stylemorphworld-build24-changes]] 的最后一步:归档 + CLI 之后,
gallery 卡片本身还看不到"从 Build21 首快照到今天怎么走的"。这里输出一段
inline SVG(≈80×18 viewBox),给 `_card_html` 拼进 `.badge` 一起显示。

设计:
- 纯函数 + 常量,`build_gallery.py` 只负责调 + 拼。不摸 dataclass、不 import UI。
- 输入是 `core.baseline_history.metric_trend()` 直接返回的 rows;不重复 parse。
- 少于 2 个有效点 → 返回空串,调用侧决定不渲染(单点画不出趋势,画了反而误导)。
- 颜色分类只用 CSS class 名(higher_worse / lower_worse / neutral),避免在这里
  写死颜色 —— `_HTML_TEMPLATE` 的 <style> 里跟 base-regress / base-improve
  同色调,保持视觉一致性。
"""

from __future__ import annotations

import html
from typing import Iterable, Optional


# 卡片上出哪些 metric 的 sparkline。direction 与 quality_gates 用同名字符串,
# 未来若加新 metric 就往这里追加一条即可。
SPARKLINE_METRICS: list[dict] = [
    {
        "metric": "morph_summary.centroid_drift_mean",
        "label": "drift trend",
        "direction": "higher_worse",
    },
    {
        "metric": "seam_signals.seam_delta_median",
        # seam_delta 越负 → seam 越"羽化"(edge_fade 越明显),Build18 起是好事
        "label": "seam Δ trend",
        "direction": "lower_worse",
    },
    # Build26: pointcount_ratio_min ——K=n morph tile 里"最贫瘠"tile 相对最富
    # anchor 的点数占比。掉下来 → morph tile 稀化(采样问题 / K 过大)。
    # gate 里就有 warn_below/fail_below,方向 lower_worse。
    {
        "metric": "morph_summary.pointcount_ratio_min",
        "label": "pt-ratio min",
        "direction": "lower_worse",
    },
]


# viewBox 常量。这个尺寸能塞进 badge 行内不撑破 12px 字号布局。
_W = 80
_H = 18
_PAD = 2   # 上下 padding,polyline 顶点不贴边


def _extract_pairs(rows: Iterable[dict]) -> list[tuple[str, float, bool]]:
    """从 metric_trend rows 里拿 (build_tag, value, is_current),丢掉 None。"""
    out: list[tuple[str, float, bool]] = []
    for r in rows or []:
        v = r.get("value") if isinstance(r, dict) else None
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        tag = str(r.get("build_tag") or "?")
        out.append((tag, fv, bool(r.get("is_current"))))
    return out


def _fmt_val(v: float) -> str:
    """4 sig fig,和 baseline_trend / eval_report 表现一致。"""
    return f"{v:.4g}"


def build_sparkline_svg(
    rows: list[dict],
    *,
    direction: str = "neutral",
    width: int = _W,
    height: int = _H,
) -> str:
    """Render a compact inline SVG sparkline.

    Empty / single-point / all-None → returns "".

    direction 只是 CSS class hint,画的坐标 / 顶点位置不受影响。higher_worse
    时最后一点在图形高位 = 红 dot,在低位 = 青 dot;lower_worse 反过来。这一层
    的语义交给 CSS,SVG 里就只贴 `dir-higher_worse` / `dir-lower_worse` / `dir-neutral`。
    """
    pts = _extract_pairs(rows)
    if len(pts) < 2:
        return ""

    values = [p[1] for p in pts]
    vmin, vmax = min(values), max(values)
    span = vmax - vmin
    # 全部一样值 → 画一条水平中线;不返回空,因为"多次跑都稳"本身是有用信号。
    y_range = max(1, height - 2 * _PAD)

    def _y(v: float) -> float:
        if span <= 1e-12:
            return height / 2.0
        # normalise 到 [0, 1],翻转 y(SVG 原点左上)。值大 → y 小 → 图形高处。
        norm = (v - vmin) / span
        return _PAD + (1.0 - norm) * y_range

    x_step = (width - 2 * _PAD) / (len(pts) - 1) if len(pts) > 1 else 0
    coords = [(_PAD + i * x_step, _y(v)) for i, v in enumerate(values)]

    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    last_x, last_y = coords[-1]

    # <title> 是 SVG 自带 tooltip(浏览器悬停即出),不是 HTML title 属性。
    # 每行一个 build,和 baseline_trend CLI 的文本表格对齐。current 加 *。
    tip_lines: list[str] = []
    for tag, v, is_cur in pts:
        marker = " *" if is_cur else ""
        tip_lines.append(f"{tag}{marker}: {_fmt_val(v)}")
    tip = html.escape("\n".join(tip_lines))

    dir_class = f"dir-{direction}" if direction else "dir-neutral"
    last_is_current = pts[-1][2]
    dot_class = "current-dot" if last_is_current else "last-dot"

    return (
        f'<svg class="spark-svg {dir_class}" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" preserveAspectRatio="none" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="trend">'
        f'<title>{tip}</title>'
        f'<polyline class="spark-line" points="{poly_pts}" '
        f'fill="none" stroke="currentColor" stroke-width="1.2" '
        f'vector-effect="non-scaling-stroke"/>'
        f'<circle class="{dot_class}" cx="{last_x:.1f}" cy="{last_y:.1f}" '
        f'r="1.8" fill="currentColor"/>'
        f'</svg>'
    )


def sparkline_rows_for_scene(
    history,
    scene: str,
    metrics: Optional[list[dict]] = None,
) -> dict[str, list[dict]]:
    """给某个 scene 抽 SPARKLINE_METRICS 里每个 metric 的 metric_trend rows。

    返回 `{metric_dotted: rows}`,rows 结构与 `core.baseline_history.metric_trend`
    完全一致(便于 manifest.json 直接吐)。history 空 → 返回 {}。
    """
    if not history:
        return {}
    # 延迟 import,避免 core 内部循环依赖(core.baseline_history 不 import 这个)
    from core.baseline_history import metric_trend

    metrics = metrics or SPARKLINE_METRICS
    out: dict[str, list[dict]] = {}
    for spec in metrics:
        key = spec["metric"]
        out[key] = metric_trend(history, scene, key)
    return out


__all__ = [
    "SPARKLINE_METRICS",
    "build_sparkline_svg",
    "sparkline_rows_for_scene",
]
