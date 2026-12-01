"""中文报告渲染。"""
from __future__ import annotations

from .model import Dataset, Interval, fmt_num
from .reconcile import (
    CAUSE_LABEL,
    DOWNTIME,
    KIND_LABEL,
    MISSING,
    ReconResult,
)


def _pct(err: float, truth: float) -> str:
    if abs(truth) < 1e-9:
        return "—"
    return f"{err / truth * 100:+.1f}%"


def render_scenario(ds: Dataset) -> str:
    lines = [
        "【场景设定】",
        f"  计量周期 {ds.period_len}s × {len(ds.periods)} 期，"
        f"计数器上报节拍 {ds.expected_cadence}s，"
        f"宿主机总量含 ≤{fmt_num(ds.overhead_max)} cpu·s/期 的未归属系统开销",
        "  宿主机 H1：常驻容器 B1（0.2 CPU）；H2：常驻容器 B2（0.3 CPU）",
        "  容器 C1（限额 1.0 CPU）真实时间线：",
        "    P1 [0,1200)      H1 运行 0.5 CPU                 → 600",
        "    P1 [1200,1500)   宕机后重启（计数器归零）         → 0      停机",
        "    P1 [1500,3300)   H1 运行                          → 900",
        "    P1 [3300,3360)   迁移 H1→H2，双端各上报一小段     → 15+15",
        "    P1 [3360,3600)   H2 运行，目的端周期汇总丢失      → 120    缺报",
        "    P2 [3600,3900)   H2 运行，读数断流                → 150    缺报（跨周期）",
        "    P2 [3900,6300)   H2 运行                          → 1200",
        "         其中 [4500,5400) Agent 缺报但计数器连续",
        "    P2 [6300,7200)   停机                             → 0      停机",
        "  真实合计：C1 P1 = 1650，C1 P2 = 1350",
        "  观测缺口：C1@H2 两期容器汇总丢失（周期末迁移，只剩源端汇总）；",
        "           C1@H2 计数器 [3360,3900)、[4500,5400) 断流；停机期间无读数。",
    ]
    return "\n".join(lines)


def render_naive(
    ds: Dataset,
    totals: dict[tuple[str, int], float],
    notes: list[str],
) -> str:
    lines = [
        "【对照：朴素方案 = 计数器差值直接相加】",
        f"  {'周期':<4}{'容器':<6}{'朴素结果':>10}{'真实值':>10}{'偏差':>10}{'偏差率':>9}",
    ]
    gt = ds.ground_truth.totals if ds.ground_truth else {}
    for (container, period) in sorted(gt):
        got = totals.get((container, period), 0.0)
        truth = gt[(container, period)]
        err = got - truth
        lines.append(
            f"  P{period + 1:<3}{container:<6}{fmt_num(got):>10}{fmt_num(truth):>10}"
            f"{fmt_num(err):>10}{_pct(err, truth):>9}"
        )
    lines.append("  病因：")
    for n in notes:
        lines.append(f"    · {n}")
    lines.append("    · 无读数窗口一律记 0：停机与缺报无从区分")
    return "\n".join(lines)


def _merged_blocks(result: ReconResult, container: str, period: int):
    """精确段合并相邻块，与未知窗口一起按时间排序输出。"""
    segs = sorted(
        (s for s in result.exact_segments
         if s.container == container and s.period == period),
        key=lambda s: s.t0,
    )
    blocks: list[tuple[int, int, str]] = []  # (t0, t1, text)
    acc: list | None = None  # [start, end, value]

    def flush() -> None:
        nonlocal acc
        if acc is not None:
            blocks.append((acc[0], acc[1], f"{fmt_num(acc[2])} 精确"))
            acc = None

    for s in segs:
        if s.note:
            flush()
            blocks.append((s.t0, s.t1, f"{fmt_num(s.value)} 精确（{s.note}）"))
        elif acc is not None and s.t0 == acc[1]:
            acc[1], acc[2] = s.t1, acc[2] + s.value
        else:
            flush()
            acc = [s.t0, s.t1, s.value]
    flush()
    for u in result.unknowns.values():
        if u.container == container and u.period == period:
            finding = next(
                (f for f in result.findings
                 if f.container == u.container and f.host == u.host
                 and f.t0 == u.t0 and f.t1 == u.t1),
                None,
            )
            label = CAUSE_LABEL[u.cause]
            if u.interval.is_point:
                text = f"{u.interval}（{label}，已被约束钉死"
            else:
                text = f"区间 {u.interval}（{label}"
            if finding is not None:
                text += f"，判定：{KIND_LABEL[finding.kind]}"
            text += "）"
            blocks.append((u.t0, u.t1, text))
    blocks.sort(key=lambda b: b[0])
    return blocks


def render_fixed(ds: Dataset, result: ReconResult) -> str:
    lines = ["【修复后：计数器 + 宿主机总量 + 迁移记录 三方对齐】"]
    gt = ds.ground_truth.totals if ds.ground_truth else {}

    lines.append("  对齐过程：")
    for e in result.events:
        lines.append(f"    · {e}")
    if result.warnings:
        lines.append("  告警：")
        for w in result.warnings:
            lines.append(f"    ! {w}")

    interesting = sorted(
        {c for c, _ in result.totals} - {"B1", "B2"}
    ) + ["B1", "B2"]
    for container in interesting:
        for period in ds.periods:
            total = result.totals.get((container, period))
            if total is None:
                continue
            truth = gt.get((container, period))
            mark = ""
            if truth is not None:
                mark = "  ✓ 包住真实值" if total.contains(truth) else "  ✗ 未包住真实值"
                truth_s = f"（真实 {fmt_num(truth)}）"
            else:
                truth_s = ""
            lines.append(
                f"  {container} P{period + 1} = {total} {truth_s}{mark}"
            )
            blocks = _merged_blocks(result, container, period)
            # 常驻容器数据太平，只展开有区间/注解的
            has_detail = any("区间" in t or "（" in t for _, _, t in blocks)
            if has_detail:
                for t0, t1, text in blocks:
                    lines.append(f"      [{t0},{t1}) {text}")

    lines.append("  停机 / 缺报判定：")
    for f in sorted(result.findings, key=lambda f: (f.period, f.t0)):
        lines.append(
            f"    [{f.t0},{f.t1}) {f.container}@{f.host} → {KIND_LABEL[f.kind]}：{f.detail}"
        )

    lines.append("  宿主机总量自洽（隐含系统开销应落在容差内）：")
    for (host, period), ov in sorted(result.overhead.items()):
        ok = ov.intersect(Interval(0.0, ds.overhead_max)) is not None
        lines.append(
            f"    {host} P{period + 1}：隐含开销 {ov} "
            f"{'✓ 在容差内' if ok else '✗ 超出容差'}"
            f"（容差 [0, {fmt_num(ds.overhead_max)}]）"
        )
    return "\n".join(lines)
