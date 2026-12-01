"""修复方案：对齐进程计数器、宿主机总量与容器迁移记录。

计量原则：
- 计数器连续段 → 精确值；
- 重启归零 / 迁移换机 / 周期末缺报造成的缺口 → 区间，并用两类外部约束收紧：
  1. 容器周期汇总（若该 (容器, 宿主机, 周期) 的汇总还在）；
  2. 宿主机总量残差（总量 − 已知容器 − 系统开销上界）；
- 跨周期差值拆成两个联立未知量，绝不错归到单一周期；
- 最后按残差与开销容差的关系区分「停机」与「单纯缺报」。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .model import EPS, CounterSample, Dataset, Interval, MigrationRecord, fmt_num

# ---- 未知窗口成因 ----
RESET_GAP = "RESET_GAP"                # 重启归零造成的缺口
PERIOD_END_TAIL = "PERIOD_END_TAIL"    # 直到周期末都再无读数
PERIOD_START_HEAD = "PERIOD_START_HEAD"  # 周期开始时无读数
MID_GAP = "MID_GAP"                    # 归属期中段缺口
STRADDLE_PRE = "STRADDLE_PRE"          # 跨周期差值的前半段
STRADDLE_POST = "STRADDLE_POST"        # 跨周期差值的后半段

CAUSE_LABEL = {
    RESET_GAP: "重启归零缺口",
    PERIOD_END_TAIL: "周期末缺报",
    PERIOD_START_HEAD: "周期初缺报",
    MID_GAP: "中段缺报",
    STRADDLE_PRE: "跨周期差值·前半",
    STRADDLE_POST: "跨周期差值·后半",
}

# ---- 结论类别 ----
DOWNTIME = "DOWNTIME"            # 停机一致：残差可被系统开销解释
MISSING = "MISSING"              # 缺报：容器在运行，存在无归属用量
INDETERMINATE = "INDETERMINATE"  # 现有约束无法区分

KIND_LABEL = {
    DOWNTIME: "停机（一致）",
    MISSING: "缺报（容器在跑）",
    INDETERMINATE: "无法区分",
}


@dataclass
class Run:
    """一段计数器连续未归零的读数序列。"""

    container: str
    host: str
    samples: list[CounterSample]
    explained_by: MigrationRecord | None = None  # 新计数器是否被迁移记录解释

    @property
    def start_ts(self) -> int:
        return self.samples[0].ts

    @property
    def end_ts(self) -> int:
        return self.samples[-1].ts

    @property
    def first_value(self) -> float:
        return self.samples[0].cpu_seconds


@dataclass
class ExactSegment:
    """计数器连续段：用量精确已知。"""

    container: str
    host: str
    period: int
    t0: int
    t1: int
    value: float
    note: str = ""


@dataclass
class Unknown:
    """未知窗口：用量只能给区间。"""

    key: str
    container: str
    host: str
    period: int
    t0: int
    t1: int
    cause: str
    interval: Interval
    note: str = ""


@dataclass
class _Equality:
    """sum(keys) == target"""

    keys: tuple[str, ...]
    target: float
    label: str


@dataclass
class _RangeSum:
    """lo <= sum(keys) <= hi"""

    keys: tuple[str, ...]
    lo: float
    hi: float
    label: str


@dataclass
class Finding:
    """对某个未知窗口的判定结论。"""

    container: str
    host: str
    period: int
    t0: int
    t1: int
    kind: str  # DOWNTIME / MISSING / INDETERMINATE
    interval: Interval
    detail: str


@dataclass
class ReconResult:
    totals: dict[tuple[str, int], Interval]  # (container, period) -> 用量区间
    exact_segments: list[ExactSegment]
    unknowns: dict[str, Unknown]
    findings: list[Finding]
    events: list[str]        # 对齐过程中识别出的事件（重启/迁移/断流…）
    warnings: list[str]      # 数据不自洽告警
    overhead: dict[tuple[str, int], Interval]  # (host, period) -> 隐含开销估计
    runs: list[Run]


# ---------------------------------------------------------------------------
# 第一步：按计数器归零切分 Run，并用迁移记录佐证
# ---------------------------------------------------------------------------


def _build_runs(ds: Dataset) -> tuple[list[Run], list[str]]:
    events: list[str] = []
    by_ch: dict[tuple[str, str], list[CounterSample]] = {}
    for s in ds.samples:
        by_ch.setdefault((s.container, s.host), []).append(s)

    runs: list[Run] = []
    cad = ds.expected_cadence
    for (container, host), samples in sorted(by_ch.items()):
        samples.sort(key=lambda s: s.ts)
        current: list[CounterSample] = []
        for s in samples:
            if current and s.cpu_seconds < current[-1].cpu_seconds - EPS:
                explained = any(
                    m.container == container
                    and m.dst == host
                    and m.window_start - cad <= s.ts <= m.window_end + cad
                    for m in ds.migrations
                )
                runs.append(Run(container, host, current))
                if explained:
                    events.append(
                        f"{container}@{host} 计数器 {current[-1].cpu_seconds:.0f}→{s.cpu_seconds:.0f}"
                        f" @t={s.ts}：有迁移记录佐证，属迁移换机"
                    )
                else:
                    events.append(
                        f"{container}@{host} 计数器 {current[-1].cpu_seconds:.0f}→{s.cpu_seconds:.0f}"
                        f" @t={s.ts}：无迁移记录，判定为重启归零"
                    )
                current = []
            current.append(s)
        if current:
            runs.append(Run(container, host, current))

    # 新宿主机上首次出现的计数器，查迁移记录佐证
    for run in runs:
        for m in ds.migrations:
            if (
                m.container == run.container
                and m.dst == run.host
                and m.window_start - cad <= run.start_ts <= m.window_end + cad
            ):
                run.explained_by = m
                events.append(
                    f"{run.container}@{run.host} 新计数器自 t={run.start_ts} 起步："
                    f"迁移记录 {m.src}→{m.dst} 窗口[{m.window_start},{m.window_end}] 佐证，"
                    f"非重启"
                )
    return runs, events


# ---------------------------------------------------------------------------
# 第二步：连续段出精确值；跨周期差值拆成联立未知量
# ---------------------------------------------------------------------------


def _extract_segments(
    ds: Dataset, runs: list[Run]
) -> tuple[list[ExactSegment], dict[str, Unknown], list[_Equality], list[str]]:
    exact: list[ExactSegment] = []
    unknowns: dict[str, Unknown] = {}
    equalities: list[_Equality] = []
    events: list[str] = []
    uid = 0

    for run in runs:
        limit = ds.cpu_limits.get(run.container, 1.0)
        for prev, cur in zip(run.samples, run.samples[1:]):
            delta = cur.cpu_seconds - prev.cpu_seconds
            p0 = prev.ts // ds.period_len
            # 段 [t0,t1) 属于周期 p 当且仅当 t0 与 t1-1 同周期；
            # 只有 t0 < B < t1（B 为周期边界）才算跨周期，
            # t1 恰好落在边界上不算（如节拍对齐的常驻容器）。
            p_end = (cur.ts - 1) // ds.period_len
            if p_end == p0:
                note = ""
                if cur.ts - prev.ts > ds.expected_cadence:
                    gap = cur.ts - prev.ts
                    note = f"缺报 {gap}s，但计数器连续，差值仍精确"
                    events.append(
                        f"{run.container}@{run.host} [{prev.ts},{cur.ts}) 上报断流 {gap}s，"
                        f"计数器连续 → 精确补齐 {fmt_num(delta)}"
                    )
                exact.append(
                    ExactSegment(run.container, run.host, p0, prev.ts, cur.ts, delta, note)
                )
            else:
                if p_end != p0 + 1:
                    raise ValueError("暂不支持跨多个周期的计数器差值")
                boundary = (p0 + 1) * ds.period_len
                assert prev.ts < boundary < cur.ts
                pre_key, post_key = f"s{uid}", f"s{uid + 1}"
                uid += 2
                unknowns[pre_key] = Unknown(
                    pre_key, run.container, run.host, p0, prev.ts, boundary,
                    STRADDLE_PRE, Interval(0.0, (boundary - prev.ts) * limit),
                )
                unknowns[post_key] = Unknown(
                    post_key, run.container, run.host, p_end, boundary, cur.ts,
                    STRADDLE_POST, Interval(0.0, (cur.ts - boundary) * limit),
                )
                equalities.append(
                    _Equality(
                        (pre_key, post_key), delta,
                        f"计数器差值 [{prev.ts},{cur.ts})={fmt_num(delta)} 跨周期，拆分联立",
                    )
                )
                events.append(
                    f"{run.container}@{run.host} 差值 {fmt_num(delta)} 横跨周期边界 "
                    f"t={boundary}：拆为两个联立区间，不错归单一周期"
                )
    return exact, unknowns, equalities, events


# ---------------------------------------------------------------------------
# 第三步：按调度归属找出所有「应有数据而没有」的窗口
# ---------------------------------------------------------------------------


def _placement_windows(
    ds: Dataset,
    runs: list[Run],
    exact: list[ExactSegment],
    unknowns: dict[str, Unknown],
) -> list[str]:
    events: list[str] = []
    covered: dict[tuple[str, str, int], list[tuple[int, int]]] = {}
    for seg in exact:
        covered.setdefault((seg.container, seg.host, seg.period), []).append((seg.t0, seg.t1))
    for u in unknowns.values():
        covered.setdefault((u.container, u.host, u.period), []).append((u.t0, u.t1))

    runs_by_ch: dict[tuple[str, str], list[Run]] = {}
    for r in runs:
        runs_by_ch.setdefault((r.container, r.host), []).append(r)

    uid = 0
    for pl in ds.placements:
        limit = ds.cpu_limits.get(pl.container, 1.0)
        for p in ds.periods:
            p0, p1 = ds.period_bounds(p)
            w0, w1 = max(pl.start, p0), min(pl.end, p1)
            if w0 >= w1:
                continue
            spans = sorted(
                (max(a, w0), min(b, w1))
                for a, b in covered.get((pl.container, pl.host, p), [])
                if b > w0 and a < w1
            )
            gaps: list[tuple[int, int]] = []
            cursor = w0
            for a, b in spans:
                if a > cursor:
                    gaps.append((cursor, a))
                cursor = max(cursor, b)
            if cursor < w1:
                gaps.append((cursor, w1))

            for g0, g1 in gaps:
                ch_runs = runs_by_ch.get((pl.container, pl.host), [])
                next_run = next((r for r in ch_runs if r.start_ts == g1), None)
                prev_run = next((r for r in ch_runs if r.end_ts == g0), None)
                if prev_run is not None and next_run is not None:
                    cause, lo = RESET_GAP, next_run.first_value
                elif g1 == p1:
                    cause, lo = PERIOD_END_TAIL, 0.0
                elif g0 == p0:
                    cause, lo = PERIOD_START_HEAD, 0.0
                else:
                    cause, lo = MID_GAP, 0.0
                key = f"g{uid}"
                uid += 1
                unknowns[key] = Unknown(
                    key, pl.container, pl.host, p, g0, g1, cause,
                    Interval(lo, (g1 - g0) * limit),
                )
                events.append(
                    f"{pl.container}@{pl.host} [{g0},{g1}) 归属期内无任何读数"
                    f"（{CAUSE_LABEL[cause]}）→ 留区间待约束"
                )
    return events


# ---------------------------------------------------------------------------
# 第四步：外部约束 —— 容器周期汇总 + 宿主机总量残差
# ---------------------------------------------------------------------------


def _summary_constraints(
    ds: Dataset,
    exact: list[ExactSegment],
    unknowns: dict[str, Unknown],
    warnings: list[str],
) -> list[_Equality]:
    exact_sum: dict[tuple[str, str, int], float] = {}
    for seg in exact:
        k = (seg.container, seg.host, seg.period)
        exact_sum[k] = exact_sum.get(k, 0.0) + seg.value

    equalities: list[_Equality] = []
    for summ in ds.summaries:
        scope = (summ.container, summ.host, summ.period)
        keys = tuple(
            u.key for u in unknowns.values()
            if (u.container, u.host, u.period) == scope
        )
        known = exact_sum.get(scope, 0.0)
        if keys:
            equalities.append(
                _Equality(
                    keys, summ.cpu_seconds - known,
                    f"周期汇总 {summ.container}@{summ.host} "
                    f"P{summ.period + 1}={fmt_num(summ.cpu_seconds)}",
                )
            )
        elif abs(known - summ.cpu_seconds) > EPS:
            warnings.append(
                f"汇总与计数器不符：{summ.container}@{summ.host} P{summ.period + 1}"
                f" 汇总 {fmt_num(summ.cpu_seconds)} vs 计数器 {fmt_num(known)}"
            )
    return equalities


def _host_constraints(
    ds: Dataset,
    exact: list[ExactSegment],
    unknowns: dict[str, Unknown],
) -> list[_RangeSum]:
    exact_by_hp: dict[tuple[str, int], float] = {}
    for seg in exact:
        k = (seg.host, seg.period)
        exact_by_hp[k] = exact_by_hp.get(k, 0.0) + seg.value

    ranges: list[_RangeSum] = []
    for ht in ds.host_totals:
        keys = tuple(
            u.key for u in unknowns.values()
            if (u.host, u.period) == (ht.host, ht.period)
        )
        if not keys:
            continue
        known = exact_by_hp.get((ht.host, ht.period), 0.0)
        ranges.append(
            _RangeSum(
                keys,
                ht.cpu_seconds - ds.overhead_max - known,
                ht.cpu_seconds - known,
                f"宿主机总量 {ht.host} P{ht.period + 1}={fmt_num(ht.cpu_seconds)}"
                f"（残差须扣除 ≤{fmt_num(ds.overhead_max)} 系统开销）",
            )
        )
    return ranges


# ---------------------------------------------------------------------------
# 第五步：区间约束传播至不动点
# ---------------------------------------------------------------------------


def _propagate(
    unknowns: dict[str, Unknown],
    equalities: list[_Equality],
    ranges: list[_RangeSum],
    warnings: list[str],
) -> None:
    def narrow(key: str, bound: Interval, label: str) -> bool:
        u = unknowns[key]
        new = u.interval.intersect(bound)
        if new is None:
            warnings.append(
                f"约束不自洽：{u.container}@{u.host} [{u.t0},{u.t1}) 与「{label}」无交集"
            )
            return False
        if new.hi - new.lo < u.interval.hi - u.interval.lo - EPS:
            u.interval = new
            return True
        return False

    for _ in range(200):
        changed = False
        for eq in equalities:
            for k in eq.keys:
                others = Interval.point(0.0)
                for k2 in eq.keys:
                    if k2 != k:
                        others = others + unknowns[k2].interval
                changed |= narrow(k, Interval.point(eq.target) - others, eq.label)
        for rg in ranges:
            for k in rg.keys:
                lo = rg.lo - sum(
                    unknowns[k2].interval.hi for k2 in rg.keys if k2 != k
                )
                hi = rg.hi - sum(
                    unknowns[k2].interval.lo for k2 in rg.keys if k2 != k
                )
                if lo > hi + EPS:
                    warnings.append(f"约束不自洽：「{rg.label}」上下界颠倒")
                    continue
                changed |= narrow(k, Interval(lo, hi), rg.label)
        if not changed:
            return
    warnings.append("区间传播未收敛（达到迭代上限）")


# ---------------------------------------------------------------------------
# 汇总、开销自洽、停机/缺报判定
# ---------------------------------------------------------------------------


def _classify(ds: Dataset, unknowns: dict[str, Unknown]) -> list[Finding]:
    findings: list[Finding] = []
    for u in unknowns.values():
        if u.interval.lo > EPS:
            kind = MISSING
            detail = (
                f"宿主机残差中至少有 {fmt_num(u.interval.lo)} 无法被已知容器和系统开销解释："
                f"容器在运行但上报缺失"
            )
        elif u.interval.hi <= ds.overhead_max + EPS:
            kind = DOWNTIME
            detail = (
                f"残差 ≤{fmt_num(u.interval.hi)}，可被系统开销"
                f"（≤{fmt_num(ds.overhead_max)}）完全解释：与停机一致"
            )
        else:
            kind = INDETERMINATE
            detail = "残差超出开销容差但下界为 0，现有约束不足以区分停机与缺报"
        findings.append(
            Finding(u.container, u.host, u.period, u.t0, u.t1, kind, u.interval, detail)
        )
    return findings


def reconcile(ds: Dataset) -> ReconResult:
    warnings: list[str] = []

    runs, events = _build_runs(ds)
    exact, unknowns, equalities, ev = _extract_segments(ds, runs)
    events += ev
    events += _placement_windows(ds, runs, exact, unknowns)
    equalities += _summary_constraints(ds, exact, unknowns, warnings)
    ranges = _host_constraints(ds, exact, unknowns)
    _propagate(unknowns, equalities, ranges, warnings)

    # 容器级周期总量 = 精确段 + 未知窗口区间
    totals: dict[tuple[str, int], Interval] = {}
    for seg in exact:
        k = (seg.container, seg.period)
        totals[k] = totals.get(k, Interval.point(0.0)) + Interval.point(seg.value)
    for u in unknowns.values():
        k = (u.container, u.period)
        totals[k] = totals.get(k, Interval.point(0.0)) + u.interval

    # 宿主机总量自洽性：隐含系统开销必须落在 [0, overhead_max]
    exact_by_hp: dict[tuple[str, int], float] = {}
    for seg in exact:
        k = (seg.host, seg.period)
        exact_by_hp[k] = exact_by_hp.get(k, 0.0) + seg.value
    overhead: dict[tuple[str, int], Interval] = {}
    for ht in ds.host_totals:
        k = (ht.host, ht.period)
        residual = Interval.point(ht.cpu_seconds - exact_by_hp.get(k, 0.0))
        for u in unknowns.values():
            if (u.host, u.period) == k:
                residual = residual - u.interval
        ok = residual.intersect(Interval(0.0, ds.overhead_max))
        if ok is None:
            warnings.append(
                f"宿主机总量不自洽：{ht.host} P{ht.period + 1} 隐含开销 {residual}"
                f" 超出 [0, {fmt_num(ds.overhead_max)}]"
            )
            overhead[k] = residual
        else:
            overhead[k] = ok  # 展示与容差求交后的隐含开销

    findings = _classify(ds, unknowns)
    return ReconResult(
        totals=totals,
        exact_segments=exact,
        unknowns=unknowns,
        findings=findings,
        events=events,
        warnings=warnings,
        overhead=overhead,
        runs=runs,
    )
