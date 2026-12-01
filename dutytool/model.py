"""数据模型与区间算术。

计量单位统一为 cpu·s（CPU 秒）。所有「不确定」都用 Interval 显式表达，
绝不用 0 或估计值冒充精确值。
"""
from __future__ import annotations

from dataclasses import dataclass, field

EPS = 1e-6


@dataclass(frozen=True)
class Interval:
    """用量区间 [lo, hi]（闭区间），单位 cpu·s。"""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if self.lo > self.hi + EPS:
            raise ValueError(f"空区间: [{self.lo}, {self.hi}]")

    @classmethod
    def point(cls, v: float) -> "Interval":
        return cls(v, v)

    def __add__(self, other: "Interval") -> "Interval":
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other: "Interval") -> "Interval":
        # Minkowski 差：x ∈ a, y ∈ b ⇒ x - y ∈ a - b
        return Interval(self.lo - other.hi, self.hi - other.lo)

    def intersect(self, other: "Interval") -> "Interval | None":
        lo, hi = max(self.lo, other.lo), min(self.hi, other.hi)
        if lo > hi + EPS:
            return None
        return Interval(lo, hi)

    def contains(self, v: float) -> bool:
        return self.lo - EPS <= v <= self.hi + EPS

    @property
    def is_point(self) -> bool:
        return self.hi - self.lo <= EPS

    def __str__(self) -> str:
        if self.is_point:
            return fmt_num(self.lo)
        return f"[{fmt_num(self.lo)}, {fmt_num(self.hi)}]"


def fmt_num(v: float) -> str:
    """整数不显示小数点。"""
    if abs(v - round(v)) < 1e-6:
        return f"{round(v):d}"
    return f"{v:.1f}"


# ---------------------------------------------------------------------------
# 输入数据
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CounterSample:
    """进程计数器读数：累计 cpu·s。进程重启后归零重新累计。"""

    container: str
    host: str
    ts: int
    cpu_seconds: float


@dataclass(frozen=True)
class PeriodSummary:
    """周期汇总：某容器在某宿主机、某周期内的总用量。周期末上报，可能丢失。"""

    container: str
    host: str
    period: int
    cpu_seconds: float


@dataclass(frozen=True)
class HostTotal:
    """宿主机总量：整机一个周期的总用量（含未归属任何容器的系统开销）。"""

    host: str
    period: int
    cpu_seconds: float


@dataclass(frozen=True)
class MigrationRecord:
    """容器迁移记录。window 内源端和目的端会各自上报一小段；

    cutover 为执行权切换时刻：此前用量记源端，此后记目的端。
    """

    container: str
    src: str
    dst: str
    window_start: int
    cutover: int
    window_end: int


@dataclass(frozen=True)
class Placement:
    """调度归属：[start, end) 内容器归属于某宿主机。

    停机不改变归属（容器对象仍在，只是进程不跑），
    因此停机窗口也会作为未知窗口被检查。
    """

    container: str
    host: str
    start: int
    end: int


@dataclass
class GroundTruth:
    """样例自带的真实答案。只用于核对，绝不参与计量。"""

    totals: dict[tuple[str, int], float]  # (container, period) -> cpu·s
    downtimes: list[tuple[str, int, int]]  # (container, start, end) 停机窗口
    missing_while_running: list[tuple[str, int, int]]  # 缺报但容器在跑的窗口


@dataclass
class Dataset:
    """一次对账所需的全部输入。"""

    period_len: int  # 计量周期长度（秒）
    periods: list[int]  # 周期编号
    expected_cadence: int  # 计数器上报节拍（秒）
    overhead_max: float  # 每期每主机未归属系统开销的上界（cpu·s）
    cpu_limits: dict[str, float]  # 容器 CPU 限额（核）
    placements: list[Placement]
    samples: list[CounterSample]
    summaries: list[PeriodSummary]
    host_totals: list[HostTotal]
    migrations: list[MigrationRecord]
    ground_truth: GroundTruth | None = None

    def period_bounds(self, p: int) -> tuple[int, int]:
        return p * self.period_len, (p + 1) * self.period_len


# ---------------------------------------------------------------------------
# JSON 序列化（供 gen-sample / run / check 落盘交换）
# ---------------------------------------------------------------------------


def dataset_to_dict(ds: Dataset) -> dict:
    def samples():
        return [vars(s) for s in ds.samples]

    gt = None
    if ds.ground_truth is not None:
        gt = {
            "totals": [
                {"container": c, "period": p, "cpu_seconds": v}
                for (c, p), v in sorted(ds.ground_truth.totals.items())
            ],
            "downtimes": [
                {"container": c, "start": a, "end": b}
                for c, a, b in ds.ground_truth.downtimes
            ],
            "missing_while_running": [
                {"container": c, "start": a, "end": b}
                for c, a, b in ds.ground_truth.missing_while_running
            ],
        }
    return {
        "period_len": ds.period_len,
        "periods": ds.periods,
        "expected_cadence": ds.expected_cadence,
        "overhead_max": ds.overhead_max,
        "cpu_limits": ds.cpu_limits,
        "placements": [vars(p) for p in ds.placements],
        "samples": samples(),
        "summaries": [vars(s) for s in ds.summaries],
        "host_totals": [vars(h) for h in ds.host_totals],
        "migrations": [vars(m) for m in ds.migrations],
        "ground_truth": gt,
    }


def dataset_from_dict(d: dict) -> Dataset:
    gt = None
    if d.get("ground_truth"):
        g = d["ground_truth"]
        gt = GroundTruth(
            totals={(t["container"], t["period"]): t["cpu_seconds"] for t in g["totals"]},
            downtimes=[(x["container"], x["start"], x["end"]) for x in g["downtimes"]],
            missing_while_running=[
                (x["container"], x["start"], x["end"]) for x in g["missing_while_running"]
            ],
        )
    return Dataset(
        period_len=d["period_len"],
        periods=list(d["periods"]),
        expected_cadence=d["expected_cadence"],
        overhead_max=d["overhead_max"],
        cpu_limits=dict(d["cpu_limits"]),
        placements=[Placement(**p) for p in d["placements"]],
        samples=[CounterSample(**s) for s in d["samples"]],
        summaries=[PeriodSummary(**s) for s in d["summaries"]],
        host_totals=[HostTotal(**h) for h in d["host_totals"]],
        migrations=[MigrationRecord(**m) for m in d["migrations"]],
        ground_truth=gt,
    )
