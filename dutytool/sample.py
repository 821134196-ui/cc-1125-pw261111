"""内置样例：已知 CPU 用量与停机区间的对账场景。

场景（周期 3600s，上报节拍 300s，宿主机总量含 ≤60 cpu·s 未归属开销）：

  H1：B1 常驻 0.2 CPU；C1 前半程运行于此
  H2：B2 常驻 0.3 CPU；C1 迁移后运行于此

  C1（限额 1.0 CPU）真实时间线：
    P1 [0,1200)      H1 运行 0.5 CPU                → 600
    P1 [1200,1500)   宕机后重启，计数器归零          → 0      （停机）
    P1 [1500,3300)   H1 运行                        → 900
    P1 [3300,3360)   迁移 H1→H2，双端各上报一小段    → 15 + 15
    P1 [3360,3600)   H2 运行，目的端周期汇总丢失     → 120    （缺报，周期末只剩源端汇总）
    P2 [3600,3900)   H2 运行，读数断流               → 150    （缺报，与 P1 尾连成跨周期差值）
    P2 [3900,6300)   H2 运行                        → 1200
                     其中 [4500,5400) Agent 缺报但计数器连续 → 差值仍精确
    P2 [6300,7200)   停机                            → 0      （停机）

  真实合计：C1 P1 = 1650，C1 P2 = 1350。

  观测缺口（对账时拿不到的数据）：
    - C1@H2 两个周期的容器周期汇总全部丢失（迁移发生在周期末，
      目的端汇总管道故障，只剩源端 H1 的汇总）；
    - C1@H2 计数器在 [3360,3900)、[4500,5400) 两段断流；
    - C1 停机期间没有任何读数（进程不存在，无计数器可报）。
"""
from __future__ import annotations

from .model import (
    CounterSample,
    Dataset,
    GroundTruth,
    HostTotal,
    MigrationRecord,
    PeriodSummary,
    Placement,
)

PERIOD_LEN = 3600
CADENCE = 300
OVERHEAD_MAX = 60.0  # 每期每主机未归属系统开销上界（cpu·s）

# 各宿主机各周期的真实系统开销（只用于造宿主机总量，对账方看不到）
_TRUE_OVERHEAD = {("H1", 0): 40.0, ("H2", 0): 30.0, ("H1", 1): 25.0, ("H2", 1): 30.0}


def _c1_samples() -> list[CounterSample]:
    rows = [
        # H1 第一段运行：0.5 CPU，t=1200 时累计 600，随后宕机
        ("H1", 0, 0.0), ("H1", 300, 150.0), ("H1", 600, 300.0),
        ("H1", 900, 450.0), ("H1", 1200, 600.0),
        # t=1500 重启：计数器归零（重启前 [1200,1500) 为停机，无读数）
        ("H1", 1500, 0.0), ("H1", 1800, 150.0), ("H1", 2100, 300.0),
        ("H1", 2400, 450.0), ("H1", 2700, 600.0), ("H1", 3000, 750.0),
        ("H1", 3300, 900.0),
        ("H1", 3330, 915.0),  # 迁移窗口内源端尾段 [3300,3330)
        # 迁移 H1→H2：目的端新计数器自 0 起步
        ("H2", 3330, 0.0),
        ("H2", 3360, 15.0),   # 迁移窗口内目的端头段 [3330,3360)
        # [3360,3900) 读数断流（跨周期），下一条读数在 P2
        ("H2", 3900, 285.0),  # 285 = 15 + 120(P1尾) + 150(P2头)
        ("H2", 4200, 435.0), ("H2", 4500, 585.0),
        # [4500,5400) Agent 缺报，但容器在跑、计数器连续
        ("H2", 5400, 1035.0), ("H2", 5700, 1185.0),
        ("H2", 6000, 1335.0), ("H2", 6300, 1485.0),
        # [6300,7200) 停机：无读数
    ]
    return [CounterSample("C1", h, ts, v) for h, ts, v in rows]


def _steady_samples(container: str, host: str, cpus: float) -> list[CounterSample]:
    """常驻容器：全程按节拍干净上报。"""
    return [
        CounterSample(container, host, ts, cpus * ts)
        for ts in range(0, 2 * PERIOD_LEN + 1, CADENCE)
    ]


def build_sample() -> Dataset:
    samples = (
        _c1_samples()
        + _steady_samples("B1", "H1", 0.2)
        + _steady_samples("B2", "H2", 0.3)
    )

    summaries = [
        # 常驻容器汇总齐全
        PeriodSummary("B1", "H1", 0, 720.0),
        PeriodSummary("B1", "H1", 1, 720.0),
        PeriodSummary("B2", "H2", 0, 1080.0),
        PeriodSummary("B2", "H2", 1, 1080.0),
        # 周期末迁移：只剩源端 H1 的汇总（600 + 900 + 15 = 1515）
        PeriodSummary("C1", "H1", 0, 1515.0),
        # C1@H2 的 P1/P2 汇总丢失 —— 这正是要留区间的部分
    ]

    # 宿主机总量 = 全部容器真实用量 + 真实系统开销
    host_totals = [
        HostTotal("H1", 0, 720.0 + 1515.0 + _TRUE_OVERHEAD[("H1", 0)]),  # 2275
        HostTotal("H2", 0, 1080.0 + 135.0 + _TRUE_OVERHEAD[("H2", 0)]),   # 1245
        HostTotal("H1", 1, 720.0 + _TRUE_OVERHEAD[("H1", 1)]),            # 745
        HostTotal("H2", 1, 1080.0 + 1350.0 + _TRUE_OVERHEAD[("H2", 1)]),  # 2460
    ]

    migrations = [
        MigrationRecord("C1", src="H1", dst="H2",
                        window_start=3300, cutover=3330, window_end=3360),
    ]

    placements = [
        Placement("C1", "H1", 0, 3330),      # cutover 前归 H1
        Placement("C1", "H2", 3330, 7200),   # cutover 后归 H2（停机不改变归属）
        Placement("B1", "H1", 0, 7200),
        Placement("B2", "H2", 0, 7200),
    ]

    ground_truth = GroundTruth(
        totals={
            ("C1", 0): 1650.0, ("C1", 1): 1350.0,
            ("B1", 0): 720.0, ("B1", 1): 720.0,
            ("B2", 0): 1080.0, ("B2", 1): 1080.0,
        },
        downtimes=[("C1", 1200, 1500), ("C1", 6300, 7200)],
        missing_while_running=[
            ("C1", 3360, 3600),   # 周期末目的端汇总丢失
            ("C1", 3600, 3900),   # 跨周期断流
            ("C1", 4500, 5400),   # Agent 缺报但计数器连续
        ],
    )

    return Dataset(
        period_len=PERIOD_LEN,
        periods=[0, 1],
        expected_cadence=CADENCE,
        overhead_max=OVERHEAD_MAX,
        cpu_limits={"C1": 1.0, "B1": 1.0, "B2": 1.0},
        placements=placements,
        samples=samples,
        summaries=summaries,
        host_totals=host_totals,
        migrations=migrations,
        ground_truth=ground_truth,
    )
