"""dutytool —— 值班计量对齐工具。

把三类数据源对齐后再出账：
1. 进程计数器（cgroup 风格累计 cpu·s，重启归零）；
2. 宿主机总量（整机等效用量，含未归属系统开销）；
3. 容器迁移记录（迁移窗口内源端/目的端各自上报一小段）。

输出不是单个数字，而是「精确段 + 区间段」，并能区分停机与单纯缺报。
"""

from .model import (
    CounterSample,
    Dataset,
    GroundTruth,
    HostTotal,
    Interval,
    MigrationRecord,
    PeriodSummary,
    Placement,
)
from .naive import naive_meter
from .reconcile import (
    DOWNTIME,
    INDETERMINATE,
    MISSING,
    ReconResult,
    reconcile,
)
from .sample import build_sample

__version__ = "0.1.0"

__all__ = [
    "CounterSample",
    "Dataset",
    "GroundTruth",
    "HostTotal",
    "Interval",
    "MigrationRecord",
    "PeriodSummary",
    "Placement",
    "naive_meter",
    "reconcile",
    "ReconResult",
    "DOWNTIME",
    "MISSING",
    "INDETERMINATE",
    "build_sample",
    "__version__",
]
