"""错误对照方案：把计数器差值直接相加。

这是最常见的错误计量方式，四处硬伤：

1. 重启归零产生负差值，直接把重启前已累计的用量抵消掉；
2. 周期末缺报会形成跨周期差值，被整个归入差值起点所在的周期
   （换种归法也只是把错误搬到另一个周期）；
3. 没有读数的窗口一律当 0，停机和缺报无从区分；
4. 完全不看宿主机总量和迁移记录，错了也没有任何线索。
"""
from __future__ import annotations

from .model import Dataset


def naive_meter(ds: Dataset) -> tuple[dict[tuple[str, int], float], list[str]]:
    """返回 ((container, period) -> cpu·s, 病因记录)。"""
    totals: dict[tuple[str, int], float] = {}
    notes: list[str] = []

    by_ch: dict[tuple[str, str], list] = {}
    for s in ds.samples:
        by_ch.setdefault((s.container, s.host), []).append(s)

    for (container, host), samples in sorted(by_ch.items()):
        samples.sort(key=lambda s: s.ts)
        for prev, cur in zip(samples, samples[1:]):
            delta = cur.cpu_seconds - prev.cpu_seconds
            p_prev = prev.ts // ds.period_len
            p_end = (cur.ts - 1) // ds.period_len  # 段 [t0,t1) 实际所在周期
            if delta < 0:
                notes.append(
                    f"{container}@{host} t={cur.ts} 差值 {delta:.0f}（计数器归零）："
                    f"负差值直接入账，把此前累计用量抵消"
                )
            if p_end != p_prev:
                notes.append(
                    f"{container}@{host} 差值 {delta:.0f} 横跨周期边界 "
                    f"t={(p_prev + 1) * ds.period_len}，被整个归入 P{p_prev + 1}"
                )
            totals[(container, p_prev)] = totals.get((container, p_prev), 0.0) + delta

    return totals, notes
