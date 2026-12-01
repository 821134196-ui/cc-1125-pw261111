"""核对修复方案的计量正确性，并对照朴素方案的错误。"""
from __future__ import annotations

import unittest

from dutytool.model import Interval, dataset_from_dict, dataset_to_dict
from dutytool.naive import naive_meter
from dutytool.reconcile import (
    DOWNTIME,
    MISSING,
    PERIOD_END_TAIL,
    RESET_GAP,
    STRADDLE_POST,
    STRADDLE_PRE,
    reconcile,
)
from dutytool.sample import build_sample


def find_unknown(result, container, t0, t1):
    for u in result.unknowns.values():
        if u.container == container and u.t0 == t0 and u.t1 == t1:
            return u
    raise AssertionError(f"未找到未知窗口 {container} [{t0},{t1})")


def find_finding(result, container, t0, t1):
    for f in result.findings:
        if f.container == container and f.t0 == t0 and f.t1 == t1:
            return f
    raise AssertionError(f"未找到判定 {container} [{t0},{t1})")


class NaiveSchemeTest(unittest.TestCase):
    """错误对照：计数器差值直接相加。"""

    @classmethod
    def setUpClass(cls):
        cls.ds = build_sample()
        cls.totals, cls.notes = naive_meter(cls.ds)

    def test_underestimates_restart_period(self):
        # 归零差值 -600 把重启前的 600 全部抵消；跨周期差值错归
        self.assertAlmostEqual(self.totals[("C1", 0)], 1200.0)
        self.assertLess(self.totals[("C1", 0)], 1650.0)

    def test_underestimates_second_period(self):
        # 周期头 150 被吞进跨周期差值并错归到 P1
        self.assertAlmostEqual(self.totals[("C1", 1)], 1200.0)
        self.assertLess(self.totals[("C1", 1)], 1350.0)

    def test_clean_container_unaffected(self):
        # 无重启无迁移的常驻容器，朴素方案碰巧正确
        self.assertAlmostEqual(self.totals[("B1", 0)], 720.0)
        self.assertAlmostEqual(self.totals[("B2", 1)], 1080.0)

    def test_failure_modes_recorded(self):
        text = "\n".join(self.notes)
        self.assertIn("归零", text)
        self.assertIn("横跨周期边界", text)


class FixedSchemeTest(unittest.TestCase):
    """修复方案：三方对齐。"""

    @classmethod
    def setUpClass(cls):
        cls.ds = build_sample()
        cls.result = reconcile(cls.ds)

    def test_totals_bracket_ground_truth(self):
        for (container, period), truth in self.ds.ground_truth.totals.items():
            total = self.result.totals[(container, period)]
            self.assertTrue(
                total.contains(truth),
                f"{container} P{period + 1}: {total} 未包住真实值 {truth}",
            )

    def test_period_totals_are_intervals_where_expected(self):
        # 目的端汇总丢失 + 跨周期断流 → 两期总量都只能是区间
        self.assertEqual(self.result.totals[("C1", 0)], Interval(1620.0, 1680.0))
        self.assertEqual(self.result.totals[("C1", 1)], Interval(1320.0, 1440.0))
        # 常驻容器全程干净 → 精确点值
        self.assertTrue(self.result.totals[("B1", 0)].is_point)
        self.assertTrue(self.result.totals[("B2", 1)].is_point)

    def test_source_summary_pins_restart_gap(self):
        # 源端汇总还在 → 重启缺口被钉死为 0（精确，而非区间）
        gap = find_unknown(self.result, "C1", 1200, 1500)
        self.assertEqual(gap.cause, RESET_GAP)
        self.assertTrue(gap.interval.is_point)
        self.assertAlmostEqual(gap.interval.lo, 0.0)

    def test_period_end_tail_remains_interval(self):
        # 目的端汇总丢失 → 周期末尾巴只能用宿主机残差约束成区间
        tail = find_unknown(self.result, "C1", 3360, 3600)
        self.assertEqual(tail.cause, STRADDLE_PRE)
        self.assertEqual(tail.interval, Interval(90.0, 150.0))
        self.assertTrue(tail.interval.contains(120.0))  # 真实值在区间内
        self.assertFalse(tail.interval.is_point)  # 必须留成区间

    def test_straddle_split_couples_periods(self):
        # 跨周期差值 270 拆成两个联立未知量
        pre = find_unknown(self.result, "C1", 3360, 3600)
        post = find_unknown(self.result, "C1", 3600, 3900)
        self.assertEqual(pre.cause, STRADDLE_PRE)
        self.assertEqual(post.cause, STRADDLE_POST)
        self.assertEqual(post.interval, Interval(120.0, 180.0))
        # 联立约束：两半之和恒等于计数器差值 270
        self.assertAlmostEqual(pre.interval.lo + post.interval.lo, 210.0)
        self.assertAlmostEqual(pre.interval.hi + post.interval.hi, 330.0)
        for v in (pre.interval.lo, pre.interval.hi):
            self.assertTrue(Interval(0, 270).contains(270 - v))

    def test_counter_continuous_gap_stays_exact(self):
        # [4500,5400) 缺报但计数器连续 → 精确段，不留区间
        seg = next(
            s for s in self.result.exact_segments
            if s.container == "C1" and s.t0 == 4500 and s.t1 == 5400
        )
        self.assertAlmostEqual(seg.value, 450.0)
        self.assertIn("缺报", seg.note)

    def test_downtime_vs_missing_classification(self):
        # 停机：残差可被系统开销解释
        self.assertEqual(find_finding(self.result, "C1", 1200, 1500).kind, DOWNTIME)
        self.assertEqual(find_finding(self.result, "C1", 6300, 7200).kind, DOWNTIME)
        # 缺报：残差中存在无归属用量
        self.assertEqual(find_finding(self.result, "C1", 3360, 3600).kind, MISSING)
        self.assertEqual(find_finding(self.result, "C1", 3600, 3900).kind, MISSING)

    def test_downtime_window_cause(self):
        down = find_unknown(self.result, "C1", 6300, 7200)
        self.assertEqual(down.cause, PERIOD_END_TAIL)
        self.assertEqual(down.interval, Interval(0.0, 60.0))

    def test_reset_and_migration_events(self):
        text = "\n".join(self.result.events)
        self.assertIn("重启归零", text)       # t=1500 的重启被识别
        self.assertIn("迁移记录", text)       # H2 新计数器被迁移记录佐证
        # C1 应切出 3 个 Run：H1 两段 + H2 一段
        c1_runs = [r for r in self.result.runs if r.container == "C1"]
        self.assertEqual(len(c1_runs), 3)
        h2_run = next(r for r in c1_runs if r.host == "H2")
        self.assertIsNotNone(h2_run.explained_by)

    def test_host_totals_self_consistent(self):
        # 每期每主机的隐含系统开销都必须与容差相容
        for (host, period), ov in self.result.overhead.items():
            self.assertIsNotNone(
                ov.intersect(Interval(0.0, self.ds.overhead_max)),
                f"{host} P{period + 1} 隐含开销 {ov} 超出容差",
            )
        self.assertEqual(self.result.warnings, [])

    def test_no_false_downtime_for_steady_containers(self):
        # 常驻容器不应产生任何停机/缺报判定
        self.assertFalse(
            [f for f in self.result.findings if f.container in ("B1", "B2")]
        )


class JsonRoundTripTest(unittest.TestCase):
    def test_dataset_roundtrip(self):
        ds = build_sample()
        ds2 = dataset_from_dict(dataset_to_dict(ds))
        self.assertEqual(len(ds2.samples), len(ds.samples))
        self.assertEqual(ds2.host_totals, ds.host_totals)
        self.assertEqual(ds2.migrations, ds.migrations)
        self.assertEqual(
            ds2.ground_truth.totals, ds.ground_truth.totals
        )
        # 序列化后再跑一遍，结果一致
        r1, r2 = reconcile(ds), reconcile(ds2)
        self.assertEqual(r1.totals, r2.totals)


if __name__ == "__main__":
    unittest.main()
