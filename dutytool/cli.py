"""命令行入口。

用法：
  python -m dutytool demo                    内置样例全流程演示（默认）
  python -m dutytool gen-sample --out s.json 导出样例数据集
  python -m dutytool run --data s.json --scheme naive|fixed|both
  python -m dutytool check --data s.json     核对计量结果与真实值
"""
from __future__ import annotations

import argparse
import json
import sys

from .model import Dataset, Interval, dataset_from_dict, dataset_to_dict, fmt_num
from .naive import naive_meter
from .reconcile import DOWNTIME, MISSING, ReconResult, reconcile
from .report import render_fixed, render_naive, render_scenario
from .sample import build_sample


def _load(path: str) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        return dataset_from_dict(json.load(f))


def _check(ds: Dataset, result: ReconResult) -> tuple[list[str], bool]:
    """核对：修复后的区间是否包住真实值、停机与缺报是否被正确区分。"""
    lines: list[str] = []
    ok_all = True
    gt = ds.ground_truth
    if gt is None:
        return ["  （数据集不含真实值，无法核对）"], True

    def mark(ok: bool) -> str:
        nonlocal ok_all
        ok_all = ok_all and ok
        return "✓" if ok else "✗"

    # 1. 每个真实周期总量都落在修复后区间内
    for (container, period), truth in sorted(gt.totals.items()):
        total = result.totals.get((container, period))
        ok = total is not None and total.contains(truth)
        lines.append(
            f"  {mark(ok)} {container} P{period + 1}：修复后 {total}，真实 {fmt_num(truth)}"
        )

    # 2. 停机窗口必须被「停机一致」结论覆盖
    for container, t0, t1 in gt.downtimes:
        ok = any(
            f.kind == DOWNTIME and f.container == container
            and f.t0 <= t0 and f.t1 >= t1
            for f in result.findings
        )
        lines.append(f"  {mark(ok)} 停机窗口 [{t0},{t1}) {container} 被判定为停机")

    # 3. 缺报窗口必须被「缺报」结论或「缺报但计数连续」的精确段覆盖
    for container, t0, t1 in gt.missing_while_running:
        by_finding = any(
            f.kind == MISSING and f.container == container
            and f.t0 <= t0 and f.t1 >= t1
            for f in result.findings
        )
        by_exact = any(
            s.container == container and "缺报" in s.note
            and s.t0 <= t0 and s.t1 >= t1
            for s in result.exact_segments
        )
        ok = by_finding or by_exact
        how = "缺报判定" if by_finding else ("计数连续精确补齐" if by_exact else "未识别")
        lines.append(f"  {mark(ok)} 缺报窗口 [{t0},{t1}) {container} 被识别（{how}）")

    # 4. 宿主机总量自洽
    for (host, period), ov in sorted(result.overhead.items()):
        ok = ov.intersect(Interval(0.0, ds.overhead_max)) is not None
        lines.append(f"  {mark(ok)} {host} P{period + 1} 隐含开销 {ov} 与容差相容")

    # 5. 不应有不自洽告警
    lines.append(f"  {mark(not result.warnings)} 无数据不自洽告警")
    for w in result.warnings:
        lines.append(f"      ! {w}")
    return lines, ok_all


def cmd_demo() -> int:
    ds = build_sample()
    print("=" * 72)
    print("值班计量对齐工具 · 样例演示")
    print("=" * 72)
    print(render_scenario(ds))
    print()

    naive_totals, naive_notes = naive_meter(ds)
    print(render_naive(ds, naive_totals, naive_notes))
    print()

    result = reconcile(ds)
    print(render_fixed(ds, result))
    print()

    print("【核对】")
    lines, ok = _check(ds, result)
    print("\n".join(lines))
    print()
    print("结论：" + ("全部通过 ✓" if ok else "存在未通过项 ✗"))
    return 0 if ok else 1


def cmd_gen_sample(out: str) -> int:
    ds = build_sample()
    with open(out, "w", encoding="utf-8") as f:
        json.dump(dataset_to_dict(ds), f, ensure_ascii=False, indent=2)
    print(f"样例数据集已写入 {out}")
    return 0


def cmd_run(data: str, scheme: str) -> int:
    ds = _load(data)
    if scheme in ("naive", "both"):
        totals, notes = naive_meter(ds)
        print(render_naive(ds, totals, notes))
        print()
    if scheme in ("fixed", "both"):
        print(render_fixed(ds, reconcile(ds)))
    return 0


def cmd_check(data: str) -> int:
    ds = _load(data)
    result = reconcile(ds)
    lines, ok = _check(ds, result)
    print("\n".join(lines))
    print("结论：" + ("全部通过 ✓" if ok else "存在未通过项 ✗"))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dutytool",
        description="值班计量对齐工具：对齐进程计数器、宿主机总量与容器迁移记录",
    )
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("demo", help="内置样例全流程演示（默认）")

    p_gen = sub.add_parser("gen-sample", help="导出样例数据集 JSON")
    p_gen.add_argument("--out", required=True)

    p_run = sub.add_parser("run", help="对数据集执行计量")
    p_run.add_argument("--data", required=True)
    p_run.add_argument("--scheme", choices=["naive", "fixed", "both"], default="both")

    p_chk = sub.add_parser("check", help="核对计量结果与真实值")
    p_chk.add_argument("--data", required=True)

    args = parser.parse_args(argv)
    if args.cmd in (None, "demo"):
        return cmd_demo()
    if args.cmd == "gen-sample":
        return cmd_gen_sample(args.out)
    if args.cmd == "run":
        return cmd_run(args.data, args.scheme)
    if args.cmd == "check":
        return cmd_check(args.data)
    parser.error("未知命令")
    return 2


if __name__ == "__main__":
    sys.exit(main())
