#!/usr/bin/env python
"""配对检验：闭环评测里"被拒绝"的比例之间的差别是不是偶然。

闭环评测 (scripts/clone_eval.py) 对每条语音在每种条件下各克隆了一次，参考语音和内容来源都对应同一条语音，
所以结果可以逐条配对，用 McNemar 检验 (只看两边结果不一致的配对：一边被拒绝、另一边被接受)。这里做两组比较：
  1. 同一种克隆前处理下，参考 = 受保护 对 参考 = 干净：保护带来的提升是不是显著
  2. 参考 = 受保护时，做过某一种处理 对 不做处理：这种处理对保护的削弱是不是显著
给了 --against <run> 时再做第三组 (比较两种保护方法时用)：
  3. 参考 = 受保护时，本 run 对 另一个 run，同一种克隆前处理：改进之后被拒绝的条数是不是真的变多了
检验用的"被拒绝"就是闭环评测里说话人验证的判定，没有引入新的模型。

用法 (项目根目录)：
    python scripts/significance.py --run results/official_80
    python scripts/significance.py --run results/mine_eot --against results/official_80
    python scripts/significance.py --run results/mine_multi --against results/official_80 --seedvc   # Seed-VC 闭环评测
输出 <run>/clone/significance.json (--seedvc 时是 <run>/seedvc/significance.json)，并在屏幕上打印一张表。
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]


def light_purifiers():
    """按文件路径加载 stm/purifiers.py：常规 import 会先执行 stm/__init__.py 导入 torch，这里用不着。"""
    spec = importlib.util.spec_from_file_location("stm_purifiers_light", ROOT / "stm" / "purifiers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mcnemar(first: dict[str, int], second: dict[str, int]) -> dict | None:
    """first、second 都是 {语音: 是否被拒绝 (0/1)}。返回两边不一致的配对数和精确检验的 p 值。"""
    shared = sorted(set(first) & set(second))
    only_first = sum(1 for key in shared if first[key] and not second[key])
    only_second = sum(1 for key in shared if second[key] and not first[key])
    if not shared:
        return None
    result = dict(n=len(shared), rejected_first=sum(first[key] for key in shared), rejected_second=sum(second[key] for key in shared),
                  only_first=only_first, only_second=only_second)
    result["p"] = float(binomtest(only_first, only_first + only_second, 0.5).pvalue) if only_first + only_second else 1.0
    return result


def read_outcomes(path: Path) -> dict[tuple[str, str], dict[str, int]]:
    """把闭环评测的 metrics.csv 读成 {(处理, 参考), {语音: 是否被拒绝}}。"""
    with path.open(encoding="utf-8") as handle:
        outcomes: dict[tuple[str, str], dict[str, int]] = {}
        for row in csv.DictReader(handle):
            outcomes.setdefault((row["purify"], row["base"]), {})[row["utt_id"]] = int(row["rejected"])
    return outcomes


def read_seedvc_outcomes(path: Path, model: str) -> dict[tuple[str, str], dict[str, int]]:
    """把 Seed-VC 闭环评测的 sv_models.csv (scripts/second_cloning_eval.py) 读成同样的 {(处理, 参考), {语音: 是否被拒绝}}。"""
    with path.open(encoding="utf-8") as handle:
        outcomes: dict[tuple[str, str], dict[str, int]] = {}
        for row in csv.DictReader(handle):
            if row["model"] == model:
                outcomes.setdefault((row["purify"], row["base"]), {})[row["utt_id"]] = int(row["rejected"])
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="闭环评测所在的 run 目录")
    parser.add_argument("--against", default=None, help="另一次闭环评测的 run 目录：逐条比较两边参考 = 受保护的结果")
    parser.add_argument("--seedvc", action="store_true", help="检验 Seed-VC 闭环评测 (seedvc/sv_models.csv) 而不是 FreeVC 闭环评测")
    parser.add_argument("--model", default="ecapa", help="配合 --seedvc：用哪个验证模型的判定")
    args = parser.parse_args()

    folder, filename = ("seedvc", "sv_models.csv") if args.seedvc else ("clone", "metrics.csv")

    def read(run: str) -> dict[tuple[str, str], dict[str, int]]:
        path = ROOT / run / folder / filename
        return read_seedvc_outcomes(path, args.model) if args.seedvc else read_outcomes(path)

    path = ROOT / args.run / folder / filename
    if not path.is_file():
        raise SystemExit(f"缺少 {path}：先运行 scripts/{'second_cloning_eval.py --run ' + args.run if args.seedvc else 'clone_eval.py --run ' + args.run + ' --purify ...'}")
    outcomes = read(args.run)
    names = list(dict.fromkeys(purify for purify, _ in outcomes))
    other = read(args.against) if args.against else {}
    if "none" not in names:
        raise SystemExit("metrics.csv 里没有不做处理的结果，没法做第 2 组比较")

    labels = {"none": "无"}
    try:
        labels.update({name: label for name, (label, _) in light_purifiers().PURIFIERS.items()})
    except Exception:  # noqa: BLE001  登记表读不了就用名字
        pass

    table = {}
    for name in names:
        entry = {}
        protected, clean = outcomes.get((name, "protected")), outcomes.get((name, "clean"))
        if protected and clean:
            entry["protected_vs_clean"] = mcnemar(protected, clean)
        if name != "none" and protected and ("none", "protected") in outcomes:
            entry["vs_no_processing"] = mcnemar(outcomes[("none", "protected")], protected)
        if protected and (name, "protected") in other:
            entry["vs_other_run"] = mcnemar(other[(name, "protected")], protected)
        if entry:
            table[name] = entry

    output = path.with_name("significance.json")
    output.write_text(json.dumps(dict(run=args.run, against=args.against, seedvc=args.seedvc, model=args.model if args.seedvc else None,
                                      test="exact McNemar on paired outcomes", results=table),
                                ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n== {args.run}：{'Seed-VC ' if args.seedvc else ''}闭环结果的配对检验 (McNemar，精确检验) ==")
    print(f"  克隆前处理 | 受保护 对 干净 | 该处理 对 不做处理 (两边都是受保护)" + (f" | 本 run 对 {args.against} (两边都是受保护)" if args.against else ""))
    for name, entry in table.items():
        cells = []
        for key in ("protected_vs_clean", "vs_no_processing", "vs_other_run"):
            if key == "vs_other_run" and not args.against:
                continue
            result = entry.get(key)
            if result is None:
                cells.append("—")
            elif result["only_first"] + result["only_second"] == 0:
                cells.append("没有不一致的配对")
            else:
                cells.append(f"p = {result['p']:.1e} ({result['only_first']} / {result['only_second']})")
        print(f"  {labels.get(name, name)} | " + " | ".join(cells))
    print("\n括号里是两边结果不一致的配对数：前者被拒绝而后者没有 / 后者被拒绝而前者没有。")
    print(f"写入 {output}")


if __name__ == "__main__":
    main()
