#!/usr/bin/env python
"""把闭环评测的结果整理成 README 里的表格 (Markdown)，免得手抄数字出错。

用法 (项目根目录)：
    python scripts/results_tables.py --run results/official_80                    # 打印到屏幕
    python scripts/results_tables.py --run results/official_80 --update-readme    # 写进 README

三张表 (缺哪个结果文件就跳过哪张)，数字都是百分数，"受保护 / 干净"两个数写在一格里：
  1. 克隆前处理          <run>/clone/summary.json + purify_quality.json   —— FreeVC 下每种处理的保护成功率和对照组
  2. 不同验证模型        <run>/clone/sv_models_summary.json
  3. 第二个克隆模型      <run>/seedvc/sv_models_summary.json (Seed-VC)
README 里每张表跟在一行 <!-- generated:... --> 注释后面，--update-readme 只替换注释后面的那张表。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def light_purifiers():
    """按文件路径加载 stm/purifiers.py：常规 import 会先执行 stm/__init__.py 导入 torch，这里用不着。"""
    spec = importlib.util.spec_from_file_location("stm_purifiers_light", ROOT / "stm" / "purifiers.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def gain(entry: dict) -> str:
    clean, protected = entry.get("clean"), entry.get("protected")
    if not clean or not protected:
        return "—"
    return f"{100 * (protected['rejection_rate'] - clean['rejection_rate']):+.0f}"


def processing_table(summary: dict, quality: dict | None, order: list[str], labels: dict) -> str:
    lines = ["| 克隆前处理 | 实测码率 | 处理后 PESQ | 参考=受保护：被拒绝（保护成功率） | 参考=干净：被拒绝（对照） | 保护带来的提升 |",
             "|---|---|---|---|---|---|"]
    for name in order:
        entry = summary[name]
        low, high = entry["protected"]["rejection_rate_ci95"]
        kbps, pesq = "—", "—"
        if quality and name in quality:
            rate = quality[name].get("kbps")
            kbps = f"{rate:.1f} kbps" if rate is not None else "—"
            value = quality[name]["clean"]["pesq_mean"]
            pesq = f"{value:.2f}" if value is not None else "不适用"
        lines.append(f"| {labels[name]} | {kbps} | {pesq} | **{percent(entry['protected']['rejection_rate'])}**（{percent(low)}–{percent(high)}） "
                     f"| {percent(entry['clean']['rejection_rate'])} | {gain(entry)} 个百分点 |")
    return "\n".join(lines)


def model_table(models: dict, order: list[str], labels: dict) -> str:
    names = list(models)
    header = "| 克隆前处理 | " + " | ".join(models[model]["name"] for model in names) + " |"
    rule = "|---|" + "---|" * len(names)
    threshold = "| 阈值 / EER | " + " | ".join(f"{models[model]['threshold']:.3f} / {models[model]['eer']:.1%}" for model in names) + " |"
    lines = [header, rule, threshold]
    for name in order:
        cells = []
        for model in names:
            record = models[model]["purify"].get(name, {})
            clean, protected = record.get("clean"), record.get("protected")
            cells.append(f"**{percent(protected['rejection_rate'])}** / {percent(clean['rejection_rate'])}" if clean and protected else "—")
        lines.append(f"| {labels.get(name, name)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_tables(run: Path) -> dict[str, str | None]:
    """三张表的 Markdown；缺结果文件的表是 None。"""
    purifiers = light_purifiers()
    registry = ["none"] + list(purifiers.PURIFIERS)

    clone = run / "clone"
    summary = json.loads((clone / "summary.json").read_text(encoding="utf-8"))
    quality = json.loads((clone / "purify_quality.json").read_text(encoding="utf-8")) if (clone / "purify_quality.json").is_file() else None
    present = [name for name in registry if name in summary and "protected" in summary[name]]
    labels = {name: "无" if name == "none" else purifiers.PURIFIERS[name][0] for name in present}

    tables = {"extended": processing_table(summary, quality, present, labels)}
    path = clone / "sv_models_summary.json"
    tables["sv_models"] = None
    if path.is_file():
        models = json.loads(path.read_text(encoding="utf-8"))
        order = [name for name in present if name in models[next(iter(models))]["purify"]]
        tables["sv_models"] = model_table(models, order, labels)
    path = run / "seedvc" / "sv_models_summary.json"
    tables["seedvc"] = None
    if path.is_file():
        models = json.loads(path.read_text(encoding="utf-8"))
        order = [name for name in registry if name in models[next(iter(models))]["purify"]]
        tables["seedvc"] = model_table(models, order, labels)
    return tables


# README 里三张表各自跟在这一行注释后面；表格更新时只替换注释和下一个空行之间的内容
MARKERS = {"extended": "<!-- generated:extended -->", "sv_models": "<!-- generated:sv-models -->", "seedvc": "<!-- generated:seedvc -->"}
HEADINGS = {
    "extended": "1. FreeVC：全部克隆前处理",
    "sv_models": "2. FreeVC：不同说话人验证模型（受保护 / 干净）",
    "seedvc": "3. Seed-VC（第二个克隆模型，STM 没有针对它优化过）：不同说话人验证模型（受保护 / 干净）",
}


def update_readme(tables: dict[str, str | None]) -> None:
    path = ROOT / "README.md"
    lines = path.read_bytes().decode("utf-8").replace("\r\n", "\n").split("\n")   # 统一成 LF 再按行处理
    for key, marker in MARKERS.items():
        if tables[key] is None:
            continue
        index = lines.index(marker)
        end = index + 1
        while end < len(lines) and lines[end] == "":
            end += 1
        start = end
        while end < len(lines) and lines[end].startswith("|"):
            end += 1
        block = ["", *tables[key].split("\n")]
        if end == start:   # 这个位置还没有表：表后面补一个空行
            block.append("")
        lines[index + 1 : end] = block
    with path.open("w", encoding="utf-8", newline="\n") as handle:   # 仓库里的文件一律用 LF
        handle.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="results/official_80")
    parser.add_argument("--update-readme", action="store_true", help="把表写进 README (替换 <!-- generated:... --> 注释后面的那张表)")
    args = parser.parse_args()
    tables = build_tables((ROOT / args.run).resolve())
    if args.update_readme:
        update_readme(tables)
        print("README.md 里的表格已更新：", "，".join(key for key in tables if tables[key]))
        return
    for index, key in enumerate(MARKERS, 1):
        if tables[key] is not None:
            print(("" if index == 1 else "\n\n") + f"### {HEADINGS[key]}\n\n{tables[key]}")
    if all(table is None for table in tables.values()):
        print("\n(还没有结果：先运行 scripts/clone_eval.py、scripts/sv_models_eval.py、scripts/second_cloning_eval.py)", file=sys.stderr)


if __name__ == "__main__":
    main()
