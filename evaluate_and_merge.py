"""成员D：双阈值统一评测、画图与实体合并"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matcher_char
import matcher_multi
import matcher_tfidf

# 路径与评测配置常量
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
THRESHOLDS: Tuple[float, ...] = (0.60, 0.80)
ALGORITHMS = (
    ("matcher_char", matcher_char),
    ("matcher_tfidf", matcher_tfidf),
    ("matcher_multi", matcher_multi),
)
MODULE_BY_NAME = dict(ALGORITHMS)
# 正确率并列时优先选择的算法（AGENTS.md 第 6 节）
PREFERRED_ALGORITHM = "matcher_multi"
# 合并后的商品记录保留的核心字段
MERGE_FIELDS: Tuple[str, ...] = ("name", "brand", "model", "specs")
# 绘图中文标签的字体回退列表
FONT_CANDIDATES: Tuple[str, ...] = (
    "SimHei",
    "Microsoft YaHei",
    "PingFang SC",
    "Arial Unicode MS",
)

SUMMARY_FIELDS = ["algorithm", "threshold", "accuracy", "tp", "tn", "fp", "fn", "total"]
ERROR_FIELDS = [
    "algorithm",
    "threshold",
    "id_a",
    "id_b",
    "label",
    "score",
    "error_type",
    "note",
]


def load_json(filename: str) -> list:
    """从 data/ 目录读取 UTF-8 JSON 数据。"""
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


def load_data() -> Tuple[List[dict], List[dict], List[dict]]:
    """加载商品数据源 A/B 与人工标注对。"""
    return (
        load_json("source_a.json"),
        load_json("source_b.json"),
        load_json("labeled_pairs.json"),
    )


def index_by_id(records: Sequence[dict]) -> Dict[str, dict]:
    """按商品 id 建立索引，便于按标注对取记录。"""
    return {record["id"]: record for record in records}


def evaluate_algorithm(
    algorithm_name: str,
    module,
    source_a_map: Dict[str, dict],
    source_b_map: Dict[str, dict],
    labeled_pairs: Sequence[dict],
) -> Tuple[List[dict], List[dict]]:
    """在全部阈值下评测单个算法，返回汇总行与误/漏匹配明细。"""
    scored_pairs = [
        (pair, float(module.calc_similarity(source_a_map[pair["id_a"]], source_b_map[pair["id_b"]])))
        for pair in labeled_pairs
    ]
    total = len(labeled_pairs)
    summaries: List[dict] = []
    error_rows: List[dict] = []

    for threshold in THRESHOLDS:
        tp = tn = fp = fn = 0
        for pair, score in scored_pairs:
            label = int(pair["label"])
            predicted = 1 if score >= threshold else 0
            if predicted == 1 and label == 1:
                tp += 1
            elif predicted == 0 and label == 0:
                tn += 1
            elif predicted == 1 and label == 0:
                fp += 1
                error_rows.append(
                    {
                        "algorithm": algorithm_name,
                        "threshold": f"{threshold:.2f}",
                        "id_a": pair["id_a"],
                        "id_b": pair["id_b"],
                        "label": label,
                        "score": f"{score:.4f}",
                        "error_type": "FP",
                        "note": pair.get("note", ""),
                    }
                )
            else:
                fn += 1
                error_rows.append(
                    {
                        "algorithm": algorithm_name,
                        "threshold": f"{threshold:.2f}",
                        "id_a": pair["id_a"],
                        "id_b": pair["id_b"],
                        "label": label,
                        "score": f"{score:.4f}",
                        "error_type": "FN",
                        "note": pair.get("note", ""),
                    }
                )

        accuracy = (tp + tn) / total if total else 0.0
        summaries.append(
            {
                "algorithm": algorithm_name,
                "threshold": f"{threshold:.2f}",
                "accuracy": f"{accuracy:.4f}",
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "total": total,
            }
        )

    return summaries, error_rows


def evaluate_all(
    source_a: Sequence[dict],
    source_b: Sequence[dict],
    labeled_pairs: Sequence[dict],
) -> Tuple[List[dict], List[dict]]:
    """统一评测三套匹配算法在双阈值下的表现。"""
    source_a_map = index_by_id(source_a)
    source_b_map = index_by_id(source_b)
    all_summaries: List[dict] = []
    all_errors: List[dict] = []
    for algorithm_name, module in ALGORITHMS:
        summaries, errors = evaluate_algorithm(
            algorithm_name, module, source_a_map, source_b_map, labeled_pairs
        )
        all_summaries.extend(summaries)
        all_errors.extend(errors)
    return all_summaries, all_errors


def write_summary_csv(summaries: Sequence[dict], path: Path) -> None:
    """导出各算法双阈值评测汇总表。"""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)


def write_error_cases_csv(error_rows: Sequence[dict], path: Path) -> None:
    """导出各算法双阈值误匹配（FP）与漏匹配（FN）逐条明细。"""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=ERROR_FIELDS)
        writer.writeheader()
        writer.writerows(error_rows)


def plot_accuracy(summaries: Sequence[dict], path: Path) -> None:
    """绘制各算法在双阈值下的正确率对比图，并配置中文字体回退。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    chinese_font = next((name for name in FONT_CANDIDATES if name in available_fonts), None)
    if chinese_font:
        plt.rcParams["font.sans-serif"] = [chinese_font, *FONT_CANDIDATES]
        plt.rcParams["axes.unicode_minus"] = False
        labels = {
            "title": "各算法在双阈值下的正确率对比",
            "x": "匹配算法",
            "y": "正确率（Accuracy）",
            "threshold": "阈值",
        }
    else:
        labels = {
            "title": "Accuracy Comparison under Dual Thresholds",
            "x": "Algorithm",
            "y": "Accuracy",
            "threshold": "Threshold",
        }

    algorithm_names = [name for name, _ in ALGORITHMS]
    threshold_labels = [f"{threshold:.2f}" for threshold in THRESHOLDS]
    accuracy_lookup = {
        (row["algorithm"], row["threshold"]): float(row["accuracy"]) for row in summaries
    }

    bar_width = 0.8 / len(THRESHOLDS)
    x_positions = list(range(len(algorithm_names)))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for index, threshold_label in enumerate(threshold_labels):
        offsets = [x + (index - (len(THRESHOLDS) - 1) / 2) * bar_width for x in x_positions]
        values = [
            accuracy_lookup.get((name, threshold_label), 0.0) for name in algorithm_names
        ]
        bars = ax.bar(
            offsets,
            values,
            width=bar_width,
            label=f"{labels['threshold']} {threshold_label}",
            color=colors[index % len(colors)],
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f"{value:.1%}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_title(labels["title"], fontsize=14)
    ax.set_xlabel(labels["x"])
    ax.set_ylabel(labels["y"])
    ax.set_xticks(x_positions)
    ax.set_xticklabels(algorithm_names)
    ax.set_ylim(0.0, 1.20)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def select_best_configuration(summaries: Sequence[dict]) -> dict:
    """选择正确率最高的算法与阈值；并列时优先 matcher_multi，其次取更高阈值。"""
    return max(
        summaries,
        key=lambda row: (
            float(row["accuracy"]),
            1 if row["algorithm"] == PREFERRED_ALGORITHM else 0,
            float(row["threshold"]),
        ),
    )


def choose_field(rec_a: dict, rec_b: dict, field: str) -> str:
    """冲突消解：优先保留非空且信息更完整（去空白后字符数更多）的字段。"""
    value_a = (rec_a.get(field) or "").strip()
    value_b = (rec_b.get(field) or "").strip()
    if not value_a:
        return value_b
    if not value_b:
        return value_a
    if value_a == value_b:
        return value_a
    compact_a = "".join(value_a.split())
    compact_b = "".join(value_b.split())
    if len(compact_b) > len(compact_a):
        return value_b
    return value_a


def merge_entities(
    module,
    source_a: Sequence[dict],
    source_b: Sequence[dict],
    threshold: float,
) -> Tuple[List[dict], List[Tuple[str, str, float]]]:
    """对 A×B 全量记录做一对一贪心匹配并合并属性，未匹配记录独立保留。"""
    source_a_map = index_by_id(source_a)
    source_b_map = index_by_id(source_b)

    scored_pairs = []
    for rec_a in source_a:
        for rec_b in source_b:
            score = float(module.calc_similarity(rec_a, rec_b))
            scored_pairs.append((score, rec_a["id"], rec_b["id"]))
    # 按相似度降序匹配，分数相同时按 id 排序保证结果稳定
    scored_pairs.sort(key=lambda item: (-item[0], item[1], item[2]))

    matched_b_by_a: Dict[str, Tuple[dict, float]] = {}
    matched_b_ids = set()
    matched_pairs: List[Tuple[str, str, float]] = []
    for score, id_a, id_b in scored_pairs:
        if score < threshold:
            break
        if id_a in matched_b_by_a or id_b in matched_b_ids:
            continue
        matched_b_by_a[id_a] = (source_b_map[id_b], score)
        matched_b_ids.add(id_b)
        matched_pairs.append((id_a, id_b, score))

    products: List[dict] = []
    sequence = 0

    for rec_a in source_a:
        sequence += 1
        if rec_a["id"] in matched_b_by_a:
            rec_b, _ = matched_b_by_a[rec_a["id"]]
            record = {"id": f"M{sequence:02d}"}
            for field in MERGE_FIELDS:
                record[field] = choose_field(rec_a, rec_b, field)
            record["source_ids"] = [rec_a["id"], rec_b["id"]]
        else:
            record = {"id": f"M{sequence:02d}"}
            for field in MERGE_FIELDS:
                record[field] = rec_a.get(field, "")
            record["source_ids"] = [rec_a["id"]]
        products.append(record)

    for rec_b in source_b:
        if rec_b["id"] in matched_b_ids:
            continue
        sequence += 1
        record = {"id": f"M{sequence:02d}"}
        for field in MERGE_FIELDS:
            record[field] = rec_b.get(field, "")
        record["source_ids"] = [rec_b["id"]]
        products.append(record)

    return products, matched_pairs


def write_merged_json(products: Sequence[dict], path: Path) -> None:
    """导出合并后的商品知识库。"""
    path.write_text(
        json.dumps(products, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    """主流程：加载数据、双阈值评测、导出结果、绘图并合并实体。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    source_a, source_b, labeled_pairs = load_data()
    summaries, error_rows = evaluate_all(source_a, source_b, labeled_pairs)

    write_summary_csv(summaries, OUTPUT_DIR / "evaluation_summary.csv")
    write_error_cases_csv(error_rows, OUTPUT_DIR / "error_cases.csv")
    plot_accuracy(summaries, OUTPUT_DIR / "accuracy_comparison.png")

    best = select_best_configuration(summaries)
    best_module = MODULE_BY_NAME[best["algorithm"]]
    products, matched_pairs = merge_entities(
        best_module, source_a, source_b, float(best["threshold"])
    )
    write_merged_json(products, OUTPUT_DIR / "merged_products.json")

    print("=== 双阈值评测结果 ===")
    print(f"{'algorithm':<16}{'threshold':<10}{'accuracy':<10}{'TP':<5}{'TN':<5}{'FP':<5}{'FN':<5}")
    for row in summaries:
        print(
            f"{row['algorithm']:<16}{row['threshold']:<10}{row['accuracy']:<10}"
            f"{row['tp']:<5}{row['tn']:<5}{row['fp']:<5}{row['fn']:<5}"
        )

    print("\n=== 最优方案与实体合并 ===")
    print(
        f"最优算法: {best['algorithm']} | 最优阈值: {best['threshold']} | "
        f"正确率: {best['accuracy']}"
    )
    print(f"成功匹配对数: {len(matched_pairs)}")
    for id_a, id_b, score in matched_pairs:
        print(f"  {id_a} <-> {id_b}  score={score:.4f}")
    print(f"合并后商品记录数: {len(products)}")
    print(f"\n输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
