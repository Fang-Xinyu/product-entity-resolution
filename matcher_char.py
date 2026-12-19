"""成员A：纯字符相似度基线（编辑距离 / Jaccard）"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple

# 模块级算法与路径常量
DEFAULT_METHOD = "levenshtein"
EVAL_THRESHOLDS: Tuple[float, ...] = (0.60, 0.80)
MIN_SCORE = 0.0
MAX_SCORE = 1.0
DATA_DIR = Path(__file__).resolve().parent / "data"

_WHITESPACE_PATTERN = re.compile(r"\s+")


def _extract_name(rec: Optional[Mapping[str, Any]]) -> str:
    """安全提取商品名称字段，兼容空值与缺失键。"""
    if not isinstance(rec, Mapping):
        return ""
    raw_name = rec.get("name")
    if not isinstance(raw_name, str):
        return ""
    return raw_name.strip()


def normalize_text(text: str) -> str:
    """基础字符归一化：去首尾空白、统一小写并折叠连续空白。"""
    cleaned = _WHITESPACE_PATTERN.sub(" ", text.strip().lower())
    return cleaned


def _clamp_score(score: float) -> float:
    """将相似度分数严格约束在 [0.0, 1.0] 区间内。"""
    return float(max(MIN_SCORE, min(MAX_SCORE, score)))


def levenshtein_distance(text_a: str, text_b: str) -> int:
    """使用动态规划计算两个字符串的 Levenshtein 编辑距离（插入、删除、替换代价均为 1）。"""
    if text_a == text_b:
        return 0
    if not text_a:
        return len(text_b)
    if not text_b:
        return len(text_a)

    # 令较短字符串作为列维度，将空间复杂度压缩至 O(min(m, n))
    if len(text_a) < len(text_b):
        text_a, text_b = text_b, text_a

    prev_row = list(range(len(text_b) + 1))
    for i, char_a in enumerate(text_a, start=1):
        curr_row = [i]
        for j, char_b in enumerate(text_b, start=1):
            cost = 0 if char_a == char_b else 1
            curr_row.append(
                min(
                    prev_row[j] + 1,      # 删除
                    curr_row[j - 1] + 1,  # 插入
                    prev_row[j - 1] + cost,  # 替换或匹配
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def levenshtein_similarity(text_a: str, text_b: str) -> float:
    """基于归一化编辑距离计算字符串相似度：1 - d_lev(a, b) / max(|a|, |b|)。"""
    norm_a = normalize_text(text_a)
    norm_b = normalize_text(text_b)
    # 实体匹配场景下，任意一方缺少名称文本均视为无字面匹配依据
    if not norm_a or not norm_b:
        return MIN_SCORE

    max_len = max(len(norm_a), len(norm_b))
    distance = levenshtein_distance(norm_a, norm_b)
    return _clamp_score(1.0 - distance / max_len)


def jaccard_similarity(text_a: str, text_b: str) -> float:
    """基于字符集合计算 Jaccard 相似度：|C(a) ∩ C(b)| / |C(a) ∪ C(b)|。"""
    set_a = set(normalize_text(text_a).replace(" ", ""))
    set_b = set(normalize_text(text_b).replace(" ", ""))
    if not set_a or not set_b:
        return MIN_SCORE

    union_size = len(set_a | set_b)
    if union_size == 0:
        return MIN_SCORE
    return _clamp_score(len(set_a & set_b) / union_size)


def calc_levenshtein_similarity(rec_a: dict, rec_b: dict) -> float:
    """使用纯商品名称的归一化编辑距离计算两条商品记录的相似度。"""
    return levenshtein_similarity(_extract_name(rec_a), _extract_name(rec_b))


def calc_jaccard_similarity(rec_a: dict, rec_b: dict) -> float:
    """使用纯商品名称的字符级 Jaccard 系数计算两条商品记录的相似度。"""
    return jaccard_similarity(_extract_name(rec_a), _extract_name(rec_b))


def calc_similarity(rec_a: dict, rec_b: dict) -> float:
    """
    计算两条商品记录的纯字符相似度（统一评测接口）。

    默认绑定归一化编辑距离（DEFAULT_METHOD = "levenshtein"）作为纯字符基线；
    同时保留 calc_levenshtein_similarity 与 calc_jaccard_similarity 供实验对比。
    """
    if DEFAULT_METHOD == "jaccard":
        return calc_jaccard_similarity(rec_a, rec_b)
    return calc_levenshtein_similarity(rec_a, rec_b)


def _evaluate_method(
    method_name: str,
    scorer,
    source_a_map: Mapping[str, dict],
    source_b_map: Mapping[str, dict],
    labeled_pairs: Sequence[dict],
    thresholds: Sequence[float] = EVAL_THRESHOLDS,
) -> None:
    """在本地自测中输出指定算法在各阈值下的正确率及误/漏匹配明细。"""
    total = len(labeled_pairs)
    print(f"\n=== {method_name} 双阈值自测 ===")
    for threshold in thresholds:
        tp = tn = fp = fn = 0
        errors = []
        for pair in labeled_pairs:
            rec_a = source_a_map[pair["id_a"]]
            rec_b = source_b_map[pair["id_b"]]
            label = pair["label"]
            score = scorer(rec_a, rec_b)
            pred = 1 if score >= threshold else 0

            if pred == 1 and label == 1:
                tp += 1
            elif pred == 0 and label == 0:
                tn += 1
            elif pred == 1 and label == 0:
                fp += 1
                errors.append(("FP", pair["id_a"], pair["id_b"], score, pair["note"]))
            else:
                fn += 1
                errors.append(("FN", pair["id_a"], pair["id_b"], score, pair["note"]))

        accuracy = (tp + tn) / total if total else 0.0
        print(
            f"阈值 {threshold:.2f} | 正确率: {tp + tn}/{total} ({accuracy:.1%}) "
            f"| TP={tp} TN={tn} FP={fp} FN={fn}"
        )
        for err_type, id_a, id_b, score, note in errors:
            print(f"  [{err_type}] {id_a}-{id_b} score={score:.4f} | {note}")


def _run_edge_case_checks() -> None:
    """验证空值、缺失字段及返回值范围约束。"""
    edge_cases = [
        ({}, {}),
        ({"name": ""}, {"name": ""}),
        ({"name": None}, {"name": "Apple iPhone 15"}),
        ({"name": "   "}, {"name": "Apple iPhone 15"}),
        ({"name": "Apple iPhone 15"}, {"name": "apple  iphone 15"}),
    ]
    for rec_a, rec_b in edge_cases:
        for fn in (calc_similarity, calc_levenshtein_similarity, calc_jaccard_similarity):
            score = fn(rec_a, rec_b)
            assert isinstance(score, float), f"返回值非 float: {type(score)}"
            assert MIN_SCORE <= score <= MAX_SCORE, f"分数越界: {score}"

    assert calc_similarity({"name": ""}, {"name": ""}) == 0.0
    assert calc_similarity({"name": "Apple iPhone 15"}, {"name": "apple  iphone 15"}) == 1.0
    assert calc_jaccard_similarity({"name": "Apple iPhone 15"}, {"name": "apple  iphone 15"}) == 1.0


if __name__ == "__main__":
    _run_edge_case_checks()

    source_a = json.loads((DATA_DIR / "source_a.json").read_text(encoding="utf-8"))
    source_b = json.loads((DATA_DIR / "source_b.json").read_text(encoding="utf-8"))
    labeled_pairs = json.loads((DATA_DIR / "labeled_pairs.json").read_text(encoding="utf-8"))

    source_a_map = {rec["id"]: rec for rec in source_a}
    source_b_map = {rec["id"]: rec for rec in source_b}

    print(f"{'Pair':<10} {'Label':<6} {'Levenshtein':>12} {'Jaccard':>10}")
    print("-" * 42)
    for pair in labeled_pairs:
        rec_a = source_a_map[pair["id_a"]]
        rec_b = source_b_map[pair["id_b"]]
        lev_score = calc_levenshtein_similarity(rec_a, rec_b)
        jac_score = calc_jaccard_similarity(rec_a, rec_b)
        print(f"{pair['id_a']}-{pair['id_b']:<6} {pair['label']:<6} {lev_score:12.4f} {jac_score:10.4f}")

    _evaluate_method("Levenshtein（主接口 calc_similarity）", calc_similarity, source_a_map, source_b_map, labeled_pairs)
    _evaluate_method("Jaccard（字符集合对比）", calc_jaccard_similarity, source_a_map, source_b_map, labeled_pairs)
    print("\n所有边界条件与自测检查通过。")
