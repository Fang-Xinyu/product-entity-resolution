"""成员B：词频与统计特征匹配（N-gram / TF-IDF 余弦相似度）"""

import json
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
GRAM_SIZES = (2, 3)
THRESHOLDS = (0.60, 0.80)
BRANDS = {"苹果": "apple", "华为": "huawei", "索尼": "sony",
          "任天堂": "nintendo", "小米": "xiaomi", "罗技": "logitech", "联想": "lenovo"}
PROMOTIONS = ("官方直营", "正品保障", "顺丰包邮", "包邮", "限时特惠")


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").casefold()
    for phrase in PROMOTIONS:
        text = text.replace(phrase, " ")
    for brand, alias in BRANDS.items():
        text = text.replace(brand, " " + alias + " ")
    text = re.sub(r"apple\s*(?:iphone\s*)?(?=\d)", "apple iphone ", text)
    text = re.sub(r"(?<=\d)\s*([gt])b(?![a-z])", r"\1", text)
    # 把 12+512G 和 12G+512G 都写成 12g 512g
    text = re.sub(r"(\d+)g?\s*\+\s*(\d+[gt])", r"\1g \2", text)
    return re.sub(r"(?<=[a-z0-9])[-‐‑](?=[a-z0-9])", "", text)


def _features(record: dict) -> set:
    # 标题和属性里重复的特征只算一次
    features = set()
    for field in ("name", "brand", "model", "specs"):
        text = _clean(record.get(field))
        for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
            if len(token) == 1 or token.isascii():
                features.add(token)
            for n in GRAM_SIZES:
                features.update(token[i:i+n] for i in range(len(token) - n + 1))
    return features


def _read(filename: str) -> list:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _fit_idf():
    records = _read("source_a.json") + _read("source_b.json")
    counts = Counter(term for record in records for term in _features(record))
    base = 1 + math.log(1 + len(records))
    # 没见过的特征按 df = 0 计算
    return {term: base - math.log(1 + df) for term, df in counts.items()}, base


def calc_similarity(rec_a: dict, rec_b: dict) -> float:
    a, b = _features(rec_a), _features(rec_b)
    common = a & b
    if not common:
        return 0.0
    idf, unseen = _fit_idf()

    def squared_weights(terms):
        return math.fsum(idf.get(t, unseen) ** 2 for t in terms)

    # 每个特征只计一次，所以点积就是共有特征的 IDF 平方和
    norm_a, norm_b = squared_weights(a), squared_weights(b)
    if a == b:
        return 1.0
    return min(1.0, squared_weights(common) / math.sqrt(norm_a * norm_b))


if __name__ == "__main__":
    source_a = {r["id"]: r for r in _read("source_a.json")}
    source_b = {r["id"]: r for r in _read("source_b.json")}
    results = []
    for pair in _read("labeled_pairs.json"):
        a_id, b_id = pair["id_a"], pair["id_b"]
        score = calc_similarity(source_a[a_id], source_b[b_id])
        results.append((score, pair["label"]))
        print(f"{a_id} {b_id}  标注={pair['label']}  相似度={score:.4f}")
    for threshold in THRESHOLDS:
        fp = sum(s >= threshold and y == 0 for s, y in results)
        fn = sum(s < threshold and y == 1 for s, y in results)
        if results:
            accuracy = 1 - (fp + fn) / len(results)
            print(f"阈值={threshold:.2f}  准确率={accuracy:.2%}  FP={fp}  FN={fn}")
