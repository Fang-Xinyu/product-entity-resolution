"""成员C：多属性加权融合与消歧"""

import re
import unicodedata


WEIGHTS = {"model": 0.45, "brand": 0.25, "name": 0.20, "specs": 0.10}
PENALTIES = {"brand": 0.20, "model": 0.25, "category": 0.20, "capacity": 0.40}
CONFIDENCE = {"字段": 1.0, "名称": 0.85, "未收录": 0.60, "未知": 0.0}
WEIGHT_PROFILES = {
    "默认": WEIGHTS,
    "偏重名称": {"model": 0.20, "brand": 0.25, "name": 0.45, "specs": 0.10},
    "偏重型号": {"model": 0.60, "brand": 0.20, "name": 0.10, "specs": 0.10},
}
WEAK_LIMIT = 0.50
THRESHOLDS = (0.60, 0.80)

ALIASES = {
    "苹果": "apple", "索尼": "sony", "华为": "huawei", "小米": "xiaomi",
    "罗技": "logitech", "联想": "lenovo", "任天堂": "nintendo", "三星": "samsung",
}
KNOWN_BRANDS = frozenset(ALIASES.values())
BRAND_RE = re.compile("|".join(ALIASES) + r"|(?<![a-z])(?:" +
                      "|".join(ALIASES.values()) + r")(?![a-z])")
NOISE_RE = re.compile(r"[【\[]?(?:官方直营|正品保障|顺丰包邮)[】\]]?")
CATEGORY_WORDS = {
    "手机": r"手机|iphone|smartphone",
    "耳机": r"耳机|airpods|headphones|earbuds",
    "鼠标": r"鼠标|mouse",
    "键盘": r"键盘|keyboard",
    "笔记本": r"笔记本|laptop|macbook",
    "平板": r"平板|ipad|tablet",
    "相机": r"相机|camera",
    "游戏机": r"游戏机|switch",
}
VERSION = r"(?:\s*(?:pro\s*max|pro\+|pro|plus|mini|ultra|lite|max|fe|\+(?!\d)))?"
# 先保留系列专用写法，再识别字母前缀和数字组成的型号。避免把容量当型号。
MODEL_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:iphone|mate|xiaomi)\s*\d{1,2}"
    r"|wh[ -]?\d+xm\d+|mx\s*master\s*\d+s?"
    r"|airpods(?:\s*\d+)?|switch(?:\s*oled)?"
    r"|[a-z]{1,8}-?\d{2,6}[a-z]{0,3}"
    r")" + VERSION + r"(?![a-z0-9])"
)
SHORT_MODEL_RE = re.compile(r"\d{1,2}" + VERSION)
COMBO_RE = re.compile(r"(?<!\d)(\d+)\s*(?:gb?)?\s*\+\s*(\d+)\s*([gt])b?(?![a-z])")
CAPACITY_RE = re.compile(r"(?<![a-z0-9])(\d+)\s*([gt])(b?)(?![a-z0-9])")
COLOR_RE = re.compile(r"铂金银|雅川青|石墨黑|黑色|白色|银色|蓝色|红色|金色|灰色")


def clean_text(value):
    text = unicodedata.normalize("NFKC", value or "").casefold()
    return " ".join(NOISE_RE.sub(" ", text).split())


def extract_category(value):
    text = clean_text(value)
    # 配件名称里常包含适配机型，优先识别配件本身。
    if re.search(r"手机壳|保护壳|手机套|phone case", text):
        return "保护壳"
    found = [key for key, pattern in CATEGORY_WORDS.items() if re.search(pattern, text)]
    return found[0] if len(found) == 1 else ""


def normalize_brand(value):
    brand = clean_text(value)
    return ALIASES.get(brand, brand)


def extract_brand(rec):
    brand = normalize_brand(rec.get("brand"))
    if brand:
        return brand, "字段" if brand in KNOWN_BRANDS else "未收录"
    candidates = {normalize_brand(x) for x in BRAND_RE.findall(clean_text(rec.get("name")))}
    if len(candidates) == 1:
        return candidates.pop(), "名称"
    return "", "未知"


def canonical_name(value):
    return BRAND_RE.sub(lambda m: " " + normalize_brand(m.group()) + " ", clean_text(value))


def normalize_model(value, brand="", name=""):
    text = canonical_name(value).strip()
    if SHORT_MODEL_RE.fullmatch(text):
        if brand == "xiaomi":
            text = "xiaomi " + text
        elif brand == "apple" and re.search(r"iphone|苹果\s*\d|手机", clean_text(name)):
            text = "iphone " + text
        else:
            return ""
    if MODEL_RE.fullmatch(text):
        return re.sub(r"[\s-]", "", text).replace("+", "plus")
    return ""


def extract_model(rec, brand):
    name = rec.get("name")
    model = normalize_model(rec.get("model"), brand, name)
    if model:
        return model, "字段"
    text = canonical_name(name)
    if brand == "apple" and re.search(r"苹果\s*\d|手机", clean_text(name)):
        text = re.sub(r"\bapple\s+(?=\d)", "iphone ", text)
    candidates = {normalize_model(m.group()) for m in MODEL_RE.finditer(text)}
    if len(candidates) == 1:
        return candidates.pop(), "名称"
    # 未收录的结构化型号只用于确认完全一致，不据此施加强惩罚。
    raw = clean_text(rec.get("model"))
    if not candidates and re.fullmatch(r"(?=.*[a-z])(?=.*[0-9])[a-z0-9 -]+", raw):
        if not re.fullmatch(r"\d+\s*[gt]b?", raw):
            return raw, "未收录"
    return "", "未知"


def capacity_gb(number, unit):
    """统一使用 GB 数值，按 1 TB = 1024 GB 比较商品标称容量。"""
    return int(number) * (1024 if unit == "t" else 1)


def parse_specs(value):
    text = clean_text(value)
    specs = {}
    combo = COMBO_RE.search(text)
    if combo:
        specs["ram"] = int(combo[1])
        specs["storage"] = capacity_gb(combo[2], combo[3])
    else:
        capacities = [
            capacity_gb(n, unit) for n, unit, suffix in CAPACITY_RE.findall(text)
            if n + unit not in ("4g", "5g") or suffix
        ]
        # 两个相差明显的容量按内存和存储解析，避免把相邻的可选容量当组合。
        if len(capacities) == 2:
            small, large = sorted(capacities)
            if small <= 64 and large >= 4 * small:
                specs.update(ram=small, storage=large)
        elif len(capacities) == 1:
            if re.search(r"运行内存|运存|\bram\b", text):
                specs["ram"] = capacities[0]
            elif capacities[0] >= 64 or re.search(r"存储|硬盘|\brom\b", text):
                specs["storage"] = capacities[0]
    size = re.search(r"(\d+(?:\.\d+)?)\s*英寸", text)
    color = COLOR_RE.search(text)
    if size:
        specs["size"] = size[1]
    if color:
        specs["color"] = color[0]
    return specs


def specs_similarity(left, right):
    shared = left.keys() & right.keys()
    if not shared:
        return None
    return sum(left[k] == right[k] for k in shared) / len(shared)


def name_tokens(value):
    text = COMBO_RE.sub(r"\1g+\2\3", canonical_name(value))
    text = CAPACITY_RE.sub(r"\1\2", text)
    text = re.sub(r"[\W_]", "", text)
    if len(text) < 2:
        return {text} if text else set()
    return {text[i:i+2] for i in range(len(text) - 1)}


def name_similarity(left, right):
    """字符二元组 Dice，词块换位只影响边界处的二元组。"""
    if not left or not right:
        return None
    return 2 * len(left & right) / (len(left) + len(right))


def features(rec):
    brand, brand_source = extract_brand(rec)
    model, model_source = extract_model(rec, brand)
    specs = clean_text(rec.get("specs"))
    name = rec.get("name")
    # 结构化规格覆盖名称中同类属性，未填写的属性允许逐项回填。
    inferred, explicit = parse_specs(name), parse_specs(specs)
    confidence = {
        "brand": CONFIDENCE[brand_source],
        "model": CONFIDENCE[model_source],
        "name": 1.0,
        "specs": CONFIDENCE["字段" if explicit else "名称"],
    }
    return {
        "brand": brand, "brand_source": brand_source,
        "model": model, "model_source": model_source,
        "specs": {**inferred, **explicit},
        "category": extract_category(name), "confidence": confidence,
        "name": name_tokens(rec.get("name")),
    }


def compare_exact(a, b, key):
    if not a[key] or not b[key]:
        return None
    if a[key] == b[key]:
        return 1.0
    if "未收录" in (a[key + "_source"], b[key + "_source"]):
        return None
    return 0.0


def score_details(rec_a, rec_b, enabled=None, weights=None):
    """返回分项、证据权重及冲突原因，允许自测独立切换权重与惩罚。"""
    if enabled is None:
        enabled = PENALTIES
    if weights is None:
        weights = WEIGHTS
    a, b = features(rec_a), features(rec_b)
    scores = {
        "model": compare_exact(a, b, "model"),
        "brand": compare_exact(a, b, "brand"),
        "name": name_similarity(a["name"], b["name"]),
        "specs": specs_similarity(a["specs"], b["specs"]),
    }
    # 未知属性不进入分母，明确冲突的零分属性仍保留权重。
    active = {
        k: w * min(a["confidence"][k], b["confidence"][k])
        for k, w in weights.items() if scores[k] is not None and w > 0
    }
    total = sum(active.values())
    weights = {k: w / total for k, w in active.items()}
    base = sum(weights[k] * scores[k] for k in weights)
    weak = not ({"name", "model"} & active.keys())
    score = min(base, WEAK_LIMIT) if weak else base
    conflicts = [k for k in ("brand", "model") if scores[k] == 0.0]
    if a["category"] and b["category"] and a["category"] != b["category"]:
        conflicts.append("category")
    # 按具体配置识别商品。仅颜色差异不触发强惩罚。
    shared = a["specs"].keys() & b["specs"].keys()
    if any(a["specs"][k] != b["specs"][k] for k in shared & {"ram", "storage"}):
        conflicts.append("capacity")
    factor = 1.0
    for key in conflicts:
        if key in enabled:
            factor *= PENALTIES[key]
    return {
        "scores": scores, "weights": weights, "base": base, "weak": weak,
        "conflicts": conflicts, "factor": factor,
        "score": max(0.0, min(1.0, score * factor)),
    }


def calc_similarity(rec_a: dict, rec_b: dict) -> float:
    """返回商品相似度，由统一评测模块决定匹配阈值。"""
    return score_details(rec_a, rec_b)["score"]


if __name__ == "__main__":
    import json
    import math
    from copy import deepcopy
    from pathlib import Path

    data_dir = Path(__file__).resolve().parent / "data"

    def read_data(filename):
        return json.loads((data_dir / filename).read_text(encoding="utf-8"))

    def load_source(filename):
        records = read_data(filename)
        index = {r["id"]: r for r in records}
        assert len(index) == len(records)
        for rec in records:
            assert all(isinstance(rec[k], str) for k in ("id", "name", "brand", "model", "specs"))
        return index

    source_a = load_source("source_a.json")
    source_b = load_source("source_b.json")
    pairs = read_data("labeled_pairs.json")
    assert len({(p["id_a"], p["id_b"]) for p in pairs}) == len(pairs)
    assert all(p["label"] in (0, 1) and "note" in p for p in pairs)

    cleaned = clean_text("【官方直营】 Ｍａｔｅ ６０ Pro ")
    assert clean_text(cleaned) == cleaned == "mate 60 pro"
    assert calc_similarity({}, {"brand": None, "name": ""}) == 0.0
    assert calc_similarity({"brand": "苹果"}, {"brand": "Apple"}) == WEAK_LIMIT
    assert calc_similarity({"specs": "128G"}, {"specs": "128GB"}) == WEAK_LIMIT
    assert specs_similarity(parse_specs("128G"), parse_specs("256GB")) == 0
    assert parse_specs("12+512G") == parse_specs("12GB+512GB")
    assert extract_model({"name": "5G 128GB 16英寸"}, "")[0] == ""
    assert not score_details({"brand": "新品牌"}, {"brand": "苹果"})["conflicts"]
    assert calc_similarity({"model": "X-123"}, {"model": "x-123"}) == 1.0
    assert extract_brand({"name": "pineapple"})[0] == ""
    assert extract_model({"name": "联想 Y9000P 32G 1T"}, "lenovo")[0] == "y9000p"
    assert normalize_model("15", "apple", "苹果15 手机") == "iphone15"
    assert normalize_model("Mate 60") != normalize_model("Mate 60 Pro")
    assert normalize_model("WH-1000XM4") != normalize_model("WH-1000XM5")

    # 人工构造的回归用例只验证规则边界，不混入团队评测。
    cases = [
        ("华为 P60", "华为 P60 Pro", False),
        ("Samsung Galaxy S24", "Samsung Galaxy S24 Ultra", False),
        ("苹果手机", "苹果耳机", False),
        ("Apple iPhone 15 128GB", "苹果 iPhone 15 512G", False),
        ("相机 ZX-900", "相机 ZX-901", False),
        ("三星 Galaxy S24+", "Samsung S24", False),
        ("苹果 iPhone 15 手机壳", "苹果 iPhone 15 手机", False),
        ("索尼耳机", "苹果耳机", False),
        ("华为 P60 Pro", "HUAWEI P60Pro", True),
        ("三星 Galaxy S24 Ultra", "Samsung S24 Ultra", True),
        ("相机 ZX-900", "相机 ZX900", True),
        ("苹果15 128GB", "Apple iPhone 15 128G", True),
        ("联想 Y9000P 32GB 1TB", "联想 Y9000P 32G 1T", True),
        ("苹果 iPhone 15 手机", "苹果 iPhone 15", True),
        ("联想 Y9000P 32GB 1024GB", "联想 Y9000P 32G 1T", True),
        ("华为 P60 8+256G", "华为 P60 12+256G", False),
        ("华为 P60 8GB RAM", "华为 P60 256GB", True),
        ("小米14 5G手机 256GB", "小米 14 256G", True),
    ]
    assert parse_specs("8GB RAM") == {"ram": 8}
    assert parse_specs("32G 1T") == parse_specs("32GB 1024GB")
    assert parse_specs("5G 128GB") == {"storage": 128}
    for first, second, expected in cases:
        result = calc_similarity({"name": first}, {"name": second})
        assert (result >= max(THRESHOLDS) if expected else result < min(THRESHOLDS)), (
            first, second, result)
    print("额外回归检查通过", len(cases))

    original = deepcopy((source_a, source_b))
    for left in source_a.values():
        for right in source_b.values():
            value = calc_similarity(left, right)
            assert isinstance(value, float) and math.isfinite(value) and 0 <= value <= 1
            assert value == calc_similarity(right, left) == calc_similarity(left, right)
            assert value == calc_similarity(dict(left, id="X"), dict(right, id="Y"))
    assert original == (source_a, source_b)
    print("跨源组合检查通过", len(source_a) * len(source_b))

    samples = {}
    for pair in pairs:
        aid, bid = pair["id_a"], pair["id_b"]
        left, right = source_a[aid], source_b[bid]
        samples[(aid, bid)] = (left, right, pair["label"])
        detail = score_details(left, right)
        print(aid, bid, "标签", pair["label"], detail["scores"],
              "冲突", detail["conflicts"], "基础分", detail["base"],
              "系数", detail["factor"], "总分", detail["score"])

    def evaluate(threshold, enabled, weights):
        counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
        predictions, errors = {}, []
        for key, (left, right, label) in samples.items():
            score = score_details(left, right, enabled, weights)["score"]
            prediction = score >= threshold
            predictions[key] = prediction
            outcome = ("T" if prediction == label else "F") + ("P" if prediction else "N")
            counts[outcome] += 1
            if prediction != label:
                errors.append((key, outcome))
        accuracy = (counts["TP"] + counts["TN"]) / len(samples)
        return predictions, counts, accuracy, errors

    for threshold in THRESHOLDS:
        baseline = {}
        for enabled in ((), ("brand",), ("model",), ("brand", "model"), tuple(PENALTIES)):
            predictions, counts, accuracy, errors = evaluate(threshold, enabled, WEIGHTS)
            if not enabled:
                baseline = predictions
            changed = [key for key in predictions if predictions[key] != baseline[key]]
            print(threshold, enabled, counts, f"正确率 {accuracy:.2%}",
                  "错误", errors, "相对无惩罚改变", changed)

        # 交叉比较权重与惩罚，避免把两类改动的效果混为一谈。
        for profile, weights in WEIGHT_PROFILES.items():
            for enabled in ((), tuple(PENALTIES)):
                _, counts, accuracy, _ = evaluate(threshold, enabled, weights)
                print("权重实验", threshold, profile, "全惩罚" if enabled else "无惩罚",
                      counts, f"正确率 {accuracy:.2%}")
