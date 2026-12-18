# AGENTS.md — 团队开发结构与文件规范

本文件约束本项目（《人工智能》课程大作业 问题 7：面向多源商品数据的知识融合与实体消歧）下各成员及 AI 编程助手的开发方式、目录结构与文件规范。详细背景与业务说明见 [README.md](README.md)，两者冲突时以本文件与课程要求为准。

## 1. 项目目录结构（固定，不得随意增删改名）

```text
project/
├── data/
│   ├── source_a.json          # 数据源 A（正式规模 10 条商品记录）
│   ├── source_b.json          # 数据源 B（正式规模 10 条商品记录）
│   └── labeled_pairs.json     # 人工标注候选对（正式规模 16~20 组，含正负样本）
├── output/                    # 运行评测后自动生成：评测表、图表、合并结果，不手工提交代码
├── matcher_char.py            # 成员 A：纯字符相似度基线（编辑距离 / Jaccard）
├── matcher_tfidf.py           # 成员 B：N-gram / TF-IDF 统计匹配
├── matcher_multi.py           # 成员 C：多属性加权融合与消歧
├── evaluate_and_merge.py      # 成员 D：双阈值统一评测、画图与实体合并
├── README.md                  # 项目说明与协作规范
└── AGENTS.md                  # 本规范文件
```

- **禁止在项目内新建任何临时脚本、实验草稿或额外目录**；本地调试代码一律写在各自模块的 `if __name__ == "__main__":` 块内。
- 不得在 `data/` 之外另建数据目录或复制数据文件；所有模块统一读取 `data/` 下三份 JSON。

## 2. 数据文件规范

- 编码统一为 **UTF-8**，格式为合法 JSON（数组）。
- `source_a.json` / `source_b.json` 每条记录**必须完整包含以下 5 个键**：`id, name, brand, model, specs`。
  - 构造“属性缺省”难点时，缺失的 `brand`、`model` 或 `specs` **必须统一用空字符串 `""` 表示**，严禁省略键或使用 `null`。
- `labeled_pairs.json` 每组必须包含：`id_a, id_b, label, note`；`label` 取整数 `1`（同一商品）或 `0`（不同商品），`id_a` 必须来自 A 数据源，`id_b` 必须来自 B 数据源。
- 当前 `data/` 下内容为**数据结构示例**（商品各 2 条、标注 2 组），仅在成员 A 完成正式扩充（10+10 条商品、至少 10 组标注，建议 16~20 组）并确认后，全员才可依赖该数据进行最终评测；**数据冻结后任何成员不得私自修改**。
- 数据构造须覆盖四类难点：中英文品牌混写、型号一字之差、词序颠倒与促销噪音、属性缺省。

## 3. 代码接口规范（强制）

- 成员 A、B、C 的匹配模块**必须**暴露统一函数，供成员 D 直接导入调用：

```python
def calc_similarity(rec_a: dict, rec_b: dict) -> float:
    """返回两条商品记录的综合相似度，取值严格在 [0.0, 1.0] 之间。"""
```

- **空值与健壮性要求**：所有匹配函数在读取字段时，必须安全兼容空字符串（例如使用 `(rec.get("brand") or "").strip()`），不得因缺失属性抛出异常。
- **严禁作弊**：函数内不得硬编码测试集答案（不得通过 `id_a/id_b` 查表返回结果），必须仅基于记录字段内容计算相似度。
- **安全导入（无副作用）**：所有 `.py` 文件必须可被安全 `import`；模块顶层只允许定义常量、函数、类，**不得**在顶层直接执行读写文件、打印或运行评测。
  - **统计类模型例外条款**：允许 `matcher_tfidf.py` 在首次调用 `calc_similarity` 时**懒加载（lazy load）并缓存** `data/source_a.json` 与 `data/source_b.json` 的全量文本以正确拟合 IDF 权重（严禁在模块顶层直接执行 I/O）。
- 本地调试代码统一放在 `if __name__ == "__main__":` 块内。
- 成员 D 的 `evaluate_and_merge.py` 为唯一主入口，通过 `python evaluate_and_merge.py` 可完整跑通评测与合并，不得要求手动改代码路径或参数。

## 4. 分工、文件归属与 AI 协作防越权

| 成员 | 归属文件（其他成员不得直接修改） |
| :--- | :--- |
| 成员 A | `data/*.json`、`matcher_char.py` |
| 成员 B | `matcher_tfidf.py` |
| 成员 C | `matcher_multi.py` |
| 成员 D | `evaluate_and_merge.py` |

- **AI 助手防越权条款**：AI 编程助手在生成或修改代码前，须先确认当前对话所属的成员身份（A / B / C / D），**严禁越权修改他人归属文件或擅自重构公共接口**。
- 如确需修改他人文件或接口签名，必须先在群内说明并由对应成员修改或明确授权。
- 每位成员必须承担实际代码开发工作量，不得只写报告；须能说明自己所写函数与参数选择的理论依据。

## 5. 编码与风格约定

- Python 3.8+，使用标准库优先；第三方库限于 README 列出的范围（`jieba`、`scikit-learn`、`rapidfuzz`、`matplotlib`、`pandas` 等），引入新依赖需全员确认并同步写入 README。
- 文件编码统一 UTF-8；命名使用小写下划线风格（函数/变量 `snake_case`，常量 `UPPER_SNAKE_CASE`）。
- 路径读取统一基于 `Path(__file__).resolve().parent` 拼接，避免因执行命令时的工作目录不同导致找不到 `data/` 或 `output/`。
- 每个模块文件顶部保留一行中文 docstring 标明成员与职责。
- 关键算法参数（如权重、N-gram 范围、阈值）以模块级常量定义，便于成员 D 评测与报告引用，不得散落为魔法数字。
- 注释使用中文，仅解释方法依据与非显然逻辑，不写无意义注释。

## 6. 运行与产物约定

标准运行命令（在 `project/` 目录下执行）：

```bash
python evaluate_and_merge.py
```

脚本运行前须自动执行 `output/` 目录创建（`os.makedirs(..., exist_ok=True)`），运行后必须生成以下 4 个文件：

1. `output/evaluation_summary.csv`：各算法在双阈值（默认 `0.60` / `0.80`）下的正确率（Accuracy）、误匹配数（FP）、漏匹配数（FN）汇总表。
2. `output/error_cases.csv`：各算法在双阈值下出现误匹配（FP）与漏匹配（FN）的逐条明细（含 `algorithm, threshold, id_a, id_b, label, score, error_type, note`）。
3. `output/accuracy_comparison.png`：各算法在双阈值下的准确率对比图。绘图代码须配置常见中文字体回退（如 `SimHei` / `Microsoft YaHei` / `PingFang SC` / `Arial Unicode MS`）或统一使用英文标签，防止乱码。
4. `output/merged_products.json`：最终合并后的商品记录。
   - **合并规则**：自动选取双阈值评测中正确率最高（若并列则优先选 `matcher_multi`）的算法及对应最优阈值，对 `source_a` 与 `source_b` 全量记录（$10 \times 10$）做一对一贪心匹配（按相似度降序匹配且不低于阈值）；匹配成功的记录进行属性合并，冲突时优先保留非空且信息更完整的字段，未匹配的记录独立保留。

## 7. 提交与验收清单

成员完成自己模块后，自检以下各项：

- [ ] 文件位置与命名符合第 1 节目录结构，未在项目内残留临时文件；
- [ ] 数据文件缺失字段均为空字符串 `""`，无 `null` 或缺键情况；
- [ ] `calc_similarity` 接口签名、空值兼容性与 `[0.0, 1.0]` 返回值范围符合第 3 节；
- [ ] 模块可被安全 `import` 且不产生顶层副作用；
- [ ] 已用 `data/labeled_pairs.json` 在 `__main__` 中做过本地调试；
- [ ] 未越权修改他人文件或已冻结的 `data/` 文件，未硬编码测试答案；
- [ ] 报告中已记录本人模块的理论依据、实现过程、实验结果与个人分工。
