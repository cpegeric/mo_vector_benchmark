#!/usr/bin/env python3
"""
Synthetic ANLI dataset: the schema and filter shape of the knowledge-base table in the
ANLI nightly (#34386), with generated text and vectors. No real content.

What it keeps from the real data:
  - the 12 columns of ca_comprehensive_dataset, in CSV order (see schema.sql);
  - the shares the nightly filter depends on: allow_access holds OPEN in 90% of rows,
    ABO without OPEN in about 10% (most with SA_O in allow_identities); content_type holds
    日更 in about 23% and 直播 in about 7%. About 70% of rows pass the filter, as in the
    real table;
  - unit-length 1024-D question vectors.

Vectors are grouped by topic: each topic has a random unit centroid, and a row is its
topic centroid plus noise, normalized. Rows of one topic lie about 0.75-1.0 apart (L2),
rows of different topics about 1.4, so `l2_distance(...) < 0.96` keeps part of a topic.
Topic sizes are skewed, so a query from a small topic has fewer than 30 rows in range:
the case where a filtered vector search has to probe every list.

  python anli/anli_synth.py -o anli/sample/anli_1000            # the committed sample
  python anli/anli_synth.py --rows 715679 -o data/anli_full      # full size, for speed

Writes <out>.csv.gz (LOAD DATA format of the nightly: ',' separated, '"' enclosed,
NULL as \\N) and <out>.queries.json (query vectors: the stored vectors of --queries rows,
as the nightly picks them).
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import random

import numpy as np

DIM = 1024

WORDS = ("健康 饮食 运动 睡眠 营养 维生素 蔬菜 水果 习惯 季节 家庭 儿童 老人 皮肤 护理 心理 压力 "
         "课程 会议 品牌 市场 产品 服务 客户 团队 培训 管理 规划 目标 方法 经验 案例 技巧 问题 "
         "答案 指南 建议 知识 学习 工作 生活 旅行 城市 文化 历史 科技 数据 安全 质量 成本 效率 "
         "早餐 午餐 晚餐 咖啡 牛奶 鸡蛋 米饭 面条 汤 茶 水 盐 糖 油 蛋白质 纤维 钙 铁 锌 "
         "血压 血糖 体重 心脏 肠胃 眼睛 牙齿 头发 关节 免疫 感冒 过敏 炎症 疲劳 熬夜 作息 "
         "春天 夏天 秋天 冬天 早上 晚上 周末 假期 节日 生日 新年 月度 年度 每周 每天 "
         "介绍 分析 总结 对比 推荐 选择 注意 提醒 保持 改善 增加 减少 避免 坚持 开始").split()
SOURCES = (("text", 38), ("mp4", 30), ("kb_qa_text", 12), ("mp3", 11), ("img_text", 5), ("product", 2),
           ("jpg", 1), ("subject_bucket", 1))
CATEGORIES = (("", 52), ("品牌实力", 16), ("课程", 15), ("会议活动", 6), ("品牌实力,课程", 4), ("产品", 4),
              ("活动", 3))
GROUPS = ["FOA", "EM", "PC"]
IDS = ["ID_A", "ID_B", "ID_C", "ID_D", "ID_E", "ID_F", "ID_G"]


def pick(rng, weighted):
    total = sum(w for _, w in weighted)
    x = rng.uniform(0, total)
    for v, w in weighted:
        x -= w
        if x <= 0:
            return v
    return weighted[-1][0]


def access_fields(rng):
    """allow_access, allow_identities with the nightly's filter shares."""
    groups = [g for g in GROUPS if rng.random() < 0.7]
    if rng.random() < 0.90:
        access = ["OPEN"] + (["ABO"] if rng.random() < 0.85 else []) + groups
        if rng.random() < 0.15:
            return "OPEN", "OPEN"
        ids = rng.sample(IDS, rng.randint(3, len(IDS)))
    else:
        access = ["ABO"] + (groups or ["EM"])
        ids = rng.sample(IDS, rng.randint(2, len(IDS)))
        if rng.random() < 0.95:
            ids.append("SA_O")
    rng.shuffle(access)
    rng.shuffle(ids)
    return ",".join(access), ", ".join(ids)


def content_type(rng):
    parts = [p for p in pick(rng, CATEGORIES).split(",") if p]
    if rng.random() < 0.234:
        parts.append("日更")
    if rng.random() < 0.073:
        parts.append("直播")
    return ",".join(parts)


def question(rng, vocab):
    n = int(rng.lognormvariate(2.6, 0.7))
    n = max(4, min(n, 120))
    words = [rng.choice(vocab) if rng.random() < 0.7 else rng.choice(WORDS) for _ in range(n)]
    out = []
    for i, w in enumerate(words):
        out.append(w)
        if i and i % rng.randint(5, 9) == 0:
            out.append("，")
    return "".join(out) + "。"


def topics(rng, rows):
    """Topic of every row: about rows/40 topics with Zipf-like sizes."""
    k = max(8, rows // 40)
    weights = [1 / (i + 1) ** 0.8 for i in range(k)]
    total = sum(weights)
    return k, [min(k - 1, int(np.searchsorted(np.cumsum(weights) / total, rng.random()))) for _ in range(rows)]


def vec_text(v):
    return "[" + ", ".join(f"{x:.6f}" for x in v) + "]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", required=True, help="output prefix (<out>.csv.gz, <out>.queries.json)")
    ap.add_argument("--rows", type=int, default=1000)
    ap.add_argument("--queries", type=int, default=32, help="number of query vectors")
    ap.add_argument("--seed", type=int, default=34386)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    k, topic_of = topics(rng, args.rows)
    centroids = nrng.standard_normal((k, DIM)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    vocabs = [rng.sample(WORDS, 8) for _ in range(k)]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ids, vecs = [], []
    with gzip.open(args.out + ".csv.gz", "wt", encoding="utf-8", newline="") as gz:
        w = csv.writer(gz, lineterminator="\n")
        for i in range(args.rows):
            t = topic_of[i]
            noise = nrng.standard_normal(DIM).astype(np.float32)
            noise *= rng.uniform(0.65, 1.0) / np.linalg.norm(noise)
            v = centroids[t] + noise
            v /= np.linalg.norm(v)
            md5 = hashlib.md5(f"anli-synth-{args.seed}-{i}".encode()).hexdigest()
            q = question(rng, vocabs[t])
            answer = json.dumps({"title": q[:20], "tags": ",".join(vocabs[t][:3]), "summary_type": "30",
                                 "dataset": "synthetic"}, ensure_ascii=False)
            access, identities = access_fields(rng)
            deleted = "1" if rng.random() < 0.02 else "\\N"
            day = f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d} {rng.randint(0, 23):02d}:00:00"
            w.writerow([md5, q, answer, pick(rng, SOURCES), content_type(rng), vocabs[t][0], vec_text(v),
                        access, identities, deleted, day, day])
            ids.append(md5)
            vecs.append(v)
    picks = sorted(rng.sample(range(args.rows), min(args.queries, args.rows)))
    with open(args.out + ".queries.json", "w") as f:
        json.dump([{"md5_id": ids[i], "vec": vec_text(vecs[i])} for i in picks], f)
    print(f"wrote {args.out}.csv.gz ({args.rows} rows, {k} topics) and {args.out}.queries.json ({len(picks)} queries)")


if __name__ == "__main__":
    main()
