# MatrixOne 向量检索基准（Wiki-all）

用 cuVS Bench 的 [Wiki-all 数据集](https://docs.rapids.ai/api/cuvs/nightly/cuvs_bench/wiki_all_dataset/)
（真实 768 维 float32 向量）测 MatrixOne 向量索引的**建索引时间、召回率和 QPS / 延迟**，
覆盖 ivfflat、hnsw（CPU）与 ivfpq、cagra（GPU），以及无过滤、`file_id` 过滤、过滤 + 距离阈值
三种查询和全部过滤检索模式（`BY RANK WITH OPTION 'mode=...'`）。

全文检索（fulltext2）基准与验收套件在 [`fulltext/`](fulltext/README.md)；全文 + 向量的混合检索基准
（中文 RAG 数据，`MATCH` 过滤的向量检索）是 [`hybrid/hybrid_bench.py`](hybrid/hybrid_bench.py)，
由同一个验收套件运行。

**修复某条具体查询的 PR，用查询用例（query case）验收**：[`cases/`](cases/README.md)。
`python cases/case_bench.py new <issue>_<名称>` 在 `cases/local/`（已被 git 忽略）生成用例模板，写入问题里的 SQL、数据和索引，
在 base 与 head 两个构建上各跑一次 `run`，再 `compare`（召回、错误行、报错、QPS / 延迟），
用例文件和结果都留在自己那边（或自己的 fork），把对比数字写进 PR；`cases/` 下的用例只是示例，本仓库不接收新用例。全文、向量、混合检索都适用；示例是
[`cases/34386_anli.json`](cases/34386_anli.json)（ANLI，[合成数据](anli/README.md)）。
不要提交真实的客户或内部数据，用同结构、同取值分布的合成数据代替。

| 文件 | 作用 |
|---|---|
| `run_wiki.py` | **主入口**：生成 CSV、建表、导入、建索引、生成 GT 文件、跑召回 / QPS（一个配置一次一个操作） |
| `run_vector_test.py` | `run_wiki.py` 背后的实现；也可单独用 `run` 子命令跑召回 |
| `eval_vector_search_from_table.py` | 评测核心：发查询、算 GT 与召回、统计 QPS / 延迟 |
| `run_matrix.py` / `aggregate.py` | 基列类型 × 量化方式的整套扫描与跨算法汇总 |
| `rerank_bench.py` | hnsw 参数扫描 + SQL 精排（re-rank） |
| `recall_narrow.py`、`gen_narrow_base.py` | int8 / uint8 **基列**表的数据生成与召回 |
| `gen.py`、`gen_multi.sh` | fbin → CSV（单文件 / 多进程分片） |
| `sql_config_simple.json` | 三种查询的 SQL 模板与距离阈值 |
| `cfg/*.json` | 各算法、各规模的示例配置；`cfg/templates/` 为 `run_matrix.py` 的规模模板 |
| `cases/case_bench.py` | 查询用例：`new` 生成模板，`run` 在当前构建上跑用例，`compare` 对比 base 与 head，`report` 对比同一次运行中的 `variants`（如会话变量 A/B）；字段沿用 `cfg/*.json`（`database`、`table`、`index`、`env`、`dataset`） |
| `scripts/cluster.sh` | 用指定的 `mo-service` 和集群目录（`etc/launch/*.toml`、独立 `mo-data`）启动、停止、重启本地 MatrixOne |
| `anli/anli_synth.py` | 合成 ANLI 数据（#34386 的表结构与过滤分布），附 1000 行样本 |
| `results/` | 验收套件与查询用例的默认结果目录（`--results-dir` 或 `MO_BENCH_RESULTS` 可改），已被 git 忽略；本仓库为共享工具，**不要提交结果** |

---

## 1. 准备

### 1.1 依赖与 MatrixOne

```bash
pip install -r requirements.txt        # numpy pymysql boto3 ...
```

需要一个可连接的 MatrixOne（默认 `127.0.0.1:6001`，用户 `dump` / `111`）。过滤检索模式
`iterative_filter` 需要包含 PR #34195 的版本；其余模式 MatrixOne main 已支持。
ivfpq / cagra 需要 GPU 版 MatrixOne（`MO_CL_CUDA=1`）。

### 1.2 MatrixOne 缓存设置（CN 的 `.toml`）

查询性能取决于数据和索引是否在缓存里。CN 配置（如 `etc/launch/cn.toml`）中 `SHARED` 文件服务的
`[fileservice.cache]` 段控制三层缓存；**该段必须紧跟在 `name = "SHARED"` 的 `[[fileservice]]` 之后**
（TOML 中它属于最近的一个 `[[fileservice]]`）：

```toml
[[fileservice]]
name = "SHARED"
backend = "DISK"                      # 本地单机；对象存储用 S3 / MINIO 等
data-dir = "mo-data/shared"

[fileservice.cache]
# 内存缓存：表数据块、ivfflat 索引条目等的读缓存
memory-capacity = "16GB"
# 磁盘缓存：对象存储的本地副本（本地 DISK 后端时作用有限）
disk-capacity = "64GB"
disk-path = "mo-data/file-service-cache"
disk-min-evict-interval = "7m"
disk-evict-target = 0.8
# 索引文件缓存：hnsw / cagra / ivfpq 等向量索引文件的本地副本，与磁盘缓存分开计容量
index-file-disk-capacity = "32GB"
index-file-disk-path = "mo-data/index-file-cache"
index-file-idle-ttl = "0s"            # 无引用条目的空闲回收时间；0 = 只在磁盘空间不足时回收
```

| 键 | 默认值 | 含义 |
|---|---|---|
| `memory-capacity` | 512MB | 内存缓存容量 |
| `disk-capacity` | 8GB | 磁盘缓存容量 |
| `disk-path` | `<data-dir>-cache` | 磁盘缓存目录 |
| `disk-min-evict-interval` / `disk-evict-target` | — | 磁盘缓存回收的最小间隔 / 回收到容量的比例 |
| `index-file-disk-capacity` | 8GB | 索引文件缓存容量；≤ 1 字节为关闭（只对 CN 的 SHARED 生效） |
| `index-file-disk-path` | `<disk-path>-index-file` | 索引文件缓存目录 |
| `index-file-idle-ttl` | 0 | 无引用条目空闲多久后回收；0 关闭空闲回收（磁盘剩余 < 10% 时仍按 LRU 回收到 15%） |
| `index-file-rebuild-cache` | `read-write` | 重建索引文件时如何使用内存 / 磁盘缓存：`read-write` / `read` / `none` |
| `index-file-check-on-startup` | false | 进程启动后首次打开缓存的索引文件时校验完整 checksum |

建议：内存缓存放得下所测索引的热数据（1M × 768 维 float32 ivfflat 条目约 3 GB；10M 约 30 GB），
索引文件缓存放得下 hnsw / GPU 索引文件；对比不同版本时缓存配置保持一致。仓库里的 `mo_config/*.toml`
是一套单机示例配置。§6 的参考结果用的是默认值（未配置 `[fileservice.cache]`）。

### 1.3 数据集

```bash
curl -L -O https://data.rapids.ai/raft/datasets/wiki_all_1M/wiki_all_1M.tar     # 1M，约 2.9 GB
curl -L -O https://data.rapids.ai/raft/datasets/wiki_all_10M/wiki_all_10M.tar   # 10M
tar -xf wiki_all_1M.tar
# 88M 全量（分卷）：
mkdir -p wiki_all_88M
curl -s https://data.rapids.ai/raft/datasets/wiki_all/wiki_all.tar.{00..9} | tar -xf - -C wiki_all_88M/
```

| 文件 | 用途 | 配置键 |
|---|---|---|
| `base.<N>.fbin` | 库内向量 | `dataset.base_fbin` |
| `queries.fbin` | 查询向量（与库内向量不重叠） | `dataset.query_fbin` |
| `groundtruth.<N>.neighbors.ibin` | 每条查询的全表精确 Top-100 | `dataset.groundtruth_ibin` |

**把数据集放到（或软链到）仓库目录下**，示例配置用的是相对路径，按仓库目录解析，与当前工作目录无关：

```bash
ln -s /path/to/wiki_all_1M  wiki_all_1M      # 仓库根目录下；wiki_all_* 已在 .gitignore
```

---

## 2. 配置文件

每个 `cfg/*.json` 描述一个“表 + 索引 + 查询会话”。

| 键 | 含义 |
|---|---|
| `host` / `port` / `user` / `password` | 连接 |
| `database` / `table` | 库表；`setup` / `all` 会先 `DROP DATABASE` 再建 |
| `dimension` | 向量维度（wiki_all 为 768） |
| `base_type` | 可选，基列类型：`f32`（默认 `vecf32`）/ `f16` / `bf16` / `int8` / `uint8` |
| `index` | 建索引参数，见下表；直接拼进 `CREATE INDEX` |
| `env` | 查询会话变量，每个连接都会 `SET k = v`（如 `probe_limit`、`experimental_hnsw_index`） |
| `dataset.csv` | `gen_csv` 的默认输出、`setup` / `import` 的默认 LOAD DATA 输入 |
| `dataset.base_fbin` / `query_fbin` / `groundtruth_ibin` / `id_offset` | 数据集文件；库内 `id = 向量下标 + id_offset`（默认 1） |
| `dataset.s3` / `fbin_s3` / `ann_s3` / `gt_source` | 可选，从对象存储导入 / 下载评测文件（见 §7） |

`dataset` 下的相对路径按仓库目录解析，绝对路径原样使用。

### 2.1 `index`

| 键 | 适用 | 生成的 SQL |
|---|---|---|
| `name` / `type` / `op_type` | 全部 | `CREATE INDEX <name> USING <type> ... op_type "<op_type>"`（`vector_l2_ops` 等） |
| `include` | 全部 | 字符串数组，`INCLUDE (\`c1\`, \`c2\`)`：把这些列存进索引，过滤在索引检索里执行；`mode=iterative_filter` 要求每个过滤列都在其中 |
| `quantization` | 全部 | 索引条目的存储类型：`float32` / `float16` / `bf16` / `int8` / `uint8`（int8 / uint8 仅 L2） |
| `lists` | ivfflat / ivfpq | 聚类中心数 |
| `kmeans_train_percent` / `kmeans_max_iteration` | ivfflat / ivfpq | k-means 采样百分比 / 迭代次数（> 0 才写入） |
| `m` / `ef_construction` / `ef_search` | hnsw | 图度数、建图 / 查询的候选列表长度 |
| `m` / `bits_per_code` | ivfpq | PQ 子空间数 / 每码位数 |
| `intermediate_graph_degree` / `graph_degree` / `itopk_size` | cagra | 图参数 |
| `distribution_mode` | ivfpq / cagra | `single` / `sharded`（单卡放不下时分片） |
| `max_index_capacity` | hnsw / ivfpq / cagra | 每个索引分片的容量上限；`0` 表示由服务端决定（不写入 SQL） |

例：带 `INCLUDE` 的 ivfflat（`cfg/ivfflat_1M_include.json`）

```json
"index": {
  "name": "idx_l2", "type": "ivfflat", "lists": 1000, "op_type": "vector_l2_ops",
  "quantization": "float32", "kmeans_train_percent": 10, "kmeans_max_iteration": 20,
  "include": ["file_id"]
}
```

→ `CREATE INDEX idx_l2 USING ivfflat ON t(embedding) lists=1000 op_type "vector_l2_ops" quantization "float32" kmeans_train_percent 10 kmeans_max_iteration 20 INCLUDE (`file_id`)`

### 2.2 示例配置

| 配置 | 索引 | 说明 |
|---|---|---|
| `cfg/ivfflat_1M.json` | ivfflat, 1000 lists, `probe_limit` 32 | CPU；1M 上 recall@10 ≈ 0.96 |
| `cfg/ivfflat_1M_include.json` | 同上 + `INCLUDE (file_id)` | 与上一个共用同一张表；`iterative_filter` 用这个 |
| `cfg/hnsw.json` | hnsw, m=100, ef_construction=400, ef_search=200 | CPU；1M |
| `cfg/ivfflat_10M.json` / `ivfflat_88M.json` | ivfflat | 10M 含 S3 导入与 ann_s3 示例；10M 配置的基列一律为 `bf16`（`base_type`） |
| `cfg/ivfpq_{1M,10M,10M_sharded,88M}.json` | ivfpq + `INCLUDE (file_id)` | GPU |
| `cfg/cagra_{1M,10M,10M_sharded,88M}.json` | cagra + `INCLUDE (file_id)` | GPU |
| `cfg/wiki_smoke_{f32,f16,bf16,int8}.json` | ivfflat, 16 lists | 各基列类型的冒烟配置（无 `base_fbin`，用 `--csv` 导入对应基列类型的 CSV） |
| `cfg/s3_credentials.json` | — | S3 AK/SK 占位文件，填写后**不要提交** |

---

## 3. 端到端流程（推荐：CSV + LOAD DATA）

**导入一律先生成 CSV，再用 `LOAD DATA` 批量导入**，不要用逐行 / 逐批 `INSERT`：1M 行 LOAD DATA
约 1 分钟，INSERT 要数十分钟。`setup` / `import` 的导入优先级为
**S3 LOAD DATA > CSV LOAD DATA（`--csv` / `--input-csv-prefix` / `dataset.csv`）> fbin INSERT**；
没有 CSV 和 S3 时才会退回 INSERT，并打印警告。

```bash
CFG=cfg/ivfflat_1M.json

# 1) fbin → CSV（不连库）。默认写到 cfg.dataset.csv，也可 --output 指定
python run_wiki.py gen_csv --config $CFG --output /data/wiki_1M.csv

# 2) 建库建表 → LOAD DATA → 建索引
python run_wiki.py setup --config $CFG --csv /data/wiki_1M.csv

# 3) 召回 / QPS
python run_wiki.py recall --config $CFG -n 1000 -k 10 --concurrency 8 --warmup 1000
```

- CSV 用服务端 `LOAD DATA INFILE`（非 LOCAL）导入：**路径必须是 MatrixOne 服务端可读的路径**。
- CSV 为 6 列（`id,file_id,content,embedding,page_num,meta`，带表头），`id` 从 1 连续编号，
  与 cuVS ground truth 对齐（`id_offset = 1`）。
- `file_id = 20000000 + (id - 1) % 50`：50 个取值，每个占 2% 的行（`--file-id-base` /
  `--distinct-file-ids` 可改，评测时用同样的值）。
- 多个 fbin 或超大数据（如 88M）：`gen_csv --output-csv-prefix /data/wiki_` 或
  `./gen_multi.sh -i base.88M.fbin -o /data/wiki_88M_part -n 10` 分片生成，
  再 `setup --input-csv-prefix /data/wiki_88M_part` 依次 LOAD。
- 表结构：`id BIGINT AUTO_INCREMENT PRIMARY KEY, file_id BIGINT, content TEXT, embedding VECF32(768), page_num INT, meta JSON`，
  另有 `file_id` 二级索引和 `content` 的 ngram 全文索引。

换索引只需重建索引，数据不动：

```bash
python run_wiki.py drop_index   --config cfg/ivfflat_1M.json
python run_wiki.py create_index --config cfg/hnsw.json            # 同一张表上换成 hnsw
```

### 子命令

| 命令 | 作用 |
|---|---|
| `all` | `setup` + `recall` |
| `setup` | 清库建表 → 导入 → 建索引 |
| `create_table` / `import` / `create_index` / `drop_index` | 单步 |
| `gen_csv` | fbin → CSV（不连库） |
| `ann` | 用 `mode=force` 精确查询生成 GT 文件（fvecs / ivecs / id_mapping / filters），见 §7 |
| `recall` | 召回 + QPS / 延迟 |

完整参数：`python run_wiki.py -h`。

---

## 4. 查询

### 4.1 三种查询（`--sql-mode`，模板在 `sql_config_simple.json`）

| `--sql-mode` | SQL |
|---|---|
| `l2_only`（默认） | `SELECT file_id, id FROM t ORDER BY l2_distance(embedding, ?) ASC LIMIT k` |
| `l2_filter` | `... WHERE file_id = ? ORDER BY dist ASC LIMIT k` |
| `l2_filter_threshold` | `... WHERE file_id = ? AND l2_distance(embedding, ?) <= 2.5 ORDER BY dist ASC LIMIT k`（阈值 `m3_l2_filter_threshold.extra.max_distance`） |

过滤查询的 `file_id` 取法：

| 参数 | 含义 |
|---|---|
| `--distribute-file-ids` | **推荐**。第 i 条查询过滤 `file_id = base + i % distinct`，覆盖全部分区；GT 为该分区内的精确 Top-K（见 §5） |
| `--filter-val <file_id>` | 所有查询用同一个 `file_id` |
| `--filter-file-id-base` / `--filter-distinct-file-ids` | 与导入时的 file_id 规则一致（默认 20000000 / 50） |

### 4.2 过滤检索模式（`--filter-mode` → `BY RANK WITH OPTION 'mode=...'`）

| 模式 | 含义 | 适用 |
|---|---|---|
| 不指定 | 服务端默认：ivfflat、hnsw 为 `auto`（`enable_vector_auto_mode_by_default`），其他索引为 `post` | 全部 |
| `post` | 先索引检索 Top-K，再过滤；选择率低时结果不足 K 行、召回很低 | 全部 |
| `pre` | 过滤在一次索引检索里执行 | 全部 |
| `iterative` | `pre`，页不满时扩大检索（ivfflat 多探 list，图索引加大 itopk），直到 `max_nprobe` / `max_itopk` | 全部 |
| `include` | `iterative` 的别名 | 全部 |
| `iterative_filter` | ivfflat：按轮探测 list，每轮只在新探测的 list 里执行过滤；**所有过滤列都必须在 `INCLUDE` 中**（或主键），否则报错 | ivfflat |
| `auto` | 由过滤与选择率选择执行方式 | 全部 |
| `force` | 不走索引的精确检索（GT 即用它算） | 全部 |

### 4.3 检索参数（`--rank-option key=value`，可多次）

追加到 `BY RANK WITH OPTION`，例如 `--filter-mode iterative --rank-option nprobe=32 --rank-option max_nprobe=256`
→ `BY RANK WITH OPTION 'mode=iterative', 'nprobe=32', 'max_nprobe=256'`。

| 键 | 适用 | 含义 |
|---|---|---|
| `itopk` / `max_itopk` | 全部 | 内部候选数：起始 / 上限 |
| `nprobe` / `max_nprobe` | ivfflat / ivfpq | 探测的 list 数：起始 / 上限 |

值为正整数；不属于该索引的参数会被服务端拒绝。也可以用会话变量（写进 `cfg.env`）：
`probe_limit`（nprobe 默认值）、`vector_itopk`、`vector_max_itopk`、`vector_max_nprobe`。

### 4.4 其他评测参数

| 参数 | 含义 |
|---|---|
| `-n` / `-k` / `--concurrency` | 查询条数（默认 1000）/ Top-K（默认 10）/ 并发连接数 |
| `--warmup N` | 计时前不计时地先跑 N 条查询，排除建索引后冷缓存的影响（发布数据时建议 ≥ 查询条数） |
| `--duration S`（`run_vector_test.py run`） | 循环查询集 S 秒，测稳定吞吐 |
| `--probe N` | 覆盖 `probe_limit` |
| `--gt-source auto\|fbin\|ann` | GT 来源，见 §5 |

---

## 5. Ground truth 与召回

| 查询 | GT | 说明 |
|---|---|---|
| `l2_only` + fbin | `groundtruth_ibin` 的前 k 个 | cuVS 预计算，免查询 |
| 过滤查询 + fbin + `--distribute-file-ids` | **精确 GT**：每条查询在其 `file_id` 分区内用 `mode=force` 查出的 Top-K | 计时前算好，不计入 QPS；缓存在 `.gt_cache/`，键含服务器、库表、行数、向量列类型、查询文件、k、过滤值，同一张表上各模式 / 各索引复用 |
| 过滤查询 + fbin + `--filter-val` | 全表 Top-100 中落在该分区的邻居 | **近似**：分区只占 2% 时只剩约 2 个，不适合发布 |
| ann 文件（`--gt-source ann`） | 文件里的 GT | 由 `ann` 子命令用 `mode=force` 生成，见 §7 |
| 其他（库内抽样查询） | 计时前用 `mode=force` 在线算 | 查询向量取自表内行，结果会包含其自身 |

召回为 eligible recall@k：分母 `min(k, |GT|)`。`l2_filter_threshold` 下部分查询在阈值内没有任何行
（GT 为空），这些查询不计入平均召回，在 Summary 中单独报告。

### 输出

```
==== Summary ====
queries        = 1000
failed queries = 0
rows failing the filter = 0 in 0 queries (must be 0)
concurrency    = 8
avg recall@10 = 0.8702 (denom=min(k, |GT|); exact filtered GT, mode=force)
QPS            = 85.11
latency stats:  avg / min / max / p50 / p95 / p99   （最近秩百分位）
```

- QPS = 查询条数 / 计时阶段墙钟时间，只含实际检索 SQL（不含 GT 查询与预热）。
- 出错的查询计入 `failed queries`，不计入召回和延迟；有失败时进程退出码为 2，评测未完成为 1。
- 过滤查询（`l2_filter` / `l2_filter_threshold`）逐行检查返回结果是否满足过滤条件（`file_id` 相等；
  阈值模式下还要求 `dist <= max_distance`）。不满足的行是错误结果，与召回率无关：计入
  `rows failing the filter`，必须为 0，否则进程退出码为 3。
- 向量检索是近似的，同一索引两次运行的 Top-K 可以不同；比较两个版本时看各自相对 GT 的召回率，
  不要求结果 id 一致。

---

## 6. 参考结果（wiki_all 1M，k=10，1000 条查询，并发 8）

环境：Apple M2 Max（12 核，32 GB），单机 MatrixOne `hnsw_include` @ 3321f2fbf9，预热后。
导入 1M 行 LOAD DATA 56 s；ivfflat（1000 lists）建索引 15–19 s。

**ivfflat，`probe_limit` 调参（无过滤）**

| nprobe | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| recall@10 | 0.821 | 0.908 | 0.958 | 0.984 |
| QPS | 207 | 130 | 73 | 42 |

**ivfflat，nprobe 32，各模式**

| 模式 | 无过滤 recall / QPS | `file_id` 过滤（2%）普通索引 | `file_id` 过滤，`INCLUDE (file_id)` |
|---|---|---|---|
| 默认（auto） | 0.958 / 72 | 0.871 / 81 | 0.870 / 81 |
| `post` | 0.958 / 73 | 0.019 / 73 | 0.020 / 69 |
| `pre` | 0.958 / 73 | 0.871 / 83 | 0.870 / 86 |
| `iterative` / `include` | 0.958 / 73 | 0.871 / 83 | 0.870 / 86 |
| `iterative_filter` | 0.958 / 73 | 报错：过滤列不在 INCLUDE 中 | 0.870 / 63 |
| `auto` | 0.958 / 74 | 0.871 / 83 | 0.870 / 85 |
| `force`（精确） | 1.000 / 6.4 | 1.000 / 10.2 | 1.000 / 10.1 |

**ivfflat + `INCLUDE (file_id)`，过滤 + 距离阈值 2.5**（76 条查询阈值内无结果，不计入召回）

| 模式 | recall | QPS | p50 |
|---|---|---|---|
| 默认 | 0.932 | 12.0 | 261 ms |
| `iterative` | 0.932 | 11.5 | 260 ms |
| `iterative_filter` | 0.931 | 3.4 | 172 ms |
| `force` | 1.000 | 9.8 | 812 ms |

阈值使很多页填不满，`iterative` 类模式会一直扩大探测范围，尾延迟很高。

**hnsw**（`cfg/hnsw.json`：m=100、ef_construction=400、ef_search=200；建索引 360 s）

| 模式 | 无过滤 recall / QPS / p50 | `file_id` 过滤（2%） recall / QPS / p50 |
|---|---|---|
| 默认 / `pre` / `iterative` / `include` / `auto` | 0.9945 / 144 / 56 ms | 1.000 / 9.4 / 855 ms |
| `post` | 0.9945 / 145 / 56 ms | 0.020 / 10.2 / 784 ms |
| `iterative_filter` | 报错：仅 ivfflat 支持 | 报错 |
| `force` | 1.000 / 6.4 / 1246 ms | 1.000 / 10.1 / 795 ms |

hnsw 过滤查询慢的原因（MatrixOne 计划问题）：回表扫描被 `file_id` 二级索引改写成 INDEX JOIN 后，
向量候选（10 个主键）的 runtime filter 下推不到基表扫描，于是读取该 `file_id` 的全部 2 万行
（含向量列，每查询约 2.9 GiB）。hnsw / cagra / ivfpq / ivfflat 的回表路径相同。PR #34195 已修复
（回表扫描只接受能覆盖查询的二级索引）。修复后同一基准（并发 8）：

| hnsw，`file_id` 过滤 | 修复前 QPS / p50 | 修复后 QPS / p50 |
|---|---|---|
| 默认 / `pre` / `iterative` / `auto` | 9.4 / 855 ms | 67 / 120 ms |
| `post` | 10.2 / 784 ms | 145 / 56 ms |

ivfflat（普通索引）过滤查询修复后约 88 QPS（修复前 82）。另外本基准的 `file_id` 轮转分布
（`(id-1) % 50`）让每个数据块都含所有 `file_id`，是过滤扫描的最坏情况。

---

## 7. 其他场景

### 7.1 从 S3 导入（10M 及以上推荐）

在 cfg 中配置 `dataset.s3`（`endpoint` / `bucket` / `filepath` / `region` / `compression`），AK/SK 填在
`cfg/s3_credentials.json`（优先级：CLI `--s3-access-key-*` > cfg 内联 > `cfg/s3_credentials.json` > 环境变量）。
`setup` / `all` 会让 MatrixOne 直接从对象存储 `LOAD DATA`。示例见 `cfg/ivfflat_10M.json`。

### 7.2 生成并复用 GT 文件（`ann`）

```bash
# 全表
python run_wiki.py ann --config cfg/ivfflat_10M.json --sql-mode l2_only -n 1000 -k 10
# 过滤：查询均分到表内 DISTINCT file_id（最多 --max-distinct-file-ids 个，默认 50）
python run_wiki.py ann --config cfg/ivfflat_10M.json --sql-mode l2_filter --distribute-file-ids -n 10000 -k 10
```

产出 `query_<mode>_k<k>.fvecs`、`groundtruth_<mode>_k<k>.ivecs`、`id_mapping_<mode>_k<k>.txt`，
过滤查询另有 `query_<mode>_k<k>.filters.txt`（每行一个 file_id）。查询向量取自表内行。之后：

```bash
python run_wiki.py recall --config cfg/ivfflat_10M.json --sql-mode l2_filter \
  --query-fvecs query_l2_filter_k10.fvecs --groundtruth-ivecs groundtruth_l2_filter_k10.ivecs \
  --id-mapping id_mapping_l2_filter_k10.txt -n 1000 -k 10 --concurrency 8
```

也可把这些文件上传到 S3，在 cfg 的 `dataset.ann_s3`（`prefix`、`local_dir`、按 sql-mode 分组的文件名）中登记，
`recall --gt-source ann` 会自动下载（`--ann-s3-refresh` 强制重下）；cuVS 的 fbin / ibin 同理用
`dataset.fbin_s3`（`--fbin-s3-refresh`）。

### 7.3 基列类型 × 量化扫描（`run_matrix.py`）

对一个算法，按 `cfg/templates/<scale>.json` 生成每个格子的配置（`cfg/generated/`），依次
`create_index → recall（4 轮：第 1 轮冷，其余取中位数为热）→ drop_index`，结果写入 `bench_matrix_<algo>.json`：

```bash
python run_matrix.py --phase matrix --scale 1M --algo ivfflat --create-table --drop-tables
python run_matrix.py --phase matrix --scale 1M --algo hnsw --base f32 --quantize int8
python aggregate.py            # 汇总 bench_matrix_{ivfflat,hnsw,ivfpq,cagra}.json
```

| 参数 | 含义 |
|---|---|
| `--algo ivfflat\|hnsw\|ivfpq\|cagra` | 格子集：ivfflat 5 种基列 + f32 上 4 种量化；hnsw f32 + 4 种量化；ivfpq / cagra f32、f16 基列 + 量化 |
| `--base` / `--quantize` | 只跑某个基列类型 / 量化（`all` 为全部，`none` 为不量化） |
| `--scale 1M\|10M\|88M` / `--distribution single\|sharded` / `--data-root` | 规模模板 / GPU 分片 / 数据集根目录 |
| `--create-table` / `--drop-tables` | 每个基列表跑之前建表 + 导入（CSV LOAD DATA，模板的 `csv_prefix*`）/ 跑完删表；`--phase import` 只导入 |

int8 / uint8 基列的 CSV 用 `gen_narrow_base.py` 生成（`int8 = round(v*127)`，`uint8 = round(v*127+128)`，
保持 L2 近邻顺序，原 GT 可用），召回用 `recall_narrow.py`（查询向量按同样方式缩放）。

### 7.4 hnsw 参数扫描 + SQL 精排（`rerank_bench.py`）

```bash
python rerank_bench.py --database wiki1m --configs 100:400:200 32:200:128 --quantization int8 --rerank 40 80
```

每个 `M:ef_construction:ef_search` 建一次索引（计时），再比较直接 Top-K 与“索引取 L 个候选、按基列精确距离重排”的召回与延迟。

---

## 8. 注意事项

- 发布数据前：同一台机器、同一 MatrixOne 版本、建索引后用 `--warmup` 预热；`failed queries` 必须为 0。
- 过滤查询用 `--distribute-file-ids`（精确 GT），不要用 `--filter-val` 的近似 GT。
- `setup` / `all` 会 `DROP DATABASE`：多个配置共用一张表时，只对第一个跑 `setup`，其余用 `drop_index` / `create_index`。
- `.gt_cache/`、`cfg/generated/`、`bench_matrix_*.json`、`wiki_all_*` 都不入库。
