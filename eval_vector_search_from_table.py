import argparse
import hashlib
import json
import math
import os
import pickle
import struct
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock, local as _thread_local_cls
from typing import Any, List, Optional, Tuple

import pymysql

# ===== 配置区 =====

DB_CONFIG = dict(
    host="127.0.0.1",
    port=6001,
    user="dump",
    password="111",
    database="jst_app",
    charset="utf8mb4",
    cursorclass=pymysql.cursors.Cursor,
)

# 与 vector_query_concurrent_benchmark.py 一致：S3 的 l2 上界、默认表与列名（可被 sql_config_simple.json 覆盖）
S3_L2_DISTANCE_MAX: float = 1.77
# S2/S3 预检：分区内 / S3 阈值球内行数至少为该值（可被 sql_config_simple.json 覆盖）
MIN_VERIFY_PARTITION_ROWS: int = 2000
TABLE_NAME = "historical_file_blocks"
EMB_COL = "embedding"
FILTER_COL = "file_id"
# 主键列名（S2/S3 在 file_id 分区内可先用 RAND 抽 id 再取 embedding，减轻对向量列排序）
PK_COL = "id"
# True：WHERE file_id=%s 子查询随机 PK，再 JOIN 取 embedding；False：直接 SELECT embedding … ORDER BY RAND()
S23_SAMPLE_VIA_PK_SUBQUERY = True

# 连库抽样 / 跑评测前：校验分区内行数 **严格大于 k**（即 COUNT > k，等价至少 k+1 行）。
# False 时改为 COUNT >= max(k, 1)。
REQUIRE_PARTITION_ROW_COUNT_GT_K: bool = True
# S3：随机探针向量下满足 l2<=S3_L2_DISTANCE_MAX 的行数也须满足同上规则；最大探针次数
S3_THRESHOLD_COVERAGE_MAX_PROBES: int = 32


def load_sql_config_simple(config_path: Optional[str] = None) -> None:
    """从 sql_config_simple.json 读取 max_distance（S3 阈值）、min_verify_partition_rows（预检最小行数）。"""
    global S3_L2_DISTANCE_MAX, MIN_VERIFY_PARTITION_ROWS
    path = config_path or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "sql_config_simple.json"
    )
    if not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return
    default = cfg.get("default") or {}
    m = default.get("min_verify_partition_rows")
    if m is not None:
        MIN_VERIFY_PARTITION_ROWS = int(m)
    modes = cfg.get("sql_modes") or {}
    m3 = modes.get("m3_l2_filter_threshold") or {}
    extra = m3.get("extra") or {}
    md = extra.get("max_distance")
    if md is not None:
        S3_L2_DISTANCE_MAX = float(md)


load_sql_config_simple()


def _fq_table(simple_name: str) -> str:
    db = DB_CONFIG.get("database")
    if db:
        return f"`{db}`.`{simple_name}`"
    return f"`{simple_name}`"


def _init_sql_mode_templates() -> Tuple[str, str, str]:
    """
    与 vector_query_concurrent_benchmark.run_task_sql1/sql2/sql3 相同语义；
    LIMIT 使用 %s 占位以便与现有 pymysql 参数传递一致。
    """
    s1 = _fq_table(TABLE_NAME)
    s23 = _fq_table(TABLE_NAME)
    ec = f"`{EMB_COL}`"
    fc = f"`{FILTER_COL}`"
    lim = S3_L2_DISTANCE_MAX
    m1 = (
        f"SELECT `file_id`,`id` FROM {s1} "
        f"ORDER BY l2_distance({ec}, %s) ASC LIMIT %s"
    )
    m2 = (
        f"SELECT `file_id`, `id`, l2_distance({ec}, %s) AS dist "
        f"FROM {s23} WHERE {fc} = %s "
        f"ORDER BY dist ASC LIMIT %s"
    )
    m3 = (
        f"SELECT `file_id`, `id`, l2_distance({ec}, %s) AS dist "
        f"FROM {s23} WHERE {fc} = %s "
        f"AND l2_distance({ec}, %s) <= {lim} ORDER BY dist ASC LIMIT %s"
    )
    return m1, m2, m3


SQL_MODE_L2_ONLY, SQL_MODE_L2_FILTER, SQL_MODE_L2_FILTER_THRESHOLD = (
    _init_sql_mode_templates()
)


def refresh_sql_mode_templates() -> None:
    """DB_CONFIG['database'] 变更后重算带库前缀的 SQL（模块加载时默认已算一次）。"""
    global SQL_MODE_L2_ONLY, SQL_MODE_L2_FILTER, SQL_MODE_L2_FILTER_THRESHOLD
    SQL_MODE_L2_ONLY, SQL_MODE_L2_FILTER, SQL_MODE_L2_FILTER_THRESHOLD = (
        _init_sql_mode_templates()
    )


def fixed_query_paths(
    mode_int: int, filter_val: Optional[Any] = None
) -> Tuple[str, str]:
    """
    按 mode 缓存查询向量；S2/S3 再按 filter（file_id）区分，避免与 GT 分区不一致。
    """
    base = f"fixed_query_vectors_m{mode_int}"
    if mode_int in (2, 3) and filter_val is not None:
        h = hashlib.md5(str(filter_val).encode("utf-8")).hexdigest()[:10]
        base = f"{base}_f{h}"
    return f"{base}.pkl", f"{base}.txt"


# 调试开关：仅在 debug_single_query 等调试场景下设置为 True，用于打印 SQL 和参数
DEBUG_PRINT_SQL = False

# 失败的查询数（异常被捕获的查询不进入召回 / 延迟统计，在 Summary 中单独报告）
FAILED_QUERIES = 0
_FAILED_LOCK = Lock()


def note_query_failure(e: Exception) -> None:
    global FAILED_QUERIES
    with _FAILED_LOCK:
        FAILED_QUERIES += 1
        n = FAILED_QUERIES
    if n <= 5:
        print(f"query failed: {e}")
    elif n == 6:
        print("query failed: ... (further failures counted only)")

# 过滤检索（l2_filter / l2_filter_threshold）返回了不满足过滤条件的行：结果错误，与召回率无关
INELIGIBLE_ROWS = 0
INELIGIBLE_QUERIES = 0
_INELIGIBLE_LOCK = Lock()


def note_ineligible_rows(rows, mode: int, filter_val: Any) -> None:
    """Count returned rows that fail the query's filter: file_id = filter_val, and for
    l2_filter_threshold also dist <= max_distance."""
    global INELIGIBLE_ROWS, INELIGIBLE_QUERIES
    if mode not in (2, 3) or filter_val is None:
        return
    bad = 0
    for r in rows:
        if str(r[0]) != str(filter_val):
            bad += 1
        elif mode == 3 and len(r) >= 3 and r[2] is not None and float(r[2]) > S3_L2_DISTANCE_MAX * (1 + 1e-6):
            bad += 1
    if bad:
        with _INELIGIBLE_LOCK:
            INELIGIBLE_ROWS += bad
            INELIGIBLE_QUERIES += 1
            n = INELIGIBLE_QUERIES
        if n <= 5:
            print(f"ERROR: {bad} returned row(s) fail the filter {FILTER_COL}={filter_val!r}")


# evaluate 正常跑完（打印了 Summary）时置 True；否则进程以非 0 退出
EVAL_COMPLETED = False

# BY RANK WITH OPTION 的 mode 取值（MatrixOne 过滤向量检索模式）
FILTER_MODES = ["pre", "post", "force", "include", "iterative", "iterative_filter", "auto"]
# 追加在 mode 之后的检索参数（--rank-option key=value，可多次），如 itopk=200、max_nprobe=64
RANK_OPTIONS: List[str] = []
RANK_OPTION_KEYS = ("itopk", "max_itopk", "nprobe", "max_nprobe")


def rank_suffix(filter_mode: Optional[str]) -> str:
    """返回 ' BY RANK WITH OPTION ...' 后缀；无 mode 且无检索参数时返回空串。"""
    opts = ([f"mode={filter_mode}"] if filter_mode else []) + list(RANK_OPTIONS)
    if not opts:
        return ""
    return " BY RANK WITH OPTION " + ", ".join(f"'{o}'" for o in opts)

K = 10                # Top-K
NUM_QUERIES = 10000   # 默认抽样/评测条数；与 --duration 同时用时作为循环向量池大小

# ===== 工具函数 =====

def apply_db_connection(
    host: Optional[str] = None,
    port: Optional[int] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    database: Optional[str] = None,
) -> None:
    """用 CLI / 调用方传入的值覆盖 DB_CONFIG（未传的项保持原样）。"""
    if host is not None:
        DB_CONFIG["host"] = host
    if port is not None:
        DB_CONFIG["port"] = int(port)
    if user is not None:
        DB_CONFIG["user"] = user
    if password is not None:
        DB_CONFIG["password"] = password
    if database is not None:
        DB_CONFIG["database"] = database
        refresh_sql_mode_templates()


def get_conn():
    return pymysql.connect(**DB_CONFIG)


# 会话级 env：每次新建 connection 时 SET key=value（镜像 vector_benchmark/db.py:set_env）
_SESSION_ENV: dict = {}


def set_session_env(env: dict) -> None:
    """供启动阶段注入 cfg.env；后续每个 thread conn 都会应用。"""
    global _SESSION_ENV
    _SESSION_ENV = dict(env or {})


_SESSION_ENV_LOG_LOCK = Lock()
_SESSION_ENV_LOG_CLAIMED = False


def _apply_session_env(conn) -> None:
    """每个 worker 连接都应用一次；只有第一个进入的 worker（thread 0）负责打印。"""
    global _SESSION_ENV_LOG_CLAIMED
    if not _SESSION_ENV:
        return
    # 原子抢占打印权：第一个 worker 拿到 is_thread0=True，其余 False
    with _SESSION_ENV_LOG_LOCK:
        is_thread0 = not _SESSION_ENV_LOG_CLAIMED
        if is_thread0:
            _SESSION_ENV_LOG_CLAIMED = True
    with conn.cursor() as cur:
        for k, v in _SESSION_ENV.items():
            sql = f"SET {k} = '{v}'" if isinstance(v, str) else f"SET {k} = {v}"
            try:
                cur.execute(sql)
                if is_thread0:
                    print(f"  [env] {sql}")
            except Exception as e:
                print(f"  [env] 警告: {sql} 失败: {e}")


# 线程级连接缓存：用于 precomputed-GT 召回路径，避免每条查询都新建连接
_tls_conn = _thread_local_cls()


def get_thread_conn():
    c = getattr(_tls_conn, "conn", None)
    if c is None:
        c = get_conn()
        _apply_session_env(c)
        _tls_conn.conn = c
    return c


def row_to_eval_id(row: Tuple) -> str:
    """与 SELECT file_id, id[, dist] 对齐：召回用 file_id\\tid."""
    if not row:
        return ""
    if len(row) >= 2:
        return f"{row[0]}\t{row[1]}"
    return str(row[0])


def fetch_sample_filter_value(conn) -> Any:
    """mode 2/3：抽一条与 concurrent 一致的过滤列值（默认 file_id）。"""
    s23 = _fq_table(TABLE_NAME)
    ec = f"`{EMB_COL}`"
    fc = f"`{FILTER_COL}`"
    sql = f"SELECT {fc} FROM {s23} WHERE {ec} IS NOT NULL LIMIT 1"
    with conn.cursor() as cur:
        cur.execute(sql)
        r = cur.fetchone()
    if not r or r[0] is None:
        raise ValueError(
            f"无法从 {TABLE_NAME} 抽样 `{FILTER_COL}`，请检查表与 `{EMB_COL}` 非空数据"
        )
    return r[0]


def mode_str_to_int(mode_str: str) -> int:
    """
    将模式字符串转换为数字：
    - l2_only -> 1
    - l2_filter -> 2
    - l2_filter_threshold -> 3
    """
    mode_map = {
        "l2_only": 1,
        "l2_filter": 2,
        "l2_filter_threshold": 3,
    }
    if mode_str not in mode_map:
        raise ValueError(f"invalid mode: {mode_str}, must be one of {list(mode_map.keys())}")
    return mode_map[mode_str]


def mode_int_to_str(mode_int: int) -> str:
    """
    将模式数字转换为字符串：
    - 1 -> l2_only
    - 2 -> l2_filter
    - 3 -> l2_filter_threshold
    """
    mode_map = {
        1: "l2_only",
        2: "l2_filter",
        3: "l2_filter_threshold",
    }
    if mode_int not in mode_map:
        raise ValueError(f"invalid mode: {mode_int}, must be 1, 2, or 3")
    return mode_map[mode_int]


def mode_eval_description(mode: str) -> str:
    """评测启动日志文案（使用当前 TABLE_NAME / FILTER_COL，与 --table 一致）。"""
    t = TABLE_NAME
    if mode == "l2_only":
        return f"S1：l2_distance 全表 Top-K（{t}）"
    if mode == "l2_filter":
        return f"S2：`{FILTER_COL}` 过滤 + L2 Top-K（{t}）"
    if mode == "l2_filter_threshold":
        return (
            f"S3：`{FILTER_COL}` + L2<={S3_L2_DISTANCE_MAX} + Top-K（{t}）"
        )
    return mode


def sample_query_vectors(
    conn,
    num_queries: int,
    mode_int: int = 1,
    filter_val: Optional[Any] = None,
) -> List:
    """
    S1：从当前表（TABLE_NAME）随机抽 embedding。
    S2/S3：**在与 GT 相同的** `{FILTER_COL}`（如 file_id）分区内抽 embedding，
    避免查询向量来自其它 file_id 导致 l2 阈值下 GT 全空。
    """
    ec = f"`{EMB_COL}`"
    if mode_int == 1:
        t = _fq_table(TABLE_NAME)
        sql = (
            f"SELECT {ec} FROM {t} WHERE {ec} IS NOT NULL "
            f"ORDER BY RAND() LIMIT %s"
        )
        params: Tuple[Any, ...] = (num_queries,)
        tag = TABLE_NAME
    else:
        t = _fq_table(TABLE_NAME)
        fc = f"`{FILTER_COL}`"
        pk = f"`{PK_COL}`"
        if filter_val is not None:
            if S23_SAMPLE_VIA_PK_SUBQUERY:
                sql = (
                    f"SELECT t0.{ec} FROM {t} AS t0 "
                    f"INNER JOIN (SELECT {pk} AS rid FROM {t} "
                    f"WHERE {fc} = %s ORDER BY RAND() LIMIT %s) AS r "
                    f"ON t0.{pk} = r.rid"
                )
            else:
                sql = (
                    f"SELECT {ec} FROM {t} WHERE {fc} = %s "
                    f"ORDER BY RAND() LIMIT %s"
                )
            params = (filter_val, num_queries)
            tag = f"{TABLE_NAME} WHERE {FILTER_COL}={filter_val!r} (sample via {PK_COL})"
        else:
            sql = (
                f"SELECT {ec} FROM {t} WHERE {ec} IS NOT NULL "
                f"ORDER BY RAND() LIMIT %s"
            )
            params = (num_queries,)
            tag = f"{TABLE_NAME} (no filter)"
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    vecs = [r[0] for r in rows if r[0] is not None]
    print(f"sampled {len(vecs)} query vectors from {tag}")
    return vecs


def load_or_create_fixed_query_vectors(
    conn, num_queries: int, mode_int: int = 1, filter_val: Optional[Any] = None
) -> List:
    """
    将随机抽样的向量固定下来（路径依赖 mode，见 fixed_query_paths）：
    - 若存在对应 .pkl，则加载（DB 原始类型，如 bytes）；
    - 若存在对应 .txt，则按行读取为字符串；
    - 否则从表随机抽样并保存。
    """
    pkl_path, txt_path = fixed_query_paths(mode_int, filter_val)
    if os.path.exists(pkl_path):
        with open(pkl_path, "rb") as f:
            vecs = pickle.load(f)
        print(f"loaded {len(vecs)} fixed query vectors from {pkl_path}")
        if len(vecs) >= num_queries:
            return vecs[:num_queries]
        extra = sample_query_vectors(
            conn, num_queries - len(vecs), mode_int, filter_val=filter_val
        )
        vecs.extend(extra)
        with open(pkl_path, "wb") as f:
            pickle.dump(vecs, f)
        return vecs[:num_queries]

    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            vecs = [line.strip() for line in f if line.strip()]
        print(f"loaded {len(vecs)} fixed query vectors from {txt_path}")
        if len(vecs) >= num_queries:
            return vecs[:num_queries]
        extra = sample_query_vectors(
            conn, num_queries - len(vecs), mode_int, filter_val=filter_val
        )
        vecs.extend(extra)
        with open(txt_path, "w", encoding="utf-8") as f:
            for v in vecs:
                f.write((v if isinstance(v, str) else str(v)) + "\n")
        return vecs[:num_queries]

    vecs = sample_query_vectors(conn, num_queries, mode_int, filter_val=filter_val)
    if vecs and isinstance(vecs[0], (bytes, bytearray)):
        with open(pkl_path, "wb") as f:
            pickle.dump(vecs, f)
        print(f"saved {len(vecs)} fixed query vectors to {pkl_path}")
    else:
        with open(txt_path, "w", encoding="utf-8") as f:
            for v in vecs:
                f.write((v if isinstance(v, str) else str(v)) + "\n")
        print(f"saved {len(vecs)} fixed query vectors to {txt_path}")
    return vecs


def multi_filter_cache_key(distinct_ids: List[Any]) -> str:
    return hashlib.md5(
        ",".join(sorted(str(x) for x in distinct_ids)).encode("utf-8")
    ).hexdigest()[:12]


def fetch_distinct_filter_values(conn, max_ids: int) -> List[Any]:
    """
    取 TABLE_NAME 上 FILTER_COL 的去重值，按值排序；max_ids<=0 表示不限制条数。
    """
    t = _fq_table(TABLE_NAME)
    fc = f"`{FILTER_COL}`"
    lim = f" LIMIT {int(max_ids)} " if max_ids > 0 else ""
    sql = (
        f"SELECT DISTINCT {fc} FROM {t} WHERE {fc} IS NOT NULL "
        f"ORDER BY {fc}{lim}"
    )
    with conn.cursor() as cur:
        cur.execute(sql)
        rows = cur.fetchall()
    return [r[0] for r in rows if r[0] is not None]


def sample_queries_across_filter_values(
    conn,
    num_queries: int,
    mode_int: int,
    distinct_filters: List[Any],
) -> Tuple[List[Any], List[Any]]:
    """
    将 num_queries 尽量均分到各个 file_id（分区），每区内在该 FILTER_COL 下随机抽 embedding。
    返回 (vectors, parallel filter 列表)。
    """
    n_ids = len(distinct_filters)
    if n_ids == 0 or num_queries <= 0:
        return [], []
    base, rem = divmod(num_queries, n_ids)
    vecs: List[Any] = []
    fvals: List[Any] = []
    for i, fid in enumerate(distinct_filters):
        q = base + (1 if i < rem else 0)
        if q <= 0:
            continue
        part = sample_query_vectors(conn, q, mode_int, filter_val=fid)
        got = len(part)
        if got < q:
            print(
                f"WARNING: `{FILTER_COL}`={fid!r} 期望抽 {q} 条向量，实际 {got} 条"
            )
        vecs.extend(part)
        fvals.extend([fid] * got)
    return vecs, fvals


def load_or_create_fixed_query_vectors_multi(
    conn,
    num_queries: int,
    mode_int: int,
    distinct_ids: List[Any],
) -> Tuple[List[Any], List[Any]]:
    """
    多 file_id 场景：缓存为 pkl，内含 vecs + filters 等长列表。
    """
    key = multi_filter_cache_key(distinct_ids)
    pkl_path = f"fixed_query_vectors_m{mode_int}_multi_{key}.pkl"
    if os.path.exists(pkl_path):
        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)
        vecs: List[Any] = obj["vecs"]
        filters: List[Any] = obj["filters"]
        if len(vecs) >= num_queries and len(filters) >= num_queries:
            print(
                f"loaded {num_queries} multi-{FILTER_COL} query pairs from {pkl_path} "
                f"(distinct {FILTER_COL} count={len(distinct_ids)})"
            )
            return vecs[:num_queries], filters[:num_queries]
    vecs, filters = sample_queries_across_filter_values(
        conn, num_queries, mode_int, distinct_ids
    )
    with open(pkl_path, "wb") as f:
        pickle.dump({"vecs": vecs, "filters": filters}, f)
    print(
        f"saved {len(vecs)} multi-{FILTER_COL} query pairs to {pkl_path} "
        f"({len(distinct_ids)} distinct {FILTER_COL})"
    )
    return vecs, filters


def verify_matrixone_preconditions_multi(
    conn,
    mode_int: int,
    k: int,
    distinct_ids: List[Any],
    num_queries: int,
) -> bool:
    """对每个分片分别做与单分区相同的 Top-K / S3 球覆盖预检。"""
    if not distinct_ids:
        print(f"ERROR: 无任何 DISTINCT `{FILTER_COL}`，无法做多分区 ann。")
        return False
    per_part_queries = max(1, (num_queries + len(distinct_ids) - 1) // len(distinct_ids))
    for fid in distinct_ids:
        if not verify_matrixone_preconditions(
            conn, mode_int, k, fid, per_part_queries
        ):
            print(f"ERROR: 预检失败于 `{FILTER_COL}`={fid!r}。")
            return False
    print(
        f"[verify] 多分区：`{FILTER_COL}` 共 {len(distinct_ids)} 个取值均已通过预检。"
    )
    return True


def parse_vec_literal(vec_literal: str) -> List[float]:
    """
    将类似 "[0.1,0.2,...]" 的向量字符串解析成 float list。
    如果你的 vecf32 字符串格式不同，可以在这里做相应调整。
    """
    s = vec_literal.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    if not s:
        return []
    parts = s.split(",")
    return [float(p) for p in parts]


def vec_to_floats(v) -> List[float]:
    """
    将向量转为 float list：
    - 若为 bytes（如 DB 的 vecf32 二进制），优先按 int32(dim) + dim*float32 解析；
      若头部 dim 与总长度不匹配，则退化为“纯 float32 数组”（dim = len(v) / 4）。
    - 若为 str 则用 parse_vec_literal。
    """
    if isinstance(v, (bytes, bytearray)):
        if len(v) < 4:
            return []
        # 尝试按 [int32 dim][dim*float32] 解析
        dim = struct.unpack("<i", v[:4])[0]
        header_len = 4 + dim * 4
        if 0 < dim and header_len == len(v):
            return list(struct.unpack("<%df" % dim, v[4:header_len]))
        # 否则退化为“纯 float32 数组”：部分存储格式没有显式 dim 头
        dim_raw = len(v) // 4
        if dim_raw <= 0:
            return []
        return list(struct.unpack("<%df" % dim_raw, v[: dim_raw * 4]))
    if isinstance(v, str):
        return parse_vec_literal(v)
    return []


def floats_to_vec_bytes(vec: List[float]) -> bytes:
    """
    将 float list 编码为 vecf32 二进制格式：int32(dim) + dim*float32（小端）。
    """
    dim = len(vec)
    return struct.pack("<i", dim) + struct.pack("<%df" % dim, *vec)


def normalize_vec_param(v):
    """
    统一向量参数格式，供 SQL 占位符使用：
    - bytes/bytearray: 直接返回（DB 支持二进制时可使用）
    - list/tuple: 转为字符串 "[x,y,z,...]"，避免二进制经驱动/字符集后报 malformed vector
    - 其他类型（str 等）：原样返回
    """
    if isinstance(v, (bytes, bytearray)):
        return v
    if isinstance(v, (list, tuple)):
        # 数据库常接受字符串形式；二进制在 PyMySQL/字符集下易被破坏导致 malformed vector
        return "[" + ",".join(str(x) for x in v) + "]"
    return v


def _partition_count_satisfies_topk(n: int, k: int) -> bool:
    """分区内（或阈值球内）行数是否满足 Top-K：默认要求 n > k。"""
    if REQUIRE_PARTITION_ROW_COUNT_GT_K:
        return n > k
    return n >= max(k, 1)


def _s2_s3_verify_row_count(n: int, k: int) -> bool:
    """
    S2/S3 预检：分区内或 S3 阈值球内行数至少 MIN_VERIFY_PARTITION_ROWS（来自 sql_config_simple.json），
    且仍须满足 Top-K 抽样规则。
    """
    if n < MIN_VERIFY_PARTITION_ROWS:
        return False
    return _partition_count_satisfies_topk(n, k)


def count_s1_embedding_rows(conn) -> int:
    t = _fq_table(TABLE_NAME)
    ec = f"`{EMB_COL}`"
    sql = f"SELECT COUNT(*) FROM {t} WHERE {ec} IS NOT NULL"
    with conn.cursor() as cur:
        cur.execute(sql)
        r = cur.fetchone()
    return int(r[0]) if r else 0


def count_s23_partition_rows(conn, filter_val: Any) -> int:
    t = _fq_table(TABLE_NAME)
    fc = f"`{FILTER_COL}`"
    sql = f"SELECT COUNT(*) FROM {t} WHERE {fc} = %s"
    with conn.cursor() as cur:
        cur.execute(sql, (filter_val,))
        r = cur.fetchone()
    return int(r[0]) if r else 0


def fetch_one_embedding_from_partition(conn, filter_val: Any) -> Optional[Any]:
    t = _fq_table(TABLE_NAME)
    ec, fc = f"`{EMB_COL}`", f"`{FILTER_COL}`"
    sql = f"SELECT {ec} FROM {t} WHERE {fc} = %s ORDER BY RAND() LIMIT 1"
    with conn.cursor() as cur:
        cur.execute(sql, (filter_val,))
        r = cur.fetchone()
    if not r:
        return None
    return r[0]


def count_s23_l2_within_threshold(
    conn, filter_val: Any, query_emb: Any
) -> int:
    t = _fq_table(TABLE_NAME)
    ec, fc = f"`{EMB_COL}`", f"`{FILTER_COL}`"
    lim = S3_L2_DISTANCE_MAX
    q = normalize_vec_param(query_emb)
    sql = (
        f"SELECT COUNT(*) FROM {t} WHERE {fc} = %s "
        f"AND l2_distance({ec}, %s) <= {lim}"
    )
    with conn.cursor() as cur:
        cur.execute(sql, (filter_val, q))
        r = cur.fetchone()
    return int(r[0]) if r else 0


def verify_matrixone_preconditions(
    conn,
    mode_int: int,
    k: int,
    filter_val: Optional[Any],
    num_queries: int,
) -> bool:
    """
    连接当前 DB_CONFIG 的 MatrixOne，校验数据量满足预检规则。
    S2/S3：分区内行数至少 MIN_VERIFY_PARTITION_ROWS，且满足 Top-K；S3 另校验阈值球覆盖。
    失败打印原因并返回 False。
    """
    rule = "COUNT > k" if REQUIRE_PARTITION_ROW_COUNT_GT_K else "COUNT >= k"
    rule_s23 = (
        f"COUNT >= {MIN_VERIFY_PARTITION_ROWS} 且 {rule}（Top-{k}）"
    )
    if mode_int == 1:
        n = count_s1_embedding_rows(conn)
        if not _partition_count_satisfies_topk(n, k):
            print(
                f"ERROR: S1 表 {TABLE_NAME} 中带非空 `{EMB_COL}` 的行数为 {n}，"
                f"不满足 Top-{k} 所需（{rule}）。"
            )
            return False
        print(f"[verify] S1 `{EMB_COL}` 非空行数={n}，满足 {rule}（k={k}）。")
        return True

    if mode_int not in (2, 3):
        return True
    if filter_val is None:
        print("ERROR: S2/S3 校验需要 filter_val（如 file_id）。")
        return False

    n_part = count_s23_partition_rows(conn, filter_val)
    if not _s2_s3_verify_row_count(n_part, k):
        print(
            f"ERROR: {TABLE_NAME} WHERE `{FILTER_COL}`={filter_val!r} 行数={n_part}，"
            f"不满足 {rule_s23}。请换分区或增大簇后再试。"
        )
        return False
    print(
        f"[verify] {TABLE_NAME} 分区 `{FILTER_COL}`={filter_val!r} 行数={n_part}，满足 {rule_s23}。"
    )
    if n_part < num_queries:
        print(
            f"[verify] 警告: 计划抽样 num_queries={num_queries}，但分区内仅 {n_part} 行，"
            f"实际抽样条数以较少者为准。"
        )

    if mode_int == 3:
        ok_probe = False
        for attempt in range(1, S3_THRESHOLD_COVERAGE_MAX_PROBES + 1):
            emb = fetch_one_embedding_from_partition(conn, filter_val)
            if emb is None:
                break
            n_q = count_s23_l2_within_threshold(conn, filter_val, emb)
            if _s2_s3_verify_row_count(n_q, k):
                print(
                    f"[verify] S3 l2<={S3_L2_DISTANCE_MAX} 覆盖：探针 {attempt}/"
                    f"{S3_THRESHOLD_COVERAGE_MAX_PROBES} 得到合格行数={n_q}，满足 {rule_s23}。"
                )
                ok_probe = True
                break
        if not ok_probe:
            print(
                f"ERROR: S3 在最多 {S3_THRESHOLD_COVERAGE_MAX_PROBES} 次随机探针下，"
                f"l2_distance<={S3_L2_DISTANCE_MAX} 的行数均未满足 {rule_s23}。"
                f" 请放宽 sql_config_simple.json 中 max_distance、换 file_id 或检查向量。"
            )
            return False

    return True


def write_fvecs(path: str, vectors: List[List[float]]) -> None:
    """
    以 ann-benchmarks 使用的 fvecs 格式写入：
    每个向量 = int32(dim) + dim 个 float32，按小端序存储。
    """
    with open(path, "wb") as f:
        for vec in vectors:
            dim = len(vec)
            f.write(struct.pack("<i", dim))
            f.write(struct.pack("<%df" % dim, *vec))


def write_ivecs(path: str, neighbors: List[List[int]]) -> None:
    """
    以 ann-benchmarks 使用的 ivecs 格式写入：
    每个查询 = int32(K) + K 个 int32（邻居的索引）。
    """
    with open(path, "wb") as f:
        for neigh in neighbors:
            k = len(neigh)
            f.write(struct.pack("<i", k))
            if k:
                f.write(struct.pack("<%di" % k, *neigh))


def read_fvecs(path: str) -> List[List[float]]:
    """
    读取 ann-benchmarks 使用的 fvecs 格式，返回 float list 列表。
    """
    vectors: List[List[float]] = []
    with open(path, "rb") as f:
        while True:
            header = f.read(4)
            if not header:
                break
            if len(header) < 4:
                break
            dim = struct.unpack("<i", header)[0]
            body = f.read(dim * 4)
            if len(body) < dim * 4:
                break
            vec = list(struct.unpack("<%df" % dim, body))
            vectors.append(vec)
    return vectors


def read_ivecs(path: str) -> List[List[int]]:
    """
    读取 ann-benchmarks 使用的 ivecs 格式，返回 int 索引列表的列表。
    """
    neighbors: List[List[int]] = []
    with open(path, "rb") as f:
        while True:
            header = f.read(4)
            if not header:
                break
            if len(header) < 4:
                break
            k = struct.unpack("<i", header)[0]
            if k <= 0:
                neighbors.append([])
                continue
            body = f.read(k * 4)
            if len(body) < k * 4:
                break
            idxs = list(struct.unpack("<%di" % k, body))
            neighbors.append(idxs)
    return neighbors


# ===== cuVS / RAFT fbin / ibin 读取（用于 wiki_all 外部 ground truth）=====
#
# 格式（小端）：
#   .fbin                 : uint32 n, uint32 dim,       n*dim   float32 （行主序）
#   .neighbors.ibin       : uint32 n, uint32 k,         n*k     int32   （0-based 下标）
# 与 ann-benchmarks 的 fvecs/ivecs 不同：前者每条向量重复写 dim，后者只有一个头。


def _read_xbin_header(path: str) -> Tuple[int, int]:
    with open(path, "rb") as f:
        hdr = f.read(8)
    if len(hdr) != 8:
        raise ValueError(f"文件头过短（<8 字节）: {path}")
    n, d = struct.unpack("<II", hdr)
    return int(n), int(d)


def load_file_based_queries(
    fbin_path: str, num_queries: int
) -> List[List[float]]:
    """
    读取 cuVS query.fbin 的前 num_queries 条向量，返回 float 列表的列表（shape: N×d）。
    调用方把 list[float] 交给 normalize_vec_param() 转成 "[v1,v2,...]" 字面量后入 SQL。
    """
    n_total, d = _read_xbin_header(fbin_path)
    take = min(num_queries, n_total) if num_queries and num_queries > 0 else n_total
    vectors: List[List[float]] = []
    with open(fbin_path, "rb") as f:
        f.seek(8)  # 跳过头
        remaining = take
        # 分块读取以避免一次性大内存分配
        batch = 1024
        while remaining > 0:
            b = min(batch, remaining)
            nbytes = b * d * 4
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise ValueError(
                    f"{fbin_path} 截断：期望 {nbytes} 字节，读到 {len(raw)}"
                )
            floats = struct.unpack(f"<{b * d}f", raw)
            for i in range(b):
                vectors.append(list(floats[i * d : (i + 1) * d]))
            remaining -= b
    print(f"loaded {len(vectors)} queries (dim={d}) from {fbin_path}")
    return vectors


def load_file_based_ground_truth(
    ibin_path: str, num_queries: int, k: int, id_offset: int,
    filter_val: Optional[int] = None,
    file_id_base: Optional[int] = None,
    distinct_file_ids: Optional[int] = None,
) -> List[List[str]]:
    """
    读取 cuVS groundtruth.neighbors.ibin 前 num_queries 行的邻居下标，
    把每个 0-based 下标 `i` 映射成 DB id 字符串 `str(i + id_offset)`。

    无 filter（默认）：只读前 k 列，返回每行恰好 k 个 id。

    带 filter：读完整的 k_file 列，按
        file_id = file_id_base + (row_idx - 1) % distinct_file_ids
    的反推筛出符合 `file_id == filter_val` 的下标（row_idx = raw_idx + 1，
    raw_idx 即 .ibin 中的 0-based neighbor idx），再映射为 DB id。
    每行按出现顺序截断至最多 k 个；若不足 k 则只返回实际符合的数量（调用方应以
    eligible_recall_at_k 处理不足 k 的情况）。
    """
    filtered = filter_val is not None
    if filtered:
        if file_id_base is None or distinct_file_ids is None or distinct_file_ids <= 0:
            raise ValueError(
                "load_file_based_ground_truth: filter_val 已设置但 file_id_base/"
                "distinct_file_ids 缺失或非法"
            )
        target_res = (int(filter_val) - int(file_id_base)) % int(distinct_file_ids)

    n_total, k_file = _read_xbin_header(ibin_path)
    if not filtered and k_file < k:
        raise ValueError(
            f"{ibin_path} 的 k={k_file} 小于请求的 k={k}"
        )
    take = min(num_queries, n_total) if num_queries and num_queries > 0 else n_total
    gt: List[List[str]] = []
    short_rows = 0
    empty_rows = 0
    total_eligible = 0
    with open(ibin_path, "rb") as f:
        f.seek(8)  # 跳过头
        row_bytes = k_file * 4
        for _ in range(take):
            raw = f.read(row_bytes)
            if len(raw) != row_bytes:
                raise ValueError(
                    f"{ibin_path} 截断：期望 {row_bytes} 字节，读到 {len(raw)}"
                )
            ints = struct.unpack(f"<{k_file}i", raw)
            if not filtered:
                gt.append([str(ints[j] + id_offset) for j in range(k)])
            else:
                eligible: List[str] = []
                for raw_idx in ints:
                    # raw_idx 为 0-based；DB row_idx（1-based）= raw_idx + id_offset；
                    # 对应 file_id = file_id_base + (row_idx - 1) % distinct_file_ids
                    if ((raw_idx + id_offset - 1) % distinct_file_ids) == target_res:
                        eligible.append(str(raw_idx + id_offset))
                        if len(eligible) >= k:
                            break
                total_eligible += len(eligible)
                if len(eligible) < k:
                    short_rows += 1
                if len(eligible) == 0:
                    empty_rows += 1
                gt.append(eligible)

    if filtered:
        avg_eligible = total_eligible / float(len(gt)) if gt else 0.0
        print(
            f"loaded {len(gt)} filtered ground truth rows "
            f"(k={k}, file_k={k_file}, id_offset={id_offset}, filter_val={filter_val}, "
            f"file_id_base={file_id_base}, distinct_file_ids={distinct_file_ids}) "
            f"from {ibin_path}; avg eligible GT size={avg_eligible:.2f}"
        )
        if short_rows:
            print(
                f"  警告: {short_rows}/{len(gt)} 条 query 的可用 GT 不足 k={k}；"
                f"这些 query 将用 eligible recall denom=min(k, |filtered_gt|)"
            )
        if empty_rows:
            print(
                f"  注意: {empty_rows}/{len(gt)} 条 query 的 filtered GT 为空"
                f"（建议加大 k_file，或检查 filter_val 是否与数据 file_id 分布一致）"
            )
    else:
        print(
            f"loaded {len(gt)} ground truth rows (k={k}, file_k={k_file}, "
            f"id_offset={id_offset}) from {ibin_path}"
        )
    return gt


def load_id_mapping(path: str) -> List[str]:
    """
    加载 id_mapping 文件（格式：idx\\trow_id），row_id 通常为 file_id\\tid。
    使用 utf-8-sig 以去掉 UTF-8 BOM，避免首行解析失败导致整表为空。
    """
    mapping: dict[int, str] = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 行格式：idx\trow_id；row_id 自身可能是 file_id\tid，故优先按首个 \t 分裂
            parts = line.split("\t", 1)
            if len(parts) != 2:
                # 兼容「idx 与 row_id 之间为空格」的旧文件或手写编辑
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
            idx_str, rid = parts[0], parts[1]
            idx_str = idx_str.strip().lstrip("\ufeff")
            try:
                idx = int(idx_str)
            except ValueError:
                continue
            mapping[idx] = rid
    if not mapping:
        return []
    max_idx = max(mapping.keys())
    result = ["" for _ in range(max_idx + 1)]
    for idx, rid in mapping.items():
        if 0 <= idx <= max_idx:
            result[idx] = rid
    return result


def export_ann_files(
    query_vec_literals: List,
    all_gt_ids: List[List[str]],
    query_fvecs_path: str,
    groundtruth_ivecs_path: str,
    id_mapping_path: str,
) -> None:
    """
    按 ann-benchmarks 风格导出 query.fvecs 和 groundtruth.ivecs：
    - query_vec_literals 可为 str（如 "[0.1,0.2,...]"）或 bytes（vecf32 二进制）
    - id_mapping_path 记录整数索引与 row_id（如 file_id\\tid）的对应关系。
    """
    if not query_vec_literals or not all_gt_ids:
        print("no data to export ann-benchmark files.")
        return

    # 1) 解析查询向量（支持 str 或 bytes）
    query_vectors: List[List[float]] = []
    for s in query_vec_literals:
        vec = vec_to_floats(s)
        if not vec:
            continue
        query_vectors.append(vec)

    if not query_vectors:
        print("no valid query vectors parsed; skip ann file export.")
        return

    # 2) 为 ground truth 中出现的 row_id 分配连续整数索引
    id_to_idx: dict[str, int] = {}
    idx_to_id: List[str] = []
    neighbors_indices: List[List[int]] = []

    for gt_ids in all_gt_ids:
        neigh_idx: List[int] = []
        for rid in gt_ids:
            if rid not in id_to_idx:
                id_to_idx[rid] = len(idx_to_id)
                idx_to_id.append(rid)
            neigh_idx.append(id_to_idx[rid])
        neighbors_indices.append(neigh_idx)

    if not idx_to_id:
        nq = len(all_gt_ids)
        n_nonempty = sum(1 for g in all_gt_ids if g)
        print(
            "ERROR: 无法导出 ann：没有任何有效 ground truth id（id_mapping 会为空）。"
            f" 查询数={nq}，至少返回 1 行的 GT 条数={n_nonempty}。"
            "\n  常见原因（尤其 l2_filter_threshold / S3）："
            f"\n  - 当前 file_id 下没有满足 l2_distance <= {S3_L2_DISTANCE_MAX} 的行；"
            "\n  - --mode23-filter 的 file_id 不对或表数据/向量异常；"
            "\n  - 精确 GT SQL（含 BY RANK WITH OPTION）执行结果为 0 行。"
            "\n  请修正数据或过滤条件后重新执行 --write-ann-files，并删除已生成的不完整文件。"
            "\n  若曾用旧版脚本导出：请删掉 fixed_query_vectors_m3*.pkl/.txt 后重跑，"
            "使 S3 查询向量与当前 file_id 分区一致。"
        )
        return

    # 3) 写入 fvecs / ivecs / 映射文件
    write_fvecs(query_fvecs_path, query_vectors)
    write_ivecs(groundtruth_ivecs_path, neighbors_indices)
    with open(id_mapping_path, "w", encoding="utf-8") as f:
        for idx, rid in enumerate(idx_to_id):
            f.write(f"{idx}\t{rid}\n")

    print(
        f"exported {len(query_vectors)} queries to {query_fvecs_path}, "
        f"ground truth to {groundtruth_ivecs_path}, id mapping to {id_mapping_path}"
    )


def get_ground_truth_ids(
    conn,
    vec_literal: str,
    k: int,
    mode: int,
    filter_val: Optional[Any] = None,
) -> List[str]:
    """
    ground truth 查询：按不同模式对应的 SQL 生成 Top-K。
    要求：使用各自模式的 SQL 模板，并在 SQL 末尾追加
    `BY RANK WITH OPTION 'mode=force'` 以强制精确模式。

    注意：这里不再通过 build_where_and_params 动态拼 WHERE，
    而是直接复用上方定义的 SQL_MODE_* 常量（每种模式一条 SQL）。
    """
    # 选择不同模式对应的 SQL 模板
    if mode == 1:
        base_sql = SQL_MODE_L2_ONLY
    elif mode == 2:
        base_sql = SQL_MODE_L2_FILTER
    elif mode == 3:
        base_sql = SQL_MODE_L2_FILTER_THRESHOLD
    else:
        raise ValueError(f"invalid mode: {mode}, must be 1, 2, or 3")

    if mode in (2, 3) and filter_val is None:
        raise ValueError(
            "mode l2_filter / l2_filter_threshold 需要提供 filter_val（如 file_id）"
        )

    # 去掉注释行（避免注释中的 %s 被当成占位符）
    sql_lines = []
    for line in base_sql.splitlines():
        if line.strip().startswith("--"):
            continue
        sql_lines.append(line)
    sql_stripped = "\n".join(sql_lines).strip()

    # 去掉末尾分号后，追加 BY RANK WITH OPTION 'mode=force'
    if sql_stripped.endswith(";"):
        sql_stripped = sql_stripped[:-1]
    sql = sql_stripped + " BY RANK WITH OPTION 'mode=force';"

    # 统一处理向量参数
    vec_param = normalize_vec_param(vec_literal)

    # 参数顺序与 concurrent run_task_sql1/2/3 一致；LIMIT 用 %s
    if mode == 1:
        params = [vec_param, k]
    elif mode == 2:
        params = [vec_param, filter_val, k]
    else:
        params = [vec_param, filter_val, vec_param, k]

    if DEBUG_PRINT_SQL:
        print(f"[sql][ground_truth][mode={mode_int_to_str(mode)}]\n{sql}\nparams={params}")

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return [row_to_eval_id(r) for r in rows]


def get_index_result_ids(
    conn,
    vec_literal: str,
    k: int,
    mode: int,
    filter_val: Optional[Any] = None,
    filter_mode: Optional[str] = None,
) -> List[str]:
    """
    实际检索 SQL。
    为了评估召回率，这里与 ground truth 使用**同一种模式的 SQL 模板**，
    可通过 filter_mode 追加 BY RANK WITH OPTION 'mode=xxx'。
    """
    # 选择不同模式对应的 SQL 模板（与 get_ground_truth_ids 相同）
    if mode == 1:
        base_sql = SQL_MODE_L2_ONLY
    elif mode == 2:
        base_sql = SQL_MODE_L2_FILTER
    elif mode == 3:
        base_sql = SQL_MODE_L2_FILTER_THRESHOLD
    else:
        raise ValueError(f"invalid mode: {mode}, must be 1, 2, or 3")

    if mode in (2, 3) and filter_val is None:
        raise ValueError(
            "mode l2_filter / l2_filter_threshold 需要提供 filter_val（如 file_id）"
        )

    # 去掉注释行（避免注释中的 %s 被当成占位符）
    sql_lines = []
    for line in base_sql.splitlines():
        if line.strip().startswith("--"):
            continue
        sql_lines.append(line)
    sql_stripped = "\n".join(sql_lines).strip()

    # 根据 filter_mode 追加 BY RANK WITH OPTION
    sql = sql_stripped + rank_suffix(filter_mode)

    # 统一处理向量参数
    vec_param = normalize_vec_param(vec_literal)

    if mode == 1:
        params = [vec_param, k]
    elif mode == 2:
        params = [vec_param, filter_val, k]
    else:
        params = [vec_param, filter_val, vec_param, k]

    if DEBUG_PRINT_SQL:
        print(f"[sql][index][mode={mode_int_to_str(mode)}]\n{sql}\nparams={params}")

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    note_ineligible_rows(rows, mode, filter_val)
    return [row_to_eval_id(r) for r in rows]


def _result_ids_for_gt_compare(res: List[str], gt_ids: List[str]) -> List[str]:
    """
    与 GT 对齐后再比 recall：
    - ann id_mapping：row_id 为 file_id\\tid，保留 SQL 的 file_id\\tid；
    - cuVS .ibin GT：仅为数字 id，SQL 结果去掉 file_id 前缀。
    """
    sample = next((g for g in gt_ids if g), None)
    if sample and "\t" in str(sample):
        return res
    return [r.split("\t")[-1] for r in res]


def evaluate_single_query_with_precomputed_gt(
    vec_literal: str,
    gt_ids: List[str],
    k: int,
    mode_int: int,
    filter_val: Optional[Any] = None,
    filter_mode: Optional[str] = None,
) -> Tuple[float, List[str], List[str], float]:
    """
    使用预先计算好的 ground truth（从文件加载）来评估单个查询：
    - 只执行一次“实际检索 SQL”，同时记录该次请求耗时
    - 与提供的 gt_ids 做召回率计算
    返回 (recall, gt_ids, vec_literal, latency_sec)。
    """
    conn = get_thread_conn()
    t0 = time.perf_counter()
    res = get_index_result_ids(
        conn,
        vec_literal,
        k,
        mode_int,
        filter_val=filter_val,
        filter_mode=filter_mode,
    )
    latency = time.perf_counter() - t0
    res_for_cmp = _result_ids_for_gt_compare(res, gt_ids)
    r = eligible_recall_at_k(gt_ids, res_for_cmp, k)
    return r, gt_ids, vec_literal, latency


def recall_at_k(gt_ids: List[str], res_ids: List[str], k: int) -> float:
    gt_topk = set(gt_ids[:k])
    res_topk = set(res_ids[:k])
    if k == 0:
        return 0.0
    return len(gt_topk & res_topk) / float(k)


def eligible_recall_at_k(gt_ids: List[str], res_ids: List[str], k: int) -> Optional[float]:
    """
    Eligible recall@k：召回分母取 min(k, |gt_ids|)，避免当 filtered ground truth
    的可用邻居少于 k 时分母过大导致无法达到 1.0。
    - |gt_ids| >= k 时与 recall_at_k 等价。
    - |gt_ids| < k 时，denom = |gt_ids|，结果表示"可达 GT 的命中比例"。
    - |gt_ids| == 0 时返回 None（该 query 无可评估的 GT，不计入平均召回，在 Summary 中单独计数）。
    """
    if k <= 0:
        return 0.0
    denom = min(k, len(gt_ids))
    if denom == 0:
        return None
    gt_topk = set(gt_ids[:k])
    res_topk = set(res_ids[:k])
    return len(gt_topk & res_topk) / float(denom)


# ===== 主评估逻辑 =====

def fetch_ground_truth_only(
    vec_literal: str,
    k: int,
    mode_int: int,
    filter_val: Optional[Any] = None,
) -> Tuple[List[str], str]:
    """
    仅拉取 ground truth（一条 SQL），不跑实际检索。用于 --annfiles-only 时生成 ann 文件，
    可减半数据库请求，加快生成速度。
    返回 (gt_ids, vec_literal)。
    """
    conn = get_thread_conn()
    gt = get_ground_truth_ids(
        conn,
        vec_literal,
        k,
        mode_int,
        filter_val=filter_val,
    )
    return gt, vec_literal


def evaluate_single_query(
    vec_literal: str,
    k: int,
    mode_int: int,
    filter_val: Optional[Any] = None,
    filter_mode: Optional[str] = None,
) -> Tuple[float, List[str], List[str], float]:
    """
    执行单个查询的 ground truth 和实际检索，返回召回率、ground truth ids、查询向量及实际检索耗时。
    每个线程使用独立的数据库连接。
    """
    conn = get_conn()
    try:
        gt = get_ground_truth_ids(
            conn,
            vec_literal,
            k,
            mode_int,
            filter_val=filter_val,
        )
        t0 = time.perf_counter()
        res = get_index_result_ids(
            conn,
            vec_literal,
            k,
            mode_int,
            filter_val=filter_val,
            filter_mode=filter_mode,
        )
        latency = time.perf_counter() - t0
        r = recall_at_k(gt, res, k)
        return r, gt, vec_literal, latency
    finally:
        conn.close()


def evaluate_single_query_for_qps(
    vec_literal: str,
    k: int,
    mode_int: int,
    filter_val: Optional[Any] = None,
    filter_mode: Optional[str] = None,
) -> float:
    """
    执行单个查询用于 QPS 测试，返回延迟（秒）。
    """
    conn = get_thread_conn()
    t0 = time.perf_counter()
    _ = get_index_result_ids(
        conn,
        vec_literal,
        k,
        mode_int,
        filter_val=filter_val,
        filter_mode=filter_mode,
    )
    return time.perf_counter() - t0


def evaluate_by_duration(
    query_vecs: List[str],
    k: int,
    mode_int: int,
    concurrency: int,
    duration: float,
    filter_vals: Optional[List[Any]] = None,
    filter_mode: Optional[str] = None,
    gt_ids: Optional[List[List[str]]] = None,
):
    """
    在指定时间内循环跑 query 集，统计 QPS / 延迟；gt_ids 非空时同时统计召回。
    只计时实际检索 SQL（GT 已在调用前算好）；每个 worker 复用自己的连接。
    """
    write_ann_files = False
    if filter_vals is None or len(filter_vals) != len(query_vecs):
        filter_vals = [None] * len(query_vecs)
    next_idx = 0
    idx_lock = Lock()

    query_count = 0
    query_count_lock = Lock()
    latencies = []
    latencies_lock = Lock()
    recalls = []
    recalls_lock = Lock()
    ann_query_literals = []
    all_gt_ids = []
    start_time = time.perf_counter()
    end_time = start_time + duration

    def worker():
        """工作线程：持续运行查询直到时间到"""
        nonlocal query_count, next_idx
        conn = get_thread_conn()
        local_count = 0
        local_latencies = []
        local_recalls = []
        try:
            while time.perf_counter() < end_time:
                with idx_lock:
                    i = next_idx % len(query_vecs)
                    next_idx += 1
                try:
                    t0 = time.perf_counter()
                    res = get_index_result_ids(
                        conn, query_vecs[i], k, mode_int,
                        filter_val=filter_vals[i], filter_mode=filter_mode,
                    )
                    local_latencies.append(time.perf_counter() - t0)
                    if gt_ids is not None and gt_ids[i]:
                        local_recalls.append(
                            eligible_recall_at_k(gt_ids[i], _result_ids_for_gt_compare(res, gt_ids[i]), k)
                        )
                    local_count += 1
                except Exception as e:
                    note_query_failure(e)
                    continue
        finally:
            with query_count_lock:
                query_count += local_count
            with latencies_lock:
                latencies.extend(local_latencies)
            with recalls_lock:
                recalls.extend(local_recalls)

    print(f"running duration test for {duration}s with {concurrency} workers...")
    print(f"start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 启动工作线程
    if concurrency == 1:
        worker()
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(worker) for _ in range(concurrency)]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    print(f"worker failed: {e}")
    
    actual_duration = time.perf_counter() - start_time
    qps = query_count / actual_duration if actual_duration > 0 else 0.0
    
    global EVAL_COMPLETED
    print(f"end time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("==== Summary ====")
    print(f"duration       = {duration:.2f} s (requested)")
    print(f"actual time    = {actual_duration:.2f} s")
    print(f"queries        = {query_count}")
    print(f"failed queries = {FAILED_QUERIES}")
    print(f"rows failing the filter = {INELIGIBLE_ROWS} in {INELIGIBLE_QUERIES} queries (must be 0)")
    print(f"concurrency    = {concurrency}")
    if gt_ids is not None:
        avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
        print(f"avg recall@{k} = {avg_recall:.4f}")
    print(f"QPS            = {qps:.2f}")
    print_latency_stats(latencies)
    EVAL_COMPLETED = True


def percentile_ms(sorted_lat: List[float], p: float) -> float:
    """最近秩百分位（nearest-rank）：第 ceil(p*n) 个值，单位 ms。"""
    if not sorted_lat:
        return 0.0
    i = max(0, min(len(sorted_lat) - 1, math.ceil(p * len(sorted_lat)) - 1))
    return sorted_lat[i] * 1000


def print_latency_stats(latencies: List[float]) -> None:
    lat = sorted(latencies)
    avg = (sum(lat) / len(lat)) * 1000 if lat else 0.0
    print("latency stats:")
    print(f"  avg         = {avg:.2f} ms")
    print(f"  min         = {(lat[0] * 1000 if lat else 0.0):.2f} ms")
    print(f"  max         = {(lat[-1] * 1000 if lat else 0.0):.2f} ms")
    print(f"  p50         = {percentile_ms(lat, 0.50):.2f} ms")
    print(f"  p95         = {percentile_ms(lat, 0.95):.2f} ms")
    print(f"  p99         = {percentile_ms(lat, 0.99):.2f} ms")


GT_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".gt_cache")


def _table_identity() -> list:
    """GT 缓存键里的表身份：服务器、库表、行数与向量列类型（重新导入或换基列类型后缓存失效）。"""
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM `{TABLE_NAME}`")
            rows = cur.fetchone()[0]
            cur.execute(
                "SELECT column_type FROM information_schema.columns "
                "WHERE table_schema = %s AND table_name = %s AND column_name = %s",
                (DB_CONFIG.get("database"), TABLE_NAME, EMB_COL),
            )
            r = cur.fetchone()
            ctype = r[0] if r else None
    finally:
        conn.close()
    return [DB_CONFIG.get("host"), DB_CONFIG.get("port"), DB_CONFIG.get("database"), TABLE_NAME, rows, ctype]


def load_or_compute_exact_gt(
    query_path: Optional[str],
    query_vecs: list,
    filters: List[Optional[str]],
    k: int,
    mode_int: int,
    concurrency: int,
) -> List[List[str]]:
    """每条 query 的精确 Top-K（BY RANK WITH OPTION 'mode=force'），在计时之前算好。
    query_path 非空时按表身份、query 文件、条数、k、模式与过滤值缓存在 <repo>/.gt_cache/ 下，
    同一张表上各检索模式复用同一份 GT；query_path 为空（库内抽样的 query）时不缓存。"""
    path = None
    if query_path:
        key = json.dumps(
            [_table_identity(), os.path.abspath(query_path), len(query_vecs),
             k, mode_int, S3_L2_DISTANCE_MAX if mode_int == 3 else None, filters],
            sort_keys=True, default=str,
        )
        path = os.path.join(GT_CACHE_DIR, hashlib.sha1(key.encode()).hexdigest() + ".json")
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            gt = json.load(f)
        print(f"loaded exact filtered ground truth from {path}")
        return gt
    print(f"computing exact filtered ground truth (mode=force) for {len(query_vecs)} queries ...")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        gt = list(ex.map(lambda i: fetch_ground_truth_only(query_vecs[i], k, mode_int, filters[i])[0],
                         range(len(query_vecs))))
    print(f"exact ground truth: {time.perf_counter() - t0:.1f} s")
    if path:
        os.makedirs(GT_CACHE_DIR, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(gt, f)
        print(f"saved ground truth to {path}")
    return gt


def evaluate(
    num_queries: int = NUM_QUERIES,
    k: int = K,
    mode: str = "l2_only",
    query_fvecs_path: Optional[str] = None,
    groundtruth_ivecs_path: Optional[str] = None,
    id_mapping_path: Optional[str] = None,
    query_filters_path: Optional[str] = None,
    write_ann_files: bool = False,
    concurrency: int = 1,
    duration: Optional[float] = None,
    annfiles_only: bool = False,
    database: Optional[str] = None,
    mode23_filter_value: Optional[str] = None,
    skip_db_verify: bool = False,
    ann_distribute_file_ids: bool = False,
    ann_max_distinct_file_ids: int = 50,
    probe: Optional[int] = None,
    filter_mode: Optional[str] = None,
    query_fbin_path: Optional[str] = None,
    groundtruth_ibin_path: Optional[str] = None,
    id_offset: int = 1,
    filter_file_id_base: Optional[int] = None,
    filter_distinct_file_ids: Optional[int] = None,
    save_query_vectors: Optional[str] = None,
    load_query_vectors: Optional[str] = None,
    skip_recall: bool = False,
    warmup: int = 0,
):
    global EVAL_COMPLETED
    if database:
        apply_db_connection(database=database)
    # 每次评测前重新读取 sql_config_simple.json（阈值、预检最小行数等）
    load_sql_config_simple()
    refresh_sql_mode_templates()
    print(
        f"[config] sql_config_simple.json: max_distance={S3_L2_DISTANCE_MAX}, "
        f"min_verify_partition_rows={MIN_VERIFY_PARTITION_ROWS}"
    )

    # 连接数据库设置全局 probe_limit
    if probe is not None:
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(f"SET GLOBAL probe_limit = {probe}")
                print(f"[config] SET GLOBAL probe_limit = {probe}")
        finally:
            conn.close()

        # 新开 session 验证 probe_limit 值
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute("SHOW VARIABLES LIKE 'probe_limit'")
                result = cur.fetchone()
                if result:
                    print(f"[config] Current probe_limit: {result[1]}")
        finally:
            conn.close()

    # 打印 filter_mode 配置
    if filter_mode:
        print(f"[config] Filter mode: {filter_mode}")

    # 打印示例 SQL
    mode_int = mode_str_to_int(mode)
    if mode_int == 1:
        example_sql = SQL_MODE_L2_ONLY
    elif mode_int == 2:
        example_sql = SQL_MODE_L2_FILTER
    else:
        example_sql = SQL_MODE_L2_FILTER_THRESHOLD

    # 构造带 filter_mode 的示例 SQL
    example_sql_clean = " ".join([ln for ln in example_sql.splitlines() if not ln.strip().startswith("--")]).strip()
    example_sql_clean += rank_suffix(filter_mode)
    print(f"[config] Example SQL: {example_sql_clean[:200]}...")

    mode23_filter: Optional[Any] = None
    if mode_int in (2, 3) and not ann_distribute_file_ids:
        if mode23_filter_value is not None and str(mode23_filter_value).strip() != "":
            mode23_filter = mode23_filter_value
        else:
            c = get_conn()
            try:
                mode23_filter = fetch_sample_filter_value(c)
            finally:
                c.close()
    elif mode_int in (2, 3) and ann_distribute_file_ids:
        if mode23_filter_value is not None and str(mode23_filter_value).strip() != "":
            print(
                f"注意: 已启用 --ann-distribute-file-ids，将忽略 --mode23-filter={mode23_filter_value!r}，"
                f"改为使用表中至多 {ann_max_distinct_file_ids or '全部'} 个 DISTINCT `{FILTER_COL}`。"
            )

    mode_desc = mode_eval_description(mode)
    if duration:
        print(
            f"running evaluate with mode={mode} ({mode_desc}), k={k}, "
            f"duration={duration}s (vector pool size={num_queries}), concurrency={concurrency}"
        )
    else:
        print(
            f"running evaluate with mode={mode} ({mode_desc}), k={k}, "
            f"num_queries={num_queries}, concurrency={concurrency}"
        )
    # 1. 决定查询向量与 ground truth 的来源
    precomputed_gt_ids: Optional[List[List[str]]] = None
    per_query_filters_opt: Optional[List[Any]] = None

    if ann_distribute_file_ids and mode_int == 1:
        print("提示: --ann-distribute-file-ids 仅适用于 l2_filter / l2_filter_threshold，S1 已忽略该选项。")

    # cuVS .fbin/.ibin 直读路径（wiki_all ground truth，免 id_mapping）
    # - l2_only：直接取前 k 列；
    # - l2_filter / l2_filter_threshold：按 mode23_filter + file_id_base/
    #   distinct_file_ids 在本地把 GT 过滤成 file_id == filter_val 的邻居。
    if query_fbin_path and groundtruth_ibin_path:
        if mode_int != 1 and ann_distribute_file_ids:
            if filter_file_id_base is None or filter_distinct_file_ids is None:
                print(
                    f"错误: mode={mode} 使用 --query-fbin 与 --ann-distribute-file-ids 需要 "
                    f"--filter-file-id-base 和 --filter-distinct-file-ids（与导入时一致）。"
                )
                return
        elif mode_int in (2, 3):
            if mode23_filter is None or str(mode23_filter).strip() == "":
                print(
                    f"错误: mode={mode} 使用 --query-fbin/--groundtruth-ibin 需要 "
                    f"--mode23-filter=<file_id>；未提供则无法本地过滤 GT。"
                )
                return
            if filter_file_id_base is None or filter_distinct_file_ids is None:
                print(
                    f"错误: mode={mode} 使用 --query-fbin/--groundtruth-ibin 需要 "
                    f"--filter-file-id-base 和 --filter-distinct-file-ids（与 gen.py 生成时一致）。"
                )
                return

    if query_fbin_path and groundtruth_ibin_path:
        print(
            f"loading queries from {query_fbin_path} and ground truth from "
            f"{groundtruth_ibin_path} (id_offset={id_offset})..."
        )
        load_n = num_queries if num_queries and num_queries > 0 else 0
        query_vectors = load_file_based_queries(query_fbin_path, load_n)
        if mode_int in (2, 3) and ann_distribute_file_ids:
            # 第 i 条 query 过滤 file_id = base + i % distinct；GT 为该分区内的精确 Top-K
            # （mode=force），在计时之前算好并缓存，不计入 QPS / 延迟。
            per_query_filters_opt = [
                str(filter_file_id_base + i % filter_distinct_file_ids)
                for i in range(len(query_vectors))
            ]
            precomputed_gt_ids = load_or_compute_exact_gt(
                query_fbin_path, query_vectors, per_query_filters_opt, k, mode_int, concurrency
            )
        elif mode_int in (2, 3):
            try:
                gt_filter_val = int(mode23_filter)
            except (TypeError, ValueError):
                print(
                    f"错误: --mode23-filter={mode23_filter!r} 不是整数，无法用于本地 GT 过滤。"
                )
                return
            precomputed_gt_ids = load_file_based_ground_truth(
                groundtruth_ibin_path, load_n, k, id_offset,
                filter_val=gt_filter_val,
                file_id_base=filter_file_id_base,
                distinct_file_ids=filter_distinct_file_ids,
            )
        else:
            precomputed_gt_ids = load_file_based_ground_truth(
                groundtruth_ibin_path, load_n, k, id_offset
            )
        total = min(len(query_vectors), len(precomputed_gt_ids))
        if not duration and num_queries and num_queries > 0:
            total = min(total, num_queries)
        query_vectors = query_vectors[:total]
        precomputed_gt_ids = precomputed_gt_ids[:total]
        if not query_vectors or not precomputed_gt_ids:
            print("ERROR: 加载的 query/ground truth 为空，退出。")
            return
        query_vecs = query_vectors
        print(
            f"loaded {len(query_vecs)} queries and corresponding ground truth "
            f"from cuVS fbin/ibin."
        )
    elif query_fvecs_path and groundtruth_ivecs_path and id_mapping_path:
        if ann_distribute_file_ids:
            print(
                "提示: 已指定 --query-fvecs 等文件，--ann-distribute-file-ids 不参与加载（vectors/filters 来自文件）。"
            )
        # 使用预先生成的 ann 文件：只跑实际检索 + 从文件比召回
        print(f"loading queries from {query_fvecs_path} and ground truth from {groundtruth_ivecs_path} ...")
        query_vectors = read_fvecs(query_fvecs_path)
        neighbors_indices = read_ivecs(groundtruth_ivecs_path)
        id_mapping = load_id_mapping(id_mapping_path)

        if not query_vectors or not neighbors_indices or not id_mapping:
            print(
                "failed to load query/groundtruth/id_mapping files; please check paths and contents."
            )
            print(
                f"  query_vectors={len(query_vectors)}, "
                f"neighbors_indices={len(neighbors_indices)}, "
                f"id_mapping_len={len(id_mapping)}"
            )
            if query_vectors and neighbors_indices and not id_mapping:
                print(
                    "  hint: 确认 id_mapping 路径正确；每行「idx\\trow_id」或「idx row_id」；"
                    "已用 utf-8-sig 读入以兼容 BOM。若从 Excel 导出请用制表符而非逗号。"
                )
            return

        # 对齐长度
        total = min(len(query_vectors), len(neighbors_indices))
        # 按 num_queries 进行裁剪（duration 模式下只按 duration 控制循环时间）
        if not duration:
            total = min(total, num_queries)
        query_vectors = query_vectors[:total]
        neighbors_indices = neighbors_indices[:total]

        # 将 index ground truth 转成 row_id 列表（与 id_mapping 一致）
        precomputed_gt_ids = []
        for idx_list in neighbors_indices:
            row_ids: List[str] = []
            for idx in idx_list:
                if 0 <= idx < len(id_mapping):
                    row_ids.append(id_mapping[idx])
            precomputed_gt_ids.append(row_ids)

        # 评估阶段直接使用 float list 作为 vec_literal
        query_vecs = query_vectors
        # S2/S3：可选每条 query 对应一个 filter（多 file_id 导出的 .filters.txt）
        filters_guess = (
            query_filters_path
            or (
                query_fvecs_path.replace(".fvecs", ".filters.txt")
                if query_fvecs_path.endswith(".fvecs")
                else None
            )
        )
        if mode_int in (2, 3) and filters_guess and os.path.isfile(filters_guess):
            with open(filters_guess, "r", encoding="utf-8") as ff:
                per_query_filters_opt = [ln.strip() for ln in ff if ln.strip()]
            if len(per_query_filters_opt) != len(query_vecs):
                print(
                    f"ERROR: {filters_guess} 行数 {len(per_query_filters_opt)} "
                    f"与 query 数 {len(query_vecs)} 不一致。"
                )
                return
            print(
                f"loaded per-query `{FILTER_COL}` from {filters_guess} "
                f"({len(per_query_filters_opt)} rows)."
            )
        print(f"loaded {len(query_vecs)} queries and corresponding ground truth from files.")
    elif load_query_vectors:
        # 从保存的向量文件加载
        print(f"loading query vectors from {load_query_vectors}...")
        with open(load_query_vectors, "rb") as f:
            saved_data = pickle.load(f)
        query_vecs = saved_data["query_vecs"]
        per_query_filters_opt = saved_data.get("filters", None)
        mode_int_saved = saved_data.get("mode_int")

        if mode_int_saved and mode_int_saved != mode_int:
            print(f"WARNING: 保存的 mode={mode_int_to_str(mode_int_saved)}，但当前指定 mode={mode}，可能不匹配")

        if num_queries < len(query_vecs):
            query_vecs = query_vecs[:num_queries]
            if per_query_filters_opt:
                per_query_filters_opt = per_query_filters_opt[:num_queries]

        print(f"loaded {len(query_vecs)} query vectors from {load_query_vectors}")
    else:
        # 从数据库抽样并固定查询向量，同时在线计算 ground truth
        conn = get_conn()
        try:
            # --duration 时同样加载 num_queries 条进入池子，在时间窗口内循环使用（不再截断为 1000）
            vecs_to_load = num_queries
            if ann_distribute_file_ids and mode_int in (2, 3):
                distinct = fetch_distinct_filter_values(conn, ann_max_distinct_file_ids)
                print(
                    f"multi-{FILTER_COL}: DISTINCT 取值 {len(distinct)} 个 "
                    f"(ann_max_distinct_file_ids={ann_max_distinct_file_ids or '无限制'})"
                )
                if len(distinct) == 0:
                    print(f"ERROR: 表中无可用 DISTINCT `{FILTER_COL}`。")
                    return
                if not skip_db_verify:
                    if not verify_matrixone_preconditions_multi(
                        conn, mode_int, k, distinct, vecs_to_load
                    ):
                        return
                query_vecs, per_query_filters_opt = load_or_create_fixed_query_vectors_multi(
                    conn, vecs_to_load, mode_int, distinct
                )
                if len(query_vecs) != len(per_query_filters_opt):
                    m = min(len(query_vecs), len(per_query_filters_opt))
                    query_vecs = query_vecs[:m]
                    per_query_filters_opt = per_query_filters_opt[:m]
            else:
                if not skip_db_verify:
                    if not verify_matrixone_preconditions(
                        conn,
                        mode_int,
                        k,
                        mode23_filter if mode_int in (2, 3) else None,
                        vecs_to_load,
                    ):
                        return
                query_vecs = load_or_create_fixed_query_vectors(
                    conn,
                    vecs_to_load,
                    mode_int,
                    filter_val=mode23_filter if mode_int in (2, 3) else None,
                )
            if not query_vecs:
                print("no query vectors sampled, please check data.")
                return

            # 如果指定了保存路径，保存查询向量
            if save_query_vectors:
                save_data = {
                    "query_vecs": query_vecs,
                    "filters": per_query_filters_opt,
                    "mode_int": mode_int,
                    "mode": mode,
                    "k": k,
                    "num_queries": len(query_vecs),
                }
                with open(save_query_vectors, "wb") as f:
                    pickle.dump(save_data, f)
                print(f"saved {len(query_vecs)} query vectors to {save_query_vectors}")
        finally:
            conn.close()

    if mode_int in (2, 3):
        if per_query_filters_opt is not None:
            q_filters = per_query_filters_opt
        else:
            q_filters = [mode23_filter] * len(query_vecs)
    else:
        q_filters = [None] * len(query_vecs)

    if len(q_filters) != len(query_vecs):
        print(
            f"ERROR: query 条数 {len(query_vecs)} 与 filter 条数 {len(q_filters)} 不一致。"
        )
        return

    # 如果指定了 duration，按时间运行
    # 库内抽样 / ann 未提供 GT 时：先用 mode=force 算出精确 GT（不计时），
    # 之后与文件 GT 走同一条计时路径，QPS / 延迟只含实际检索 SQL。
    online_gt = False
    if precomputed_gt_ids is None and not skip_recall:
        precomputed_gt_ids = load_or_compute_exact_gt(
            None, query_vecs, q_filters, k, mode_int, concurrency
        )
        online_gt = True

    if warmup > 0 and query_vecs:
        # 预热：先不计时地跑 warmup 条查询（按 query 集循环），让索引进入缓存
        n_w = warmup
        print(f"warming up with {n_w} queries (not timed) ...")
        t_w = time.perf_counter()
        warm_failed = []
        def _warm(i):
            j = i % len(query_vecs)
            try:
                get_index_result_ids(get_thread_conn(), query_vecs[j], k, mode_int,
                                     filter_val=q_filters[j], filter_mode=filter_mode)
            except Exception as e:
                warm_failed.append(e)
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
            list(ex.map(_warm, range(n_w)))
        print(f"warmup done in {time.perf_counter() - t_w:.1f} s"
              + (f", {len(warm_failed)} failed, e.g. {warm_failed[0]}" if warm_failed else ""))

    if duration:
        return evaluate_by_duration(
            query_vecs,
            k,
            mode_int,
            concurrency,
            duration,
            filter_vals=q_filters,
            filter_mode=filter_mode,
            gt_ids=precomputed_gt_ids,
        )

    # 2. 召回率 + QPS 合并为单轮：每条 query 只打一次实际检索，同时统计召回和耗时
    recalls = []
    latencies: List[float] = []
    ann_query_literals: List[str] = []
    all_gt_ids: List[List[str]] = []
    processed_count = 0
    processed_lock = Lock()
    start_time = time.perf_counter()
    last_log_time = start_time
    # 仅生成 ann 文件时不计算召回，日志里不输出 recall
    progress_show_recall = not (annfiles_only and write_ann_files) and not skip_recall

    def update_progress(last_recall: float):
        """
        每隔约 2 秒打印一次当前进度、近似 QPS；若在算召回则再打印 last recall@k。
        """
        nonlocal processed_count, last_log_time
        now = time.perf_counter()
        with processed_lock:
            processed_count += 1
            elapsed = now - last_log_time
            # 到达总数时强制打一条日志；否则按 2 秒节流
            if processed_count == len(query_vecs) or elapsed >= 2.0:
                total_elapsed = now - start_time
                current_qps = processed_count / total_elapsed if total_elapsed > 0 else 0.0
                if progress_show_recall:
                    print(
                        f"[recall] processed {processed_count}/{len(query_vecs)} queries, "
                        f"approx QPS={current_qps:.2f}, last recall@{k}="
                        f"{'n/a' if last_recall is None else f'{last_recall:.4f}'}"
                    )
                else:
                    print(
                        f"[ann] processed {processed_count}/{len(query_vecs)} queries, "
                        f"approx QPS={current_qps:.2f}"
                    )
                last_log_time = now

    if online_gt and annfiles_only and write_ann_files:
        # 只生成 ann 文件：GT 已算好，不跑实际检索
        pass
    elif precomputed_gt_ids is not None:
        # 使用已有的 ground truth（文件或上面预先算好的），只执行实际检索 SQL，同时记录耗时
        if concurrency == 1:
            for i, (vec_literal, gt_ids) in enumerate(
                zip(query_vecs, precomputed_gt_ids)
            ):
                r, gt, vec, latency = evaluate_single_query_with_precomputed_gt(
                    vec_literal,
                    gt_ids,
                    k,
                    mode_int,
                    filter_val=q_filters[i],
                    filter_mode=filter_mode,
                )
                recalls.append(r)
                latencies.append(latency)
                update_progress(r)
        else:
            print(f"running recall + QPS (single pass) with {concurrency} workers (precomputed ground truth)...")
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                future_to_i = {
                    executor.submit(
                        evaluate_single_query_with_precomputed_gt,
                        query_vecs[i],
                        precomputed_gt_ids[i],
                        k,
                        mode_int,
                        q_filters[i],
                        filter_mode,
                    ): i
                    for i in range(len(query_vecs))
                }

                results = []
                for future in as_completed(future_to_i):
                    try:
                        r, gt, vec, latency = future.result()
                        idx = future_to_i[future]
                        results.append((idx, r, gt, vec, latency))
                        update_progress(r)
                    except Exception as e:
                        note_query_failure(e)

                results.sort(key=lambda x: x[0])
                for idx, r, gt, vec, latency in results:
                    recalls.append(r)
                    latencies.append(latency)
    else:
        # 在线计算 ground truth
        # skip_recall 时只跑实际检索 SQL，不跑 ground truth，纯 QPS 测试
        if skip_recall:
            if concurrency == 1:
                for i, vec_literal in enumerate(query_vecs):
                    latency = evaluate_single_query_for_qps(
                        vec_literal, k, mode_int, filter_val=q_filters[i], filter_mode=filter_mode
                    )
                    latencies.append(latency)
                    update_progress(0.0)
            else:
                print(f"running QPS only (no recall) with {concurrency} workers...")
                with ThreadPoolExecutor(max_workers=concurrency) as executor:
                    future_to_i = {
                        executor.submit(
                            evaluate_single_query_for_qps,
                            query_vecs[i],
                            k,
                            mode_int,
                            q_filters[i],
                            filter_mode,
                        ): i
                        for i in range(len(query_vecs))
                    }
                    results = []
                    for future in as_completed(future_to_i):
                        try:
                            latency = future.result()
                            idx = future_to_i[future]
                            results.append((idx, latency))
                            update_progress(0.0)
                        except Exception as e:
                            note_query_failure(e)
                    results.sort(key=lambda x: x[0])
                    for idx, latency in results:
                        latencies.append(latency)
        # annfiles_only 时只跑 ground truth SQL，不跑实际检索，约可减半耗时
        elif annfiles_only and write_ann_files:
            if concurrency == 1:
                for i, vec_literal in enumerate(query_vecs):
                    gt, vec = fetch_ground_truth_only(
                        vec_literal, k, mode_int, filter_val=q_filters[i]
                    )
                    all_gt_ids.append(gt)
                    ann_query_literals.append(vec)
                    update_progress(1.0)
            else:
                print(f"generating ann files (ground truth only, no index query) with {concurrency} workers...")
                with ThreadPoolExecutor(max_workers=concurrency) as executor:
                    future_to_i = {
                        executor.submit(
                            fetch_ground_truth_only,
                            query_vecs[i],
                            k,
                            mode_int,
                            q_filters[i],
                        ): i
                        for i in range(len(query_vecs))
                    }
                    results = []
                    for future in as_completed(future_to_i):
                        try:
                            gt, vec = future.result()
                            idx = future_to_i[future]
                            results.append((idx, gt, vec))
                            update_progress(1.0)
                        except Exception as e:
                            note_query_failure(e)
                    results.sort(key=lambda x: x[0])
                    for idx, gt, vec in results:
                        all_gt_ids.append(gt)
                        ann_query_literals.append(vec)
        else:
            # 需要召回率：跑 ground truth + 实际检索，同时记录实际检索耗时
            if concurrency == 1:
                for i, vec_literal in enumerate(query_vecs):
                    r, gt, vec, latency = evaluate_single_query(
                        vec_literal, k, mode_int, filter_val=q_filters[i]
                    )
                    recalls.append(r)
                    latencies.append(latency)
                    if write_ann_files:
                        ann_query_literals.append(vec)
                        all_gt_ids.append(gt)
                    update_progress(r)
            else:
                print(f"running recall + QPS (single pass) with {concurrency} workers...")
                with ThreadPoolExecutor(max_workers=concurrency) as executor:
                    future_to_i = {
                        executor.submit(
                            evaluate_single_query,
                            query_vecs[i],
                            k,
                            mode_int,
                            q_filters[i],
                            filter_mode,
                        ): i
                        for i in range(len(query_vecs))
                    }
                    
                    results = []
                    for future in as_completed(future_to_i):
                        try:
                            r, gt, vec, latency = future.result()
                            idx = future_to_i[future]
                            results.append((idx, r, gt, vec, latency))
                            update_progress(r)
                        except Exception as e:
                            note_query_failure(e)
                    
                    results.sort(key=lambda x: x[0])
                    for idx, r, gt, vec, latency in results:
                        recalls.append(r)
                        latencies.append(latency)
                        if write_ann_files:
                            ann_query_literals.append(vec)
                            all_gt_ids.append(gt)

    phase_end_time = time.perf_counter()
    scored = [r for r in recalls if r is not None]
    no_gt_queries = len(recalls) - len(scored)
    avg_recall = sum(scored) / len(scored) if scored else 0.0

    # 3. 如需要，先导出 ann-benchmark 风格的 query.fvecs 和 groundtruth.ivecs 文件
    #    当使用预先计算的 ground truth 时，不再重复导出
    if write_ann_files and online_gt:
        ann_query_literals = list(query_vecs)
        all_gt_ids = list(precomputed_gt_ids)
    if write_ann_files and (precomputed_gt_ids is None or online_gt):
        # 根据 mode 和其他参数生成文件名
        mode_suffix = mode
        query_fvecs_path = f"query_{mode_suffix}_k{k}.fvecs"
        groundtruth_ivecs_path = f"groundtruth_{mode_suffix}_k{k}.ivecs"
        id_mapping_path = f"id_mapping_{mode_suffix}_k{k}.txt"

        export_ann_files(
            ann_query_literals,
            all_gt_ids,
            query_fvecs_path,
            groundtruth_ivecs_path,
            id_mapping_path,
        )

        if mode_int in (2, 3):
            filters_out = f"query_{mode_suffix}_k{k}.filters.txt"
            with open(filters_out, "w", encoding="utf-8") as ff:
                for fv in q_filters:
                    ff.write(f"{fv}\n")
            print(
                f"exported per-query `{FILTER_COL}` ({len(q_filters)} lines) to {filters_out}"
            )

        if annfiles_only:
            print("ann files generated; skip QPS as annfiles_only=True.")
            EVAL_COMPLETED = True
            return

    # 4. 召回与 QPS 已在一轮中完成，用同一轮耗时和 latencies 统计
    if latencies:
        total = phase_end_time - start_time
        qps = len(latencies) / total if total > 0 else 0.0
    else:
        total = 0.0
        qps = 0.0
    qpm = qps * 60.0

    used_precomputed_filtered_gt = (
        precomputed_gt_ids is not None
        and mode_int in (2, 3)
        and query_fbin_path
        and groundtruth_ibin_path
        and not ann_distribute_file_ids
    )

    print("==== Summary ====")
    print(f"queries        = {len(query_vecs)}")
    print(f"failed queries = {FAILED_QUERIES}")
    print(f"rows failing the filter = {INELIGIBLE_ROWS} in {INELIGIBLE_QUERIES} queries (must be 0)")
    print(f"concurrency    = {concurrency}")
    if used_precomputed_filtered_gt:
        avg_eligible = (
            sum(len(g) for g in precomputed_gt_ids) / float(len(precomputed_gt_ids))
            if precomputed_gt_ids else 0.0
        )
        print(
            f"avg eligible recall@{k} = {avg_recall:.4f} "
            f"(denom=min(k, |filtered_gt|); filter_val={mode23_filter}, "
            f"avg filtered GT size={avg_eligible:.2f})"
        )
    elif skip_recall:
        print("avg recall     = n/a (--skip-recall)")
    else:
        gt_kind = "exact filtered GT, mode=force" if mode_int in (2, 3) and (online_gt or ann_distribute_file_ids) else "GT"
        print(f"avg recall@{k} = {avg_recall:.4f} (denom=min(k, |GT|); {gt_kind})")
    if no_gt_queries:
        print(f"queries without GT = {no_gt_queries} (empty ground truth, not in avg recall)")
    print(f"QPS            = {qps:.2f}")
    print(f"QPM            = {qpm:.2f}")
    print(f"total time    = {total:.2f} s")
    print_latency_stats(latencies)
    EVAL_COMPLETED = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate vector search recall & QPS（SQL 与 vector_query_concurrent_benchmark S1/S2/S3 对齐）"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="l2_only",
        choices=["l2_only", "l2_filter", "l2_filter_threshold"],
        help="l2_only=S1 全表 l2_distance Top-K；l2_filter=S2 file_id+L2；l2_filter_threshold=S3 同上且 l2 距离阈值见 sql_config_simple.json",
    )
    parser.add_argument(
        "--table",
        type=str,
        default=None,
        help="指定表名（覆盖默认的 historical_file_blocks）",
    )
    parser.add_argument("--k", type=int, default=K, help="Top-K size")
    parser.add_argument(
        "--num-queries",
        type=int,
        default=NUM_QUERIES,
        help="从库抽样/缓存的 query 条数（默认 10000）；"
        "指定 --duration 时该值仍有效：先抽满池子再在时间窗内循环",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        metavar="SECONDS",
        help="压测时长（秒）：在指定时间内循环执行查询+QPS；需先有 num_queries 大小的向量池。"
        "示例: --num-queries 10000 --duration 120",
    )
    parser.add_argument(
        "--write-ann-files",
        action="store_true",
        help="if set, export query.fvecs and groundtruth.ivecs (ann-benchmarks style)",
    )
    parser.add_argument(
        "--query-fvecs",
        type=str,
        default=None,
        help="path to precomputed query.fvecs (if set, use it instead of sampling from DB)",
    )
    parser.add_argument(
        "--groundtruth-ivecs",
        type=str,
        default=None,
        help="path to precomputed groundtruth.ivecs (paired with --query-fvecs)",
    )
    parser.add_argument(
        "--id-mapping",
        type=str,
        default=None,
        help="id_mapping.txt：ivecs 下标 -> row_id（如 file_id\\tid）",
    )
    parser.add_argument(
        "--annfiles-only",
        action="store_true",
        help="only export ann files (query.fvecs/groundtruth.ivecs) and skip QPS",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="number of concurrent workers for testing (default: 1, serial execution)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="覆盖 DB_CONFIG 中的主机（默认 127.0.0.1）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="覆盖 DB_CONFIG 中的端口（默认 6001）",
    )
    parser.add_argument(
        "--user",
        type=str,
        default=None,
        help="覆盖 DB_CONFIG 中的用户名",
    )
    parser.add_argument(
        "--password",
        type=str,
        default=None,
        help="覆盖 DB_CONFIG 中的密码",
    )
    parser.add_argument(
        "--database",
        type=str,
        default=None,
        help="覆盖 DB_CONFIG 中的库名（并与 SQL 中 `db`.`table` 一致）；默认 jst_app",
    )
    parser.add_argument(
        "--mode23-filter",
        type=str,
        default=None,
        dest="mode23_filter",
        metavar="VALUE",
        help="S2/S3 时固定过滤列值（默认与 FILTER_COL，常为 file_id）；不设则从表中抽样一条",
    )
    parser.add_argument(
        "--skip-db-verify",
        action="store_true",
        help="跳过连库预检（分区内行数须 >k、S3 l2 球覆盖等）",
    )
    parser.add_argument(
        "--ann-distribute-file-ids",
        action="store_true",
        help="生成 ann/在线评测时：S2/S3 将 num_queries 均分到表中多个 DISTINCT file_id，"
        "每条 query 在对应分区内抽样向量（需配合 --write-ann-files 或全量评测）",
    )
    parser.add_argument(
        "--ann-max-distinct-file-ids",
        type=int,
        default=50,
        help="配合 --ann-distribute-file-ids：最多使用多少个 DISTINCT file_id；0=不限制（全表 distinct）",
    )
    parser.add_argument(
        "--query-filters",
        type=str,
        default=None,
        help="与 --query-fvecs 配套：每行一个 file_id，与 query 顺序一一对应；"
        "不设则若存在同名 .filters.txt 会自动加载",
    )
    parser.add_argument(
        "--probe",
        type=int,
        default=None,
        help="设置 probe_limit 值（用于 IVF 索引查询）",
    )
    parser.add_argument(
        "--session-env-json",
        type=str,
        default=None,
        help="JSON 字典：每个新建 DB 连接都会 SET key=value（供 cagra 等索引的 experimental_* env）",
    )
    parser.add_argument(
        "--filter-mode",
        type=str,
        default=None,
        choices=FILTER_MODES,
        help="SQL 后缀 BY RANK WITH OPTION 'mode=...'：pre / post / force（精确）/ include（= iterative）/ iterative / iterative_filter（ivfflat，过滤列须在 INCLUDE 中）/ auto",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="计时前不计时地先跑 N 条查询（按 query 集循环），排除索引冷缓存的影响（默认 0）",
    )
    parser.add_argument(
        "--rank-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="追加到 BY RANK WITH OPTION 的检索参数，可多次：itopk / max_itopk（hnsw、cagra、IVF）、nprobe / max_nprobe（ivfflat、ivfpq）",
    )
    parser.add_argument(
        "--query-fbin",
        type=str,
        default=None,
        help="cuVS query.fbin 路径（<II>头 + n*dim float32）。与 --groundtruth-ibin 配对；仅 l2_only 生效",
    )
    parser.add_argument(
        "--groundtruth-ibin",
        type=str,
        default=None,
        help="cuVS groundtruth.neighbors.ibin 路径（<II>头 + n*k int32，0-based）",
    )
    parser.add_argument(
        "--id-offset",
        type=int,
        default=1,
        help="fbin 0-based 下标 i 映射到 DB id = i + id_offset；AUTO_INCREMENT 从 1 起时取默认 1",
    )
    parser.add_argument(
        "--filter-file-id-base",
        type=int,
        default=None,
        help="本地过滤 GT 用的 file_id_base（与 gen.py 的 --file-id-base 一致；默认 20000000）",
    )
    parser.add_argument(
        "--filter-distinct-file-ids",
        type=int,
        default=None,
        help="本地过滤 GT 用的 distinct_file_ids（与 gen.py 的 --distinct-file-ids 一致；默认 50）",
    )
    parser.add_argument(
        "--save-query-vectors",
        type=str,
        default=None,
        metavar="PATH",
        help="保存生成的查询向量到文件（pickle 格式），供后续 --load-query-vectors 使用",
    )
    parser.add_argument(
        "--load-query-vectors",
        type=str,
        default=None,
        metavar="PATH",
        help="从文件加载预先生成的查询向量（pickle 格式），跳过数据库抽样步骤",
    )
    parser.add_argument(
        "--skip-recall",
        action="store_true",
        help="只测试 QPS，不计算 recall（不执行 ground truth SQL，速度更快）",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        metavar="PATH",
        help="索引 JSON（cfg/*.json）；配合 dataset.ann_s3 / fbin_s3 从 S3 下载评测文件",
    )
    parser.add_argument(
        "--gt-source",
        choices=["auto", "fbin", "ann"],
        default=None,
        help="GT 来源：auto=有 fbin 用 fbin；fbin/ann=强制一套（与 run_wiki recall 一致）",
    )
    parser.add_argument(
        "--ann-s3-refresh",
        action="store_true",
        help="强制从 S3 重新下载 dataset.ann_s3 中的 ann 文件",
    )
    parser.add_argument(
        "--fbin-s3-refresh",
        action="store_true",
        help="强制从 S3 重新下载 dataset.fbin_s3 中的 fbin/ibin",
    )
    parser.add_argument(
        "--s3-credentials-file",
        type=str,
        default=None,
        help="S3 密钥 JSON（默认 cfg/s3_credentials.json）",
    )
    parser.add_argument("--s3-endpoint", default=None, help="S3/OSS endpoint（覆盖 cfg.dataset.s3）")
    parser.add_argument("--s3-bucket", default=None, help="S3 bucket")
    parser.add_argument("--s3-region", default=None, help="S3 region")
    parser.add_argument("--s3-access-key-id", default=None, help="覆盖凭证文件中的 AK")
    parser.add_argument("--s3-secret-access-key", default=None, help="覆盖凭证文件中的 SK")
    return parser.parse_args()


def bootstrap_eval_config(args: argparse.Namespace) -> Optional[str]:
    """加载 --config，应用连库/表/env 默认值，并从 S3 物化 ann/fbin 评测文件。"""
    if not args.config:
        return None
    if not os.path.isfile(args.config):
        return f"配置文件不存在: {args.config}"
    from run_vector_test import resolve_dataset_paths

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = resolve_dataset_paths(json.load(f))
    args._index_config = cfg

    for key in ("host", "port", "user", "password", "database"):
        if getattr(args, key, None) is None and cfg.get(key) is not None:
            setattr(args, key, cfg[key])
    if args.table is None and cfg.get("table"):
        args.table = cfg["table"]

    env = cfg.get("env") or {}
    if env and not args.session_env_json:
        args.session_env_json = json.dumps(env)
    if args.probe is None and env.get("probe_limit") is not None:
        args.probe = int(env["probe_limit"])

    from ann_s3 import prepare_recall_dataset_from_config

    return prepare_recall_dataset_from_config(args)


if __name__ == "__main__":
    args = parse_args()
    for _opt in args.rank_option:
        _k, _, _v = _opt.partition("=")
        if _k not in RANK_OPTION_KEYS or not _v.isdigit():
            print(f"错误: --rank-option 需要 key=正整数，key 为 {', '.join(RANK_OPTION_KEYS)}；收到 {_opt!r}")
            raise SystemExit(1)
    RANK_OPTIONS[:] = args.rank_option
    cfg_err = bootstrap_eval_config(args)
    if cfg_err:
        print(f"错误: {cfg_err}")
        raise SystemExit(1)
    apply_db_connection(
        host=args.host,
        port=args.port,
        user=args.user,
        password=args.password,
        database=args.database,
    )
    # 如果指定了表名，更新全局表名变量
    if args.table:
        TABLE_NAME = args.table
        # 刷新 SQL 模板
        refresh_sql_mode_templates()
    # 会话级 env（供 cagra 等需要 experimental_cagra_index=1 的索引）
    if args.session_env_json:
        try:
            set_session_env(json.loads(args.session_env_json))
        except Exception as e:
            print(f"[env] 警告: --session-env-json 解析失败: {e}")
    evaluate(
        num_queries=args.num_queries,
        k=args.k,
        mode=args.mode,
        query_fvecs_path=args.query_fvecs,
        groundtruth_ivecs_path=args.groundtruth_ivecs,
        id_mapping_path=args.id_mapping,
        query_filters_path=args.query_filters,
        write_ann_files=args.write_ann_files,
        concurrency=args.concurrency,
        duration=args.duration,
        annfiles_only=args.annfiles_only,
        database=None,
        mode23_filter_value=args.mode23_filter,
        skip_db_verify=args.skip_db_verify,
        ann_distribute_file_ids=args.ann_distribute_file_ids,
        ann_max_distinct_file_ids=args.ann_max_distinct_file_ids,
        probe=args.probe,
        filter_mode=args.filter_mode,
        query_fbin_path=args.query_fbin,
        groundtruth_ibin_path=args.groundtruth_ibin,
        id_offset=args.id_offset,
        filter_file_id_base=args.filter_file_id_base,
        filter_distinct_file_ids=args.filter_distinct_file_ids,
        save_query_vectors=args.save_query_vectors,
        load_query_vectors=args.load_query_vectors,
        skip_recall=args.skip_recall,
        warmup=args.warmup,
    )
    if not EVAL_COMPLETED:
        print("ERROR: 评测未完成（见上方错误）。")
        raise SystemExit(1)
    if FAILED_QUERIES:
        print(f"ERROR: {FAILED_QUERIES} 条查询失败。")
        raise SystemExit(2)
    if INELIGIBLE_ROWS:
        print(f"ERROR: {INELIGIBLE_ROWS} returned rows fail the filter (wrong results).")
        raise SystemExit(3)
