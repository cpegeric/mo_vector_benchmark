#!/usr/bin/env python3
"""Wiki 基准测试全流程流水线（清库建表 → 导入 → 建索引 → recall）。"""

from __future__ import annotations

import glob
import os
import time
from typing import Any, Tuple

from gen import load_csv_into_matrixone, load_s3_into_matrixone
from s3_credentials import DEFAULT_S3_CREDENTIALS_FILE, load_s3_credentials


def resolve_s3_config(args: Any, cfg: dict) -> dict | None:
    """合并 cfg.dataset.s3、CLI 与 cfg/s3_credentials.json（LOAD DATA 导入用，需 filepath）。"""
    from ann_s3 import resolve_s3_connection

    s3_cfg = resolve_s3_connection(args, cfg)
    if not any(s3_cfg.get(k) for k in ("endpoint", "bucket", "filepath")):
        return None
    return s3_cfg


def resolve_input_csvs(args: Any) -> list[str] | None:
    if getattr(args, "csv", None):
        return [args.csv]
    prefix = getattr(args, "input_csv_prefix", None)
    if prefix:
        return sorted(glob.glob(f"{prefix}*.csv"))
    return None


def attach_dataset_fields(args: Any, cfg: dict) -> None:
    """从 cfg.dataset 填充导入/召回相关 args 字段。"""
    dataset = cfg.get("dataset", {}) or {}
    raw_fbin = dataset.get("base_fbin")
    if raw_fbin is None:
        args.fbin = getattr(args, "fbin", None)
    elif isinstance(raw_fbin, str):
        args.fbin = [raw_fbin]
    else:
        args.fbin = list(raw_fbin)

    args.s3 = resolve_s3_config(args, cfg)

    # cfg.dataset.csv：gen_csv 的默认输出 / import 的默认 LOAD DATA 输入（CLI --csv 优先）
    if not getattr(args, "csv", None) and not getattr(args, "input_csv_prefix", None):
        if dataset.get("csv"):
            args.csv = dataset["csv"]

    if not hasattr(args, "batch_size") or args.batch_size is None:
        args.batch_size = 20000
    if not hasattr(args, "file_id_base") or args.file_id_base is None:
        args.file_id_base = 20000000

    env = cfg.get("env", {}) or {}
    if getattr(args, "probe", None) is None:
        args.probe = env.get("probe_limit")
    if not getattr(args, "skip_db_verify", False):
        args.skip_db_verify = True


def recall_allows_missing_filter_val(args: Any) -> bool:
    """S2/S3 召回是否可不传 --filter-val。

    - l2_only：不需要 filter。
    - --distribute-file-ids：eval 从表取 DISTINCT file_id，queries 均分到各分区。
    - ann + cfg/S3 含 query_filters（或 CLI --query-filters）：每条 query 自带 file_id。
    - 其它：eval 会从库中随机抽一个 file_id（仅当 ann 全表同一分区时合理）。
    """
    sql_mode = getattr(args, "sql_mode", None) or "l2_only"
    if sql_mode not in ("l2_filter", "l2_filter_threshold"):
        return True

    if getattr(args, "distribute_file_ids", False):
        return True

    from run_vector_test import resolve_gt_source

    if resolve_gt_source(args) != "ann":
        return False

    if getattr(args, "query_filters", None):
        return True

    # 与 eval 一致：query.fvecs 旁的同名 .filters.txt（ann 子命令的产物）
    qf = getattr(args, "query_fvecs", None)
    if qf and qf.endswith(".fvecs") and os.path.isfile(qf[: -len(".fvecs")] + ".filters.txt"):
        return True

    cfg = getattr(args, "_index_config", None) or {}
    ds = cfg.get("dataset", {}) or {}
    ann_s3 = ds.get("ann_s3") or {}
    if not ann_s3:
        return False

    from ann_s3 import resolve_ann_file_specs

    specs = resolve_ann_file_specs(args, ann_s3, ds)
    return bool(specs.get("query_filters"))


def validate_import_paths(args: Any) -> int:
    if getattr(args, "s3", None):
        required = (
            "endpoint",
            "access_key_id",
            "secret_access_key",
            "bucket",
            "filepath",
            "region",
        )
        missing = [k for k in required if not args.s3.get(k)]
        if missing:
            print(
                "错误: S3 导入缺少参数: "
                + ", ".join(missing)
                + "。请在 cfg.dataset.s3、cfg/s3_credentials.json（见 s3_credentials.example.json）、"
                "CLI --s3-* 或环境变量中配置密钥。"
            )
            return 1
        return 0

    csvs = resolve_input_csvs(args)
    if csvs is not None:
        if not csvs:
            print(
                f"错误: --input-csv-prefix 未匹配到 "
                f"{args.input_csv_prefix}*.csv"
            )
            return 1
        for p in csvs:
            if not os.path.exists(p):
                print(f"错误: CSV 文件不存在: {p}")
                return 1
        return 0

    fbin = getattr(args, "fbin", None)
    if not fbin:
        print(
            "错误: 未配置导入源。请在 cfg.dataset.s3 中设置 S3，"
            "或 dataset.base_fbin / --csv / --input-csv-prefix。"
        )
        return 1
    for p in fbin:
        if not os.path.exists(p):
            print(f"错误: base_fbin 文件不存在: {p}")
            return 1
    return 0


def validate_recall_paths(args: Any) -> None:
    from run_vector_test import (
        _paths_ann_ready,
        _paths_fbin_ready,
        apply_gt_source,
        resolve_gt_source,
    )

    ds = (getattr(args, "_index_config", None) or {}).get("dataset", {}) or {}

    def _pick(attr: str, key: str):
        v = getattr(args, attr, None)
        if v is not None and v != "":
            return v
        return ds.get(key)

    id_offset = getattr(args, "id_offset", None)
    if id_offset is None or id_offset == 1 and "id_offset" in ds:
        id_offset = ds.get("id_offset")

    raw_paths = {
        "query_fbin": _pick("query_fbin", "query_fbin"),
        "groundtruth_ibin": _pick("groundtruth_ibin", "groundtruth_ibin"),
        "query_fvecs": _pick("query_fvecs", "query_fvecs"),
        "groundtruth_ivecs": _pick("groundtruth_ivecs", "groundtruth_ivecs"),
        "id_mapping": _pick("id_mapping", "id_mapping"),
        "query_filters": _pick("query_filters", "query_filters"),
        "id_offset": id_offset,
    }

    try:
        paths = apply_gt_source(raw_paths, resolve_gt_source(args))
    except ValueError as e:
        print(f"错误: {e}")
        return

    effective = paths.get("_gt_source_effective", "db")
    gt_src = resolve_gt_source(args)

    def _exists(p):
        return bool(p) and os.path.isfile(p)

    if effective == "ann":
        print(
            f"[pipeline] GT 来源=ann (--gt-source={gt_src}): "
            f"query_fvecs={paths.get('query_fvecs')!r}"
        )
        for label, p in (
            ("query_fvecs", paths.get("query_fvecs")),
            ("groundtruth_ivecs", paths.get("groundtruth_ivecs")),
            ("id_mapping", paths.get("id_mapping")),
        ):
            if p and not _exists(p):
                print(f"警告: {label} 路径不存在: {p!r}")
    elif effective == "fbin":
        print(
            f"[pipeline] GT 来源=fbin (--gt-source={gt_src}): "
            f"query_fbin={paths.get('query_fbin')!r}"
        )
        for label, p in (
            ("query_fbin", paths.get("query_fbin")),
            ("groundtruth_ibin", paths.get("groundtruth_ibin")),
        ):
            if p and not _exists(p):
                print(f"警告: {label} 路径不存在: {p!r}")
    else:
        print(
            f"[pipeline] GT 来源=DB 在线 (--gt-source={gt_src})；"
            " 未启用完整的 fbin 或 ann 文件集。"
        )

    raw_fbin = _paths_fbin_ready(raw_paths)
    raw_ann = _paths_ann_ready(raw_paths)
    if raw_fbin and raw_ann and gt_src == "auto":
        print(
            "提示: cfg 中同时配置了 fbin/ibin 与 ann 三件套，auto 默认使用 fbin；"
            " 测 ann 请加 --gt-source ann。"
        )

    if effective in ("fbin", "ann") and getattr(args, "filter_val", None) is not None:
        print(
            f"[pipeline] 过滤召回 file_id={args.filter_val} "
            f"(base={getattr(args, 'filter_file_id_base', None)}, "
            f"distinct={getattr(args, 'filter_distinct_file_ids', None)})"
        )


def run_import_step(args: Any, log_prefix: str = "[pipeline]") -> Tuple[str, Any]:
    """执行数据导入（S3 > CSV > fbin INSERT）。返回 (步骤名, 可调用对象)。"""
    if getattr(args, "s3", None):

        def _do_s3() -> int:
            print(
                f"{log_prefix} LOAD DATA S3: bucket={args.s3['bucket']}, "
                f"filepath={args.s3['filepath']}",
                flush=True,
            )
            load_s3_into_matrixone(
                s3=args.s3,
                host=args.host,
                port=args.port,
                user=args.user,
                password=args.password,
                database=args.database,
                table=args.table,
            )
            return 0

        return "import (S3 LOAD DATA)", _do_s3

    csvs = resolve_input_csvs(args)
    if csvs is not None:

        def _do_csv() -> int:
            for p in csvs:
                print(f"{log_prefix} LOAD DATA: {p}", flush=True)
                load_csv_into_matrixone(
                    csv_path=p,
                    host=args.host,
                    port=args.port,
                    user=args.user,
                    password=args.password,
                    database=args.database,
                    table=args.table,
                )
            return 0

        suffix = f" x{len(csvs)}" if len(csvs) > 1 else ""
        return f"import (csv LOAD DATA{suffix})", _do_csv

    from run_vector_test import run_wiki_import

    print(
        f"{log_prefix} 警告: 未配置 CSV（--csv / cfg.dataset.csv）或 S3，改用 fbin 逐批 INSERT，"
        f"百万行以上很慢；建议先 gen_csv 再用 LOAD DATA 导入。",
        flush=True,
    )
    return "import (fbin INSERT)", lambda: run_wiki_import(args)


def _banner(title: str, log_prefix: str) -> None:
    print()
    print("=" * 70)
    print(f"{log_prefix} {title}")
    print("=" * 70)


def run_setup_pipeline(args: Any, log_prefix: str = "[setup]") -> int:
    """清库建表 → 导入 → 建索引（不跑 recall）。"""
    cfg = getattr(args, "_index_config", None)
    if not cfg:
        print("错误: 需要 --config cfg/xxx.json（含 index / env / dataset）")
        return 2

    attach_dataset_fields(args, cfg)
    if validate_import_paths(args):
        return 1

    from run_vector_test import run_wiki_create_index, run_wiki_create_table

    timings: dict[str, float] = {}

    def _run_step(label: str, fn) -> int:
        _banner(label, log_prefix)
        t0 = time.perf_counter()
        rc = fn()
        timings[label] = time.perf_counter() - t0
        if rc:
            print(f"{log_prefix} 步骤失败: {label} (rc={rc})")
        return rc

    if _run_step("1/3  drop-db + create-table", lambda: run_wiki_create_table(args)):
        return 1

    import_label, import_fn = run_import_step(args, log_prefix=log_prefix)
    if _run_step(f"2/3  {import_label}", import_fn):
        return 1

    rc = _run_step("3/3  create-index", lambda: run_wiki_create_index(args))

    _banner("完成：步骤耗时", log_prefix)
    for lbl, elapsed in timings.items():
        print(f"  {lbl:<32} {elapsed:8.2f} s")
    print(f"  {'TOTAL':<32} {sum(timings.values()):8.2f} s")
    return rc


def run_all_pipeline(args: Any, log_prefix: str = "[all]") -> int:
    """清库建表 → 导入 → 建索引 → recall。"""
    validate_recall_paths(args)
    rc = run_setup_pipeline(args, log_prefix=log_prefix)
    if rc:
        return rc

    from run_vector_test import run_eval

    log_prefix = log_prefix if log_prefix != "[setup]" else "[all]"
    timings: dict[str, float] = {}

    _banner("4/4  run (recall)", log_prefix)
    t0 = time.perf_counter()
    rc = run_eval(args)
    elapsed = time.perf_counter() - t0
    if rc:
        print(f"{log_prefix} 步骤失败: run (recall) (rc={rc})")
    print(f"{log_prefix} recall 耗时 {elapsed:.2f} s")
    return rc
