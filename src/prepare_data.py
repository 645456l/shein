from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config import (
    BASE_COLS,
    CALIB_START,
    HOLDOUT_START,
    ID_COL,
    ISSUE_TIME_COL,
    LSP_COL,
    MILESTONE_PROFILE_CSV,
    NUMERIC_BASE_COLS,
    ONLINE_CUTOFF,
    PAY_TIME_COL,
    RAW_TEST_CSV,
    RAW_TRAIN_CSV,
    SIGN_TIME_COL,
    SPLIT_MAP,
    STRING_BASE_COLS,
    TARGET_COL,
    TEST_BASE_PARQUET,
    TIME_BASE_COLS,
    TRAIN_BASE_PARQUET,
    TRAIN_MILESTONES_PARQUET,
)
from metrics import assign_time_split

CHUNK_SIZE = 500_000
DT_FORMAT = "%Y-%m-%d %H:%M:%S"


def _parse_dt_seconds(series: pd.Series) -> pd.Series:
    """固定格式快速解析 YYYY-MM-DD HH:MM:SS，统一精度为 datetime64[s]。"""
    return pd.to_datetime(series, format=DT_FORMAT, errors="coerce").astype("datetime64[s]")


def _build_base_schema(include_train_extras: bool) -> pa.Schema:
    fields: list[pa.Field] = []
    for col in BASE_COLS:
        if col in NUMERIC_BASE_COLS:
            fields.append(pa.field(col, pa.float32()))
        elif col in TIME_BASE_COLS:
            fields.append(pa.field(col, pa.timestamp("s")))
        else:
            fields.append(pa.field(col, pa.string()))

    fields.append(pa.field("lag_hours", pa.float32()))

    if include_train_extras:
        fields.extend(
            [
                pa.field(SIGN_TIME_COL, pa.timestamp("s")),
                pa.field(TARGET_COL, pa.float32()),
                pa.field("post_issue_hours", pa.float32()),
                pa.field("split", pa.int8()),
            ]
        )
    return pa.schema(fields)


def _build_milestones_schema(milestone_cols: list[str]) -> pa.Schema:
    fields = [
        pa.field(ID_COL, pa.string()),
        pa.field(PAY_TIME_COL, pa.timestamp("s")),
        pa.field(ISSUE_TIME_COL, pa.timestamp("s")),
        pa.field(LSP_COL, pa.string()),
        pa.field("shpp_chnl", pa.string()),
        pa.field("start_airport_cd", pa.string()),
        pa.field("end_airport_cd", pa.string()),
    ]
    for col in milestone_cols:
        fields.append(pa.field(col, pa.timestamp("s")))
    return pa.schema(fields)


def convert_test_csv() -> None:
    t0 = time.time()
    print(f"\n[1/3] 转换测试集: {RAW_TEST_CSV} -> {TEST_BASE_PARQUET}")
    header_cols = pd.read_csv(RAW_TEST_CSV, nrows=0).columns.tolist()
    missing_cols = [c for c in BASE_COLS if c not in header_cols]
    if missing_cols:
        raise ValueError(f"测试集缺少预期列: {missing_cols}")

    schema = _build_base_schema(include_train_extras=False)
    total_rows = 0

    with pq.ParquetWriter(TEST_BASE_PARQUET, schema=schema, compression="zstd") as writer:
        for i, chunk in enumerate(
            pd.read_csv(
                RAW_TEST_CSV,
                usecols=BASE_COLS,
                dtype=str,
                keep_default_na=True,
                chunksize=CHUNK_SIZE,
            )
        ):
            chunk = chunk[BASE_COLS].copy()
            for col in NUMERIC_BASE_COLS:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("float32")
            for col in TIME_BASE_COLS:
                chunk[col] = _parse_dt_seconds(chunk[col])
            for col in STRING_BASE_COLS:
                chunk[col] = chunk[col].astype("string")

            chunk["lag_hours"] = (
                (chunk[ISSUE_TIME_COL] - chunk[PAY_TIME_COL]).dt.total_seconds() / 3600.0
            ).astype("float32")

            table = pa.Table.from_pandas(chunk, schema=schema, preserve_index=False)
            writer.write_table(table)
            total_rows += len(chunk)
            print(f"  - Test chunk {i + 1}: 累计 {total_rows:,} 行")

    print(
        f"[DONE] 测试集转换完成: {total_rows:,} 行, "
        f"耗时 {time.time() - t0:.1f}s, 文件大小 {TEST_BASE_PARQUET.stat().st_size / 1e6:.1f} MB"
    )


def convert_train_csv() -> None:
    t0 = time.time()
    print(f"\n[2/3] 转换训练集（物理分离基础列与 43 列全链路时间戳）: {RAW_TRAIN_CSV}")
    train_header = pd.read_csv(RAW_TRAIN_CSV, nrows=0).columns.tolist()
    print(f"  - 训练集总列数: {len(train_header)}")

    missing_base = [c for c in BASE_COLS if c not in train_header]
    if missing_base:
        raise ValueError(f"训练集缺少基础列: {missing_base}")
    if SIGN_TIME_COL not in train_header:
        raise ValueError(f"训练集未找到 {SIGN_TIME_COL} 列，请检查 config.py 中的列名。")

    has_target_in_csv = TARGET_COL in train_header
    non_base_cols = [c for c in train_header if c not in BASE_COLS]
    milestone_cols = [c for c in non_base_cols if c != TARGET_COL]
    print(
        f"  - 识别到基础列 {len(BASE_COLS)} 个, 时间戳列 {len(milestone_cols)} 个, "
        f"CSV 含 {TARGET_COL}={has_target_in_csv}"
    )

    base_schema = _build_base_schema(include_train_extras=True)
    ms_schema = _build_milestones_schema(milestone_cols)

    ms_non_null = {c: 0 for c in milestone_cols}
    ms_valid_pair = {c: 0 for c in milestone_cols}
    ms_diff_sum = {c: 0.0 for c in milestone_cols}
    ms_diff_pos = {c: 0 for c in milestone_cols}
    ms_sample_diffs: dict[str, list[np.ndarray]] = {c: [] for c in milestone_cols}
    rng = np.random.default_rng(2026)

    total_rows = 0
    with (
        pq.ParquetWriter(TRAIN_BASE_PARQUET, schema=base_schema, compression="zstd") as w_base,
        pq.ParquetWriter(TRAIN_MILESTONES_PARQUET, schema=ms_schema, compression="zstd") as w_ms,
    ):
        for i, chunk in enumerate(
            pd.read_csv(
                RAW_TRAIN_CSV,
                dtype=str,
                keep_default_na=True,
                chunksize=CHUNK_SIZE,
            )
        ):
            n_chunk = len(chunk)
            total_rows += n_chunk

            # ---------- A. 处理 23 个基础列 + 标签 ----------
            base_df = chunk[BASE_COLS].copy()
            for col in NUMERIC_BASE_COLS:
                base_df[col] = pd.to_numeric(base_df[col], errors="coerce").astype("float32")
            for col in TIME_BASE_COLS:
                base_df[col] = _parse_dt_seconds(base_df[col])
            for col in STRING_BASE_COLS:
                base_df[col] = base_df[col].astype("string")

            lag_h = (
                (base_df[ISSUE_TIME_COL] - base_df[PAY_TIME_COL]).dt.total_seconds() / 3600.0
            ).astype("float32")
            base_df["lag_hours"] = lag_h

            sign_dt = _parse_dt_seconds(chunk[SIGN_TIME_COL])
            base_df[SIGN_TIME_COL] = sign_dt

            if has_target_in_csv:
                y_total = pd.to_numeric(chunk[TARGET_COL], errors="coerce").astype("float32")
            else:
                y_total = (
                    (sign_dt - base_df[PAY_TIME_COL]).dt.total_seconds() / 3600.0
                ).astype("float32")

            base_df[TARGET_COL] = y_total
            base_df["post_issue_hours"] = (y_total - lag_h).astype("float32")
            base_df["split"] = assign_time_split(
                base_df[PAY_TIME_COL], CALIB_START, HOLDOUT_START
            )

            w_base.write_table(
                pa.Table.from_pandas(base_df, schema=base_schema, preserve_index=False)
            )

            # ---------- B. 物理隔离处理 43 列全链路时间戳 ----------
            ms_dict: dict[str, pd.Series] = {
                ID_COL: base_df[ID_COL],
                PAY_TIME_COL: base_df[PAY_TIME_COL],
                ISSUE_TIME_COL: base_df[ISSUE_TIME_COL],
                LSP_COL: base_df[LSP_COL],
                "shpp_chnl": base_df["shpp_chnl"],
                "start_airport_cd": base_df["start_airport_cd"],
                "end_airport_cd": base_df["end_airport_cd"],
            }

            issue_notna = base_df[ISSUE_TIME_COL].notna().to_numpy()
            issue_dt_arr = base_df[ISSUE_TIME_COL].to_numpy(dtype="datetime64[s]")
            sample_mask = rng.random(n_chunk) < 0.02  # 2% 抽样估计分位数

            for col in milestone_cols:
                dt_s = sign_dt if col == SIGN_TIME_COL else _parse_dt_seconds(chunk[col])
                ms_dict[col] = dt_s

                dt_notna = dt_s.notna().to_numpy()
                ms_non_null[col] += int(dt_notna.sum())

                # 严格要求里程碑时间与 issue_time 均非空，防止 NaT 导致差值异常
                valid = dt_notna & issue_notna
                cnt = int(valid.sum())
                ms_valid_pair[col] += cnt
                if cnt > 0:
                    dt_arr = dt_s.to_numpy(dtype="datetime64[s]")
                    diff_h = (dt_arr[valid] - issue_dt_arr[valid]) / np.timedelta64(1, "h")
                    ms_diff_sum[col] += float(diff_h.sum())
                    ms_diff_pos[col] += int((diff_h >= 0).sum())

                    sub_valid = valid & sample_mask
                    if sub_valid.any():
                        sub_diff = (
                            dt_arr[sub_valid] - issue_dt_arr[sub_valid]
                        ) / np.timedelta64(1, "h")
                        ms_sample_diffs[col].append(sub_diff.astype(np.float32))

            ms_df = pd.DataFrame(ms_dict)
            w_ms.write_table(
                pa.Table.from_pandas(ms_df, schema=ms_schema, preserve_index=False)
            )

            del base_df, ms_df, ms_dict, chunk
            gc.collect()
            print(f"  - Train chunk {i + 1}: 累计 {total_rows:,} 行 ({time.time() - t0:.1f}s)")

    # 输出 43 列里程碑体检报告
    prof_rows = []
    for col in milestone_cols:
        cnt_nn = ms_non_null[col]
        cnt_pair = ms_valid_pair[col]
        cov = 100.0 * cnt_nn / total_rows
        mean_h = ms_diff_sum[col] / cnt_pair if cnt_pair > 0 else np.nan
        pos_pct = 100.0 * ms_diff_pos[col] / cnt_pair if cnt_pair > 0 else np.nan
        if ms_sample_diffs[col]:
            s_arr = np.concatenate(ms_sample_diffs[col])
            p50 = float(np.quantile(s_arr, 0.50))
            p90 = float(np.quantile(s_arr, 0.90))
        else:
            p50, p90 = np.nan, np.nan
        prof_rows.append(
            {
                "milestone_col": col,
                "coverage_pct": cov,
                "after_issue_pct": pos_pct,
                "mean_from_issue_h": mean_h,
                "p50_from_issue_h": p50,
                "p90_from_issue_h": p90,
            }
        )

    prof_df = pd.DataFrame(prof_rows).sort_values("p50_from_issue_h", na_position="last")
    prof_df.to_csv(MILESTONE_PROFILE_CSV, index=False)

    print(
        f"[DONE] 训练集转换完成: {total_rows:,} 行, 耗时 {time.time() - t0:.1f}s\n"
        f"  - train_base.parquet      : {TRAIN_BASE_PARQUET.stat().st_size / 1e6:.1f} MB\n"
        f"  - train_milestones.parquet: {TRAIN_MILESTONES_PARQUET.stat().st_size / 1e6:.1f} MB\n"
        f"  - milestone_profile.csv   : {MILESTONE_PROFILE_CSV}"
    )


def _summarize_subset(label: str, df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {
            "cohort": label,
            "n": 0,
            "mean": np.nan,
            "p50": np.nan,
            "p90": np.nan,
            "p97": np.nan,
            "p97_m24": np.nan,
        }
    y = df[TARGET_COL].to_numpy(dtype=np.float64)
    p97 = float(np.quantile(y, 0.97))
    return {
        "cohort": label,
        "n": len(df),
        "mean": float(np.mean(y)),
        "p50": float(np.quantile(y, 0.50)),
        "p90": float(np.quantile(y, 0.90)),
        "p97": p97,
        "p97_m24": p97 - 24.0,
    }


def run_split_diagnostics() -> None:
    print("\n[3/3] 三段式切分、严格 sign_time 截断与分布漂移体检")
    tr = pd.read_parquet(
        TRAIN_BASE_PARQUET,
        columns=[
            PAY_TIME_COL,
            ISSUE_TIME_COL,
            SIGN_TIME_COL,
            LSP_COL,
            "shpp_chnl",
            "lag_hours",
            TARGET_COL,
            "post_issue_hours",
            "split",
        ],
    )
    te = pd.read_parquet(
        TEST_BASE_PARQUET,
        columns=[PAY_TIME_COL, ISSUE_TIME_COL, LSP_COL, "shpp_chnl", "lag_hours"],
    )

    # 基础空值与异常检查
    print("\n--- 0. 核心时间戳与目标空值体检 ---")
    for name, df in [("train", tr), ("test", te)]:
        nat_pay = int(df[PAY_TIME_COL].isna().sum())
        nat_iss = int(df[ISSUE_TIME_COL].isna().sum())
        extra = ""
        if name == "train":
            nat_sig = int(df[SIGN_TIME_COL].isna().sum())
            neg_post = int((df["post_issue_hours"] <= 0).sum())
            extra = f", sign_NaT={nat_sig}, post_issue<=0: {neg_post}"
        print(f"  {name:<5} | N={len(df):>9,} | pay_NaT={nat_pay}, issue_NaT={nat_iss}{extra}")

    # A. 未截断 pay_time 三段分布（作为完整真值基线）
    print("\n--- A. 按 pay_time 三段切分（完整标签基线）---")
    for code, name in SPLIT_MAP.items():
        sub = tr[tr["split"] == code]
        print(
            f"  {name:<8} | N={len(sub):>9,} | "
            f"pay: {sub[PAY_TIME_COL].min()} ~ {sub[PAY_TIME_COL].max()} | "
            f"y_mean={sub[TARGET_COL].mean():.2f}h | "
            f"y_p90={sub[TARGET_COL].quantile(0.90):.2f}h | "
            f"y_p97={sub[TARGET_COL].quantile(0.97):.2f}h | "
            f"post_min={sub['post_issue_hours'].min():.2f}h"
        )
    print(
        f"  {'test':<8} | N={len(te):>9,} | "
        f"pay: {te[PAY_TIME_COL].min()} ~ {te[PAY_TIME_COL].max()} | "
        f"lag_mean={te['lag_hours'].mean():.2f}h"
    )

    # B. 严格 sign_time < 切分时刻 对照体检（量化右删失效应与签收窗校准集质量）
    print("\n--- B. 严格 sign_time < 切分时刻 对照体检（核心防泄漏 + 右删失诊断）---")
    t_calib = pd.Timestamp(CALIB_START)
    t_hold = pd.Timestamp(HOLDOUT_START)
    t_online = pd.Timestamp(ONLINE_CUTOFF)

    diag_rows = [
        # 截点 1: 09-03
        _summarize_subset("T1[raw]  pay<09-03 (无截断)", tr[tr[PAY_TIME_COL] < t_calib]),
        _summarize_subset(
            "T1[strict] pay<09-03 & sign<09-03",
            tr[(tr[PAY_TIME_COL] < t_calib) & (tr[SIGN_TIME_COL] < t_calib)],
        ),
        _summarize_subset(
            "T1[mature] pay<08-20 & sign<09-03",
            tr[(tr[PAY_TIME_COL] < t_calib - pd.Timedelta(days=14)) & (tr[SIGN_TIME_COL] < t_calib)],
        ),
        _summarize_subset(
            "V1[val]  pay in [09-03,09-12) 完整真值",
            tr[(tr[PAY_TIME_COL] >= t_calib) & (tr[PAY_TIME_COL] < t_hold)],
        ),
        # 截点 2: 09-12
        _summarize_subset("T2[raw]  pay<09-12 (无截断)", tr[tr[PAY_TIME_COL] < t_hold]),
        _summarize_subset(
            "T2[strict] pay<09-12 & sign<09-12",
            tr[(tr[PAY_TIME_COL] < t_hold) & (tr[SIGN_TIME_COL] < t_hold)],
        ),
        _summarize_subset(
            "T2[mature] pay<08-29 & sign<09-12",
            tr[(tr[PAY_TIME_COL] < t_hold - pd.Timedelta(days=14)) & (tr[SIGN_TIME_COL] < t_hold)],
        ),
        _summarize_subset(
            "T2[sign_win] sign in [09-03,09-12) 无删失校准窗",
            tr[(tr[SIGN_TIME_COL] >= t_calib) & (tr[SIGN_TIME_COL] < t_hold)],
        ),
        _summarize_subset(
            "V2[hold] pay in [09-12,09-21) 完整真值",
            tr[tr[PAY_TIME_COL] >= t_hold],
        ),
        # 截点 3: 09-21 (线上提交时点对照)
        _summarize_subset(
            "T3[strict] pay<09-21 & sign<09-21",
            tr[tr[SIGN_TIME_COL] < t_online],
        ),
        _summarize_subset(
            "T3[sign_win] sign in [09-12,09-21) 线上校准窗",
            tr[(tr[SIGN_TIME_COL] >= t_hold) & (tr[SIGN_TIME_COL] < t_online)],
        ),
    ]
    diag_df = pd.DataFrame(diag_rows)
    print(diag_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # C. 8 服务商在截点 09-12 严格截断 vs 签收窗 vs 完整 Holdout 对照
    print("\n--- C. 8 服务商分布对照（截点 09-12 严格截断 vs 签收窗 vs Holdout 完整真值）---")
    rows = []
    m_strict_t2 = (tr[PAY_TIME_COL] < t_hold) & (tr[SIGN_TIME_COL] < t_hold)
    m_sign_win = (tr[SIGN_TIME_COL] >= t_calib) & (tr[SIGN_TIME_COL] < t_hold)
    m_hold = tr[PAY_TIME_COL] >= t_hold

    for g in sorted(tr[LSP_COL].dropna().unique().tolist()):
        g_t2 = tr[m_strict_t2 & (tr[LSP_COL] == g)]
        g_sw = tr[m_sign_win & (tr[LSP_COL] == g)]
        g_ho = tr[m_hold & (tr[LSP_COL] == g)]
        g_te = te[te[LSP_COL] == g]
        rows.append(
            {
                "lsp": g,
                "t2_strict_n": len(g_t2),
                "sign_win_n": len(g_sw),
                "hold_n": len(g_ho),
                "test_n": len(g_te),
                "t2_strict_mean": g_t2[TARGET_COL].mean(),
                "sign_win_mean": g_sw[TARGET_COL].mean(),
                "hold_mean": g_ho[TARGET_COL].mean(),
                "sign_win_p97m24": g_sw[TARGET_COL].quantile(0.97) - 24.0,
                "hold_p97m24": g_ho[TARGET_COL].quantile(0.97) - 24.0,
            }
        )
    print(
        pd.DataFrame(rows)
        .sort_values("test_n", ascending=False)
        .to_string(index=False, float_format=lambda x: f"{x:.2f}")
    )

    unseen_chnl = set(te["shpp_chnl"].dropna().unique()) - set(tr["shpp_chnl"].dropna().unique())
    print(f"\n  测试集未见 shpp_chnl 数量: {len(unseen_chnl)} -> {sorted(unseen_chnl)}")

    # D. 43 列里程碑覆盖率与中位耗时 Top 20
    prof = pd.read_csv(MILESTONE_PROFILE_CSV)
    print("\n--- D. 全链路时间戳覆盖率与中位耗时 Top 20（按相对 issue_time 排序）---")
    print(prof.head(20).to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    if not RAW_TRAIN_CSV.exists() or not RAW_TEST_CSV.exists():
        raise FileNotFoundError(
            f"请先在 config.py 中确认原始 CSV 路径：\n  train={RAW_TRAIN_CSV}\n  test={RAW_TEST_CSV}"
        )
    convert_test_csv()
    convert_train_csv()
    run_split_diagnostics()