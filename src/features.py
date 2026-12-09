from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd

from config import (
    ISSUE_TIME_COL,
    LSP_COL,
    PAY_TIME_COL,
    SIGN_TIME_COL,
    TEST_BASE_PARQUET,
    TRAIN_BASE_PARQUET,
    TRAIN_MILESTONES_PARQUET,
)

# 有效类别特征（已剔除常量列 shpp_country_nm / pay_mthd 及无语义匿名列 shpp_post_no）
CAT_COLS = [
    "lgs_company_nm",
    "shpp_chnl",
    "shpp_prvn_nm",
    "stk_cate_tp_nm",
    "combine_flag",
    "combine_type",
    "start_airport_cd",
    "end_airport_cd",
    "mode_category",
    "business_tp",
    "operation_type",
    "route_cat",
    "sale_area",
    "lsp_route",
]

# 上游里程碑静态快照：(列名, 短名, 成熟缓冲小时数)
UPSTREAM_SNAPSHOT_SPECS = [
    ("pack_time", "pack", 36.0),          # 66.1% 覆盖, p90=23.6h
    ("goods_send_time", "gsend", 72.0),   # 100.0% 覆盖, p90=57.8h
    ("takeoff_time", "takeoff", 144.0),   # 53.7% 覆盖, p90=115.8h
]

# 消除数据集起始日(08-01)左截断偏差的预热天数：前14天签收窗缺失慢件，统一置 NaN
SIGN_WARMUP_DAYS = 14


def _to_epoch_sec(dt_series: pd.Series) -> np.ndarray:
    arr = dt_series.to_numpy(dtype="datetime64[s]")
    return (arr - np.datetime64("1970-01-01T00:00:00", "s")) // np.timedelta64(1, "s")


def _day_index(dt_series: pd.Series, base_day: np.datetime64) -> np.ndarray:
    return (dt_series.to_numpy(dtype="datetime64[D]") - base_day).astype(np.int32)


def _rolling_matrix_sum(mat: np.ndarray, window: int) -> np.ndarray:
    """严格因果滚动和：位置 t 输出 [max(0, t-window), t) 之和（不含当天 t）。"""
    k, d = mat.shape
    pref = np.empty((k, d + 1), dtype=np.float64)
    pref[:, 0] = 0.0
    np.cumsum(mat, axis=1, out=pref[:, 1:])
    t_idx = np.arange(d, dtype=np.int32)
    s_idx = np.maximum(0, t_idx - window)
    return pref[:, t_idx] - pref[:, s_idx]


def _build_realtime_inflow_features(
    all_df: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
) -> dict[str, np.ndarray]:
    """
    基于 train_base + test_base 完整到达流构建逐单实时 24h / 72h 流入单量与激增比（100% 零未来泄漏）。
    """
    n = len(all_df)
    iss_sec = _to_epoch_sec(all_df[ISSUE_TIME_COL])
    cut_sec = int(
        (np.datetime64(cutoff_ts, "s") - np.datetime64("1970-01-01T00:00:00", "s"))
        // np.timedelta64(1, "s")
    )
    base_start_sec = cut_sec - 14 * 86400

    feats: dict[str, np.ndarray] = {}

    for col, prefix, min_base_daily in [
        (LSP_COL, "lsp", 50.0),
        ("shpp_chnl", "chnl", 10.0),
        ("start_airport_cd", "sair", 20.0),
    ]:
        keys = all_df[col].fillna("__NA__").astype(str).to_numpy()
        codes, uniques = pd.factorize(keys, sort=False)

        inflow_24h = np.zeros(n, dtype=np.float32)
        inflow_72h = np.zeros(n, dtype=np.float32)
        surge_24h = np.ones(n, dtype=np.float32)
        surge_72h = np.ones(n, dtype=np.float32)

        order = np.lexsort((iss_sec, codes))
        sorted_codes = codes[order]
        sorted_sec = iss_sec[order]

        boundaries = np.flatnonzero(np.diff(sorted_codes)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [n]))

        for s, e in zip(starts, ends):
            g_sec = sorted_sec[s:e]
            g_idx = order[s:e]

            r = np.searchsorted(g_sec, g_sec, side="left")
            l24 = np.searchsorted(g_sec, g_sec - 86400, side="left")
            l72 = np.searchsorted(g_sec, g_sec - 3 * 86400, side="left")

            c24 = (r - l24).astype(np.float64)
            c72_daily = (r - l72).astype(np.float64) / 3.0

            b_l = int(np.searchsorted(g_sec, base_start_sec, side="left"))
            b_r = int(np.searchsorted(g_sec, cut_sec, side="left"))
            base_daily = (b_r - b_l) / 14.0

            inflow_24h[g_idx] = np.log1p(c24).astype(np.float32)
            inflow_72h[g_idx] = np.log1p(c72_daily).astype(np.float32)

            if base_daily >= min_base_daily:
                s24 = np.clip(c24 / base_daily, 0.2, 5.0)
                s72 = np.clip(c72_daily / base_daily, 0.2, 5.0)
                early = g_sec < (g_sec[0] + 86400)
                s24 = np.where(early, 1.0, s24)
                s72 = np.where(g_sec < (g_sec[0] + 3 * 86400), s24, s72)
                surge_24h[g_idx] = s24.astype(np.float32)
                surge_72h[g_idx] = s72.astype(np.float32)

        feats[f"inflow24h_{prefix}"] = inflow_24h
        feats[f"inflow72h_{prefix}"] = inflow_72h
        feats[f"vol_surge24_{prefix}"] = surge_24h
        feats[f"vol_surge72_{prefix}"] = surge_72h

    return feats


def _build_static_upstream_snapshot(
    all_df: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
) -> dict[str, np.ndarray]:
    """
    全局截点静态上游拥堵快照：严格限定 pay_time < cutoff - buffer 且 milestone_ts < cutoff，
    无 9 天预测窗后半段断流与偏态风险。
    """
    ms_cols_needed = [PAY_TIME_COL, ISSUE_TIME_COL, LSP_COL, "shpp_chnl"] + [
        c for c, _, _ in UPSTREAM_SNAPSHOT_SPECS
    ]
    ms = pd.read_parquet(TRAIN_MILESTONES_PARQUET, columns=ms_cols_needed)

    pay_arr = ms[PAY_TIME_COL].to_numpy(dtype="datetime64[s]")
    iss_arr = ms[ISSUE_TIME_COL].to_numpy(dtype="datetime64[s]")
    cut_np = np.datetime64(cutoff_ts, "s")

    lsp_uniques = sorted(all_df[LSP_COL].dropna().unique().tolist())
    lsp_to_id = {g: i for i, g in enumerate(lsp_uniques)}
    all_lsp_codes = all_df[LSP_COL].astype(str).map(lsp_to_id).to_numpy(dtype=np.int32)

    feats: dict[str, np.ndarray] = {}

    for ms_col, tag, buffer_h in UPSTREAM_SNAPSHOT_SPECS:
        dt_s = ms[ms_col]
        mature_pay_cut = cut_np - np.timedelta64(int(buffer_h), "h")
        recent_start = cut_np - np.timedelta64(5, "D")
        hist_start = cut_np - np.timedelta64(19, "D")

        valid = (
            dt_s.notna().to_numpy()
            & (pay_arr < mature_pay_cut)
            & (dt_s.to_numpy(dtype="datetime64[s]") < cut_np)
        )
        if not np.any(valid):
            continue

        dt_v = dt_s.to_numpy(dtype="datetime64[s]")[valid]
        iss_v = iss_arr[valid]
        dur_h = ((dt_v - iss_v) / np.timedelta64(1, "h")).astype(np.float64)
        ok = (dur_h >= 0.0) & (dur_h <= 360.0)

        dt_v = dt_v[ok]
        dur_v = dur_h[ok]
        lsp_v = ms[LSP_COL].astype(str).to_numpy()[valid][ok]
        chnl_v = ms["shpp_chnl"].fillna("__NA__").astype(str).to_numpy()[valid][ok]

        m_rec = (dt_v >= recent_start) & (dt_v < cut_np)
        m_his = (dt_v >= hist_start) & (dt_v < recent_start)

        lsp_rec_m = np.full(len(lsp_uniques), np.nan, dtype=np.float32)
        lsp_rec_p90 = np.full(len(lsp_uniques), np.nan, dtype=np.float32)
        lsp_ratio = np.ones(len(lsp_uniques), dtype=np.float32)

        for g, gid in lsp_to_id.items():
            gm = lsp_v == g
            gr = gm & m_rec
            gh = gm & m_his
            if np.sum(gr) >= 20:
                lsp_rec_m[gid] = float(np.mean(dur_v[gr]))
                lsp_rec_p90[gid] = float(np.quantile(dur_v[gr], 0.90))
            elif np.sum(gm) >= 20:
                lsp_rec_m[gid] = float(np.mean(dur_v[gm]))
                lsp_rec_p90[gid] = float(np.quantile(dur_v[gm], 0.90))

            if np.sum(gr) >= 20 and np.sum(gh) >= 20:
                hm = float(np.mean(dur_v[gh]))
                if hm > 1.0:
                    lsp_ratio[gid] = float(np.clip(lsp_rec_m[gid] / hm, 0.4, 2.5))

        feats[f"snap_{tag}_lsp_mean"] = lsp_rec_m[all_lsp_codes]
        feats[f"snap_{tag}_lsp_p90"] = lsp_rec_p90[all_lsp_codes]
        feats[f"snap_{tag}_lsp_ratio"] = lsp_ratio[all_lsp_codes]

        rec_df = pd.DataFrame({"ch": chnl_v[m_rec], "dur": dur_v[m_rec]})
        ch_agg = rec_df.groupby("ch")["dur"].agg(cnt="count", sum="sum")
        all_ch = all_df["shpp_chnl"].fillna("__NA__").astype(str)
        c_arr = all_ch.map(ch_agg["cnt"]).fillna(0.0).to_numpy(dtype=np.float64)
        s_arr = all_ch.map(ch_agg["sum"]).fillna(0.0).to_numpy(dtype=np.float64)
        prior = np.where(np.isfinite(feats[f"snap_{tag}_lsp_mean"]), feats[f"snap_{tag}_lsp_mean"], 25.0)
        feats[f"snap_{tag}_chnl_mean"] = ((s_arr + 25.0 * prior) / (c_arr + 25.0)).astype(np.float32)

    del ms
    gc.collect()
    return feats


def _build_exact_lsp_sign_and_cohort_stats(
    hist_df: pd.DataFrame,
    all_df: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
    base_day: np.datetime64,
    cutoff_day_idx: int,
    lookup_day: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    严格因果签收窗分位数 + 成熟批次基准：
      - 仅在 d >= SIGN_WARMUP_DAYS (14天) 后输出签收窗分位，彻底避免 8 月上旬左截断倒挂；
      - 同时输出成熟批次 (pay_time < cutoff - 13d) 真实均值/分位作为稳健先验。
    """
    n_days_hist = cutoff_day_idx + 1
    lsp_uniques = sorted(all_df[LSP_COL].dropna().unique().tolist())
    lsp_to_id = {g: i for i, g in enumerate(lsp_uniques)}
    k = len(lsp_uniques)

    res_keys = ["mean7", "p50_7", "p90_7", "p97_7", "mean14", "p50_14", "p90_14", "p97_14"]
    mats = {rk: np.full((k, n_days_hist), np.nan, dtype=np.float32) for rk in res_keys}

    hist_sign_d = _day_index(hist_df[SIGN_TIME_COL], base_day)
    hist_y = hist_df["post_issue_hours"].to_numpy(dtype=np.float32)
    hist_lsp = hist_df[LSP_COL].astype(str).to_numpy()

    mature_cut = cutoff_ts - pd.Timedelta(days=13)
    hist_mature_mask = (hist_df[PAY_TIME_COL] < mature_cut).to_numpy()

    mat_mean = np.full(k, np.nan, dtype=np.float32)
    mat_p90 = np.full(k, np.nan, dtype=np.float32)
    mat_p97 = np.full(k, np.nan, dtype=np.float32)

    for g, gid in lsp_to_id.items():
        mask = hist_lsp == g
        sd = hist_sign_d[mask]
        yv = hist_y[mask]
        order = np.argsort(sd, kind="mergesort")
        sd = sd[order]
        yv = yv[order]

        # 仅在预热期 (d >= 14) 后计算滚动签收窗，消除数据集起点左截断伪低值
        for d in range(SIGN_WARMUP_DAYS, n_days_hist):
            r = int(np.searchsorted(sd, d, side="left"))
            l7 = int(np.searchsorted(sd, d - 7, side="left"))
            l14 = int(np.searchsorted(sd, d - 14, side="left"))

            if r - l7 >= 30:
                s7 = yv[l7:r]
                q7 = np.quantile(s7, [0.50, 0.90, 0.97])
                mats["mean7"][gid, d] = float(np.mean(s7))
                mats["p50_7"][gid, d] = float(q7[0])
                mats["p90_7"][gid, d] = float(q7[1])
                mats["p97_7"][gid, d] = float(q7[2])

            if r - l14 >= 30:
                s14 = yv[l14:r]
                q14 = np.quantile(s14, [0.50, 0.90, 0.97])
                mats["mean14"][gid, d] = float(np.mean(s14))
                mats["p50_14"][gid, d] = float(q14[0])
                mats["p90_14"][gid, d] = float(q14[1])
                mats["p97_14"][gid, d] = float(q14[2])

        gm_mat = mask & hist_mature_mask
        if np.sum(gm_mat) >= 30:
            ym = hist_y[gm_mat]
            mat_mean[gid] = float(np.mean(ym))
            mat_p90[gid] = float(np.quantile(ym, 0.90))
            mat_p97[gid] = float(np.quantile(ym, 0.97))

    for suffix in ("mean", "p50_", "p90_", "p97_"):
        k7, k14 = f"{suffix}7", f"{suffix}14"
        na7 = np.isnan(mats[k7])
        mats[k7][na7] = mats[k14][na7]

    all_lsp_codes = all_df[LSP_COL].astype(str).map(lsp_to_id).to_numpy(dtype=np.int32)
    ld = np.clip(lookup_day, 0, n_days_hist - 1)

    feats: dict[str, np.ndarray] = {}
    for rk in res_keys:
        feats[f"lsp_sign_{rk}"] = mats[rk][all_lsp_codes, ld]

    feats["lsp_mature_mean"] = mat_mean[all_lsp_codes]
    feats["lsp_mature_p90"] = mat_p90[all_lsp_codes]
    feats["lsp_mature_p97"] = mat_p97[all_lsp_codes]
    feats["lsp_sign_vs_mature_diff"] = (
        feats["lsp_mature_mean"] - feats["lsp_sign_mean14"]
    ).astype(np.float32)

    feats["lsp_sign_drift_p50"] = (
        feats["lsp_sign_p50_7"] / np.maximum(feats["lsp_sign_p50_14"], 10.0)
    ).astype(np.float32)
    feats["lsp_sign_drift_p97"] = (
        feats["lsp_sign_p97_7"] / np.maximum(feats["lsp_sign_p97_14"], 10.0)
    ).astype(np.float32)
    feats["lsp_sign_tail_gap7"] = (
        feats["lsp_sign_p97_7"] - 24.0 - feats["lsp_sign_p90_7"]
    ).astype(np.float32)

    return feats


def _build_eb_sign_group_stats(
    hist_df: pd.DataFrame,
    all_df: pd.DataFrame,
    key_series_hist: pd.Series,
    key_series_all: pd.Series,
    prefix: str,
    prior_all: np.ndarray,
    base_day: np.datetime64,
    cutoff_day_idx: int,
    lookup_day: np.ndarray,
    smooth_m: float = 30.0,
) -> dict[str, np.ndarray]:
    """中高基数组合键的严格因果签收滚动统计（带 14 天左截断预热保护与 EB 平滑）。"""
    n_days_hist = cutoff_day_idx + 1
    uniques = pd.Index(key_series_hist.fillna("__NA__").astype(str).unique())
    k = len(uniques)

    hist_codes = uniques.get_indexer(key_series_hist.fillna("__NA__").astype(str))
    all_codes = uniques.get_indexer(key_series_all.fillna("__NA__").astype(str))

    hist_sign_d = _day_index(hist_df[SIGN_TIME_COL], base_day)
    hist_y_clip = np.clip(hist_df["post_issue_hours"].to_numpy(dtype=np.float64), 10.0, 900.0)

    valid = (hist_codes >= 0) & (hist_sign_d >= 0) & (hist_sign_d < n_days_hist)
    hc = hist_codes[valid]
    hd = hist_sign_d[valid]
    hy = hist_y_clip[valid]

    cnt_mat = np.zeros((k, n_days_hist), dtype=np.float64)
    sum_mat = np.zeros((k, n_days_hist), dtype=np.float64)
    sq_mat = np.zeros((k, n_days_hist), dtype=np.float64)

    np.add.at(cnt_mat, (hc, hd), 1.0)
    np.add.at(sum_mat, (hc, hd), hy)
    np.add.at(sq_mat, (hc, hd), hy * hy)

    cnt7 = _rolling_matrix_sum(cnt_mat, 7)
    sum7 = _rolling_matrix_sum(sum_mat, 7)
    cnt14 = _rolling_matrix_sum(cnt_mat, 14)
    sum14 = _rolling_matrix_sum(sum_mat, 14)
    sq14 = _rolling_matrix_sum(sq_mat, 14)

    ld = np.clip(lookup_day, 0, n_days_hist - 1)
    seen = all_codes >= 0
    safe_c = np.where(seen, all_codes, 0)

    c7 = np.where(seen, cnt7[safe_c, ld], 0.0)
    s7 = np.where(seen, sum7[safe_c, ld], 0.0)
    c14 = np.where(seen, cnt14[safe_c, ld], 0.0)
    s14 = np.where(seen, sum14[safe_c, ld], 0.0)
    q14 = np.where(seen, sq14[safe_c, ld], 0.0)

    prior = np.where(np.isfinite(prior_all), prior_all, 165.0).astype(np.float64)
    mean7 = (s7 + smooth_m * prior) / (c7 + smooth_m)
    mean14 = (s14 + smooth_m * prior) / (c14 + smooth_m)

    raw_mean14 = s14 / np.maximum(c14, 1.0)
    raw_var14 = np.maximum(q14 / np.maximum(c14, 1.0) - raw_mean14 * raw_mean14, 0.0)
    std14 = np.where(c14 >= 20.0, np.sqrt(raw_var14), np.nan)
    drift = mean7 / np.maximum(mean14, 10.0)
    log_c14 = np.log1p(c14)

    # 左截断预热保护：前 14 天不输出失真签收统计
    pre_warm = ld < SIGN_WARMUP_DAYS
    mean7 = np.where(pre_warm, np.nan, mean7)
    mean14 = np.where(pre_warm, np.nan, mean14)
    drift = np.where(pre_warm, np.nan, drift)
    std14 = np.where(pre_warm, np.nan, std14)
    log_c14 = np.where(pre_warm, np.nan, log_c14)

    return {
        f"{prefix}_sign_mean7": mean7.astype(np.float32),
        f"{prefix}_sign_mean14": mean14.astype(np.float32),
        f"{prefix}_sign_drift": drift.astype(np.float32),
        f"{prefix}_sign_std14": std14.astype(np.float32),
        f"{prefix}_sign_cnt14": log_c14.astype(np.float32),
    }


def _build_static_mature_group_stats(
    hist_df: pd.DataFrame,
    all_df: pd.DataFrame,
    key_series_hist: pd.Series,
    key_series_all: pd.Series,
    prefix: str,
    prior_all: np.ndarray,
    cutoff_ts: pd.Timestamp,
    smooth_m: float = 30.0,
) -> dict[str, np.ndarray]:
    """
    基于截点前成熟批次 (pay_time < cutoff - 13d & sign_time < cutoff) 计算稳健静态分组统计，
    为 8 月上旬及未见渠道提供无左右截断偏差的稳定基线。
    """
    m_mat = (hist_df[PAY_TIME_COL] < cutoff_ts - pd.Timedelta(days=13)).to_numpy()
    sub_k = key_series_hist.fillna("__NA__").astype(str).to_numpy()[m_mat]
    sub_y = np.clip(hist_df["post_issue_hours"].to_numpy(dtype=np.float64)[m_mat], 10.0, 900.0)

    grp = pd.DataFrame({"k": sub_k, "y": sub_y}).groupby("k")["y"].agg(
        cnt="count", sum="sum", std="std"
    )
    ak = key_series_all.fillna("__NA__").astype(str)
    c = ak.map(grp["cnt"]).fillna(0.0).to_numpy(dtype=np.float64)
    s = ak.map(grp["sum"]).fillna(0.0).to_numpy(dtype=np.float64)
    sd = ak.map(grp["std"]).to_numpy(dtype=np.float64)

    prior = np.where(np.isfinite(prior_all), prior_all, 165.0).astype(np.float64)
    eb_mean = (s + smooth_m * prior) / (c + smooth_m)
    return {
        f"{prefix}_mat_mean": eb_mean.astype(np.float32),
        f"{prefix}_mat_std": np.where(c >= 20.0, sd, np.nan).astype(np.float32),
    }


def build_feature_dataset(
    cutoff_ts_str: str,
    include_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """严格以 cutoff_ts_str 为因果截点构建零泄漏、抗左右截断的特征矩阵。"""
    t0 = time.time()
    cutoff_ts = pd.Timestamp(cutoff_ts_str)
    print(f"\n[Features] 开始构建严格防泄漏特征矩阵 (cutoff={cutoff_ts}, include_test={include_test})")

    tr = pd.read_parquet(TRAIN_BASE_PARQUET)
    tr["is_test"] = np.int8(0)

    if include_test:
        te = pd.read_parquet(TEST_BASE_PARQUET)
        te["is_test"] = np.int8(1)
        all_df = pd.concat([tr, te], ignore_index=True)
        del tr, te
    else:
        all_df = tr
    gc.collect()

    base_day = all_df[ISSUE_TIME_COL].to_numpy(dtype="datetime64[D]").min()
    issue_day_arr = _day_index(all_df[ISSUE_TIME_COL], base_day)
    cutoff_day_idx = int((np.datetime64(cutoff_ts.date(), "D") - base_day).astype(np.int32))
    lookup_day = np.minimum(issue_day_arr, cutoff_day_idx)

    hist_mask = (all_df["is_test"] == 0) & (all_df[SIGN_TIME_COL] < cutoff_ts)
    hist_df = all_df.loc[hist_mask].reset_index(drop=True)
    print(f"  - 总样本={len(all_df):,}, 严格合规历史池(sign<{cutoff_ts})={len(hist_df):,}")

    X_dict: dict[str, np.ndarray | pd.Series] = {}

    # ==================== 1. 基础物理量、路径结构与时点特征 ====================
    weight = all_df["weight"].to_numpy(dtype=np.float32)
    goods = all_df["pkg_goods_cnt"].to_numpy(dtype=np.float32)
    lag = all_df["lag_hours"].to_numpy(dtype=np.float32)

    X_dict["weight"] = weight
    X_dict["log1p_weight"] = np.log1p(np.maximum(weight, 0.0)).astype(np.float32)
    X_dict["pkg_goods_cnt"] = goods
    X_dict["weight_per_good"] = (weight / np.maximum(goods, 1.0)).astype(np.float32)
    X_dict["lag_hours"] = lag
    X_dict["log1p_lag"] = np.log1p(np.maximum(lag, 0.0)).astype(np.float32)

    X_dict["has_air_route"] = all_df["start_airport_cd"].notna().astype(np.int8).to_numpy()
    X_dict["is_send_missing"] = all_df["send_country_nm"].isna().astype(np.int8).to_numpy()

    iss_dt = all_df[ISSUE_TIME_COL]
    pay_dt = all_df[PAY_TIME_COL]
    iss_dow = iss_dt.dt.dayofweek.to_numpy(dtype=np.int8)
    X_dict["issue_dow"] = iss_dow
    X_dict["issue_hour"] = iss_dt.dt.hour.to_numpy(dtype=np.int8)
    X_dict["is_weekend_issue"] = (iss_dow >= 5).astype(np.int8)
    X_dict["pay_dow"] = pay_dt.dt.dayofweek.to_numpy(dtype=np.int8)
    X_dict["pay_hour"] = pay_dt.dt.hour.to_numpy(dtype=np.int8)

    all_lsp_route = (
        all_df[LSP_COL].fillna("__NA__").astype(str)
        + "|" + all_df["route_cat"].fillna("__NA__").astype(str)
        + "|" + all_df["mode_category"].fillna("__NA__").astype(str)
    )
    all_df["lsp_route"] = all_lsp_route
    hist_df["lsp_route"] = all_lsp_route.loc[hist_mask].reset_index(drop=True)

    all_lsp_prvn = (
        all_df[LSP_COL].fillna("__NA__").astype(str)
        + "|" + all_df["shpp_prvn_nm"].fillna("__NA__").astype(str)
    )
    hist_lsp_prvn = all_lsp_prvn.loc[hist_mask].reset_index(drop=True)

    all_lane = (
        all_df[LSP_COL].fillna("__NA__").astype(str)
        + "|" + all_df["start_airport_cd"].fillna("__NA__").astype(str)
        + "|" + all_df["end_airport_cd"].fillna("__NA__").astype(str)
    )
    hist_lane = all_lane.loc[hist_mask].reset_index(drop=True)

    all_lsp_city = (
        all_df[LSP_COL].fillna("__NA__").astype(str)
        + "|" + all_df["shpp_city_nm"].fillna("__NA__").astype(str)
    )
    hist_lsp_city = all_lsp_city.loc[hist_mask].reset_index(drop=True)

    for col, fname in [
        ("shpp_city_nm", "city_hist_freq"),
        ("shpp_prvn_nm", "prvn_hist_freq"),
        ("shpp_chnl", "chnl_hist_freq"),
    ]:
        vc = hist_df[col].fillna("__NA__").astype(str).value_counts()
        mapped = all_df[col].fillna("__NA__").astype(str).map(vc).fillna(0.0).to_numpy(dtype=np.float32)
        X_dict[fname] = np.log1p(mapped).astype(np.float32)

    # ==================== 2. 逐单实时 24h / 72h 流入单量激增比 ====================
    t1 = time.time()
    X_dict.update(_build_realtime_inflow_features(all_df, cutoff_ts))
    print(f"  - [OK] 实时 24h/72h 流入单量激增特征 ({time.time() - t1:.1f}s)")

    # ==================== 3. 因果签收窗（带14天预热保护）+ 成熟批次层级统计 ====================
    t2 = time.time()
    lsp_q_feats = _build_exact_lsp_sign_and_cohort_stats(
        hist_df, all_df, cutoff_ts, base_day, cutoff_day_idx, lookup_day
    )
    X_dict.update(lsp_q_feats)
    lsp_sign_prior = lsp_q_feats["lsp_sign_mean14"]
    lsp_mat_prior = lsp_q_feats["lsp_mature_mean"]

    # 滚动签收窗统计（捕捉近期漂移）
    route_stats = _build_eb_sign_group_stats(
        hist_df, all_df, hist_df["lsp_route"], all_df["lsp_route"],
        "route", lsp_sign_prior, base_day, cutoff_day_idx, lookup_day, smooth_m=30.0
    )
    X_dict.update(route_stats)
    route_prior = route_stats["route_sign_mean14"]

    X_dict.update(
        _build_eb_sign_group_stats(
            hist_df, all_df, hist_df["shpp_chnl"], all_df["shpp_chnl"],
            "chnl", route_prior, base_day, cutoff_day_idx, lookup_day, smooth_m=40.0
        )
    )
    X_dict.update(
        _build_eb_sign_group_stats(
            hist_df, all_df, hist_lane, all_lane,
            "lane", route_prior, base_day, cutoff_day_idx, lookup_day, smooth_m=30.0
        )
    )
    prvn_stats = _build_eb_sign_group_stats(
        hist_df, all_df, hist_lsp_prvn, all_lsp_prvn,
        "prvn", lsp_sign_prior, base_day, cutoff_day_idx, lookup_day, smooth_m=30.0
    )
    X_dict.update(prvn_stats)

    X_dict.update(
        _build_eb_sign_group_stats(
            hist_df, all_df, hist_lsp_city, all_lsp_city,
            "city", prvn_stats["prvn_sign_mean14"], base_day, cutoff_day_idx, lookup_day, smooth_m=50.0
        )
    )

    # 成熟批次静态层级统计（为全期提供无左右截断偏差的高精度横截面基线）
    route_mat = _build_static_mature_group_stats(
        hist_df, all_df, hist_df["lsp_route"], all_df["lsp_route"],
        "route", lsp_mat_prior, cutoff_ts, smooth_m=30.0
    )
    X_dict.update(route_mat)
    X_dict.update(
        _build_static_mature_group_stats(
            hist_df, all_df, hist_df["shpp_chnl"], all_df["shpp_chnl"],
            "chnl", route_mat["route_mat_mean"], cutoff_ts, smooth_m=40.0
        )
    )
    X_dict.update(
        _build_static_mature_group_stats(
            hist_df, all_df, hist_lane, all_lane,
            "lane", route_mat["route_mat_mean"], cutoff_ts, smooth_m=30.0
        )
    )
    prvn_mat = _build_static_mature_group_stats(
        hist_df, all_df, hist_lsp_prvn, all_lsp_prvn,
        "prvn", lsp_mat_prior, cutoff_ts, smooth_m=30.0
    )
    X_dict.update(prvn_mat)
    X_dict.update(
        _build_static_mature_group_stats(
            hist_df, all_df, hist_lsp_city, all_lsp_city,
            "city", prvn_mat["prvn_mat_mean"], cutoff_ts, smooth_m=50.0
        )
    )
    print(f"  - [OK] 签收端与成熟批次因果统计 ({time.time() - t2:.1f}s)")

    # ==================== 4. 全局截点静态上游拥堵快照 ====================
    t3 = time.time()
    X_dict.update(_build_static_upstream_snapshot(all_df, cutoff_ts))
    print(f"  - [OK] 截点静态上游里程碑拥堵快照 ({time.time() - t3:.1f}s)")

    # ==================== 5. 放量拥堵交互特征 ====================
    s24_lsp = X_dict["vol_surge24_lsp"]
    excess_surge = np.maximum(s24_lsp - 1.0, 0.0).astype(np.float32)
    X_dict["lsp_surge_excess24"] = excess_surge
    X_dict["lsp_surge_x_mat"] = (excess_surge * X_dict["lsp_mature_mean"]).astype(np.float32)

    # ==================== 6. 类别列统一编码 ====================
    for col in CAT_COLS:
        s = all_df[col].fillna("__NA__").astype(str)
        X_dict[col] = pd.Categorical(s)

    X_df = pd.DataFrame(X_dict)
    feature_cols = list(X_df.columns)

    meta_cols = [
        "pkg_no",
        LSP_COL,
        PAY_TIME_COL,
        ISSUE_TIME_COL,
        "lag_hours",
        "is_test",
    ]
    for extra in (SIGN_TIME_COL, "y_total_hours", "post_issue_hours", "split"):
        if extra in all_df.columns:
            meta_cols.append(extra)
    meta_df = all_df[meta_cols].copy()
    meta_df["vol_surge24_lsp"] = X_dict["vol_surge24_lsp"]

    del all_df, hist_df, X_dict
    gc.collect()

    mem_mb = X_df.memory_usage(deep=True).sum() / 1e6
    print(
        f"[Features DONE] shape={X_df.shape}, 特征数={len(feature_cols)} (类别={len(CAT_COLS)}), "
        f"内存={mem_mb:.1f} MB, 总耗时={time.time() - t0:.1f}s"
    )
    return meta_df, X_df, feature_cols, CAT_COLS