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

# 因果滚动上游里程碑配置：(列名, 短名, 成熟缓冲天数, 近期积压探测天数, 是否仅限空运分母)
UPSTREAM_ROLLING_SPECS = [
    ("pack_time", "pack", 2, None, False),          # 66.1% 覆盖, p90=23.6h
    ("goods_send_time", "gsend", 3, 2, False),      # 100.0% 覆盖, p90=57.8h -> 48h 发货完结率
    ("takeoff_time", "takeoff", 6, 4, True),        # 53.7% 覆盖, p90=115.8h -> 96h 空运起飞完结率
]

SIGN_WARMUP_DAYS = 14
UPSTREAM_WARMUP_DAYS = 12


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


def _build_causal_inflow_features(all_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    严格因果且训练/预测尺度完全对齐的实时流入单量与激增比：
      - vol_surge24: [t-1d, t) 对比自身前 14 天因果基线 [t-15d, t-1d)
      - vol_surge72: [t-3d, t) 日均对比无重叠前 14 天因果基线 [t-17d, t-3d)
      - 对起始预热不足 4 天或基线极低的新通道默认回退 1.0，零未来信息、尺度跨月一致。
    """
    n = len(all_df)
    iss_sec = _to_epoch_sec(all_df[ISSUE_TIME_COL])
    global_start_sec = int(iss_sec.min())

    feats: dict[str, np.ndarray] = {}

    for col, prefix, min_base_daily in [
        (LSP_COL, "lsp", 50.0),
        ("shpp_chnl", "chnl", 10.0),
        ("start_airport_cd", "sair", 20.0),
    ]:
        keys = all_df[col].fillna("__NA__").astype(str).to_numpy()
        codes, _ = pd.factorize(keys, sort=False)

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
            g_start = max(global_start_sec, int(g_sec[0]))

            r = np.searchsorted(g_sec, g_sec, side="left")
            l1d = np.searchsorted(g_sec, g_sec - 86400, side="left")
            l3d = np.searchsorted(g_sec, g_sec - 3 * 86400, side="left")
            l15d = np.searchsorted(g_sec, g_sec - 15 * 86400, side="left")
            l17d = np.searchsorted(g_sec, g_sec - 17 * 86400, side="left")

            c24 = (r - l1d).astype(np.float64)
            c72_daily = (r - l3d).astype(np.float64) / 3.0

            # 逐单严格因果基线 [t-15d, t-1d) 与 [t-17d, t-3d)
            avail_14_a = np.clip((g_sec - 86400 - g_start) / 86400.0, 1.0, 14.0)
            base_daily_a = (l1d - l15d).astype(np.float64) / avail_14_a

            avail_14_b = np.clip((g_sec - 3 * 86400 - g_start) / 86400.0, 1.0, 14.0)
            base_daily_b = (l3d - l17d).astype(np.float64) / avail_14_b

            inflow_24h[g_idx] = np.log1p(c24).astype(np.float32)
            inflow_72h[g_idx] = np.log1p(c72_daily).astype(np.float32)

            warm_a = (g_sec >= g_start + 4 * 86400) & (base_daily_a >= min_base_daily)
            warm_b = (g_sec >= g_start + 6 * 86400) & (base_daily_b >= min_base_daily)

            s24 = np.where(warm_a, np.clip(c24 / np.maximum(base_daily_a, 1.0), 0.2, 5.0), 1.0)
            s72 = np.where(warm_b, np.clip(c72_daily / np.maximum(base_daily_b, 1.0), 0.2, 5.0), s24)

            surge_24h[g_idx] = s24.astype(np.float32)
            surge_72h[g_idx] = s72.astype(np.float32)

        feats[f"inflow24h_{prefix}"] = inflow_24h
        feats[f"inflow72h_{prefix}"] = inflow_72h
        feats[f"vol_surge24_{prefix}"] = surge_24h
        feats[f"vol_surge72_{prefix}"] = surge_72h

    return feats


def _build_causal_rolling_upstream_features(
    all_df: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
    base_day: np.datetime64,
    cutoff_day_idx: int,
    lookup_day: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    按日因果滚动上游里程碑拥堵雷达（训练期动态变化 + 预测窗夹紧在 cutoff_day_idx，绝不断流）：
      1) 成熟批次耗时：对日 d 聚合 pay_day in [d-buffer-5, d-buffer) 且 milestone_day < d 的均值/P90/漂移比；
      2) 近期积压完结率（零右删失）：对日 d 统计刚下单 [d-probe-2, d-probe) 的订单截至 d 是否已完成发货/起飞；
      3) 统一 UPSTREAM_WARMUP_DAYS = 12 预热保护，8 月上旬置 NaN 防止左边界样本不足失真。
    """
    n_days_hist = cutoff_day_idx + 1
    ms_cols_needed = [PAY_TIME_COL, ISSUE_TIME_COL, LSP_COL, "shpp_chnl", "start_airport_cd"] + [
        c for c, _, _, _, _ in UPSTREAM_ROLLING_SPECS
    ]
    ms = pd.read_parquet(TRAIN_MILESTONES_PARQUET, columns=ms_cols_needed)

    # 仅保留严格早于截点下单的记录并按 pay_day 排序，方便 O(log N) 切片
    pay_dt_s = ms[PAY_TIME_COL].to_numpy(dtype="datetime64[s]")
    cut_np = np.datetime64(cutoff_ts, "s")
    keep = pay_dt_s < cut_np
    ms = ms.loc[keep].reset_index(drop=True)

    pay_day = _day_index(ms[PAY_TIME_COL], base_day)
    order = np.argsort(pay_day, kind="mergesort")
    pay_day = pay_day[order]
    iss_s = ms[ISSUE_TIME_COL].to_numpy(dtype="datetime64[s]")[order]
    has_air = ms["start_airport_cd"].notna().to_numpy()[order]

    lsp_uniques = pd.Index(sorted(all_df[LSP_COL].dropna().unique().tolist()))
    k_lsp = len(lsp_uniques)
    h_lsp_c = lsp_uniques.get_indexer(ms[LSP_COL].astype(str).to_numpy()[order])
    a_lsp_c = lsp_uniques.get_indexer(all_df[LSP_COL].astype(str))

    ch_uniques = pd.Index(ms["shpp_chnl"].fillna("__NA__").astype(str).unique())
    k_ch = len(ch_uniques)
    h_ch_c = ch_uniques.get_indexer(ms["shpp_chnl"].fillna("__NA__").astype(str).to_numpy()[order])
    a_ch_c = ch_uniques.get_indexer(all_df["shpp_chnl"].fillna("__NA__").astype(str))
    seen_ch = a_ch_c >= 0
    safe_ch = np.where(seen_ch, a_ch_c, 0)

    ld = np.clip(lookup_day, 0, n_days_hist - 1)
    feats: dict[str, np.ndarray] = {}

    for ms_col, tag, buffer_d, probe_d, air_only in UPSTREAM_ROLLING_SPECS:
        dt_arr = ms[ms_col].to_numpy(dtype="datetime64[s]")[order]
        valid_dt = (~np.isnat(dt_arr)) & (dt_arr < cut_np)

        ms_day = np.full(len(dt_arr), 999_999, dtype=np.int32)
        ms_day[valid_dt] = (dt_arr[valid_dt].astype("datetime64[D]") - base_day).astype(np.int32)

        dur_h = np.full(len(dt_arr), np.nan, dtype=np.float64)
        dur_h[valid_dt] = (dt_arr[valid_dt] - iss_s[valid_dt]) / np.timedelta64(1, "h")
        dur_ok = valid_dt & (dur_h >= 0.0) & (dur_h <= 360.0)

        lsp_m_rec = np.full((k_lsp, n_days_hist), np.nan, dtype=np.float32)
        lsp_p90_rec = np.full((k_lsp, n_days_hist), np.nan, dtype=np.float32)
        lsp_ratio = np.full((k_lsp, n_days_hist), np.nan, dtype=np.float32)
        ch_m_rec = np.full((k_ch, n_days_hist), np.nan, dtype=np.float32)
        lsp_comp_rate = np.full((k_lsp, n_days_hist), np.nan, dtype=np.float32) if probe_d else None

        start_d = max(UPSTREAM_WARMUP_DAYS, buffer_d + 6)
        for d in range(start_d, n_days_hist):
            # --- A. 近期 5 天成熟批次 [d - buffer - 5, d - buffer) ---
            p_lo = int(np.searchsorted(pay_day, d - buffer_d - 5, side="left"))
            p_hi = int(np.searchsorted(pay_day, d - buffer_d, side="left"))
            if p_hi > p_lo:
                sl_obs = (ms_day[p_lo:p_hi] < d) & dur_ok[p_lo:p_hi]
                if np.any(sl_obs):
                    sl_lsp = h_lsp_c[p_lo:p_hi][sl_obs]
                    sl_ch = h_ch_c[p_lo:p_hi][sl_obs]
                    sl_dur = dur_h[p_lo:p_hi][sl_obs]

                    # LSP 级均值与精确 P90
                    for gid in range(k_lsp):
                        gm = sl_lsp == gid
                        if np.sum(gm) >= 20:
                            gv = sl_dur[gm]
                            lsp_m_rec[gid, d] = float(np.mean(gv))
                            lsp_p90_rec[gid, d] = float(np.quantile(gv, 0.90))

                    # 渠道级快速向量化均值（含平滑计数）
                    ch_cnt = np.bincount(sl_ch, minlength=k_ch).astype(np.float64)
                    ch_sum = np.bincount(sl_ch, weights=sl_dur, minlength=k_ch)
                    # 先存原始均值，稍后统一用对应行 LSP 均值做 EB 平滑
                    ch_m_rec[:, d] = np.where(ch_cnt >= 15.0, ch_sum / np.maximum(ch_cnt, 1.0), np.nan).astype(np.float32)

            # --- B. 历史 14 天成熟对照窗 [d - buffer - 19, d - buffer - 5) 计算拥堵加速比 ---
            h_lo = int(np.searchsorted(pay_day, d - buffer_d - 19, side="left"))
            h_hi = p_lo
            if h_hi > h_lo:
                hl_obs = (ms_day[h_lo:h_hi] < d) & dur_ok[h_lo:h_hi]
                if np.any(hl_obs):
                    hl_lsp = h_lsp_c[h_lo:h_hi][hl_obs]
                    hl_dur = dur_h[h_lo:h_hi][hl_obs]
                    hc = np.bincount(hl_lsp, minlength=k_lsp).astype(np.float64)
                    hs = np.bincount(hl_lsp, weights=hl_dur, minlength=k_lsp)
                    hm = np.where(hc >= 30.0, hs / np.maximum(hc, 1.0), np.nan)
                    r_val = np.where(
                        np.isfinite(lsp_m_rec[:, d]) & np.isfinite(hm) & (hm > 1.0),
                        np.clip(lsp_m_rec[:, d] / hm, 0.4, 2.5),
                        np.nan,
                    )
                    lsp_ratio[:, d] = r_val.astype(np.float32)

            # --- C. 零右删失积压探测：近期 [d - probe - 2, d - probe) 批次截至 d 的完结率 ---
            if probe_d is not None and lsp_comp_rate is not None:
                c_lo = int(np.searchsorted(pay_day, d - probe_d - 2, side="left"))
                c_hi = int(np.searchsorted(pay_day, d - probe_d, side="left"))
                if c_hi > c_lo:
                    elig = has_air[c_lo:c_hi] if air_only else np.ones(c_hi - c_lo, dtype=bool)
                    if np.any(elig):
                        cl_lsp = h_lsp_c[c_lo:c_hi][elig]
                        cl_done = (ms_day[c_lo:c_hi][elig] < d).astype(np.float64)
                        tot_c = np.bincount(cl_lsp, minlength=k_lsp).astype(np.float64)
                        done_c = np.bincount(cl_lsp, weights=cl_done, minlength=k_lsp)
                        lsp_comp_rate[:, d] = np.where(
                            tot_c >= 30.0, done_c / np.maximum(tot_c, 1.0), np.nan
                        ).astype(np.float32)

        lsp_m_vec = lsp_m_rec[a_lsp_c, ld]
        feats[f"ms_{tag}_lsp_m5"] = lsp_m_vec
        feats[f"ms_{tag}_lsp_p90_5"] = lsp_p90_rec[a_lsp_c, ld]
        feats[f"ms_{tag}_lsp_ratio"] = lsp_ratio[a_lsp_c, ld]

        ch_raw = np.where(seen_ch, ch_m_rec[safe_ch, ld], np.nan)
        feats[f"ms_{tag}_chnl_m5"] = np.where(np.isfinite(ch_raw), ch_raw, lsp_m_vec).astype(np.float32)

        if lsp_comp_rate is not None:
            feats[f"ms_{tag}_lsp_comprate"] = lsp_comp_rate[a_lsp_c, ld]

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
    """严格因果签收窗精确分位数（带 14 天预热保护）+ 成熟批次稳健基线。"""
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
    """中高基数组合键的严格因果签收滚动统计（带 14 天预热保护与 EB 平滑）。"""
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
    with_quantiles: bool = False,
) -> dict[str, np.ndarray]:
    """基于成熟批次 (pay < cutoff - 13d & sign < cutoff) 构建高精度横截面统计（可选分位数）。"""
    m_mat = (hist_df[PAY_TIME_COL] < cutoff_ts - pd.Timedelta(days=13)).to_numpy()
    sub_k = key_series_hist.fillna("__NA__").astype(str).to_numpy()[m_mat]
    sub_y = np.clip(hist_df["post_issue_hours"].to_numpy(dtype=np.float64)[m_mat], 10.0, 900.0)

    df_sub = pd.DataFrame({"k": sub_k, "y": sub_y})
    grp = df_sub.groupby("k")["y"].agg(cnt="count", sum="sum", std="std")
    ak = key_series_all.fillna("__NA__").astype(str)
    c = ak.map(grp["cnt"]).fillna(0.0).to_numpy(dtype=np.float64)
    s = ak.map(grp["sum"]).fillna(0.0).to_numpy(dtype=np.float64)
    sd = ak.map(grp["std"]).to_numpy(dtype=np.float64)

    prior = np.where(np.isfinite(prior_all), prior_all, 165.0).astype(np.float64)
    eb_mean = (s + smooth_m * prior) / (c + smooth_m)
    out = {
        f"{prefix}_mat_mean": eb_mean.astype(np.float32),
        f"{prefix}_mat_std": np.where(c >= 20.0, sd, np.nan).astype(np.float32),
    }

    if with_quantiles:
        # 对重要通道/航线显式提取成熟 P90/P97，帮模型精准捕捉如 LSP_0004 长尾渠道
        q90 = df_sub.groupby("k")["y"].quantile(0.90)
        q97 = df_sub.groupby("k")["y"].quantile(0.97)
        raw_q90 = ak.map(q90).to_numpy(dtype=np.float64)
        raw_q97 = ak.map(q97).to_numpy(dtype=np.float64)
        out[f"{prefix}_mat_p90"] = np.where(c >= 30.0, raw_q90, np.nan).astype(np.float32)
        out[f"{prefix}_mat_p97"] = np.where(c >= 50.0, raw_q97, np.nan).astype(np.float32)

    return out


def build_feature_dataset_v2(
    cutoff_ts_str: str,
    include_test: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """v2 严格防泄漏、全因果对齐特征工程。"""
    t0 = time.time()
    cutoff_ts = pd.Timestamp(cutoff_ts_str)
    print(f"\n[Features v2] 构建全因果特征矩阵 (cutoff={cutoff_ts}, include_test={include_test})")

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
    print(f"  - 总样本={len(all_df):,}, 合规历史池(sign<{cutoff_ts})={len(hist_df):,}")

    X_dict: dict[str, np.ndarray | pd.Series] = {}

    # ==================== 1. 基础物理量、路径结构与周期编码 ====================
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
    iss_hour = iss_dt.dt.hour.to_numpy(dtype=np.int8)
    X_dict["issue_dow"] = iss_dow
    X_dict["issue_hour"] = iss_hour
    X_dict["issue_hour_sin"] = np.sin(2.0 * np.pi * iss_hour / 24.0).astype(np.float32)
    X_dict["issue_hour_cos"] = np.cos(2.0 * np.pi * iss_hour / 24.0).astype(np.float32)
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

    all_chnl_prvn = (
        all_df["shpp_chnl"].fillna("__NA__").astype(str)
        + "|" + all_df["shpp_prvn_nm"].fillna("__NA__").astype(str)
    )
    hist_chnl_prvn = all_chnl_prvn.loc[hist_mask].reset_index(drop=True)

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

    # ==================== 2. 逐单因果对齐 24h / 72h 流入激增特征 ====================
    t1 = time.time()
    X_dict.update(_build_causal_inflow_features(all_df))
    print(f"  - [OK] 因果滚动基准 24h/72h 流入激增特征 ({time.time() - t1:.1f}s)")

    # ==================== 3. 签收端滚动分位 + 成熟批次（含渠道/航线 P90/P97）====================
    t2 = time.time()
    lsp_q_feats = _build_exact_lsp_sign_and_cohort_stats(
        hist_df, all_df, cutoff_ts, base_day, cutoff_day_idx, lookup_day
    )
    X_dict.update(lsp_q_feats)
    lsp_sign_prior = lsp_q_feats["lsp_sign_mean14"]
    lsp_mat_prior = lsp_q_feats["lsp_mature_mean"]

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

    # 成熟批次横截面统计（核心增益：为 chnl / lane / chnl+prvn 补充成熟 P90/P97，攻克长尾组）
    route_mat = _build_static_mature_group_stats(
        hist_df, all_df, hist_df["lsp_route"], all_df["lsp_route"],
        "route", lsp_mat_prior, cutoff_ts, smooth_m=30.0, with_quantiles=True
    )
    X_dict.update(route_mat)

    chnl_mat = _build_static_mature_group_stats(
        hist_df, all_df, hist_df["shpp_chnl"], all_df["shpp_chnl"],
        "chnl", route_mat["route_mat_mean"], cutoff_ts, smooth_m=40.0, with_quantiles=True
    )
    X_dict.update(chnl_mat)

    X_dict.update(
        _build_static_mature_group_stats(
            hist_df, all_df, hist_lane, all_lane,
            "lane", route_mat["route_mat_mean"], cutoff_ts, smooth_m=30.0, with_quantiles=True
        )
    )
    prvn_mat = _build_static_mature_group_stats(
        hist_df, all_df, hist_lsp_prvn, all_lsp_prvn,
        "prvn", lsp_mat_prior, cutoff_ts, smooth_m=30.0, with_quantiles=True
    )
    X_dict.update(prvn_mat)

    X_dict.update(
        _build_static_mature_group_stats(
            hist_df, all_df, hist_chnl_prvn, all_chnl_prvn,
            "chprvn", chnl_mat["chnl_mat_mean"], cutoff_ts, smooth_m=30.0, with_quantiles=False
        )
    )
    X_dict.update(
        _build_static_mature_group_stats(
            hist_df, all_df, hist_lsp_city, all_lsp_city,
            "city", prvn_mat["prvn_mat_mean"], cutoff_ts, smooth_m=50.0, with_quantiles=False
        )
    )
    print(f"  - [OK] 签收端与成熟批次高阶分位统计 ({time.time() - t2:.1f}s)")

    # ==================== 4. 按日因果滚动上游拥堵雷达 + 积压完结率 ====================
    t3 = time.time()
    X_dict.update(
        _build_causal_rolling_upstream_features(
            all_df, cutoff_ts, base_day, cutoff_day_idx, lookup_day
        )
    )
    print(f"  - [OK] 按日因果滚动上游里程碑与积压完结率 ({time.time() - t3:.1f}s)")

    # ==================== 5. 放量拥堵交互特征 ====================
    s24_lsp = X_dict["vol_surge24_lsp"]
    s72_lsp = X_dict["vol_surge72_lsp"]
    excess24 = np.maximum(s24_lsp - 1.0, 0.0).astype(np.float32)
    excess72 = np.maximum(s72_lsp - 1.0, 0.0).astype(np.float32)
    X_dict["lsp_surge_excess24"] = excess24
    X_dict["lsp_surge_excess72"] = excess72
    X_dict["lsp_surge_x_mat"] = (excess72 * X_dict["lsp_mature_mean"]).astype(np.float32)
    X_dict["chnl_tail_ratio"] = (
        X_dict["chnl_mat_p97"] / np.maximum(X_dict["chnl_mat_mean"], 20.0)
    ).astype(np.float32)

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
    meta_df["vol_surge72_lsp"] = X_dict["vol_surge72_lsp"]

    del all_df, hist_df, X_dict
    gc.collect()

    mem_mb = X_df.memory_usage(deep=True).sum() / 1e6
    print(
        f"[Features v2 DONE] shape={X_df.shape}, 特征数={len(feature_cols)} (类别={len(CAT_COLS)}), "
        f"内存={mem_mb:.1f} MB, 总耗时={time.time() - t0:.1f}s"
    )
    return meta_df, X_df, feature_cols, CAT_COLS