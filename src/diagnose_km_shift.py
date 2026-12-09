from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from config import (
    HOLDOUT_START,
    LSP_COL,
    MODEL_DIR,
    ONLINE_CUTOFF,
    PAY_TIME_COL,
    SIGN_TIME_COL,
    TARGET_COL,
    TRAIN_BASE_PARQUET,
)
from exp_v2_clop_opt import (
    _align_and_blend_s1_s2,
    _blend_q,
    apply_clop_v3,
    fit_clop_v3,
)
from metrics import evaluate_predictions


def weighted_km_quantiles(
    obs_time: np.ndarray,
    event: np.ndarray,
    weights: np.ndarray,
    quantiles: tuple[float, ...] = (0.50, 0.75, 0.90, 0.97),
    bin_hours: float = 0.25,
) -> dict[Any, float]:
    """
    高速精确的加权 Kaplan-Meier 分位数估计（0.25h 分辨率，100% 仅使用 cutoff 前可观测信息）。
    - obs_time: 若已签收为真实 y_total，若未签收为删失时长 (cutoff - pay_time)
    - event: 1 表示 sign_time < cutoff，0 表示截点前仍在途（右删失）
    """
    t_bin = np.round(obs_time / bin_hours).astype(np.int64)
    uniq_t, inv = np.unique(t_bin, return_inverse=True)
    m = len(uniq_t)

    ev_mask = event.astype(bool)
    d_w = np.bincount(inv[ev_mask], weights=weights[ev_mask], minlength=m)
    c_w = np.bincount(inv[~ev_mask], weights=weights[~ev_mask], minlength=m)
    tot_w = d_w + c_w

    # 每个时间点 t 之前的风险集总权重 n_k = sum_{j >= k} (d_j + c_j)
    at_risk = np.cumsum(tot_w[::-1])[::-1]
    hazard = np.where(at_risk > 1e-12, d_w / np.maximum(at_risk, 1e-12), 0.0)
    surv = np.cumprod(np.clip(1.0 - hazard, 0.0, 1.0))

    t_vals = uniq_t.astype(np.float64) * bin_hours
    out: dict[Any, float] = {}
    for q in quantiles:
        target_s = 1.0 - q
        idx = int(np.searchsorted(-surv, -target_s, side="left"))
        if idx < m:
            out[q] = float(t_vals[idx])
        else:
            out[q] = float(t_vals[-1])
    out["min_surv"] = float(surv[-1])
    out["max_t"] = float(t_vals[-1])
    return out


def compute_km_vs_signwin_table(
    tr: pd.DataFrame,
    cutoff_str: str,
    window_days: int = 35,
    half_life_days: float = 4.5,
) -> pd.DataFrame:
    """
    在任意截点 cutoff_str，仅使用 sign_time < cutoff_str 对比 SignWin 与加权 KM 的分布估计。
    默认 window_days=35 (840h) 完整覆盖 LSP_0004 等超长尾风险集，同时 half_life_days=4.5 让近 1~9 天主导趋势。
    """
    t_cut = pd.Timestamp(cutoff_str)
    t_sw_s = t_cut - pd.Timedelta(days=9)
    t_km_s = t_cut - pd.Timedelta(days=window_days)
    cut_np = np.datetime64(t_cut, "s")

    m_sw = (tr[SIGN_TIME_COL] >= t_sw_s) & (tr[SIGN_TIME_COL] < t_cut)
    m_km = (tr[PAY_TIME_COL] >= t_km_s) & (tr[PAY_TIME_COL] < t_cut)

    sub_km = tr.loc[m_km]
    pay_s = sub_km[PAY_TIME_COL].to_numpy(dtype="datetime64[s]")
    sig_s = sub_km[SIGN_TIME_COL].to_numpy(dtype="datetime64[s]")
    y_true = sub_km[TARGET_COL].to_numpy(dtype=np.float64)
    lsp_km = sub_km[LSP_COL].astype(str).to_numpy()

    # 严格零泄漏：未在 cutoff 前签收的样本绝不读取 y_true，仅用删失时长 C_i = cutoff - pay_time
    event = sig_s < cut_np
    censor_h = ((cut_np - pay_s) / np.timedelta64(1, "h")).astype(np.float64)
    obs_h = np.where(event, y_true, censor_h)

    age_days = np.maximum(censor_h / 24.0, 0.0)
    w_decay = np.exp(-np.log(2.0) * age_days / half_life_days)

    rows = []
    for g in sorted(tr[LSP_COL].dropna().unique().tolist()):
        g_sw = tr.loc[m_sw & (tr[LSP_COL] == g), TARGET_COL].to_numpy(dtype=np.float64)
        sw_p50 = float(np.quantile(g_sw, 0.50))
        sw_p90 = float(np.quantile(g_sw, 0.90))
        sw_p97m24 = float(np.quantile(g_sw, 0.97) - 24.0)
        sw_sla = max(sw_p90, sw_p97m24)

        mg = lsp_km == g
        q_km = weighted_km_quantiles(obs_h[mg], event[mg], w_decay[mg])
        km_p50 = q_km[0.50]
        km_p90 = q_km[0.90]
        km_p97m24 = q_km[0.97] - 24.0
        km_sla = max(km_p90, km_p97m24)

        ratio_p50 = km_p50 / max(sw_p50, 20.0)
        ratio_sla = km_sla / max(sw_sla, 20.0)
        ratio_comb = float(np.clip(0.35 * ratio_p50 + 0.65 * ratio_sla, 0.90, 1.25))

        rows.append(
            {
                "lsp": g,
                "min_surv": q_km["min_surv"],
                "sw_p50": sw_p50,
                "km_p50": km_p50,
                "sw_p97m24": sw_p97m24,
                "km_p97m24": km_p97m24,
                "ratio_p50": ratio_p50,
                "ratio_sla": ratio_sla,
                "km_mult": ratio_comb,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    tr = pd.read_parquet(
        TRAIN_BASE_PARQUET,
        columns=[LSP_COL, PAY_TIME_COL, SIGN_TIME_COL, TARGET_COL],
    )

    # 1. 检验截点 09-12 (Local) 与 09-21 (Online) 的 35 天加权 KM 零泄漏检测精度
    km_0912 = compute_km_vs_signwin_table(tr, HOLDOUT_START, window_days=35)
    km_0921 = compute_km_vs_signwin_table(tr, ONLINE_CUTOFF, window_days=35)
    km_0921_22d = compute_km_vs_signwin_table(tr, ONLINE_CUTOFF, window_days=22)

    ho_tr = tr[tr[PAY_TIME_COL] >= pd.Timestamp(HOLDOUT_START)]
    ho_stats = (
        ho_tr.groupby(LSP_COL)[TARGET_COL]
        .agg(ho_p50="median", ho_p97m24=lambda s: float(s.quantile(0.97) - 24.0))
        .reset_index()
        .rename(columns={LSP_COL: "lsp"})
    )

    print("\n=== [审计 1] 截点 2026-09-12 (Local, 35d): SignWin vs 加权 KM vs 未来 Holdout 真实值 ===")
    print(km_0912.merge(ho_stats, on="lsp").to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== [审计 2] 截点 2026-09-21 (Online, 35d): SignWin vs 加权 KM vs 刚结束 09-12~20 真实值 ===")
    print(km_0921.merge(ho_stats, on="lsp").to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== [补充] 截点 2026-09-21 严格 22 天袋外窗 (528h) 末端生存率体检 ===")
    print(
        km_0921_22d[["lsp", "min_surv", "km_p50", "km_p97m24", "km_mult"]].to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        )
    )

    # 2. 在本地 Holdout (v1+v2 SuperBlend + CLOP-v3, 原 86.624) 上盲测 35d KM 纠偏增益
    v2_dir = MODEL_DIR / "v2_local"
    v1_dir = MODEL_DIR / "v1_local"
    cal2 = np.load(v2_dir / "calib_v2.npz", allow_pickle=True)
    ho2 = np.load(v2_dir / "holdout_v2.npz", allow_pickle=True)
    cal1 = np.load(v1_dir / "calib_quantiles_v1.npz", allow_pickle=True)
    ho1 = np.load(v1_dir / "holdout_quantiles_v1.npz", allow_pickle=True)
    with open(v2_dir / "meta_v2.json", "r", encoding="utf-8") as f:
        w_nn = float(json.load(f).get("w_nn", 0.15))

    y_cal, lag_cal, lsp_cal, surge_cal = cal2["y_true"], cal2["lag"], cal2["lsp"].astype(str), cal2["surge_eff"]
    y_ho, lag_ho, lsp_ho, surge_ho = ho2["y_true"], ho2["lag"], ho2["lsp"].astype(str), ho2["surge_eff"]
    hold_counts = pd.Series(lsp_ho).value_counts().to_dict()

    v2_cal = _blend_q(
        (cal2["lgb_q50"], cal2["lgb_q90"], cal2["lgb_q97"]),
        (cal2["nn_q50"], cal2["nn_q90"], cal2["nn_q97"]),
        w_nn,
    )
    v2_ho_s1 = _blend_q(
        (ho2["lgb_s1_q50"], ho2["lgb_s1_q90"], ho2["lgb_s1_q97"]),
        (ho2["nn_s1_q50"], ho2["nn_s1_q90"], ho2["nn_s1_q97"]),
        w_nn,
    )
    v2_ho_s2 = _blend_q(
        (ho2["lgb_s2_q50"], ho2["lgb_s2_q90"], ho2["lgb_s2_q97"]),
        (ho2["nn_s2_q50"], ho2["nn_s2_q90"], ho2["nn_s2_q97"]),
        w_nn,
    )
    v2_ho_bl = _align_and_blend_s1_s2(v2_ho_s1, v2_ho_s2, lsp_ho, w_s2=0.50)
    sup_cal = _blend_q(v2_cal, (cal1["q50"], cal1["q90"], cal1["q97"]), 0.30)
    sup_ho = _blend_q(v2_ho_bl, (ho1["q50_s1"], ho1["q90_s1"], ho1["q97_s1"]), 0.30)

    cal_v3 = fit_clop_v3(
        y_cal, lag_cal, *sup_cal, lsp_cal, hold_counts,
        surge_eff=surge_cal, surge_gamma=0.35, df=5.0, floor_z=0.15, neg_loc_shrink=0.20
    )
    pred_base = apply_clop_v3(lag_ho, *sup_ho, lsp_ho, cal_v3, surge_eff=surge_ho)

    mult_map_0912 = dict(zip(km_0912["lsp"], km_0912["km_mult"]))
    post_base = pred_base - lag_ho

    print("\n=== [审计 3] 本地 Holdout 盲测 35d KM 纠偏效果 (零未来泄漏) ===")
    r0 = evaluate_predictions(y_ho, pred_base, lsp_ho, lag=lag_ho, verbose=False)
    print(
        f"  原 CLOP-v3 (无 KM 纠偏)       : "
        f"Strict A={r0['strict_A']:.3f} | ME={r0['ME']:.3f} | PenOn={r0['Pen_ontime']:.3f} | PenSev={r0['Pen_severe']:.3f}"
    )

    for tag, up_only, damp in [
        ("KM 双向纠偏 (damp=1.0)", False, 1.0),
        ("KM 非对称纠偏 (上1.0 / 下0.5)", "asym", 1.0),
        ("KM 仅向上风控保护 (up_only=1.0)", True, 1.0),
    ]:
        pred_adj = np.empty_like(pred_base)
        for g, mult in mult_map_0912.items():
            mg = lsp_ho == g
            if up_only is True:
                eff = max(1.0, mult)
            elif up_only == "asym":
                eff = mult if mult >= 1.0 else 1.0 + 0.5 * (mult - 1.0)
            else:
                eff = 1.0 + damp * (mult - 1.0)
            pred_adj[mg] = lag_ho[mg] + post_base[mg] * eff
        r = evaluate_predictions(
            y_ho, pred_adj, lsp_ho, lag=lag_ho,
            verbose=(tag == "KM 非对称纠偏 (上1.0 / 下0.5)"), title=tag
        )
        print(
            f"  {tag:<30}: "
            f"Strict A={r['strict_A']:.3f} | ME={r['ME']:.3f} | PenOn={r['Pen_ontime']:.3f} | PenSev={r['Pen_severe']:.3f}"
        )

    # 3. 预览 35d KM 非对称纠偏作用在线上 test_final_v3.npz 上的 8 服务商预测变化
    te_npz = np.load(MODEL_DIR / "final_online" / "test_final_v3.npz", allow_pickle=True)
    te_lsp = te_npz["lsp"].astype(str)
    te_lag = te_npz["lag"]
    te_pred0 = te_npz["pred"]
    mult_map_0921 = dict(zip(km_0921["lsp"], km_0921["km_mult"]))

    print(f"\n=== [审计 4] 线上测试集应用 35d KM 非对称纠偏后的预测预览 (耗时 {time.time() - t0:.1f}s) ===")
    preview = []
    te_pred_km = np.empty_like(te_pred0)
    for g in sorted(mult_map_0921.keys()):
        mg = te_lsp == g
        mult = mult_map_0921[g]
        eff = mult if mult >= 1.0 else 1.0 + 0.5 * (mult - 1.0)
        te_pred_km[mg] = te_lag[mg] + (te_pred0[mg] - te_lag[mg]) * eff
        preview.append(
            {
                "lsp": g,
                "n": int(mg.sum()),
                "km_mult_raw": mult,
                "eff_mult": eff,
                "old_predM": float(np.mean(te_pred0[mg])),
                "new_predM": float(np.mean(te_pred_km[mg])),
                "new_p99": float(np.quantile(te_pred_km[mg], 0.99)),
            }
        )
    p_df = pd.DataFrame(preview).sort_values("n", ascending=False)
    print(p_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"  全局均值变化: {te_pred0.mean():.2f}h -> {te_pred_km.mean():.2f}h")


if __name__ == "__main__":
    main()