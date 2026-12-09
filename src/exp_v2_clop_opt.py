from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import norm, t as student_t

from clop_fast import apply_clop_fast, compute_moment_alignment, fit_clop_fast
from config import MODEL_DIR, ONTIME_TARGET, SEVERE_TARGET, SEVERE_THRESHOLD_HOURS
from metrics import evaluate_predictions

SEARCH_SUBSAMPLE = 60_000


def _student_t_const(df: float) -> float:
    return float(np.exp(gammaln(0.5 * (df + 1.0)) - gammaln(0.5 * df)) / np.sqrt(df * np.pi))


def extract_logt_params(
    q50: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
    df: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """用 Log-Student-t(df) 分位点反推位置 mu 与尺度 sigma，更贴合物流重尾分布。"""
    z90 = float(student_t.ppf(0.90, df))
    z97 = float(student_t.ppf(0.97, df))
    l50 = np.log(np.maximum(q50, 5.0))
    l90 = np.log(np.maximum(q90, q50 + 1e-3))
    l97 = np.log(np.maximum(q97, q90 + 1e-3))
    sig90 = (l90 - l50) / z90
    sig97 = (l97 - l50) / z97
    sigma = np.clip(0.30 * sig90 + 0.70 * sig97, 0.06, 0.85)
    return l50.astype(np.float64), sigma.astype(np.float64)


def _solve_clop_logt(
    mu: np.ndarray,
    sigma: np.ndarray,
    alpha: float,
    beta: float,
    low: np.ndarray,
    high: np.ndarray,
    df: float = 5.0,
    n_iter: int = 13,
) -> np.ndarray:
    """
    重尾 Log-Student-t(df) 核的严格凸二分求解器。
    对任意 t >= exp(mu)，z >= 0，f_t(t) 与 f_t(t+24) 均严格单调递减，保证全局唯一解。
    """
    c_nu = _student_t_const(df)
    exp_pow = -0.5 * (df + 1.0)
    inv_df = 1.0 / df

    def marginal_gain(t_val: np.ndarray) -> np.ndarray:
        z1 = (np.log(t_val) - mu) / sigma
        f1 = c_nu * np.power(1.0 + (z1 * z1) * inv_df, exp_pow) / (t_val * sigma)
        t2 = t_val + SEVERE_THRESHOLD_HOURS
        z2 = (np.log(t2) - mu) / sigma
        f2 = c_nu * np.power(1.0 + (z2 * z2) * inv_df, exp_pow) / (t2 * sigma)
        return alpha * f1 + beta * f2

    lo = low.copy()
    hi = high.copy()
    g_lo = marginal_gain(lo)
    g_hi = marginal_gain(hi)
    hi = np.where(g_lo <= 1.0, lo, hi)
    lo = np.where(g_hi >= 1.0, hi, lo)

    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        need_higher = marginal_gain(mid) > 1.0
        lo = np.where(need_higher, mid, lo)
        hi = np.where(need_higher, hi, mid)
    return 0.5 * (lo + hi)


def _find_min_s_logt(
    yp: np.ndarray,
    yp_m24: np.ndarray,
    mu_cal: np.ndarray,
    sig_cal: np.ndarray,
    low_g: np.ndarray,
    high_g: np.ndarray,
    rho: float,
    r_target: float,
    s_target: float,
    df: float,
) -> tuple[float, float] | None:
    s_hi = 4000.0
    feasible = False
    for _ in range(9):
        t_hi = _solve_clop_logt(
            mu_cal, sig_cal, (1.0 - rho) * s_hi, rho * s_hi, low_g, high_g, df=df
        )
        if np.mean(yp <= t_hi) >= r_target and np.mean(yp_m24 > t_hi) <= s_target:
            feasible = True
            break
        s_hi *= 3.0
    if not feasible:
        return None

    lo_log = np.log(10.0)
    hi_log = np.log(s_hi)
    for _ in range(15):
        mid_s = float(np.exp(0.5 * (lo_log + hi_log)))
        t_mid = _solve_clop_logt(
            mu_cal, sig_cal, (1.0 - rho) * mid_s, rho * mid_s, low_g, high_g, df=df
        )
        if np.mean(yp <= t_mid) >= r_target and np.mean(yp_m24 > t_mid) <= s_target:
            hi_log = 0.5 * (lo_log + hi_log)
        else:
            lo_log = 0.5 * (lo_log + hi_log)

    s_opt = float(np.exp(hi_log))
    t_opt = _solve_clop_logt(
        mu_cal, sig_cal, (1.0 - rho) * s_opt, rho * s_opt, low_g, high_g, df=df
    )
    return s_opt, float(np.mean(t_opt))


def fit_clop_v3(
    y_true: np.ndarray,
    lag: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
    lsp: np.ndarray,
    eval_lsp_counts: dict[str, int],
    surge_eff: np.ndarray | None = None,
    surge_gamma: float = 0.35,
    df: float = 5.0,
    floor_z: float = 0.15,
    cap_z: float = 3.5,
    neg_loc_shrink: float = 0.20,
    base_drift_on: float = 0.009,
    base_drift_sev: float = 0.0085,
) -> dict[str, Any]:
    """
    v3 升级版重尾包络定理 CLOP 校准器：
      1) Log-Student-t(df=5) 重尾核，更贴合物流极端延误尾部；
      2) 非对称 loc_g 收缩保护：正偏保留，负偏（暂态加速/签收窗乐观偏倚）收缩至 neg_loc_shrink；
      3) 两步包络定理报童裕度：先在标称目标 (90.5%, 2.5%) 求解导频对偶乘子 S_pilot，
         利用包络定理 d(mean T_g)/d(-s_g) = S_pilot 精确计算各服务商最优报童安全目标。
    """
    y_post = np.maximum(np.asarray(y_true, dtype=np.float64) - np.asarray(lag, dtype=np.float64), 1.0)
    lsp_arr = np.asarray(lsp, dtype=str)
    mu_raw, sig_raw = extract_logt_params(q50, q90, q97, df=df)

    if surge_eff is not None and surge_gamma > 0.0:
        s_mult = 1.0 + surge_gamma * np.log(np.clip(np.asarray(surge_eff, dtype=np.float64), 1.0, 4.0))
    else:
        s_mult = np.ones(len(y_post), dtype=np.float64)

    total_eval = max(sum(eval_lsp_counts.values()), 1)
    groups = sorted(np.unique(lsp_arr).tolist())
    rng = np.random.default_rng(2026)
    rho_grid = [0.0, 0.35, 0.65, 0.85, 0.95, 1.0]
    t95 = float(student_t.ppf(0.95, df))

    params: dict[str, dict[str, float]] = {}

    for g in groups:
        m = lsp_arr == g
        yp = y_post[m]
        mu0 = mu_raw[m]
        sig0 = sig_raw[m]
        sm = s_mult[m]
        n_cal = int(m.sum())
        n_eval = int(eval_lsp_counts.get(g, n_cal))
        w_g = n_eval / total_eval

        # 1. 非对称收缩的经验残差校准
        z_emp = (np.log(yp) - mu0) / sig0
        raw_loc = float(np.median(z_emp))
        loc_g = raw_loc if raw_loc >= 0.0 else raw_loc * neg_loc_shrink
        scale_g = float(np.clip((np.quantile(z_emp, 0.95) - raw_loc) / t95, 0.70, 2.40))

        mu_cal = mu0 + loc_g * sig0
        sig_cal = np.clip(sig0 * scale_g * sm, 0.06, 1.10)

        low_g = np.maximum(np.exp(mu_cal + floor_z * sig_cal), 10.0)
        high_g = np.minimum(np.exp(mu_cal + cap_z * sig_cal), 780.0)
        high_g = np.maximum(high_g, low_g + 1.0)

        if n_cal > SEARCH_SUBSAMPLE:
            sub_idx = rng.choice(n_cal, size=SEARCH_SUBSAMPLE, replace=False)
            yp_s, mu_s, sig_s, lo_s, hi_s = (
                yp[sub_idx], mu_cal[sub_idx], sig_cal[sub_idx], low_g[sub_idx], high_g[sub_idx]
            )
        else:
            yp_s, mu_s, sig_s, lo_s, hi_s = yp, mu_cal, sig_cal, low_g, high_g
        yp_s_m24 = yp_s - SEVERE_THRESHOLD_HOURS

        # 2. Pass-1 导频对偶求解 -> 由包络定理读出真实条件边际代价 S_pilot
        pilot_res = _find_min_s_logt(
            yp_s, yp_s_m24, mu_s, sig_s, lo_s, hi_s, rho=0.80, r_target=0.905, s_target=0.025, df=df
        )
        c_dual = float(np.clip(pilot_res[0], 250.0, 4000.0)) if pilot_res is not None else 900.0

        tail_ratio = float(np.quantile(yp, 0.97) / max(np.quantile(yp, 0.50), 20.0))
        tail_mult = float(np.clip(tail_ratio / 1.85, 0.85, 2.25))

        se_on = np.sqrt(ONTIME_TARGET * (1.0 - ONTIME_TARGET) * (1.0 / n_cal + 1.0 / max(n_eval, 1)))
        se_sev = np.sqrt(SEVERE_TARGET * (1.0 - SEVERE_TARGET) * (1.0 / n_cal + 1.0 / max(n_eval, 1)))
        sig_on = np.sqrt(se_on ** 2 + (base_drift_on * tail_mult) ** 2)
        sig_sev = np.sqrt(se_sev ** 2 + (base_drift_sev * tail_mult) ** 2)

        # 包络定理精确报童分位：罚分斜率 500 vs 全局 ME 边际代价 w_g * c_dual
        alpha_nv = 500.0 / (500.0 + w_g * c_dual)
        z_nv = float(norm.ppf(alpha_nv))

        r_target = float(np.clip(ONTIME_TARGET + z_nv * sig_on, 0.903, 0.965))
        s_target = float(np.clip(SEVERE_TARGET - z_nv * sig_sev, 0.005, 0.0275))

        # 3. Pass-2 精确搜索最优 rho 与全量最优乘子 S
        best_rho = 0.85
        best_sub_mean = np.inf
        best_sub_s = 1000.0
        for rho in rho_grid:
            res = _find_min_s_logt(
                yp_s, yp_s_m24, mu_s, sig_s, lo_s, hi_s, rho, r_target, s_target, df=df
            )
            if res is not None and res[1] < best_sub_mean:
                best_sub_s, best_sub_mean = res
                best_rho = rho

        if n_cal > SEARCH_SUBSAMPLE:
            full_res = _find_min_s_logt(
                yp, yp - SEVERE_THRESHOLD_HOURS, mu_cal, sig_cal, low_g, high_g,
                best_rho, r_target, s_target, df=df
            )
            s_final, mean_final = full_res if full_res is not None else (best_sub_s, best_sub_mean)
        else:
            s_final, mean_final = best_sub_s, best_sub_mean

        params[g] = {
            "raw_loc": raw_loc,
            "loc_g": loc_g,
            "scale_g": scale_g,
            "c_dual": c_dual,
            "rho": best_rho,
            "alpha": (1.0 - best_rho) * s_final,
            "beta": best_rho * s_final,
            "r_target_pct": r_target * 100.0,
            "s_target_pct": s_target * 100.0,
            "w_eval_pct": w_g * 100.0,
            "cal_mean_post": mean_final,
        }

    return {
        "df": df,
        "surge_gamma": surge_gamma,
        "floor_z": floor_z,
        "cap_z": cap_z,
        "params": params,
    }


def apply_clop_v3(
    lag: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
    lsp: np.ndarray,
    calibrator: dict[str, Any],
    surge_eff: np.ndarray | None = None,
    moment_align: dict[str, tuple[float, float]] | None = None,
) -> np.ndarray:
    lag_arr = np.asarray(lag, dtype=np.float64)
    lsp_arr = np.asarray(lsp, dtype=str)
    df = float(calibrator["df"])
    mu_raw, sig_raw = extract_logt_params(q50, q90, q97, df=df)

    surge_gamma = float(calibrator["surge_gamma"])
    floor_z = float(calibrator["floor_z"])
    cap_z = float(calibrator["cap_z"])

    if surge_eff is not None and surge_gamma > 0.0:
        s_mult = 1.0 + surge_gamma * np.log(np.clip(np.asarray(surge_eff, dtype=np.float64), 1.0, 4.0))
    else:
        s_mult = np.ones(len(lag_arr), dtype=np.float64)

    out_post = np.empty(len(lag_arr), dtype=np.float64)
    for g, p in calibrator["params"].items():
        m = lsp_arr == g
        if not np.any(m):
            continue
        d_mu, r_sig = moment_align.get(g, (0.0, 1.0)) if moment_align else (0.0, 1.0)
        mu_a = mu_raw[m] + d_mu
        sig_a = sig_raw[m] * r_sig

        mu_cal = mu_a + p["loc_g"] * sig_a
        sig_cal = np.clip(sig_a * p["scale_g"] * s_mult[m], 0.06, 1.10)
        low_g = np.maximum(np.exp(mu_cal + floor_z * sig_cal), 10.0)
        high_g = np.minimum(np.exp(mu_cal + cap_z * sig_cal), 780.0)
        high_g = np.maximum(high_g, low_g + 1.0)
        out_post[m] = _solve_clop_logt(
            mu_cal, sig_cal, p["alpha"], p["beta"], low_g, high_g, df=df
        )

    return lag_arr + out_post


def _blend_q(q_a, q_b, w_b: float):
    w_a = 1.0 - w_b
    q50 = np.exp(w_a * np.log(np.maximum(q_a[0], 1.0)) + w_b * np.log(np.maximum(q_b[0], 1.0)))
    q90 = np.exp(w_a * np.log(np.maximum(q_a[1], 1.0)) + w_b * np.log(np.maximum(q_b[1], 1.0)))
    q97 = np.exp(w_a * np.log(np.maximum(q_a[2], 1.0)) + w_b * np.log(np.maximum(q_b[2], 1.0)))
    return q50, np.maximum(q90, q50), np.maximum(q97, np.maximum(q90, q50))


def _align_and_blend_s1_s2(q_s1, q_s2, lsp_ho, w_s2: float = 0.5):
    align = compute_moment_alignment(*q_s1, *q_s2, lsp_ho, align_mu=True, align_sigma=True)
    # 先在 log 空间把 S2 对齐到 S1 的位置和尾部尺度，再融合
    mu1 = np.log(np.maximum(q_s1[0], 1.0))
    mu2 = np.log(np.maximum(q_s2[0], 1.0))
    out = []
    for idx in range(3):
        l1 = np.log(np.maximum(q_s1[idx], 1.0))
        l2 = np.log(np.maximum(q_s2[idx], 1.0))
        bl = np.empty_like(l1)
        for g, (d_mu, r_sig) in align.items():
            mg = lsp_ho == g
            # 位置偏移 d_mu + 尾部离差缩放 r_sig
            l2_adj = (mu2[mg] + d_mu) + (l2[mg] - mu2[mg]) * r_sig
            bl[mg] = (1.0 - w_s2) * l1[mg] + w_s2 * l2_adj
        out.append(np.exp(bl))
    return out[0], np.maximum(out[1], out[0]), np.maximum(out[2], np.maximum(out[1], out[0]))


def main() -> None:
    t0 = time.time()
    v2_dir = MODEL_DIR / "v2_local"
    v1_dir = MODEL_DIR / "v1_local"

    cal2 = np.load(v2_dir / "calib_v2.npz", allow_pickle=True)
    ho2 = np.load(v2_dir / "holdout_v2.npz", allow_pickle=True)
    with open(v2_dir / "meta_v2.json", "r", encoding="utf-8") as f:
        meta2 = json.load(f)
    w_nn = float(meta2.get("w_nn", 0.15))

    y_cal, lag_cal, lsp_cal, surge_cal = cal2["y_true"], cal2["lag"], cal2["lsp"].astype(str), cal2["surge_eff"]
    y_ho, lag_ho, lsp_ho, surge_ho = ho2["y_true"], ho2["lag"], ho2["lsp"].astype(str), ho2["surge_eff"]
    hold_counts = pd.Series(lsp_ho).value_counts().to_dict()

    # v2 异构融合 (LGB + PyTorch NN)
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
    v2_ho_blend = _align_and_blend_s1_s2(v2_ho_s1, v2_ho_s2, lsp_ho, w_s2=0.50)

    # 同时检查 v1+v2 跨特征集融合（若 v1_local 存在且样本对齐）
    has_v1 = (v1_dir / "calib_quantiles_v1.npz").exists() and (v1_dir / "holdout_quantiles_v1.npz").exists()
    if has_v1:
        cal1 = np.load(v1_dir / "calib_quantiles_v1.npz", allow_pickle=True)
        ho1 = np.load(v1_dir / "holdout_quantiles_v1.npz", allow_pickle=True)
        assert np.allclose(cal1["y_true"], y_cal) and np.allclose(ho1["y_true"], y_ho)
        v1_cal = (cal1["q50"], cal1["q90"], cal1["q97"])
        v1_ho_s1 = (ho1["q50_s1"], ho1["q90_s1"], ho1["q97_s1"])
        # 70% v2 (LGB+NN) + 30% v1 (LGB)
        v12_cal = _blend_q(v2_cal, v1_cal, 0.30)
        v12_ho = _blend_q(v2_ho_blend, v1_ho_s1, 0.30)
    else:
        v12_cal, v12_ho = v2_cal, v2_ho_blend

    rows = []

    # 0. 对照基准：原 v2 CLOP (Lognormal, raw Newsvendor)
    c_old = fit_clop_fast(
        y_cal, lag_cal, *v2_cal, lsp_cal, hold_counts,
        surge_eff=surge_cal, surge_gamma=0.35, floor_z=0.25
    )
    p_old = apply_clop_fast(lag_ho, *v2_ho_blend, lsp_ho, c_old, surge_eff=surge_ho)
    rows.append(("v2 Base CLOP (Lognormal, old NV)", evaluate_predictions(y_ho, p_old, lsp_ho, lag=lag_ho, verbose=False)))

    # 逐项消融验证 v3 校准升级（全程仅在 Calib 拟合）
    configs = [
        ("v2 + CLOP-v3 (Log-t5 + EnvNV, no loc shrink)", v2_cal, v2_ho_blend, 5.0, 0.15, 1.00, 0.35),
        ("v2 + CLOP-v3 (Log-t5 + EnvNV + negLoc0.2)", v2_cal, v2_ho_blend, 5.0, 0.15, 0.20, 0.35),
        ("v2 + CLOP-v3 (Log-t5 + EnvNV + negLoc0.2, fl=0.0)", v2_cal, v2_ho_blend, 5.0, 0.00, 0.20, 0.35),
        ("v2 + CLOP-v3 (Log-t4 + EnvNV + negLoc0.2, fl=0.0)", v2_cal, v2_ho_blend, 4.0, 0.00, 0.20, 0.35),
        ("v2 + CLOP-v3 (S2-only aligned, fl=0.0)", v2_cal, _align_and_blend_s1_s2(v2_ho_s1, v2_ho_s2, lsp_ho, w_s2=1.0), 5.0, 0.00, 0.20, 0.35),
    ]
    if has_v1:
        configs.append(("v1+v2 SuperBlend + CLOP-v3 (Log-t5, fl=0.0)", v12_cal, v12_ho, 5.0, 0.00, 0.20, 0.35))
        configs.append(("v1+v2 SuperBlend + CLOP-v3 (Log-t5, fl=0.15)", v12_cal, v12_ho, 5.0, 0.15, 0.20, 0.35))

    best_score = float("inf")
    best_pack = None

    for label, q_c, q_h, df, fl, nls, sg in configs:
        cal_v3 = fit_clop_v3(
            y_cal, lag_cal, *q_c, lsp_cal, hold_counts,
            surge_eff=surge_cal, surge_gamma=sg, df=df, floor_z=fl, neg_loc_shrink=nls
        )
        pred = apply_clop_v3(lag_ho, *q_h, lsp_ho, cal_v3, surge_eff=surge_ho)
        res = evaluate_predictions(y_ho, pred, lsp_ho, lag=lag_ho, verbose=False)
        rows.append((label, res))
        if res["strict_A"] < best_score:
            best_score = res["strict_A"]
            best_pack = (label, cal_v3, pred)

    assert best_pack is not None
    b_label, b_cal, b_pred = best_pack

    # 打印冠军校准器参数表（重点观察 c_dual 与 s_target_pct 是否解锁！）
    p_df = pd.DataFrame([{"lsp": g, **p} for g, p in b_cal["params"].items()]).sort_values("w_eval_pct", ascending=False)
    print(f"\n--- 冠军校准器参数 [{b_label}] ---")
    print(p_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    evaluate_predictions(y_ho, b_pred, lsp_ho, lag=lag_ho, verbose=True, title=f"[BEST] {b_label}")

    print(f"\n================ CLOP-v3 数学升级消融总表 (耗时 {time.time() - t0:.1f}s) ================")
    df_sum = pd.DataFrame(
        [
            {
                "variant": name,
                "Strict_A": r["strict_A"],
                "Standard_B": r["standard_B"],
                "ME": r["ME"],
                "Pen_ontime": r["Pen_ontime"],
                "Pen_severe": r["Pen_severe"],
                "MAE": r["MAE"],
            }
            for name, r in rows
        ]
    )
    print(df_sum.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()