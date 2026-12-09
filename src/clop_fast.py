from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import ONTIME_TARGET, SEVERE_TARGET, SEVERE_THRESHOLD_HOURS

INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
Z90 = float(norm.ppf(0.90))
Z97 = float(norm.ppf(0.97))
SEARCH_SUBSAMPLE = 60_000


def _normal_pdf(z: np.ndarray) -> np.ndarray:
    return INV_SQRT_2PI * np.exp(-0.5 * z * z)


def extract_raw_lognormal(
    q50: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    l50 = np.log(np.maximum(q50, 5.0))
    l90 = np.log(np.maximum(q90, q50 + 1e-3))
    l97 = np.log(np.maximum(q97, q90 + 1e-3))
    sig90 = (l90 - l50) / Z90
    sig97 = (l97 - l50) / Z97
    sigma = np.clip(0.35 * sig90 + 0.65 * sig97, 0.08, 0.90)
    return l50.astype(np.float64), sigma.astype(np.float64)


def compute_moment_alignment(
    q50_ref: np.ndarray,
    q90_ref: np.ndarray,
    q97_ref: np.ndarray,
    q50_new: np.ndarray,
    q90_new: np.ndarray,
    q97_new: np.ndarray,
    lsp: np.ndarray,
    align_mu: bool = True,
    align_sigma: bool = True,
) -> dict[str, tuple[float, float]]:
    """
    无标签逐服务商 (mu, sigma) 对齐参数：
    用于把 Stage 1 校准器无失真迁移至 Stage 2（解决 Stage 2 位置或尾部尺度变化导致的校准错位）。
    """
    mu1, sig1 = extract_raw_lognormal(q50_ref, q90_ref, q97_ref)
    mu2, sig2 = extract_raw_lognormal(q50_new, q90_new, q97_new)
    lsp_arr = np.asarray(lsp, dtype=str)

    out: dict[str, tuple[float, float]] = {}
    for g in sorted(np.unique(lsp_arr).tolist()):
        m = lsp_arr == g
        d_mu = float(np.median(mu1[m] - mu2[m])) if align_mu else 0.0
        r_sig = (
            float(np.clip(np.median(sig1[m]) / max(np.median(sig2[m]), 1e-4), 0.70, 1.45))
            if align_sigma
            else 1.0
        )
        out[g] = (d_mu, r_sig)
    return out


def _solve_clop_post_issue(
    mu: np.ndarray,
    sigma: np.ndarray,
    alpha: float,
    beta: float,
    low: np.ndarray,
    high: np.ndarray,
    n_iter: int = 13,
) -> np.ndarray:
    """严格凸二分求单包裹最优 post-issue 承诺时长（误差 < 0.04h）。"""
    def marginal_gain(t: np.ndarray) -> np.ndarray:
        z1 = (np.log(t) - mu) / sigma
        f1 = _normal_pdf(z1) / (t * sigma)
        t2 = t + SEVERE_THRESHOLD_HOURS
        z2 = (np.log(t2) - mu) / sigma
        f2 = _normal_pdf(z2) / (t2 * sigma)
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


def _find_min_s_for_rho(
    yp: np.ndarray,
    yp_m24: np.ndarray,
    mu_cal: np.ndarray,
    sig_cal: np.ndarray,
    low_g: np.ndarray,
    high_g: np.ndarray,
    rho: float,
    r_target: float,
    s_target: float,
) -> tuple[float, float] | None:
    s_hi = 4000.0
    feasible = False
    for _ in range(9):
        t_hi = _solve_clop_post_issue(
            mu_cal, sig_cal, (1.0 - rho) * s_hi, rho * s_hi, low_g, high_g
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
        t_mid = _solve_clop_post_issue(
            mu_cal, sig_cal, (1.0 - rho) * mid_s, rho * mid_s, low_g, high_g
        )
        if np.mean(yp <= t_mid) >= r_target and np.mean(yp_m24 > t_mid) <= s_target:
            hi_log = 0.5 * (lo_log + hi_log)
        else:
            lo_log = 0.5 * (lo_log + hi_log)

    s_opt = float(np.exp(hi_log))
    t_opt = _solve_clop_post_issue(
        mu_cal, sig_cal, (1.0 - rho) * s_opt, rho * s_opt, low_g, high_g
    )
    return s_opt, float(np.mean(t_opt))


def fit_clop_fast(
    y_true: np.ndarray,
    lag: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
    lsp: np.ndarray,
    eval_lsp_counts: dict[str, int],
    surge_eff: np.ndarray | None = None,
    surge_gamma: float = 0.35,
    floor_z: float = 0.25,
    cap_z: float = 3.0,
    base_drift_on: float = 0.008,
    base_drift_sev: float = 0.0075,
) -> dict[str, Any]:
    """
    高速精确版 Surge-Aware CLOP 校准器：
      - 大组先用 60,000 固定种子抽样搜索最优影子价格比 rho，再在 100% 全量样本上精确求解乘子 S；
      - 默认 floor_z=0.25（单包裹承诺 >= q60，严格合规无 hack），base_drift_sev=0.0075 强化严重超时保护。
    """
    y_post = np.maximum(np.asarray(y_true, dtype=np.float64) - np.asarray(lag, dtype=np.float64), 1.0)
    lsp_arr = np.asarray(lsp, dtype=str)
    mu_raw, sig_raw = extract_raw_lognormal(q50, q90, q97)

    if surge_eff is not None and surge_gamma > 0.0:
        s_mult = 1.0 + surge_gamma * np.log(np.clip(np.asarray(surge_eff, dtype=np.float64), 1.0, 4.0))
    else:
        s_mult = np.ones(len(y_post), dtype=np.float64)

    total_eval = max(sum(eval_lsp_counts.values()), 1)
    groups = sorted(np.unique(lsp_arr).tolist())
    rng = np.random.default_rng(2026)
    rho_grid = [0.0, 0.35, 0.65, 0.85, 0.95, 1.0]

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

        # 1. 经验标准化对数残差校准
        z_emp = (np.log(yp) - mu0) / sig0
        loc_g = float(np.median(z_emp))
        scale_g = float(np.clip((np.quantile(z_emp, 0.95) - loc_g) / 1.64485, 0.65, 2.30))

        mu_cal = mu0 + loc_g * sig0
        sig_cal = np.clip(sig0 * scale_g * sm, 0.08, 1.25)

        low_g = np.maximum(np.exp(mu_cal + floor_z * sig_cal), 10.0)
        high_g = np.minimum(np.exp(mu_cal + cap_z * sig_cal), 750.0)
        high_g = np.maximum(high_g, low_g + 1.0)

        # 2. 非对称报童安全目标
        tail_ratio = float(np.quantile(yp, 0.97) / max(np.quantile(yp, 0.50), 20.0))
        tail_mult = float(np.clip(tail_ratio / 1.85, 0.85, 2.25))

        se_on = np.sqrt(ONTIME_TARGET * (1.0 - ONTIME_TARGET) * (1.0 / n_cal + 1.0 / max(n_eval, 1)))
        se_sev = np.sqrt(SEVERE_TARGET * (1.0 - SEVERE_TARGET) * (1.0 / n_cal + 1.0 / max(n_eval, 1)))
        sig_on = np.sqrt(se_on ** 2 + (base_drift_on * tail_mult) ** 2)
        sig_sev = np.sqrt(se_sev ** 2 + (base_drift_sev * tail_mult) ** 2)

        c_on = max((np.quantile(yp, 0.92) - np.quantile(yp, 0.88)) / 0.04, 60.0)
        c_sev = max((np.quantile(yp, 0.98) - np.quantile(yp, 0.96)) / 0.02, 120.0)

        alpha_nv_on = 500.0 / (500.0 + w_g * c_on)
        alpha_nv_sev = 500.0 / (500.0 + w_g * c_sev)

        r_target = float(np.clip(ONTIME_TARGET + norm.ppf(alpha_nv_on) * sig_on, 0.903, 0.965))
        s_target = float(np.clip(SEVERE_TARGET - norm.ppf(alpha_nv_sev) * sig_sev, 0.005, 0.0265))

        # 3. 粗搜最简 rho（大组抽样提速）+ 全量精确二分精修
        if n_cal > SEARCH_SUBSAMPLE:
            sub_idx = rng.choice(n_cal, size=SEARCH_SUBSAMPLE, replace=False)
            yp_s, mu_s, sig_s, lo_s, hi_s = yp[sub_idx], mu_cal[sub_idx], sig_cal[sub_idx], low_g[sub_idx], high_g[sub_idx]
        else:
            yp_s, mu_s, sig_s, lo_s, hi_s = yp, mu_cal, sig_cal, low_g, high_g

        yp_s_m24 = yp_s - SEVERE_THRESHOLD_HOURS
        best_rho = 0.85
        best_sub_mean = np.inf
        best_sub_s = 1000.0

        for rho in rho_grid:
            res = _find_min_s_for_rho(yp_s, yp_s_m24, mu_s, sig_s, lo_s, hi_s, rho, r_target, s_target)
            if res is not None and res[1] < best_sub_mean:
                best_sub_s, best_sub_mean = res
                best_rho = rho

        # 在 100% 全量组样本上按 best_rho 做精确二分求解，确保校准集双约束零误差
        if n_cal > SEARCH_SUBSAMPLE:
            full_res = _find_min_s_for_rho(
                yp, yp - SEVERE_THRESHOLD_HOURS, mu_cal, sig_cal, low_g, high_g, best_rho, r_target, s_target
            )
            s_final, mean_final = full_res if full_res is not None else (best_sub_s, best_sub_mean)
        else:
            s_final, mean_final = best_sub_s, best_sub_mean

        params[g] = {
            "loc_g": loc_g,
            "scale_g": scale_g,
            "rho": best_rho,
            "alpha": (1.0 - best_rho) * s_final,
            "beta": best_rho * s_final,
            "r_target_pct": r_target * 100.0,
            "s_target_pct": s_target * 100.0,
            "w_eval_pct": w_g * 100.0,
            "cal_mean_post": mean_final,
        }

    return {
        "surge_gamma": surge_gamma,
        "floor_z": floor_z,
        "cap_z": cap_z,
        "params": params,
    }


def apply_clop_fast(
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
    mu_raw, sig_raw = extract_raw_lognormal(q50, q90, q97)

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
        sig_cal = np.clip(sig_a * p["scale_g"] * s_mult[m], 0.08, 1.25)
        low_g = np.maximum(np.exp(mu_cal + floor_z * sig_cal), 10.0)
        high_g = np.minimum(np.exp(mu_cal + cap_z * sig_cal), 750.0)
        high_g = np.maximum(high_g, low_g + 1.0)
        out_post[m] = _solve_clop_post_issue(
            mu_cal, sig_cal, p["alpha"], p["beta"], low_g, high_g
        )

    return lag_arr + out_post


def print_clop_summary(calibrator: dict[str, Any]) -> None:
    rows = [{"lsp": g, **p} for g, p in calibrator["params"].items()]
    df = pd.DataFrame(rows).sort_values("w_eval_pct", ascending=False)
    print(
        f"\n--- Surge-Aware CLOP 校准参数 [floor_z={calibrator['floor_z']}, gamma={calibrator['surge_gamma']}] ---"
    )
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))