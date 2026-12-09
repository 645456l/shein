from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from config import ONTIME_TARGET, SEVERE_TARGET, SEVERE_THRESHOLD_HOURS
from exp_v2_clop_opt import _solve_clop_logt, extract_logt_params

SEARCH_SUBSAMPLE = 60_000


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """精确加权分位数。"""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    tot = float(cw[-1])
    if tot <= 1e-12:
        return float(np.quantile(v, q))
    idx = int(np.searchsorted(cw, q * tot, side="left"))
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[idx])


def compute_stute_km_weights_per_lsp(
    pay_time_all: pd.Series,
    sign_time_all: pd.Series,
    y_total_all: np.ndarray,
    lsp_all: np.ndarray,
    cutoff_ts: pd.Timestamp,
    half_life_days: float = 6.0,
    bin_hours: float = 0.25,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    在 [cutoff - 35d, cutoff) 全量已下单队列上计算严格零泄漏 Stute 加权 KM 概率质量：
      - 未在 cutoff 前签收的样本绝不读取 y_total，仅以删失时长 C_i = cutoff - pay_time 留在风险集；
      - 对每个服务商 g，返回所有已签收样本 (sign_time < cutoff) 的精确概率质量 w_km_obs，
        满足 sum(w_km_obs[g]) + m_tail[g] == 1.0（机器精度守恒）。
    """
    cut_np = np.datetime64(cutoff_ts, "s")
    pay_s = pay_time_all.to_numpy(dtype="datetime64[s]")
    sig_s = sign_time_all.to_numpy(dtype="datetime64[s]")
    y_arr = np.asarray(y_total_all, dtype=np.float64)
    lsp_arr = np.asarray(lsp_all, dtype=str)

    event_all = sig_s < cut_np
    censor_h = ((cut_np - pay_s) / np.timedelta64(1, "h")).astype(np.float64)
    obs_h_all = np.where(event_all, y_arr, censor_h)

    age_days = np.maximum(censor_h / 24.0, 0.0)
    r_all = np.exp(-np.log(2.0) * age_days / half_life_days)

    w_km_full = np.zeros(len(y_arr), dtype=np.float64)
    m_tail_map: dict[str, float] = {}

    for g in sorted(np.unique(lsp_arr).tolist()):
        mg = lsp_arr == g
        obs_g = obs_h_all[mg]
        ev_g = event_all[mg]
        r_g = r_all[mg]

        t_bin = np.round(obs_g / bin_hours).astype(np.int64)
        uniq_t, inv = np.unique(t_bin, return_inverse=True)
        m = len(uniq_t)

        d_w = np.bincount(inv[ev_g], weights=r_g[ev_g], minlength=m)
        c_w = np.bincount(inv[~ev_g], weights=r_g[~ev_g], minlength=m)
        tot_w = d_w + c_w

        at_risk = np.cumsum(tot_w[::-1])[::-1]
        hazard = np.where(at_risk > 1e-12, d_w / np.maximum(at_risk, 1e-12), 0.0)
        surv = np.cumprod(np.clip(1.0 - hazard, 0.0, 1.0))

        surv_prev = np.empty(m, dtype=np.float64)
        surv_prev[0] = 1.0
        surv_prev[1:] = surv[:-1]
        delta_s = surv_prev - surv

        w_g = np.zeros(len(obs_g), dtype=np.float64)
        inv_ev = inv[ev_g]
        w_g[ev_g] = delta_s[inv_ev] * (r_g[ev_g] / np.maximum(d_w[inv_ev], 1e-15))

        w_km_full[mg] = w_g
        m_tail_map[g] = float(surv[-1])

    w_km_obs = w_km_full[event_all]
    return w_km_obs, m_tail_map


def _find_min_s_logt_weighted(
    yp: np.ndarray,
    yp_m24: np.ndarray,
    w_km: np.ndarray,
    m_tail: float,
    mu_cal: np.ndarray,
    sig_cal: np.ndarray,
    low_g: np.ndarray,
    high_g: np.ndarray,
    rho: float,
    r_target: float,
    s_target: float,
    df: float,
) -> tuple[float, float] | None:
    """在 Stute KM 概率测度下二分求满足双 SLA 约束的最小拉格朗日总乘子 S。"""
    w_sum = max(float(np.sum(w_km)), 1e-12)

    def is_feasible(t_pred: np.ndarray) -> bool:
        r_est = float(np.sum(w_km[yp <= t_pred]))
        s_est = m_tail + float(np.sum(w_km[yp_m24 > t_pred]))
        return (r_est >= r_target) and (s_est <= s_target)

    s_hi = 4000.0
    feasible = False
    for _ in range(9):
        t_hi = _solve_clop_logt(
            mu_cal, sig_cal, (1.0 - rho) * s_hi, rho * s_hi, low_g, high_g, df=df
        )
        if is_feasible(t_hi):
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
        if is_feasible(t_mid):
            hi_log = 0.5 * (lo_log + hi_log)
        else:
            lo_log = 0.5 * (lo_log + hi_log)

    s_opt = float(np.exp(hi_log))
    t_opt = _solve_clop_logt(
        mu_cal, sig_cal, (1.0 - rho) * s_opt, rho * s_opt, low_g, high_g, df=df
    )
    w_mean = float(np.sum(w_km * t_opt) / w_sum)
    return s_opt, w_mean


def fit_clop_v4_km(
    y_true_obs: np.ndarray,
    lag_obs: np.ndarray,
    q50_obs: np.ndarray,
    q90_obs: np.ndarray,
    q97_obs: np.ndarray,
    lsp_obs: np.ndarray,
    w_km_obs: np.ndarray,
    m_tail_map: dict[str, float],
    eval_lsp_counts: dict[str, int],
    surge_eff_obs: np.ndarray | None = None,
    oof_mask_obs: np.ndarray | None = None,
    surge_gamma: float = 0.35,
    df: float = 5.0,
    floor_z: float = 0.15,
    cap_z: float = 3.5,
    neg_loc_shrink: float = 0.20,
    base_drift_on: float = 0.009,
    base_drift_sev: float = 0.0085,
) -> dict[str, Any]:
    """Stute KM-Weighted CLOP-v4 校准器（含严格袋外离散度 scale_oof 兜底）。"""
    y_post = np.maximum(np.asarray(y_true_obs, dtype=np.float64) - np.asarray(lag_obs, dtype=np.float64), 1.0)
    lsp_arr = np.asarray(lsp_obs, dtype=str)
    w_arr = np.asarray(w_km_obs, dtype=np.float64)
    mu_raw, sig_raw = extract_logt_params(q50_obs, q90_obs, q97_obs, df=df)

    if surge_eff_obs is not None and surge_gamma > 0.0:
        s_mult = 1.0 + surge_gamma * np.log(np.clip(np.asarray(surge_eff_obs, dtype=np.float64), 1.0, 4.0))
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
        wg = w_arr[m]
        mu0 = mu_raw[m]
        sig0 = sig_raw[m]
        sm = s_mult[m]
        m_tail = float(m_tail_map.get(g, 0.0))

        w_sum = max(float(np.sum(wg)), 1e-12)
        w_sq_sum = max(float(np.sum(wg * wg)), 1e-15)
        n_eff = float((w_sum * w_sum) / w_sq_sum)
        n_eval = int(eval_lsp_counts.get(g, int(m.sum())))
        share_g = n_eval / total_eval

        oof_w_pct = (
            float(np.sum(wg[oof_mask_obs[m]]) / w_sum * 100.0)
            if oof_mask_obs is not None
            else 100.0
        )

        # 1. KM 加权标准化对数残差校准（用严格袋外子集兜底离散度 scale_g，防止早期入训样本残差偏窄）
        z_emp = (np.log(yp) - mu0) / sig0
        raw_loc = weighted_quantile(z_emp, wg, 0.50)
        q95_z = weighted_quantile(z_emp, wg, 0.95)
        loc_g = raw_loc if raw_loc >= 0.0 else raw_loc * neg_loc_shrink
        scale_km = (q95_z - raw_loc) / t95
        if oof_mask_obs is not None and np.sum(oof_mask_obs[m]) >= 100:
            m_oof = oof_mask_obs[m]
            z_oof = z_emp[m_oof]
            w_oof = wg[m_oof]
            scale_oof = (
                weighted_quantile(z_oof, w_oof, 0.95)
                - weighted_quantile(z_oof, w_oof, 0.50)
            ) / t95
            scale_g = float(np.clip(max(scale_km, scale_oof), 0.70, 2.40))
        else:
            scale_g = float(np.clip(scale_km, 0.70, 2.40))

        mu_cal = mu0 + loc_g * sig0
        sig_cal = np.clip(sig0 * scale_g * sm, 0.06, 1.10)

        low_g = np.maximum(np.exp(mu_cal + floor_z * sig_cal), 10.0)
        high_g = np.minimum(np.exp(mu_cal + cap_z * sig_cal), 780.0)
        high_g = np.maximum(high_g, low_g + 1.0)

        n_obs = len(yp)
        if n_obs > SEARCH_SUBSAMPLE:
            sub_idx = rng.choice(n_obs, size=SEARCH_SUBSAMPLE, replace=False)
            yp_s, mu_s, sig_s, lo_s, hi_s = (
                yp[sub_idx], mu_cal[sub_idx], sig_cal[sub_idx], low_g[sub_idx], high_g[sub_idx]
            )
            w_s = wg[sub_idx] * (w_sum / max(float(np.sum(wg[sub_idx])), 1e-12))
        else:
            yp_s, mu_s, sig_s, lo_s, hi_s, w_s = yp, mu_cal, sig_cal, low_g, high_g, wg
        yp_s_m24 = yp_s - SEVERE_THRESHOLD_HOURS

        # 2. Pass-1 导频对偶求解 -> 包络定理精确估计条件边际代价 c_dual
        pilot_s_target = max(0.025, m_tail + 0.004)
        pilot_r_target = min(0.905, 1.0 - m_tail - 0.01)
        pilot_res = _find_min_s_logt_weighted(
            yp_s, yp_s_m24, w_s, m_tail, mu_s, sig_s, lo_s, hi_s,
            rho=0.80, r_target=pilot_r_target, s_target=pilot_s_target, df=df
        )
        c_dual = float(np.clip(pilot_res[0], 250.0, 4000.0)) if pilot_res is not None else 900.0

        tail_ratio = weighted_quantile(yp, wg, 0.97) / max(weighted_quantile(yp, wg, 0.50), 20.0)
        tail_mult = float(np.clip(tail_ratio / 1.85, 0.85, 2.25))

        se_on = np.sqrt(ONTIME_TARGET * (1.0 - ONTIME_TARGET) * (1.0 / max(n_eff, 100.0) + 1.0 / max(n_eval, 1)))
        se_sev = np.sqrt(SEVERE_TARGET * (1.0 - SEVERE_TARGET) * (1.0 / max(n_eff, 100.0) + 1.0 / max(n_eval, 1)))
        sig_on = np.sqrt(se_on ** 2 + (base_drift_on * tail_mult) ** 2)
        sig_sev = np.sqrt(se_sev ** 2 + (base_drift_sev * tail_mult) ** 2)

        alpha_nv = 500.0 / (500.0 + share_g * c_dual)
        z_nv = float(norm.ppf(alpha_nv))

        r_target = float(np.clip(ONTIME_TARGET + z_nv * sig_on, 0.903, min(0.965, 1.0 - m_tail - 0.006)))
        s_target = float(np.clip(SEVERE_TARGET - z_nv * sig_sev, max(0.005, m_tail + 0.003), 0.0275))

        # 3. Pass-2 搜索最优 rho 并在 100% 全量组样本上精确二分求解
        best_rho = 0.85
        best_sub_mean = np.inf
        best_sub_s = 1000.0
        for rho in rho_grid:
            res = _find_min_s_logt_weighted(
                yp_s, yp_s_m24, w_s, m_tail, mu_s, sig_s, lo_s, hi_s,
                rho=rho, r_target=r_target, s_target=s_target, df=df
            )
            if res is not None and res[1] < best_sub_mean:
                best_sub_s, best_sub_mean = res
                best_rho = rho

        if n_obs > SEARCH_SUBSAMPLE:
            full_res = _find_min_s_logt_weighted(
                yp, yp - SEVERE_THRESHOLD_HOURS, wg, m_tail, mu_cal, sig_cal, low_g, high_g,
                rho=best_rho, r_target=r_target, s_target=s_target, df=df
            )
            s_final, mean_final = full_res if full_res is not None else (best_sub_s, best_sub_mean)
        else:
            s_final, mean_final = best_sub_s, best_sub_mean

        params[g] = {
            "m_tail": m_tail,
            "n_eff": n_eff,
            "oof_w_pct": oof_w_pct,
            "raw_loc": raw_loc,
            "loc_g": loc_g,
            "scale_g": scale_g,
            "c_dual": c_dual,
            "rho": best_rho,
            "alpha": (1.0 - best_rho) * s_final,
            "beta": best_rho * s_final,
            "r_target_pct": r_target * 100.0,
            "s_target_pct": s_target * 100.0,
            "w_eval_pct": share_g * 100.0,
            "cal_mean_post": mean_final,
        }

    return {
        "df": df,
        "surge_gamma": surge_gamma,
        "floor_z": floor_z,
        "cap_z": cap_z,
        "params": params,
    }


def print_clop_v4_summary(calibrator: dict[str, Any], title: str = "Stute KM-Weighted CLOP-v4") -> None:
    rows = [{"lsp": g, **p} for g, p in calibrator["params"].items()]
    df = pd.DataFrame(rows).sort_values("w_eval_pct", ascending=False)
    print(f"\n--- {title} [df={calibrator['df']}, floor_z={calibrator['floor_z']}, gamma={calibrator['surge_gamma']}] ---")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))