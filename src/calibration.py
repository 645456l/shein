from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import ONTIME_TARGET, SEVERE_TARGET, SEVERE_THRESHOLD_HOURS


def compute_recency_ipcw_weights(
    pay_time_all_paid: pd.Series,
    pay_time_obs: pd.Series,
    y_total_obs: np.ndarray,
    cutoff_ts: pd.Timestamp,
    half_life_days: float = 28.0,
    min_surv: float = 0.25,
) -> np.ndarray:
    """时间衰减 + 逆删失概率权重 (Recency-Weighted IPCW)，消除右删失对长尾分位数的低估。"""
    cutoff_sec = np.datetime64(cutoff_ts, "s")
    c_all_h = (cutoff_sec - pay_time_all_paid.to_numpy(dtype="datetime64[s]")) / np.timedelta64(1, "h")
    c_obs_h = (cutoff_sec - pay_time_obs.to_numpy(dtype="datetime64[s]")) / np.timedelta64(1, "h")

    decay = np.log(2.0) / (half_life_days * 24.0)
    r_all = np.exp(-decay * np.maximum(c_all_h, 0.0))
    r_obs = np.exp(-decay * np.maximum(c_obs_h, 0.0))

    order = np.argsort(c_all_h)
    c_sorted = c_all_h[order]
    r_sorted = r_all[order]
    r_total = float(r_sorted.sum())

    pref = np.empty(len(r_sorted) + 1, dtype=np.float64)
    pref[0] = 0.0
    np.cumsum(r_sorted, out=pref[1:])

    idx = np.searchsorted(c_sorted, y_total_obs, side="left")
    surv_prob = (r_total - pref[idx]) / max(r_total, 1e-12)
    surv_clipped = np.maximum(surv_prob, min_surv)

    w = r_obs / surv_clipped
    w = w / np.mean(w)
    return w.astype(np.float32)


def compute_effective_scale(
    q50: np.ndarray,
    q90: np.ndarray,
    surge_24h: np.ndarray | None = None,
    surge_gamma: float = 0.40,
) -> np.ndarray:
    """
    异方差 + 排队拥堵弹性条件尺度：
      s_eff = clip(q90 - q50, 6.0, 150.0) * (1 + surge_gamma * ln(clip(surge_24h, 1.0, 4.0)))
    专门补偿放量期（如 LSP_0007 +32%、LSP_0001 +300%）sign_win 校准窗的乐观偏差。
    """
    base_s = np.clip(q90 - q50, 6.0, 150.0).astype(np.float64)
    if surge_24h is None or surge_gamma <= 0.0:
        return base_s
    s_clipped = np.clip(np.asarray(surge_24h, dtype=np.float64), 1.0, 4.0)
    mult = 1.0 + surge_gamma * np.log(s_clipped)
    return base_s * mult


def fit_dual_sla_cqr(
    y_true: np.ndarray,
    lag: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
    lsp: np.ndarray,
    eval_lsp_counts: dict[str, int],
    surge_24h: np.ndarray | None = None,
    surge_gamma: float = 0.40,
    mode: str = "2param_newsvendor",
    base_drift_on: float = 0.008,
    base_drift_sev: float = 0.006,
) -> dict[str, Any]:
    """8 服务商 Surge-Aware Dual-SLA 共形分位数校准器。"""
    y_arr = np.asarray(y_true, dtype=np.float64)
    lag_arr = np.asarray(lag, dtype=np.float64)
    q50_arr = np.asarray(q50, dtype=np.float64)
    q90_arr = np.asarray(q90, dtype=np.float64)
    q97_arr = np.asarray(q97, dtype=np.float64)
    lsp_arr = np.asarray(lsp, dtype=str)

    s_arr = compute_effective_scale(q50_arr, q90_arr, surge_24h=surge_24h, surge_gamma=surge_gamma)
    b90_arr = lag_arr + q90_arr
    b97_arr = lag_arr + q97_arr - SEVERE_THRESHOLD_HOURS
    b_base_arr = np.maximum(b90_arr, b97_arr)

    total_eval = max(sum(eval_lsp_counts.values()), 1)
    groups = sorted(np.unique(lsp_arr).tolist())
    params: dict[str, dict[str, float]] = {}

    for g in groups:
        m = lsp_arr == g
        yg = y_arr[m]
        sg = s_arr[m]
        b90 = b90_arr[m]
        b97 = b97_arr[m]
        b_base = b_base_arr[m]
        n_cal = int(m.sum())
        n_eval = int(eval_lsp_counts.get(g, n_cal))
        w_g = n_eval / total_eval

        u_on = (yg - b_base) / sg
        u_sev = (yg - SEVERE_THRESHOLD_HOURS - b_base) / sg

        if "fixed" in mode:
            r_target = ONTIME_TARGET
            s_target = SEVERE_TARGET
        else:
            # 尾部离散度因子：对长尾剧烈波动的服务商（如 LSP_0004）自动放大非平稳漂移不确定度
            tail_ratio = float(np.quantile(yg, 0.97) / max(np.quantile(yg, 0.50), 20.0))
            tail_mult = float(np.clip(tail_ratio / 1.85, 0.85, 2.20))

            se_on = np.sqrt(ONTIME_TARGET * (1.0 - ONTIME_TARGET) * (1.0 / n_cal + 1.0 / max(n_eval, 1)))
            se_sev = np.sqrt(SEVERE_TARGET * (1.0 - SEVERE_TARGET) * (1.0 / n_cal + 1.0 / max(n_eval, 1)))
            sig_on = np.sqrt(se_on ** 2 + (base_drift_on * tail_mult) ** 2)
            sig_sev = np.sqrt(se_sev ** 2 + (base_drift_sev * tail_mult) ** 2)

            mean_sg = float(np.mean(sg))
            c_on = max((np.quantile(u_on, 0.92) - np.quantile(u_on, 0.88)) / 0.04 * mean_sg, 60.0)
            c_sev = max((np.quantile(u_sev, 0.98) - np.quantile(u_sev, 0.96)) / 0.02 * mean_sg, 120.0)

            alpha_on = 500.0 / (500.0 + w_g * c_on)
            alpha_sev = 500.0 / (500.0 + w_g * c_sev)

            r_target = float(np.clip(ONTIME_TARGET + norm.ppf(alpha_on) * sig_on, 0.903, 0.965))
            s_target = float(np.clip(SEVERE_TARGET - norm.ppf(alpha_sev) * sig_sev, 0.006, 0.0275))

        lam_on = float(np.quantile(u_on, r_target))
        lam_sev = float(np.quantile(u_sev, 1.0 - s_target))
        lam_star = max(lam_on, lam_sev)

        best_d1 = lam_star
        best_d2 = lam_star
        best_mean = float(np.mean(b_base + lam_star * sg))

        if mode.startswith("2param"):
            u90_only = (yg - b90) / sg
            u97_only = (yg - SEVERE_THRESHOLD_HOURS - b97) / sg
            d2_ref = float(np.quantile(u97_only, 1.0 - s_target))
            d1_hi_base = max(float(np.quantile(u90_only, r_target)), lam_star) + 0.3

            d2_grid = np.linspace(d2_ref - 1.2, max(d2_ref, lam_star) + 0.3, 45)
            y_m24 = yg - SEVERE_THRESHOLD_HOURS

            for d2 in d2_grid:
                t97 = b97 + d2 * sg
                hi = d1_hi_base
                t_hi = np.maximum(b90 + hi * sg, t97)
                if np.mean(yg <= t_hi) < r_target or np.mean(y_m24 > t_hi) > s_target:
                    hi = hi + 2.5
                    t_hi = np.maximum(b90 + hi * sg, t97)
                    if np.mean(yg <= t_hi) < r_target or np.mean(y_m24 > t_hi) > s_target:
                        continue

                lo = -3.0
                t_lo = np.maximum(b90 + lo * sg, t97)
                if np.mean(yg <= t_lo) >= r_target and np.mean(y_m24 > t_lo) <= s_target:
                    cand_d1 = lo
                else:
                    for _ in range(14):
                        mid = 0.5 * (lo + hi)
                        t_mid = np.maximum(b90 + mid * sg, t97)
                        if np.mean(yg <= t_mid) >= r_target and np.mean(y_m24 > t_mid) <= s_target:
                            hi = mid
                        else:
                            lo = mid
                    cand_d1 = hi

                cand_mean = float(np.mean(np.maximum(b90 + cand_d1 * sg, t97)))
                if cand_mean < best_mean:
                    best_mean = cand_mean
                    best_d1 = float(cand_d1)
                    best_d2 = float(d2)

        params[g] = {
            "delta1": best_d1,
            "delta2": best_d2,
            "lam_1p": lam_star,
            "r_target_pct": r_target * 100.0,
            "s_target_pct": s_target * 100.0,
            "w_eval_pct": w_g * 100.0,
            "cal_mean_pred": best_mean,
        }

    return {"mode": mode, "surge_gamma": surge_gamma, "params": params}


def apply_dual_sla_cqr(
    lag: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
    lsp: np.ndarray,
    calibrator: dict[str, Any],
    surge_24h: np.ndarray | None = None,
) -> np.ndarray:
    """将拟合好的 8 服务商 Surge-Aware CQR 校准参数应用到新样本。"""
    lag_arr = np.asarray(lag, dtype=np.float64)
    q50_arr = np.asarray(q50, dtype=np.float64)
    q90_arr = np.asarray(q90, dtype=np.float64)
    q97_arr = np.asarray(q97, dtype=np.float64)
    lsp_arr = np.asarray(lsp, dtype=str)

    surge_gamma = float(calibrator.get("surge_gamma", 0.0))
    s_arr = compute_effective_scale(q50_arr, q90_arr, surge_24h=surge_24h, surge_gamma=surge_gamma)
    b90_arr = lag_arr + q90_arr
    b97_arr = lag_arr + q97_arr - SEVERE_THRESHOLD_HOURS
    out = np.empty(len(lag_arr), dtype=np.float64)

    params = calibrator["params"]
    for g, p in params.items():
        m = lsp_arr == g
        if not np.any(m):
            continue
        out[m] = np.maximum(
            b90_arr[m] + p["delta1"] * s_arr[m],
            b97_arr[m] + p["delta2"] * s_arr[m],
        )

    out = np.maximum(out, lag_arr + 10.0)
    return out


def print_calibrator_summary(calibrator: dict[str, Any]) -> None:
    rows = []
    for g, p in calibrator["params"].items():
        rows.append({"lsp": g, **p})
    df = pd.DataFrame(rows).sort_values("w_eval_pct", ascending=False)
    print(
        f"\n--- Surge-Aware Dual-SLA CQR 校准参数 [{calibrator['mode']}, gamma={calibrator.get('surge_gamma', 0.0)}] ---"
    )
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))