from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm

from calibration import apply_dual_sla_cqr, fit_dual_sla_cqr
from config import MODEL_DIR, ONTIME_TARGET, SEVERE_TARGET, SEVERE_THRESHOLD_HOURS
from metrics import evaluate_predictions

INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)
Z90 = float(norm.ppf(0.90))  # 1.28155
Z97 = float(norm.ppf(0.97))  # 1.88079


def _normal_pdf(z: np.ndarray) -> np.ndarray:
    return INV_SQRT_2PI * np.exp(-0.5 * z * z)


def _extract_raw_lognormal(
    q50: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """由分位预测反推单包裹对数正态初始位置 mu 与尾部尺度 sigma。"""
    l50 = np.log(np.maximum(q50, 5.0))
    l90 = np.log(np.maximum(q90, q50 + 1e-3))
    l97 = np.log(np.maximum(q97, q90 + 1e-3))
    sig90 = (l90 - l50) / Z90
    sig97 = (l97 - l50) / Z97
    sigma = np.clip(0.35 * sig90 + 0.65 * sig97, 0.08, 0.90)
    return l50.astype(np.float64), sigma.astype(np.float64)


def _solve_clop_post_issue(
    mu: np.ndarray,
    sigma: np.ndarray,
    alpha: float,
    beta: float,
    low: np.ndarray,
    high: np.ndarray,
    n_iter: int = 14,
) -> np.ndarray:
    """
    严格凸优化求解单包裹最优 post-issue 承诺时长：
      min_{t in [low, high]}  t - alpha * F(t) + beta * (1 - F(t + 24))
    当 low >= exp(mu) 时，marginal_gain(t) = alpha * f(t) + beta * f(t + 24) 严格递减，
    二分法 14 步即可求得全局唯一最优解（误差 < 0.03h）。
    """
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
    # 边界直接锁定
    hi = np.where(g_lo <= 1.0, lo, hi)
    lo = np.where(g_hi >= 1.0, hi, lo)

    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        need_higher = marginal_gain(mid) > 1.0
        lo = np.where(need_higher, mid, lo)
        hi = np.where(need_higher, hi, mid)
    return 0.5 * (lo + hi)


def fit_clop_calibrator(
    y_true: np.ndarray,
    lag: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
    lsp: np.ndarray,
    eval_lsp_counts: dict[str, int],
    surge_24h: np.ndarray | None = None,
    surge_gamma: float = 0.35,
    floor_z: float = 0.0,
    cap_z: float = 3.0,
    base_drift_on: float = 0.008,
    base_drift_sev: float = 0.006,
) -> dict[str, Any]:
    """
    有界拉格朗日最优风险分配校准器 (Bounded Constrained Lagrangian Optimal Promise, CLOP)。
    - floor_z=0.0 表示每个包裹承诺不低于其校准后中位数 q50（严格合乎业务直觉，零极端 hack）；
    - floor_z=0.25 表示不低于 q60；
    - 先在 Calib 上校准每组对数正态 (loc_g, scale_g)，再在经验双 SLA 可行域内求最小均值对应的 (alpha_g, beta_g)。
    """
    y_post = np.maximum(np.asarray(y_true, dtype=np.float64) - np.asarray(lag, dtype=np.float64), 1.0)
    lsp_arr = np.asarray(lsp, dtype=str)
    mu_raw, sig_raw = _extract_raw_lognormal(q50, q90, q97)

    if surge_24h is not None and surge_gamma > 0.0:
        s_mult = 1.0 + surge_gamma * np.log(np.clip(np.asarray(surge_24h, dtype=np.float64), 1.0, 4.0))
    else:
        s_mult = np.ones(len(y_post), dtype=np.float64)

    total_eval = max(sum(eval_lsp_counts.values()), 1)
    groups = sorted(np.unique(lsp_arr).tolist())
    params: dict[str, dict[str, float]] = {}

    rho_grid = [0.0, 0.25, 0.50, 0.70, 0.85, 0.93, 0.98, 1.0]

    for g in groups:
        m = lsp_arr == g
        yp = y_post[m]
        mu0 = mu_raw[m]
        sig0 = sig_raw[m]
        sm = s_mult[m]
        n_cal = int(m.sum())
        n_eval = int(eval_lsp_counts.get(g, n_cal))
        w_g = n_eval / total_eval

        # 1. 经验校准该服务商的标准化对数残差分布
        z_emp = (np.log(yp) - mu0) / sig0
        loc_g = float(np.median(z_emp))
        scale_g = float(
            np.clip((np.quantile(z_emp, 0.95) - loc_g) / 1.64485, 0.65, 2.20)
        )

        mu_cal = mu0 + loc_g * sig0
        sig_cal = np.clip(sig0 * scale_g * sm, 0.08, 1.20)

        low_g = np.maximum(np.exp(mu_cal + floor_z * sig_cal), 10.0)
        high_g = np.minimum(np.exp(mu_cal + cap_z * sig_cal), 750.0)
        high_g = np.maximum(high_g, low_g + 1.0)

        # 2. 非对称报童安全目标 (r_target, s_target)
        tail_ratio = float(np.quantile(yp, 0.97) / max(np.quantile(yp, 0.50), 20.0))
        tail_mult = float(np.clip(tail_ratio / 1.85, 0.85, 2.20))

        se_on = np.sqrt(ONTIME_TARGET * (1.0 - ONTIME_TARGET) * (1.0 / n_cal + 1.0 / max(n_eval, 1)))
        se_sev = np.sqrt(SEVERE_TARGET * (1.0 - SEVERE_TARGET) * (1.0 / n_cal + 1.0 / max(n_eval, 1)))
        sig_on = np.sqrt(se_on ** 2 + (base_drift_on * tail_mult) ** 2)
        sig_sev = np.sqrt(se_sev ** 2 + (base_drift_sev * tail_mult) ** 2)

        c_on = max((np.quantile(yp, 0.92) - np.quantile(yp, 0.88)) / 0.04, 60.0)
        c_sev = max((np.quantile(yp, 0.98) - np.quantile(yp, 0.96)) / 0.02, 120.0)

        alpha_nv_on = 500.0 / (500.0 + w_g * c_on)
        alpha_nv_sev = 500.0 / (500.0 + w_g * c_sev)

        r_target = float(np.clip(ONTIME_TARGET + norm.ppf(alpha_nv_on) * sig_on, 0.903, 0.965))
        s_target = float(np.clip(SEVERE_TARGET - norm.ppf(alpha_nv_sev) * sig_sev, 0.006, 0.0275))

        # 3. 扫描影子价格比例 rho，对每个 rho 二分求满足双约束的最小总乘子 S
        yp_m24 = yp - SEVERE_THRESHOLD_HOURS
        best_mean = np.inf
        best_alpha = 500.0
        best_beta = 500.0

        for rho in rho_grid:
            s_hi = 5000.0
            feasible = False
            for _ in range(10):
                t_hi = _solve_clop_post_issue(
                    mu_cal, sig_cal, (1.0 - rho) * s_hi, rho * s_hi, low_g, high_g
                )
                if np.mean(yp <= t_hi) >= r_target and np.mean(yp_m24 > t_hi) <= s_target:
                    feasible = True
                    break
                s_hi *= 3.0
            if not feasible:
                continue

            lo_log = np.log(10.0)
            hi_log = np.log(s_hi)
            for _ in range(16):
                mid_s = float(np.exp(0.5 * (lo_log + hi_log)))
                t_mid = _solve_clop_post_issue(
                    mu_cal, sig_cal, (1.0 - rho) * mid_s, rho * mid_s, low_g, high_g
                )
                if np.mean(yp <= t_mid) >= r_target and np.mean(yp_m24 > t_mid) <= s_target:
                    hi_log = 0.5 * (lo_log + hi_log)
                else:
                    lo_log = 0.5 * (lo_log + hi_log)

            s_opt = float(np.exp(hi_log))
            a_opt = (1.0 - rho) * s_opt
            b_opt = rho * s_opt
            t_opt = _solve_clop_post_issue(mu_cal, sig_cal, a_opt, b_opt, low_g, high_g)
            m_opt = float(np.mean(t_opt))
            if m_opt < best_mean:
                best_mean = m_opt
                best_alpha = a_opt
                best_beta = b_opt

        params[g] = {
            "loc_g": loc_g,
            "scale_g": scale_g,
            "alpha": best_alpha,
            "beta": best_beta,
            "r_target_pct": r_target * 100.0,
            "s_target_pct": s_target * 100.0,
            "w_eval_pct": w_g * 100.0,
            "cal_mean_post": best_mean,
        }

    return {
        "surge_gamma": surge_gamma,
        "floor_z": floor_z,
        "cap_z": cap_z,
        "params": params,
    }


def apply_clop_calibrator(
    lag: np.ndarray,
    q50: np.ndarray,
    q90: np.ndarray,
    q97: np.ndarray,
    lsp: np.ndarray,
    calibrator: dict[str, Any],
    surge_24h: np.ndarray | None = None,
    log_level_align: dict[str, float] | None = None,
) -> np.ndarray:
    lag_arr = np.asarray(lag, dtype=np.float64)
    lsp_arr = np.asarray(lsp, dtype=str)
    mu_raw, sig_raw = _extract_raw_lognormal(q50, q90, q97)

    surge_gamma = float(calibrator["surge_gamma"])
    floor_z = float(calibrator["floor_z"])
    cap_z = float(calibrator["cap_z"])

    if surge_24h is not None and surge_gamma > 0.0:
        s_mult = 1.0 + surge_gamma * np.log(np.clip(np.asarray(surge_24h, dtype=np.float64), 1.0, 4.0))
    else:
        s_mult = np.ones(len(lag_arr), dtype=np.float64)

    out_post = np.empty(len(lag_arr), dtype=np.float64)
    for g, p in calibrator["params"].items():
        m = lsp_arr == g
        if not np.any(m):
            continue
        align = float(log_level_align.get(g, 0.0)) if log_level_align else 0.0
        mu_cal = mu_raw[m] + align + p["loc_g"] * sig_raw[m]
        sig_cal = np.clip(sig_raw[m] * p["scale_g"] * s_mult[m], 0.08, 1.20)
        low_g = np.maximum(np.exp(mu_cal + floor_z * sig_cal), 10.0)
        high_g = np.minimum(np.exp(mu_cal + cap_z * sig_cal), 750.0)
        high_g = np.maximum(high_g, low_g + 1.0)
        out_post[m] = _solve_clop_post_issue(
            mu_cal, sig_cal, p["alpha"], p["beta"], low_g, high_g
        )

    return lag_arr + out_post


def main() -> None:
    t0 = time.time()
    v1_dir = MODEL_DIR / "v1_local"
    cal = np.load(v1_dir / "calib_quantiles_v1.npz", allow_pickle=True)
    ho = np.load(v1_dir / "holdout_quantiles_v1.npz", allow_pickle=True)

    y_cal, lag_cal, lsp_cal, surge_cal = cal["y_true"], cal["lag"], cal["lsp"].astype(str), cal["surge_24h"]
    q50_c, q90_c, q97_c = cal["q50"], cal["q90"], cal["q97"]

    y_ho, lag_ho, lsp_ho, surge_ho = ho["y_true"], ho["lag"], ho["lsp"].astype(str), ho["surge_24h"]
    q50_s1, q90_s1, q97_s1 = ho["q50_s1"], ho["q90_s1"], ho["q97_s1"]
    q50_s2, q90_s2, q97_s2 = ho["q50_s2"], ho["q90_s2"], ho["q97_s2"]

    hold_counts = pd.Series(lsp_ho).value_counts().to_dict()

    # 1. 诊断 Stage1 vs Stage2 在无标签 Holdout 上的逐服务商预测水平差（揭示错位根因）
    print("\n--- 诊断：Stage1 vs Stage2 在 Holdout 上的原始分位水平对比（无标签）---")
    shift_rows = []
    log_align_s2: dict[str, float] = {}
    for g in sorted(hold_counts.keys()):
        m = lsp_ho == g
        m50_1, m50_2 = float(np.mean(q50_s1[m])), float(np.mean(q50_s2[m]))
        m97_1, m97_2 = float(np.mean(q97_s1[m])), float(np.mean(q97_s2[m]))
        # 无标签对数中位差（用于把 Stage1 校准器无错位迁移到 Stage2）
        log_align_s2[g] = float(np.median(np.log(q50_s1[m]) - np.log(q50_s2[m])))
        shift_rows.append(
            {
                "lsp": g,
                "s1_q50": m50_1,
                "s2_q50": m50_2,
                "diff_q50": m50_2 - m50_1,
                "s1_q97": m97_1,
                "s2_q97": m97_2,
                "diff_q97": m97_2 - m97_1,
            }
        )
    print(pd.DataFrame(shift_rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    rows = []

    # 2. 打印 Stage1 + 2param_NV (88.117) 的完整 8 服务商明细
    cal_cqr = fit_dual_sla_cqr(
        y_cal, lag_cal, q50_c, q90_c, q97_c, lsp_cal, hold_counts,
        surge_24h=surge_cal, surge_gamma=0.40, mode="2param_newsvendor"
    )
    pred_s1_cqr = apply_dual_sla_cqr(
        lag_ho, q50_s1, q90_s1, q97_s1, lsp_ho, cal_cqr, surge_24h=surge_ho
    )
    r_s1_cqr = evaluate_predictions(
        y_ho, pred_s1_cqr, lsp_ho, lag=lag_ho, verbose=True,
        title="[Baseline] Stage1 + 2param_NV CQR (v1 best)"
    )
    rows.append(("Stage1 + 2param_NV CQR", r_s1_cqr))

    # 3. 对比有界拉格朗日最优风险分配 (CLOP)：不同业务下界 + Stage1 / 对齐 Stage2
    for label, floor_z, gamma, use_s2, align in [
        ("Stage1 + CLOP (floor>=q50, g=0.35)", 0.00, 0.35, False, None),
        ("Stage1 + CLOP (floor>=q60, g=0.35)", 0.25, 0.35, False, None),
        ("Stage2(aligned) + CLOP (floor>=q50, g=0.35)", 0.00, 0.35, True, log_align_s2),
        ("Stage2(aligned) + CLOP (floor>=q60, g=0.35)", 0.25, 0.35, True, log_align_s2),
        ("Blend(S1+S2_aligned) + CLOP (floor>=q50)", 0.00, 0.35, "blend", log_align_s2),
    ]:
        clop_cal = fit_clop_calibrator(
            y_cal, lag_cal, q50_c, q90_c, q97_c, lsp_cal, hold_counts,
            surge_24h=surge_cal, surge_gamma=gamma, floor_z=floor_z
        )
        if use_s2 == "blend":
            # 在无标签对齐空间融合 S1 与 S2 分位数
            scale_s2 = np.array([np.exp(log_align_s2[g]) for g in lsp_ho])
            q50_u = 0.5 * q50_s1 + 0.5 * (q50_s2 * scale_s2)
            q90_u = 0.5 * q90_s1 + 0.5 * (q90_s2 * scale_s2)
            q97_u = 0.5 * q97_s1 + 0.5 * (q97_s2 * scale_s2)
            pred = apply_clop_calibrator(lag_ho, q50_u, q90_u, q97_u, lsp_ho, clop_cal, surge_24h=surge_ho)
        elif use_s2:
            pred = apply_clop_calibrator(
                lag_ho, q50_s2, q90_s2, q97_s2, lsp_ho, clop_cal,
                surge_24h=surge_ho, log_level_align=align
            )
        else:
            pred = apply_clop_calibrator(lag_ho, q50_s1, q90_s1, q97_s1, lsp_ho, clop_cal, surge_24h=surge_ho)

        res = evaluate_predictions(
            y_ho, pred, lsp_ho, lag=lag_ho, verbose=(label == "Stage2(aligned) + CLOP (floor>=q50, g=0.35)"),
            title=label
        )
        rows.append((label, res))

    print(f"\n================ 零重训后处理对比总表 (耗时 {time.time() - t0:.1f}s) ================")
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