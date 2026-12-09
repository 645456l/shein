from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from calibration import compute_recency_ipcw_weights
from clop_km_v4 import compute_stute_km_weights_per_lsp, fit_clop_v4_km, print_clop_v4_summary
from config import (
    CALIB_START,
    HOLDOUT_START,
    ID_COL,
    LSP_COL,
    MODEL_DIR,
    ONLINE_CUTOFF,
    PAY_TIME_COL,
    SIGN_TIME_COL,
    SUB_DIR,
    TARGET_COL,
    TEST_BASE_PARQUET,
    TRAIN_BASE_PARQUET,
)
from exp_v2_clop_opt import _align_and_blend_s1_s2, _blend_q, apply_clop_v3
from features import build_feature_dataset
from features_v2 import build_feature_dataset_v2
from metrics import evaluate_predictions, validate_submission
from nn_quantile import predict_nn_quantiles, train_nn_quantile_model
from train_v2_ensemble import (
    QUANTILES,
    _build_tail_lsp_weights,
    _get_surge_eff,
    _mature_train_masks,
    predict_lgb_suite_v2,
    train_lgb_suite_v2,
)

WINDOW_DAYS = 35
W_V1_BLEND = 0.30
SUB_FILENAME = "sub_final_v4_km_strict.csv"


def _build_or_load_calib35_cache(
    cache_path: Path,
    s1_cutoff_str: str,
    eval_cutoff_str: str,
    w_nn: float,
    reuse_cache: bool,
) -> dict[str, np.ndarray]:
    """
    在 s1_cutoff_str (如本地 09-03 / 线上 09-12) 上训练 Stage 1 (v1 LGB + v2 LGB + v2 RTX 5060 NN)，
    对 [eval_cutoff - 35d, eval_cutoff) 全部已签收样本输出 SuperBlend 预测并落盘缓存。
    """
    if reuse_cache and cache_path.exists():
        print(f"[Cache HIT] 直接复用已有 35d 校准队列缓存: {cache_path}")
        return dict(np.load(cache_path, allow_pickle=True))

    t0 = time.time()
    t_cal = pd.Timestamp(s1_cutoff_str)
    t_cut = pd.Timestamp(eval_cutoff_str)
    t_win_start = t_cut - pd.Timedelta(days=WINDOW_DAYS)

    # ---------- 1. v1 LGB (cutoff = s1_cutoff) ----------
    print(f"\n[Step 1/2] 构建 v1 特征并推理 35d 校准队列 (s1_cutoff={t_cal}, eval_cutoff={t_cut})")
    meta_v1, X_v1, _, cat_cols_v1 = build_feature_dataset(cutoff_ts_str=s1_cutoff_str, include_test=False)
    m_tr1, m_paid1 = _mature_train_masks(meta_v1, t_cal)
    m_sw = (meta_v1[SIGN_TIME_COL] >= t_cal) & (meta_v1[SIGN_TIME_COL] < t_cut)
    m_coh_obs = (
        (meta_v1[PAY_TIME_COL] >= t_win_start)
        & (meta_v1[PAY_TIME_COL] < t_cut)
        & (meta_v1[SIGN_TIME_COL] < t_cut)
    )

    w_tr1 = compute_recency_ipcw_weights(
        meta_v1.loc[m_paid1, PAY_TIME_COL],
        meta_v1.loc[m_tr1, PAY_TIME_COL],
        meta_v1.loc[m_tr1, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_cal,
        half_life_days=28.0,
        min_surv=0.40,
    )
    z_tr = np.log(np.maximum(meta_v1.loc[m_tr1, "post_issue_hours"].to_numpy(dtype=np.float64), 1.0)).astype(np.float32)
    z_val = np.log(np.maximum(meta_v1.loc[m_sw, "post_issue_hours"].to_numpy(dtype=np.float64), 1.0)).astype(np.float32)

    X_tr = X_v1.loc[m_tr1]
    X_val = X_v1.loc[m_sw]
    X_obs = X_v1.loc[m_coh_obs]

    v1_obs_dict = {}
    for alpha in QUANTILES:
        ts = time.time()
        params = {
            "objective": "quantile",
            "alpha": alpha,
            "metric": "quantile",
            "boosting_type": "gbdt",
            "learning_rate": 0.05,
            "num_leaves": 127,
            "max_depth": 10,
            "min_child_samples": 300,
            "subsample": 0.80,
            "subsample_freq": 1,
            "colsample_bytree": 0.80,
            "reg_alpha": 2.0,
            "reg_lambda": 5.0,
            "max_bin": 255,
            "n_jobs": 32,
            "random_state": 2026,
            "verbose": -1,
        }
        dtrain = lgb.Dataset(X_tr, label=z_tr, weight=w_tr1, categorical_feature=cat_cols_v1, free_raw_data=True)
        dval = lgb.Dataset(X_val, label=z_val, reference=dtrain, categorical_feature=cat_cols_v1, free_raw_data=True)
        booster = lgb.train(
            params, dtrain, num_boost_round=1200, valid_sets=[dval], valid_names=["calib"],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(300)],
        )
        b_iter = int(booster.best_iteration) if booster.best_iteration and booster.best_iteration > 0 else 300
        v1_obs_dict[alpha] = np.exp(booster.predict(X_obs, num_iteration=b_iter)).astype(np.float64)
        print(f"  [v1-S1-LGB] alpha={alpha:.2f} | trees={b_iter} | {time.time() - ts:.1f}s")
        del dtrain, dval, booster
        gc.collect()

    v1_obs = (
        v1_obs_dict[0.50],
        np.maximum(v1_obs_dict[0.90], v1_obs_dict[0.50]),
        np.maximum(v1_obs_dict[0.97], np.maximum(v1_obs_dict[0.90], v1_obs_dict[0.50])),
    )
    v1_ids = meta_v1.loc[m_coh_obs, ID_COL].astype(str).to_numpy()
    del meta_v1, X_v1, X_tr, X_val, X_obs
    gc.collect()

    # ---------- 2. v2 LGB + RTX 5060 NN (cutoff = s1_cutoff) ----------
    print(f"\n[Step 2/2] 构建 v2 特征并推理 35d 校准队列 (s1_cutoff={t_cal}, w_nn={w_nn})")
    meta_v2, X_v2, _, cat_cols_v2 = build_feature_dataset_v2(cutoff_ts_str=s1_cutoff_str, include_test=False)
    m_tr2, m_paid2 = _mature_train_masks(meta_v2, t_cal)
    m_sw2 = (meta_v2[SIGN_TIME_COL] >= t_cal) & (meta_v2[SIGN_TIME_COL] < t_cut)
    m_coh_all = (meta_v2[PAY_TIME_COL] >= t_win_start) & (meta_v2[PAY_TIME_COL] < t_cut)
    m_coh_obs2 = m_coh_all & (meta_v2[SIGN_TIME_COL] < t_cut)

    v2_ids = meta_v2.loc[m_coh_obs2, ID_COL].astype(str).to_numpy()
    assert np.array_equal(v1_ids, v2_ids), "v1 与 v2 在 35d 校准队列上样本顺序不一致！"

    w_base = compute_recency_ipcw_weights(
        meta_v2.loc[m_paid2, PAY_TIME_COL],
        meta_v2.loc[m_tr2, PAY_TIME_COL],
        meta_v2.loc[m_tr2, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_cal,
        half_life_days=28.0,
        min_surv=0.40,
    )
    w_tail = _build_tail_lsp_weights(w_base, meta_v2.loc[m_tr2, LSP_COL], power=0.25)
    y_post_tr = meta_v2.loc[m_tr2, "post_issue_hours"].to_numpy(dtype=np.float64)
    y_post_sw = meta_v2.loc[m_sw2, "post_issue_hours"].to_numpy(dtype=np.float64)

    lgb_s1, _ = train_lgb_suite_v2(
        X_v2.loc[m_tr2], y_post_tr, w_base, w_tail,
        X_v2.loc[m_sw2], y_post_sw, cat_cols_v2, stage_name="v2-S1-LGB"
    )
    lgb_obs = predict_lgb_suite_v2(lgb_s1, X_v2.loc[m_coh_obs2])
    del lgb_s1
    gc.collect()

    nn_s1, _ = train_nn_quantile_model(
        X_v2.loc[m_tr2], y_post_tr, w_tail, cat_cols_v2,
        X_val=X_v2.loc[m_sw2], y_post_val=y_post_sw,
        epochs=12, batch_size=8192, lr=2.0e-3, stage_name="v2-S1-NN"
    )
    nn_obs = predict_nn_quantiles(nn_s1, X_v2.loc[m_coh_obs2])
    del nn_s1
    gc.collect()

    v2_obs = _blend_q(lgb_obs, nn_obs, w_nn)
    sup_obs = _blend_q(v2_obs, v1_obs, W_V1_BLEND)

    # 标记每个已签收校准样本是否严格袋外（未进入 Stage 1 训练集）
    is_oof_obs = (~m_tr2.loc[m_coh_obs2]).to_numpy(dtype=bool)

    cache_dict = {
        # 全量 35d 队列（含未签收删失样本，用于计算精确 Stute KM 权重）
        "all_pay_sec": meta_v2.loc[m_coh_all, PAY_TIME_COL].to_numpy(dtype="datetime64[s]").astype("int64"),
        "all_sign_sec": meta_v2.loc[m_coh_all, SIGN_TIME_COL].to_numpy(dtype="datetime64[s]").astype("int64"),
        "all_y_true": meta_v2.loc[m_coh_all, TARGET_COL].to_numpy(dtype=np.float64),
        "all_lsp": meta_v2.loc[m_coh_all, LSP_COL].astype(str).to_numpy(),
        # 已签收子集（带 SuperBlend 预测与实时拥堵特征）
        "obs_y_true": meta_v2.loc[m_coh_obs2, TARGET_COL].to_numpy(dtype=np.float64),
        "obs_lag": meta_v2.loc[m_coh_obs2, "lag_hours"].to_numpy(dtype=np.float64),
        "obs_lsp": meta_v2.loc[m_coh_obs2, LSP_COL].astype(str).to_numpy(),
        "obs_surge": _get_surge_eff(meta_v2.loc[m_coh_obs2]),
        "obs_is_oof": is_oof_obs,
        "obs_q50": sup_obs[0],
        "obs_q90": sup_obs[1],
        "obs_q97": sup_obs[2],
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **cache_dict)
    print(
        f"[Cache SAVED] 35d 校准队列已缓存至 {cache_path} "
        f"(all={len(cache_dict['all_y_true']):,}, obs={len(cache_dict['obs_y_true']):,}, 耗时={(time.time() - t0)/60:.1f} min)"
    )
    del meta_v2, X_v2
    gc.collect()
    return cache_dict


def run_local(reuse_cache: bool) -> None:
    out_dir = MODEL_DIR / "v4_local"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "calib35_v4_local.npz"

    with open(MODEL_DIR / "v2_local" / "meta_v2.json", "r", encoding="utf-8") as f:
        w_nn = float(json.load(f).get("w_nn", 0.15))

    cache = _build_or_load_calib35_cache(
        cache_path=cache_path,
        s1_cutoff_str=CALIB_START,    # 2026-09-03
        eval_cutoff_str=HOLDOUT_START, # 2026-09-12
        w_nn=w_nn,
        reuse_cache=reuse_cache,
    )

    # 直接读取已保存的 Holdout SuperBlend（零 Stage 2 重训！）
    ho2 = np.load(MODEL_DIR / "v2_local" / "holdout_v2.npz", allow_pickle=True)
    ho1 = np.load(MODEL_DIR / "v1_local" / "holdout_quantiles_v1.npz", allow_pickle=True)
    y_ho, lag_ho, lsp_ho, surge_ho = ho2["y_true"], ho2["lag"], ho2["lsp"].astype(str), ho2["surge_eff"]
    hold_counts = pd.Series(lsp_ho).value_counts().to_dict()

    v2_s1 = _blend_q((ho2["lgb_s1_q50"], ho2["lgb_s1_q90"], ho2["lgb_s1_q97"]),
                     (ho2["nn_s1_q50"], ho2["nn_s1_q90"], ho2["nn_s1_q97"]), w_nn)
    v2_s2 = _blend_q((ho2["lgb_s2_q50"], ho2["lgb_s2_q90"], ho2["lgb_s2_q97"]),
                     (ho2["nn_s2_q50"], ho2["nn_s2_q90"], ho2["nn_s2_q97"]), w_nn)
    v2_bl = _align_and_blend_s1_s2(v2_s1, v2_s2, lsp_ho, w_s2=0.50)
    sup_ho = _blend_q(v2_bl, (ho1["q50_s1"], ho1["q90_s1"], ho1["q97_s1"]), W_V1_BLEND)

    pay_all = pd.Series(cache["all_pay_sec"].astype("datetime64[s]"))
    sign_all = pd.Series(cache["all_sign_sec"].astype("datetime64[s]"))
    t_cut = pd.Timestamp(HOLDOUT_START)

    rows = []
    best_a = float("inf")
    best_pack = None

    for hl in (4.5, 6.0, 8.0, 10.0):
        w_km_obs, m_tail = compute_stute_km_weights_per_lsp(
            pay_all, sign_all, cache["all_y_true"], cache["all_lsp"].astype(str),
            cutoff_ts=t_cut, half_life_days=hl,
        )
        cal_v4 = fit_clop_v4_km(
            y_true_obs=cache["obs_y_true"],
            lag_obs=cache["obs_lag"],
            q50_obs=cache["obs_q50"],
            q90_obs=cache["obs_q90"],
            q97_obs=cache["obs_q97"],
            lsp_obs=cache["obs_lsp"].astype(str),
            w_km_obs=w_km_obs,
            m_tail_map=m_tail,
            eval_lsp_counts=hold_counts,
            surge_eff_obs=cache["obs_surge"],
            oof_mask_obs=cache["obs_is_oof"].astype(bool),
            surge_gamma=0.35,
            df=5.0,
            floor_z=0.15,
            neg_loc_shrink=0.20,
        )
        pred_ho = apply_clop_v3(lag_ho, *sup_ho, lsp_ho, cal_v4, surge_eff=surge_ho)
        res = evaluate_predictions(y_ho, pred_ho, lsp_ho, lag=lag_ho, verbose=False)
        rows.append((f"KM-CLOP-v4 (hl={hl:.1f}d)", hl, res))
        if res["strict_A"] < best_a:
            best_a = res["strict_A"]
            best_pack = (hl, cal_v4, pred_ho)

    assert best_pack is not None
    b_hl, b_cal, b_pred = best_pack
    print_clop_v4_summary(b_cal, title=f"Local Holdout 最优 KM-CLOP-v4 (hl={b_hl:.1f}d)")
    evaluate_predictions(
        y_ho, b_pred, lsp_ho, lag=lag_ho, verbose=True,
        title=f"[LOCAL BEST] SuperBlend + Stute KM-CLOP-v4 (hl={b_hl:.1f}d)"
    )

    print("\n================ Local Holdout KM-CLOP-v4 半衰期灵敏度与对照 ================")
    print("  [对照] 原 SignWin CLOP-v3     : Strict A=86.624 | ME=75.486 | PenOn=0.000 | PenSev=11.138")
    for name, _, r in rows:
        print(
            f"  {name:<29}: Strict A={r['strict_A']:.3f} | ME={r['ME']:.3f} | "
            f"PenOn={r['Pen_ontime']:.3f} | PenSev={r['Pen_severe']:.3f} | MAE={r['MAE']:.2f}"
        )

    np.savez_compressed(
        out_dir / "holdout_pred_v4.npz",
        y_true=y_ho, lag=lag_ho, lsp=lsp_ho, pred_v4=b_pred,
    )
    with open(out_dir / "meta_v4_local.json", "w", encoding="utf-8") as f:
        json.dump({"best_hl": b_hl, "best_strict_A": best_a, "calibrator": b_cal}, f, ensure_ascii=False, indent=2)


def run_submit(half_life: float, reuse_cache: bool, sub_name: str) -> None:
    out_dir = MODEL_DIR / "final_online"
    cache_path = out_dir / "calib35_v4_online.npz"

    with open(out_dir / "meta_final_online.json", "r", encoding="utf-8") as f:
        meta_on = json.load(f)
    w_nn = float(meta_on.get("w_nn", 0.25))

    cache = _build_or_load_calib35_cache(
        cache_path=cache_path,
        s1_cutoff_str=HOLDOUT_START,  # 2026-09-12
        eval_cutoff_str=ONLINE_CUTOFF, # 2026-09-21
        w_nn=w_nn,
        reuse_cache=reuse_cache,
    )

    # 直接读取已保存的 911,415 行线上 SuperBlend（零 Stage 2 重训！）
    te_npz = np.load(out_dir / "test_final_v3.npz", allow_pickle=True)
    lag_te = te_npz["lag"]
    lsp_te = te_npz["lsp"].astype(str)
    surge_te = te_npz["surge_eff"]
    pred_v3 = te_npz["pred"]
    test_counts = pd.Series(lsp_te).value_counts().to_dict()

    pay_all = pd.Series(cache["all_pay_sec"].astype("datetime64[s]"))
    sign_all = pd.Series(cache["all_sign_sec"].astype("datetime64[s]"))
    t_cut = pd.Timestamp(ONLINE_CUTOFF)

    w_km_obs, m_tail = compute_stute_km_weights_per_lsp(
        pay_all, sign_all, cache["all_y_true"], cache["all_lsp"].astype(str),
        cutoff_ts=t_cut, half_life_days=half_life,
    )
    cal_v4 = fit_clop_v4_km(
        y_true_obs=cache["obs_y_true"],
        lag_obs=cache["obs_lag"],
        q50_obs=cache["obs_q50"],
        q90_obs=cache["obs_q90"],
        q97_obs=cache["obs_q97"],
        lsp_obs=cache["obs_lsp"].astype(str),
        w_km_obs=w_km_obs,
        m_tail_map=m_tail,
        eval_lsp_counts=test_counts,
        surge_eff_obs=cache["obs_surge"],
        oof_mask_obs=cache["obs_is_oof"].astype(bool),
        surge_gamma=0.35,
        df=5.0,
        floor_z=0.15,
        neg_loc_shrink=0.20,
    )
    print_clop_v4_summary(cal_v4, title=f"Online Final KM-CLOP-v4 (hl={half_life:.1f}d)")

    pred_v4 = apply_clop_v3(
        lag=lag_te,
        q50=te_npz["super_q50"],
        q90=te_npz["super_q90"],
        q97=te_npz["super_q97"],
        lsp=lsp_te,
        calibrator=cal_v4,
        surge_eff=surge_te,
    )

    test_base = pd.read_parquet(
        TEST_BASE_PARQUET, columns=[ID_COL, LSP_COL, PAY_TIME_COL, "shpp_chnl", "lag_hours"]
    )
    sub_path = SUB_DIR / sub_name
    pd.DataFrame(
        {
            ID_COL: test_base[ID_COL].astype(str).to_numpy(),
            "pred_hours": np.round(pred_v4, 4),
        }
    ).to_csv(sub_path, index=False)

    validate_submission(sub_path, test_base)

    # 对比表：v3 (SignWin) vs v4 (原生 Stute KM-CLOP)
    print("\n--- 线上 8 服务商对照：v3 (SignWin) vs v4 (Stute KM-CLOP) ---")
    comp_rows = []
    for g in sorted(test_counts.keys()):
        mg = lsp_te == g
        comp_rows.append(
            {
                "lsp": g,
                "n": int(mg.sum()),
                "v3_mean": float(np.mean(pred_v3[mg])),
                "v4_mean": float(np.mean(pred_v4[mg])),
                "diff_h": float(np.mean(pred_v4[mg]) - np.mean(pred_v3[mg])),
                "v4_p50": float(np.median(pred_v4[mg])),
                "v4_p90": float(np.quantile(pred_v4[mg], 0.90)),
                "v4_p99": float(np.quantile(pred_v4[mg], 0.99)),
            }
        )
    print(pd.DataFrame(comp_rows).sort_values("n", ascending=False).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"  全局预测均值: v3={pred_v3.mean():.2f}h -> v4={pred_v4.mean():.2f}h")

    # 重点风控审计：LSP_0007 与 LSP_0001 逐日预测 + 未见渠道冷启动
    test_base["pred_v4"] = pred_v4
    test_base["pay_date"] = test_base[PAY_TIME_COL].dt.strftime("%Y-%m-%d")
    for g in ("LSP_0007", "LSP_0001"):
        print(f"\n--- 线上逐日风控审计: {g} ---")
        d_df = test_base[test_base[LSP_COL] == g].groupby("pay_date")["pred_v4"].agg(
            n="count", mean="mean", p50="median",
            p90=lambda s: float(s.quantile(0.90)), p99=lambda s: float(s.quantile(0.99))
        )
        print(d_df.to_string(float_format=lambda x: f"{x:.2f}"))

    print("\n--- 未见新渠道冷启动审计 ---")
    for ch in ("CH_0032", "CH_0051"):
        sc = test_base[test_base["shpp_chnl"] == ch]["pred_v4"]
        print(f"  {ch} (N={len(sc):,}): mean={sc.mean():.2f}h, min={sc.min():.2f}h, max={sc.max():.2f}h")

    np.savez_compressed(out_dir / "test_final_v4_km.npz", pred_v4=pred_v4)
    with open(out_dir / "meta_final_v4_km.json", "w", encoding="utf-8") as f:
        json.dump(
            {"sub_path": str(sub_path), "half_life": half_life, "calibrator": cal_v4},
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n[DONE] 最终排雷封版 CSV 已生成: {sub_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local", "submit"], default="local")
    parser.add_argument("--half-life", type=float, default=6.0)
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--sub-name", default=SUB_FILENAME)
    args = parser.parse_args()

    if args.mode == "local":
        run_local(reuse_cache=args.reuse_cache)
    else:
        run_submit(half_life=args.half_life, reuse_cache=args.reuse_cache, sub_name=args.sub_name)