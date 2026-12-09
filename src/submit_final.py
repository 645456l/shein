from __future__ import annotations

import gc
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from calibration import compute_recency_ipcw_weights
from config import (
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
)
from exp_v2_clop_opt import (
    _align_and_blend_s1_s2,
    _blend_q,
    apply_clop_v3,
    fit_clop_v3,
)
from features import build_feature_dataset
from features_v2 import build_feature_dataset_v2
from metrics import validate_submission
from nn_quantile import predict_nn_quantiles, train_nn_quantile_model
from train_v2_ensemble import (
    QUANTILES,
    _build_tail_lsp_weights,
    _get_surge_eff,
    _mature_train_masks,
    _select_blend_weight_on_calib,
    predict_lgb_suite_v2,
    train_lgb_suite_v2,
)

SUB_FILENAME = "sub_final_v3_strict.csv"
W_V1_BLEND = 0.30
CLOP_DF = 5.0
CLOP_FLOOR_Z = 0.15
CLOP_NEG_LOC_SHRINK = 0.20
CLOP_SURGE_GAMMA = 0.35


def _train_predict_v1_lgb_s1(
    t_cal: pd.Timestamp,
    t_on: pd.Timestamp,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray, np.ndarray]:
    """
    在截点 09-12 构建 v1 特征并训练 v1 LightGBM (S1)，提供跨特征集多样性（与本地 86.624 冠军严格同构）。
    """
    print("\n================ [Step 1/4] v1 LightGBM (cutoff=09-12) ================")
    meta_v1, X_v1, _, cat_cols = build_feature_dataset(
        cutoff_ts_str=HOLDOUT_START, include_test=True
    )
    is_tr = meta_v1["is_test"] == 0
    is_te = meta_v1["is_test"] == 1
    m_tr1, m_paid1 = _mature_train_masks(meta_v1, t_cal, is_tr)
    m_cal_sw = is_tr & (meta_v1[SIGN_TIME_COL] >= t_cal) & (meta_v1[SIGN_TIME_COL] < t_on)

    w_tr1 = compute_recency_ipcw_weights(
        meta_v1.loc[m_paid1, PAY_TIME_COL],
        meta_v1.loc[m_tr1, PAY_TIME_COL],
        meta_v1.loc[m_tr1, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_cal,
        half_life_days=28.0,
        min_surv=0.40,
    )
    z_tr = np.log(np.maximum(meta_v1.loc[m_tr1, "post_issue_hours"].to_numpy(dtype=np.float64), 1.0)).astype(np.float32)
    z_val = np.log(np.maximum(meta_v1.loc[m_cal_sw, "post_issue_hours"].to_numpy(dtype=np.float64), 1.0)).astype(np.float32)

    X_tr = X_v1.loc[m_tr1]
    X_cal = X_v1.loc[m_cal_sw]
    X_te = X_v1.loc[is_te]

    cal_preds = {}
    te_preds = {}
    for alpha in QUANTILES:
        t0 = time.time()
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
        dtrain = lgb.Dataset(X_tr, label=z_tr, weight=w_tr1, categorical_feature=cat_cols, free_raw_data=True)
        dval = lgb.Dataset(X_cal, label=z_val, reference=dtrain, categorical_feature=cat_cols, free_raw_data=True)
        booster = lgb.train(
            params,
            dtrain,
            num_boost_round=1200,
            valid_sets=[dval],
            valid_names=["calib"],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)],
        )
        b_iter = int(booster.best_iteration) if booster.best_iteration and booster.best_iteration > 0 else 300
        cal_preds[alpha] = np.exp(booster.predict(X_cal, num_iteration=b_iter)).astype(np.float64)
        te_preds[alpha] = np.exp(booster.predict(X_te, num_iteration=b_iter)).astype(np.float64)
        print(f"  [Online-v1-LGB] alpha={alpha:.2f} 完成 | best_iter={b_iter} | 耗时={time.time() - t0:.1f}s")
        del dtrain, dval, booster
        gc.collect()

    v1_cal = (
        cal_preds[0.50],
        np.maximum(cal_preds[0.90], cal_preds[0.50]),
        np.maximum(cal_preds[0.97], np.maximum(cal_preds[0.90], cal_preds[0.50])),
    )
    v1_te = (
        te_preds[0.50],
        np.maximum(te_preds[0.90], te_preds[0.50]),
        np.maximum(te_preds[0.97], np.maximum(te_preds[0.90], te_preds[0.50])),
    )
    cal_ids = meta_v1.loc[m_cal_sw, ID_COL].astype(str).to_numpy()
    te_ids = meta_v1.loc[is_te, ID_COL].astype(str).to_numpy()

    del meta_v1, X_v1, X_tr, X_cal, X_te
    gc.collect()
    return v1_cal, v1_te, cal_ids, te_ids


def main() -> None:
    t_all = time.time()
    out_dir = MODEL_DIR / "final_online"
    out_dir.mkdir(parents=True, exist_ok=True)

    t_cal = pd.Timestamp(HOLDOUT_START)  # 2026-09-12 00:00:00
    t_on = pd.Timestamp(ONLINE_CUTOFF)   # 2026-09-21 00:00:00

    # ==================== Step 1: v1 LGB (cutoff=09-12) ====================
    v1_cal, v1_te_s1, v1_cal_ids, v1_te_ids = _train_predict_v1_lgb_s1(t_cal, t_on)

    # ==================== Step 2: v2 Stage 1 (LGB + PyTorch NN, cutoff=09-12) ====================
    print("\n================ [Step 2/4] v2 Stage 1: LGB + RTX 5060 NN (cutoff=09-12) ================")
    meta_s1, X_s1, _, cat_cols = build_feature_dataset_v2(
        cutoff_ts_str=HOLDOUT_START, include_test=True
    )
    is_tr1 = meta_s1["is_test"] == 0
    is_te1 = meta_s1["is_test"] == 1
    m_tr1, m_paid1 = _mature_train_masks(meta_s1, t_cal, is_tr1)
    m_cal_sw = is_tr1 & (meta_s1[SIGN_TIME_COL] >= t_cal) & (meta_s1[SIGN_TIME_COL] < t_on)

    # 硬校验：v1 与 v2 在 Calib 签收窗及测试集上的样本顺序完全一致
    assert np.array_equal(v1_cal_ids, meta_s1.loc[m_cal_sw, ID_COL].astype(str).to_numpy()), "Calib ID 不一致！"
    assert np.array_equal(v1_te_ids, meta_s1.loc[is_te1, ID_COL].astype(str).to_numpy()), "Test ID 不一致！"

    print(
        f"  [Online S1 Split] Mature Train(pay<08-30 & sign<09-12)={int(m_tr1.sum()):,} | "
        f"Online Calib SignWin([09-12,09-21))={int(m_cal_sw.sum()):,} | Test={int(is_te1.sum()):,}"
    )

    w_base1 = compute_recency_ipcw_weights(
        meta_s1.loc[m_paid1, PAY_TIME_COL],
        meta_s1.loc[m_tr1, PAY_TIME_COL],
        meta_s1.loc[m_tr1, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_cal,
        half_life_days=28.0,
        min_surv=0.40,
    )
    w_tail1 = _build_tail_lsp_weights(w_base1, meta_s1.loc[m_tr1, LSP_COL], power=0.25)
    y_post_tr1 = meta_s1.loc[m_tr1, "post_issue_hours"].to_numpy(dtype=np.float64)
    y_post_cal = meta_s1.loc[m_cal_sw, "post_issue_hours"].to_numpy(dtype=np.float64)

    lgb_s1, best_iters = train_lgb_suite_v2(
        X_s1.loc[m_tr1], y_post_tr1, w_base1, w_tail1,
        X_s1.loc[m_cal_sw], y_post_cal, cat_cols, stage_name="Online-S1-LGB"
    )
    lgb_cal = predict_lgb_suite_v2(lgb_s1, X_s1.loc[m_cal_sw])
    lgb_te_s1 = predict_lgb_suite_v2(lgb_s1, X_s1.loc[is_te1])
    del lgb_s1
    gc.collect()

    nn_s1, best_ep = train_nn_quantile_model(
        X_s1.loc[m_tr1], y_post_tr1, w_tail1, cat_cols,
        X_val=X_s1.loc[m_cal_sw], y_post_val=y_post_cal,
        epochs=12, batch_size=8192, lr=2.0e-3, stage_name="Online-S1-NN"
    )
    nn_cal = predict_nn_quantiles(nn_s1, X_s1.loc[m_cal_sw])
    nn_te_s1 = predict_nn_quantiles(nn_s1, X_s1.loc[is_te1])
    del nn_s1
    gc.collect()

    # 在最新 9 天袋外签收窗 [09-12, 09-21) 自动寻优 LGB/NN 融合权重并拟合 CLOP-v3
    w_nn = _select_blend_weight_on_calib(y_post_cal, lgb_cal, nn_cal)
    v2_cal = _blend_q(lgb_cal, nn_cal, w_nn)
    v2_te_s1 = _blend_q(lgb_te_s1, nn_te_s1, w_nn)
    super_cal = _blend_q(v2_cal, v1_cal, W_V1_BLEND)

    y_cal = meta_s1.loc[m_cal_sw, TARGET_COL].to_numpy(dtype=np.float64)
    lag_cal = meta_s1.loc[m_cal_sw, "lag_hours"].to_numpy(dtype=np.float64)
    lsp_cal = meta_s1.loc[m_cal_sw, LSP_COL].astype(str).to_numpy()
    surge_cal = _get_surge_eff(meta_s1.loc[m_cal_sw])
    test_counts = meta_s1.loc[is_te1, LSP_COL].astype(str).value_counts().to_dict()

    print("\n--- 拟合线上 CLOP-v3 校准器 (Log-Student-t5 + 包络定理报童 + 负向收缩) ---")
    calibrator = fit_clop_v3(
        y_true=y_cal,
        lag=lag_cal,
        q50=super_cal[0],
        q90=super_cal[1],
        q97=super_cal[2],
        lsp=lsp_cal,
        eval_lsp_counts=test_counts,
        surge_eff=surge_cal,
        surge_gamma=CLOP_SURGE_GAMMA,
        df=CLOP_DF,
        floor_z=CLOP_FLOOR_Z,
        neg_loc_shrink=CLOP_NEG_LOC_SHRINK,
    )
    p_df = pd.DataFrame([{"lsp": g, **p} for g, p in calibrator["params"].items()]).sort_values(
        "w_eval_pct", ascending=False
    )
    print(p_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    del X_s1, meta_s1
    gc.collect()

    # ==================== Step 3: v2 Stage 2 合规重训 (cutoff=09-21) ====================
    print("\n================ [Step 3/4] v2 Stage 2 合规重训 (cutoff=09-21) ================")
    meta_s2, X_s2, _, cat_cols = build_feature_dataset_v2(
        cutoff_ts_str=ONLINE_CUTOFF, include_test=True
    )
    is_tr2 = meta_s2["is_test"] == 0
    is_te2 = meta_s2["is_test"] == 1
    m_tr2, m_paid2 = _mature_train_masks(meta_s2, t_on, is_tr2)
    assert np.array_equal(v1_te_ids, meta_s2.loc[is_te2, ID_COL].astype(str).to_numpy()), "S2 Test ID 不一致！"

    print(
        f"  [Online S2 Split] Mature Train(pay<09-08 & sign<09-21)={int(m_tr2.sum()):,} | "
        f"Test={int(is_te2.sum()):,}"
    )

    w_base2 = compute_recency_ipcw_weights(
        meta_s2.loc[m_paid2, PAY_TIME_COL],
        meta_s2.loc[m_tr2, PAY_TIME_COL],
        meta_s2.loc[m_tr2, TARGET_COL].to_numpy(dtype=np.float64),
        cutoff_ts=t_on,
        half_life_days=28.0,
        min_surv=0.40,
    )
    w_tail2 = _build_tail_lsp_weights(w_base2, meta_s2.loc[m_tr2, LSP_COL], power=0.25)
    y_post_tr2 = meta_s2.loc[m_tr2, "post_issue_hours"].to_numpy(dtype=np.float64)

    lgb_s2, _ = train_lgb_suite_v2(
        X_s2.loc[m_tr2], y_post_tr2, w_base2, w_tail2,
        None, None, cat_cols, num_boost_rounds=best_iters, stage_name="Online-S2-LGB"
    )
    lgb_te_s2 = predict_lgb_suite_v2(lgb_s2, X_s2.loc[is_te2])
    del lgb_s2
    gc.collect()

    # 严格沿用 Stage 1 早停最优轮数（至少 2 轮），避免 S2 神经网络过拟合
    nn_s2_epochs = max(int(best_ep), 2)
    nn_s2, _ = train_nn_quantile_model(
        X_s2.loc[m_tr2], y_post_tr2, w_tail2, cat_cols,
        epochs=nn_s2_epochs, batch_size=8192, lr=2.0e-3, stage_name="Online-S2-NN"
    )
    nn_te_s2 = predict_nn_quantiles(nn_s2, X_s2.loc[is_te2])
    del nn_s2
    gc.collect()

    v2_te_s2 = _blend_q(lgb_te_s2, nn_te_s2, w_nn)

    # ==================== Step 4: SuperBlend + CLOP-v3 推理与专项风控体检 ====================
    print("\n================ [Step 4/4] 生成最终提交文件与全维度风控体检 ================")
    lag_te = meta_s2.loc[is_te2, "lag_hours"].to_numpy(dtype=np.float64)
    lsp_te = meta_s2.loc[is_te2, LSP_COL].astype(str).to_numpy()
    surge_te = _get_surge_eff(meta_s2.loc[is_te2])

    v2_te_blend = _align_and_blend_s1_s2(v2_te_s1, v2_te_s2, lsp_te, w_s2=0.50)
    super_te = _blend_q(v2_te_blend, v1_te_s1, W_V1_BLEND)

    pred_te = apply_clop_v3(
        lag=lag_te,
        q50=super_te[0],
        q90=super_te[1],
        q97=super_te[2],
        lsp=lsp_te,
        calibrator=calibrator,
        surge_eff=surge_te,
    )

    sub_path = SUB_DIR / SUB_FILENAME
    sub_df = pd.DataFrame(
        {
            ID_COL: meta_s2.loc[is_te2, ID_COL].astype(str).to_numpy(),
            "pred_hours": np.round(pred_te, 4),
        }
    )
    sub_df.to_csv(sub_path, index=False)

    # 1. 官方硬规范校验
    test_base = pd.read_parquet(TEST_BASE_PARQUET, columns=[ID_COL, LSP_COL, PAY_TIME_COL, "shpp_chnl", "lag_hours"])
    validate_submission(sub_path, test_base)

    # 2. 专项风险审计（LSP_0001 09-23 暴量逐日响应 + CH_0032/CH_0051 冷启动渠道）
    test_base["pred_hours"] = pred_te
    test_base["surge_eff"] = surge_te
    test_base["pay_date"] = test_base[PAY_TIME_COL].dt.strftime("%Y-%m-%d")

    print("\n--- 专项审计 A: LSP_0001 测试集逐日单量、实时拥堵倍率与预测响应 ---")
    lsp1_daily = (
        test_base[test_base[LSP_COL] == "LSP_0001"]
        .groupby("pay_date")
        .agg(
            n=("pred_hours", "count"),
            mean_surge=("surge_eff", "mean"),
            mean_pred=("pred_hours", "mean"),
            p50_pred=("pred_hours", "median"),
            p90_pred=("pred_hours", lambda s: np.quantile(s, 0.90)),
        )
    )
    print(lsp1_daily.to_string(float_format=lambda x: f"{x:.2f}"))

    print("\n--- 专项审计 B: 测试集未见新渠道冷启动预测体检 ---")
    for ch in ("CH_0032", "CH_0051"):
        sub_ch = test_base[test_base["shpp_chnl"] == ch]
        lsp_ch = sub_ch[LSP_COL].iloc[0] if len(sub_ch) > 0 else "N/A"
        print(
            f"  {ch} ({lsp_ch}, N={len(sub_ch):,}): "
            f"mean={sub_ch['pred_hours'].mean():.2f}h, p50={sub_ch['pred_hours'].median():.2f}h, "
            f"min={sub_ch['pred_hours'].min():.2f}h, max={sub_ch['pred_hours'].max():.2f}h"
        )

    print(
        f"\n--- 专项审计 C: 物理合理性 ---\n"
        f"  pred < lag 数量: {int(np.sum(pred_te < test_base['lag_hours'].to_numpy()))} | "
        f"pred > 1000h 占比: {np.mean(pred_te > 1000.0) * 100.0:.4f}%"
    )

    # 保存线上全套产物供复现与论文配图
    np.savez_compressed(
        out_dir / "test_final_v3.npz",
        lag=lag_te,
        lsp=lsp_te,
        surge_eff=surge_te,
        super_q50=super_te[0],
        super_q90=super_te[1],
        super_q97=super_te[2],
        pred=pred_te,
    )
    with open(out_dir / "meta_final_online.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "sub_path": str(sub_path),
                "best_iters": {str(k): v for k, v in best_iters.items()},
                "best_nn_epoch": int(best_ep),
                "w_nn": float(w_nn),
                "w_v1_blend": W_V1_BLEND,
                "calibrator": calibrator,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n[ALL DONE] 终版合规提交已锁定: {sub_path} | 全程耗时 {(time.time() - t_all) / 60.0:.1f} 分钟")


if __name__ == "__main__":
    main()