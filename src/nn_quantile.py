from __future__ import annotations

import gc
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

QUANTILE_ALPHAS = (0.50, 0.90, 0.97)
# 平衡三个分位头的梯度量级，重点强化 P90/P97 尾部精度
QUANTILE_LOSS_WEIGHTS = (1.0, 2.2, 4.5)


class TabularPreprocessor:
    """严格仅在训练子集上拟合中位数/尺度与类别词表，零数据泄漏。"""

    def __init__(self, num_cols: list[str], cat_cols: list[str]):
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.medians: np.ndarray | None = None
        self.scales: np.ndarray | None = None
        self.cat_maps: dict[str, dict[str, int]] = {}
        self.cat_cards: list[int] = []

    def fit(self, X_tr: pd.DataFrame) -> "TabularPreprocessor":
        num_arr = X_tr[self.num_cols].to_numpy(dtype=np.float32, copy=False)
        med = np.nanmedian(num_arr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        # 稳健标准差：优先 IQR/1.349，退化时回退 std
        q75 = np.nanpercentile(num_arr, 75, axis=0)
        q25 = np.nanpercentile(num_arr, 25, axis=0)
        iqr_std = (q75 - q25) / 1.349
        raw_std = np.nanstd(num_arr, axis=0)
        scale = np.where(np.isfinite(iqr_std) & (iqr_std > 1e-4), iqr_std, raw_std)
        scale = np.where(np.isfinite(scale) & (scale > 1e-4), scale, 1.0)

        self.medians = med.astype(np.float32)
        self.scales = scale.astype(np.float32)

        self.cat_maps = {}
        self.cat_cards = []
        for c in self.cat_cols:
            vals = X_tr[c].astype(str).unique().tolist()
            # 0 号位保留给未见类别/缺失值 (如测试集 CH_0032, CH_0051)
            cmap = {v: i + 1 for i, v in enumerate(vals)}
            self.cat_maps[c] = cmap
            self.cat_cards.append(len(vals) + 1)
        return self

    def transform(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        assert self.medians is not None and self.scales is not None
        num_arr = X[self.num_cols].to_numpy(dtype=np.float32, copy=True)
        nan_mask = ~np.isfinite(num_arr)
        num_arr = (num_arr - self.medians) / self.scales
        num_arr = np.clip(num_arr, -6.0, 6.0)
        num_arr[nan_mask] = 0.0

        cat_arr = np.empty((len(X), len(self.cat_cols)), dtype=np.int64)
        for j, c in enumerate(self.cat_cols):
            cmap = self.cat_maps[c]
            cat_arr[:, j] = X[c].astype(str).map(cmap).fillna(0).to_numpy(dtype=np.int64)

        return num_arr.astype(np.float32), cat_arr


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class MultiQuantileResNet(nn.Module):
    """
    Entity-Embedding + Tabular ResNet + 结构化单调多分位头：
      z_50 = h0
      z_90 = z_50 + softplus(h1) + 0.02
      z_97 = z_90 + softplus(h2) + 0.02
    架构层面 100% 保证分位数单调不交叉。
    """

    def __init__(
        self,
        num_dim: int,
        cat_cards: list[int],
        init_z50: float = 5.05,
        hidden_dim: int = 256,
        n_blocks: int = 3,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.embs = nn.ModuleList()
        emb_total = 0
        for card in cat_cards:
            edim = min(24, max(4, int(round((card ** 0.45) * 2.0))))
            self.embs.append(nn.Embedding(card, edim))
            emb_total += edim

        self.in_proj = nn.Sequential(
            nn.Linear(num_dim + emb_total, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 3)

        # 初始化偏置到合理对数区间，加速首 epoch 收敛
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([init_z50, -0.8, -1.5], dtype=torch.float32))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        emb_list = [emb(x_cat[:, j]) for j, emb in enumerate(self.embs)]
        h = torch.cat([x_num, *emb_list], dim=1)
        h = self.in_proj(h)
        h = self.blocks(h)
        raw = self.head(self.out_norm(h))

        z50 = raw[:, 0]
        z90 = z50 + F.softplus(raw[:, 1]) + 0.02
        z97 = z90 + F.softplus(raw[:, 2]) + 0.02
        return torch.stack([z50, z90, z97], dim=1)


def _weighted_pinball_loss(
    preds: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, tuple[float, float, float]]:
    w_sum = torch.clamp(weights.sum(), min=1e-6)
    total = preds.new_tensor(0.0)
    parts = []
    for idx, (alpha, lw) in enumerate(zip(QUANTILE_ALPHAS, QUANTILE_LOSS_WEIGHTS)):
        err = target - preds[:, idx]
        pl = torch.maximum(alpha * err, (alpha - 1.0) * err)
        q_loss = (pl * weights).sum() / w_sum
        total = total + lw * q_loss
        parts.append(float(q_loss.detach().cpu()))
    return total, (parts[0], parts[1], parts[2])


@torch.no_grad()
def predict_nn_quantiles(
    bundle: dict[str, Any],
    X: pd.DataFrame,
    batch_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model: MultiQuantileResNet = bundle["model"]
    prep: TabularPreprocessor = bundle["prep"]
    device: torch.device = bundle["device"]

    x_num, x_cat = prep.transform(X)
    n = len(X)
    preds_z = np.empty((n, 3), dtype=np.float32)

    model.eval()
    use_amp = device.type == "cuda"
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        bn = torch.from_numpy(x_num[s:e]).to(device, non_blocking=True)
        bc = torch.from_numpy(x_cat[s:e]).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(bn, bc)
        preds_z[s:e] = out.float().cpu().numpy()

    q50 = np.exp(preds_z[:, 0]).astype(np.float64)
    q90 = np.exp(preds_z[:, 1]).astype(np.float64)
    q97 = np.exp(preds_z[:, 2]).astype(np.float64)
    return q50, q90, q97


def train_nn_quantile_model(
    X_tr: pd.DataFrame,
    y_post_tr: np.ndarray,
    w_tr: np.ndarray,
    cat_cols: list[str],
    X_val: pd.DataFrame | None = None,
    y_post_val: np.ndarray | None = None,
    epochs: int = 12,
    batch_size: int = 8192,
    lr: float = 2.0e-3,
    seed: int = 2026,
    stage_name: str = "NN",
) -> tuple[dict[str, Any], int]:
    """在 RTX 5060 GPU 上训练跨家族多头单调分位残差网络。"""
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    num_cols = [c for c in X_tr.columns if c not in cat_cols]
    prep = TabularPreprocessor(num_cols=num_cols, cat_cols=cat_cols).fit(X_tr)
    xn_tr, xc_tr = prep.transform(X_tr)
    z_tr = np.log(np.maximum(y_post_tr, 1.0)).astype(np.float32)
    wt_tr = np.asarray(w_tr, dtype=np.float32)

    has_val = X_val is not None and y_post_val is not None
    if has_val:
        xn_val, xc_val = prep.transform(X_val)
        z_val = np.log(np.maximum(y_post_val, 1.0)).astype(np.float32)
        wt_val = np.ones(len(z_val), dtype=np.float32)

    init_z50 = float(np.median(z_tr))
    model = MultiQuantileResNet(
        num_dim=len(num_cols),
        cat_cards=prep.cat_cards,
        init_z50=init_z50,
        hidden_dim=256,
        n_blocks=3,
        dropout=0.15,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    n_tr = len(z_tr)
    rng = np.random.default_rng(seed)
    best_val_loss = float("inf")
    best_epoch = epochs
    best_state: dict[str, torch.Tensor] | None = None

    print(
        f"  [{stage_name}] 启动 PyTorch Multi-Quantile ResNet (device={device}, "
        f"N_tr={n_tr:,}, num={len(num_cols)}, cat={len(cat_cols)}, epochs={epochs})"
    )

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        tr_loss_sum = 0.0
        n_batches = 0

        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            bn = torch.from_numpy(xn_tr[idx]).to(device, non_blocking=True)
            bc = torch.from_numpy(xc_tr[idx]).to(device, non_blocking=True)
            by = torch.from_numpy(z_tr[idx]).to(device, non_blocking=True)
            bw = torch.from_numpy(wt_tr[idx]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                preds = model(bn, bc)
                loss, _ = _weighted_pinball_loss(preds, by, bw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            tr_loss_sum += float(loss.detach().cpu())
            n_batches += 1

        scheduler.step()
        tr_avg = tr_loss_sum / max(n_batches, 1)

        if has_val:
            model.eval()
            val_loss_sum = 0.0
            val_cnt = 0
            q_parts = np.zeros(3, dtype=np.float64)
            with torch.no_grad():
                for s in range(0, len(z_val), 16384):
                    e = min(s + 16384, len(z_val))
                    bn = torch.from_numpy(xn_val[s:e]).to(device, non_blocking=True)
                    bc = torch.from_numpy(xc_val[s:e]).to(device, non_blocking=True)
                    by = torch.from_numpy(z_val[s:e]).to(device, non_blocking=True)
                    bw = torch.from_numpy(wt_val[s:e]).to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                        preds = model(bn, bc)
                        vloss, parts = _weighted_pinball_loss(preds, by, bw)
                    bsz = e - s
                    val_loss_sum += float(vloss.cpu()) * bsz
                    q_parts += np.array(parts) * bsz
                    val_cnt += bsz
            val_avg = val_loss_sum / max(val_cnt, 1)
            q_parts /= max(val_cnt, 1)

            if val_avg < best_val_loss:
                best_val_loss = val_avg
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if ep == 1 or ep % 3 == 0 or ep == epochs:
                print(
                    f"    ep {ep:02d}/{epochs} | tr={tr_avg:.4f} | val={val_avg:.4f} "
                    f"(q50={q_parts[0]:.4f}, q90={q_parts[1]:.4f}, q97={q_parts[2]:.4f})"
                )
        else:
            if ep == 1 or ep % 4 == 0 or ep == epochs:
                print(f"    ep {ep:02d}/{epochs} | tr={tr_avg:.4f}")

    if has_val and best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    del xn_tr, xc_tr
    if has_val:
        del xn_val, xc_val
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"  [{stage_name}] NN 训练完成 | best_epoch={best_epoch} | 耗时={time.time() - t0:.1f}s"
    )
    return {"model": model, "prep": prep, "device": device}, best_epoch