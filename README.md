# SHEIN F4 跨境全链路物流履约时效预测方案

面向非平稳长尾履约的 **Stute KM 生存校准与有界拉格朗日最优承诺框架（KM-CLOP-v4）**。

## 目录结构
- `src/`：全链路零泄漏特征工程、LightGBM + PyTorch ResNet 异构融合、35 天 Stute KM-CLOP-v4 校准及出图/PDF 构建源码
- `report/`：最终 9 页技术方案 PDF（含《作品说明单》）（`SHEIN_F4_Solution_Report.pdf`）、独立《AI 协作记录》（`SHEIN_F4_AI协作记录.md`）与 6 张 300-DPI 高清图（`figures/`）
- `data/`：（需自行放入官方原始训练/测试数据，不随仓库分发）

## 环境要求与随机种子
- Python 3.12（依赖见 `requirements.txt`，PyTorch 需对应 CUDA 12.8 环境以启用 GPU 加速）
- 全局随机种子：`seed = 2026`

## 端到端一键复现命令
将官方原始数据置于 `./data/` 后，从仓库根目录依次执行：

    pip install -r requirements.txt
    cd src
    python prepare_data.py                                # 1. 数据清洗与物理分离 Parquet (~1.5 min)
    python train_v1.py --mode local                       # 2. v1 基线与本地 Holdout 产物 (~10 min)
    python train_v2_ensemble.py --mode local              # 3. v2 122维特征 + LGB/RTX5060 NN 融合 (~15 min)
    python submit_final.py                                # 4. 线上 SuperBlend 推理与缓存落盘 (~27 min)
    python run_km_clop_v4.py --mode local                 # 5. 35d Stute KM-CLOP-v4 本地验证 (~16 min)
    python run_km_clop_v4.py --mode submit --half-life 4.5 # 6. 生成终版合规提交 submissions/sub_final_v4_km_strict.csv (~21 min)
    python make_report_figures.py                         # 7. 复现全部 6 张高清图 (<10 s)
    python build_report_pdf.py                            # 8. 构建终版 9 页 PDF (<5 s)
