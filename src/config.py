from pathlib import Path

# ==================== 1. D 盘工作路径配置 ====================
WORK_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = WORK_DIR / "data"
_PACK_DATA = WORK_DIR / "F4_包裹何时到_资料包" / "data"
RAW_DIR = _PACK_DATA if _PACK_DATA.exists() else DATA_DIR
DATA_DIR = WORK_DIR / "data"
MODEL_DIR = WORK_DIR / "models"
SUB_DIR = WORK_DIR / "submissions"

RAW_TRAIN_CSV = RAW_DIR / "train_202608_0920.csv"
RAW_TEST_CSV = RAW_DIR / "test_202609.csv"

# 转换后的 Parquet 文件路径
TRAIN_BASE_PARQUET = DATA_DIR / "train_base.parquet"
TRAIN_MILESTONES_PARQUET = DATA_DIR / "train_milestones.parquet"
TEST_BASE_PARQUET = DATA_DIR / "test_base.parquet"
MILESTONE_PROFILE_CSV = DATA_DIR / "milestone_profile.csv"

# ==================== 2. 核心列定义 ====================
ID_COL = "pkg_no"
LSP_COL = "lgs_company_nm"
PAY_TIME_COL = "pay_time"
ISSUE_TIME_COL = "issue_time"
SIGN_TIME_COL = "sign_time"
TARGET_COL = "y_total_hours"

# 测试集 23 个基础列
BASE_COLS = [
    "pkg_no", "pkg_goods_cnt", "weight",
    "shpp_country_nm", "shpp_prvn_nm", "shpp_city_nm",
    "stk_cate_tp_nm", "shpp_chnl", "lgs_company_nm",
    "combine_flag", "combine_type",
    "start_airport_cd", "end_airport_cd", "mode_category",
    "pay_mthd", "business_tp", "operation_type",
    "route_cat", "sale_area", "send_country_nm",
    "shpp_post_no", "pay_time", "issue_time",
]

NUMERIC_BASE_COLS = ["pkg_goods_cnt", "weight"]
TIME_BASE_COLS = [PAY_TIME_COL, ISSUE_TIME_COL]
STRING_BASE_COLS = [
    c for c in BASE_COLS if c not in NUMERIC_BASE_COLS and c not in TIME_BASE_COLS
]

# ==================== 3. 三段式严格时序切分与因果截点 ====================
CALIB_START = "2026-09-03 00:00:00"    # 截点 1：预测 calib (09-03 ~ 09-11)
HOLDOUT_START = "2026-09-12 00:00:00"  # 截点 2：预测 holdout (09-12 ~ 09-20)
ONLINE_CUTOFF = "2026-09-21 00:00:00"  # 截点 3：预测线上 test (09-21 ~ 09-29)

SPLIT_MAP = {
    0: "train",    # 08-01 ~ 09-02
    1: "calib",    # 09-03 ~ 09-11
    2: "holdout",  # 09-12 ~ 09-20
}

# ==================== 4. 赛题官方约束常量 ====================
EXPECTED_TEST_ROWS = 911_415
ONTIME_TARGET = 0.90
SEVERE_TARGET = 0.03
SEVERE_THRESHOLD_HOURS = 24.0
PENALTY_PER_PCT_POINT = 5.0

for _d in (DATA_DIR, MODEL_DIR, SUB_DIR):
    _d.mkdir(parents=True, exist_ok=True)