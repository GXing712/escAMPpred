"""
escAMPpred 全局配置
架构：ESM-2(N,L,480) → AE按位置压缩(N,L,bn) → CNN+SE+自注意力 → 集成分类器
"""
import os

# ==================== 路径 ====================
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATA_DIR       = os.path.join(BASE_DIR, "data")
TRAIN_DATA_DIR = os.path.join(DATA_DIR, "train")
TEST_DATA_DIR  = os.path.join(DATA_DIR, "test")

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
ESM_CACHE_DIR  = os.path.join(BASE_DIR, "esm_cache")
os.makedirs(ESM_CACHE_DIR, exist_ok=True)

AUTOENCODER_PATH   = os.path.join(CHECKPOINT_DIR, "autoencoder.pt")
FE_MODEL_PATH      = os.path.join(CHECKPOINT_DIR, "feature_extractor.pt")
ENSEMBLE_PATH      = os.path.join(CHECKPOINT_DIR, "ensemble.pkl")
BEST_PARAMS_PATH   = os.path.join(CHECKPOINT_DIR, "best_params.pkl")
OPTUNA_DB_PATH     = os.path.join(CHECKPOINT_DIR, "optuna_study.db")
OPTUNA_STUDY_PATH = os.path.join(CHECKPOINT_DIR, "optuna_study.pkl")

# DataLoader workers
DATALOADER_NUM_WORKERS =0

# ==================== ESM-2 ====================
ESM_MODEL_NAME = "esm2_t12_35M_UR50D"
ESM_OUTPUT_DIM = 480
# 缓存格式：(N, MAX_SEQ_LEN, 480)，存磁盘用 mmap 读
# AMP序列读取长度限制
MAX_SEQ_LEN    = 200

# ==================== 自编码器 ====================
AE_INPUT_DIM      = ESM_OUTPUT_DIM   # 480
AE_HIDDEN_DIMS    = [256, 128]
AE_BOTTLENECK_DIM = 64               # Optuna 候选: [64, 128]
AE_BATCH_SIZE     = 512
AE_LR             = 1e-3
AE_MAX_EPOCHS     = 100
AE_PATIENCE       = 15
AE_TOKEN_SAMPLE   = 150000            # AE 训练时最多采样多少真实 token

# ==================== FeatureExtractor ====================
# 输入: (B, L, bottleneck_dim)  L=真实序列位置
# 输出: (B, ATTN_OUTPUT_DIM)
CNN_FILTERS      = 64                # Optuna 候选: [32, 64, 128]
CNN_KERNEL_SIZE  = 3                 # padding=1 保持长度不变
SE_REDUCTION     = 8                 # Optuna 候选: [4, 8, 16]
ATTN_OUTPUT_DIM  = 64               # 固定，集成分类器输入维度
FE_POS_WEIGHT    = 1.0              # BCE 正样本权重
FE_BATCH_SIZE    = 64
FE_LR            = 1e-3
FE_MAX_EPOCHS    = 200
FE_PATIENCE      = 15

# ==================== 集成分类器 ====================
# 类别不平衡只在分类器层面处理，不做 SMOTE
RF_N_ESTIMATORS      = 400
RF_CLASS_WEIGHT      = None    # RF 自动处理类别不平衡
XGB_SCALE_POS_WEIGHT = 1            # 真实正负比
XGB_MAX_DEPTH        = 4
MLP_HIDDEN_DIMS      = [128, 64]
MLP_FOCAL_GAMMA      = 1             # Focal Loss 天然处理不平衡
MLP_LR               = 1e-3
MLP_BATCH_SIZE       = 64
MLP_MAX_EPOCHS       = 100
MLP_PATIENCE         = 15

# ==================== 交叉验证 ====================
CV_FOLDS     = 5
RANDOM_STATE = 42

# ==================== Optuna ====================
OPTUNA_N_TRIALS = 50      #Optuna搜索轮次

# ==================== Flask ====================
FLASK_SECRET_KEY = "escamppred-secret-key-change-in-production"
FLASK_DEBUG      = True
FLASK_HOST       = "0.0.0.0"
FLASK_PORT       = 5000

# ==================== 数据库 ====================
DB_USER     = "用户名"
DB_PASSWORD = "密码"
DB_HOST     = "127.0.0.1"
DB_PORT     = 3306
DB_NAME     = "escamppred"
SQLALCHEMY_DATABASE_URI = (
    f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    "?charset=utf8mb4"
)
SQLALCHEMY_TRACK_MODIFICATIONS = False

# ==================== Celery / Redis ====================
REDIS_URL             = "redis://localhost:6379/0"
CELERY_BROKER_URL     = REDIS_URL
CELERY_RESULT_BACKEND = REDIS_URL

# ==================== 预测服务 ====================
POLL_INTERVAL_MS    = 2000
MAX_SEQUENCE_LENGTH = 200
MAX_BATCH_SIZE      = 100     #单次提交序列数
