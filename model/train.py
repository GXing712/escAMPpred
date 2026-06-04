"""
train.py  —— 完整训练流程

架构：ESM-2(N,L,480) → AE(N,L,bn) → CNN+SE+自注意力(N,64) → 集成分类器

内存设计：
  ESM 缓存：(N, MAX_SEQ_LEN, 480)，mmap 加载，不占 RAM
  AE 训练：采样 80K token → (80K, 480) ≈ 147MB，训练完释放
  AE 编码：(N, L, bn) ≈ 590MB(bn=64) / 1.18GB(bn=128)，存入 RAM 供 CV 使用
  CV fold 拷贝：tr(472/944MB) + val(118/236MB)，fold 结束释放
  内存峰值：约 1.2-2.4GB，远低于 16GB

类别不平衡处理：
  不做 SMOTE（避免四层叠加问题）
  RF: class_weight='balanced'
  XGB: scale_pos_weight=14（真实比例）
  MLP: Focal Loss（天然处理不平衡）
  FE: pos_weight=3.0（适度，不过度补偿）
"""
import os, sys, pickle, time
import torch
import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    recall_score, classification_report, precision_recall_curve,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.autoencoder import (
    Autoencoder, train_autoencoder, load_autoencoder,
    sample_tokens_for_ae, encode_all_sequences,
)
from model.feature_extractor import (
    FeatureExtractor, train_feature_extractor,
    extract_features, load_feature_extractor,
)
from model.ensemble import EnsembleClassifier


# ==================== 日志 ====================

class _Tee:
    def __init__(self, stream, filepath):
        self._stream = stream
        self._file   = open(filepath, "a", encoding="utf-8", buffering=1)
    def write(self, d):
        self._stream.write(d); self._stream.flush()
        self._file.write(d);   self._file.flush()
    def flush(self):
        self._stream.flush(); self._file.flush()
    def fileno(self): return self._stream.fileno()
    def isatty(self): return self._stream.isatty()

def setup_logger(log_dir: str = None) -> str:
    if log_dir is None:
        log_dir = os.path.join(config.CHECKPOINT_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    lp = os.path.join(log_dir, f"train_{ts}.log")
    sys.stdout = _Tee(sys.stdout, lp)
    sys.stderr = _Tee(sys.stderr, lp)
    print(f"{'='*60}\n日志：{lp}\n开始：{time.strftime('%Y-%m-%d %H:%M:%S')}\n{'='*60}\n")
    return lp


# ==================== 1. 数据加载 ====================

def load_fasta(path: str):
    seqs, labs, lab, seq = [], [], None, ""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if seq: seqs.append(seq); labs.append(lab)
                lab = 1 if ("amp" in line[1:].lower() or
                             "positive" in line[1:].lower()) else 0
                seq = ""
            else:
                seq += line
        if seq: seqs.append(seq); labs.append(lab)
    return seqs, labs

def load_dataset(data_dir: str):
    seqs, labs = [], []
    for name in ["positive.fasta", "AMP.fasta", "amp.fasta"]:
        p = os.path.join(data_dir, name)
        if os.path.exists(p):
            s, _ = load_fasta(p)
            seqs.extend(s); labs.extend([1] * len(s))
            print(f"  正样本: {len(s)} 条 ({name})"); break
    for name in ["negative.fasta", "nonAMP.fasta", "non_amp.fasta"]:
        p = os.path.join(data_dir, name)
        if os.path.exists(p):
            s, _ = load_fasta(p)
            seqs.extend(s); labs.extend([0] * len(s))
            print(f"  负样本: {len(s)} 条 ({name})"); break
    if not seqs:
        raise FileNotFoundError(f"在 {data_dir} 未找到数据文件")
    return seqs, np.array(labs)

def remove_overlap(train_seqs, train_labels, test_seqs):
    """从训练集移除与测试集完全重复的序列"""
    ts = set(test_seqs)
    ov = sum(1 for s in train_seqs if s in ts)
    print(f"[数据检测] 训练集和测试集重叠序列数: {ov}")
    if ov > 0:
        pairs = [(s, l) for s, l in zip(train_seqs, train_labels) if s not in ts]
        train_seqs   = [x[0] for x in pairs]
        train_labels = np.array([x[1] for x in pairs])
        print(f"[数据清理] 清理后: {len(train_seqs)} 条 "
              f"(正:{train_labels.sum()}, 负:{(train_labels==0).sum()})")
    return train_seqs, train_labels


# ==================== 2. ESM-2 特征提取 ====================

def extract_esm_features(
    sequences: list,
    device: str    = None,
    batch_size: int = 32,
    cache_path: str = None,
):
    """
    提取 ESM-2 token 级特征，保留序列位置结构。
    缓存格式：(N, MAX_SEQ_LEN, ESM_OUTPUT_DIM)，用 mmap_mode='r' 加载。

    超过 MAX_SEQ_LEN 的序列截断，不足的位置补零（padding）。
    加载时检测缓存是否为正确的 3D 格式，旧 2D 缓存会报错提示删除。
    """
    if cache_path and os.path.exists(cache_path):
        arr = np.load(cache_path, mmap_mode='r')
        if arr.ndim != 3:
            raise RuntimeError(
                f"检测到旧格式 ESM 缓存（{arr.ndim}D），请删除后重新运行：\n"
                f"  {cache_path}"
            )
        print(f"[ESM-2] 加载缓存（mmap）: {cache_path}  shape={arr.shape}")
        return arr

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    import esm as esm_lib
    print(f"[ESM-2] 加载模型 {config.ESM_MODEL_NAME}，设备: {device}")
    esm_model, alphabet = esm_lib.pretrained.esm2_t12_35M_UR50D()
    esm_model = esm_model.to(device).eval()
    bc = alphabet.get_batch_converter()

    L, D, N = config.MAX_SEQ_LEN, config.ESM_OUTPUT_DIM, len(sequences)

    # 用 mmap 增量写入，避免一次性分配大内存
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        out = np.lib.format.open_memmap(
            cache_path, mode='w+', dtype=np.float32, shape=(N, L, D)
        )
    else:
        out = np.zeros((N, L, D), dtype=np.float32)

    for i in range(0, N, batch_size):
        batch = sequences[i: i + batch_size]
        data  = [(f"s{j}", s) for j, s in enumerate(batch)]
        _, _, tokens = bc(data)
        with torch.no_grad():
            rep = esm_model(tokens.to(device), repr_layers=[12],
                            return_contacts=False)["representations"][12]
        for j, s in enumerate(batch):
            seq_len = min(len(s), L)
            # rep[j, 0] = BOS，rep[j, 1:-1] = 序列 token
            out[i+j, :seq_len, :] = rep[j, 1: seq_len+1, :].cpu().numpy()
            # padding 位置保持为 0（numpy 默认初始化）

        if (i // batch_size + 1) % 10 == 0 or i + batch_size >= N:
            print(f"  已处理 {min(i+batch_size, N)}/{N} 条")

    if cache_path:
        out.flush()
        print(f"[ESM-2] 已缓存: {cache_path}  shape={out.shape}")
        # 以 mmap 方式重新加载返回（不占 RAM）
        return np.load(cache_path, mmap_mode='r')
    return out


# ==================== 3. Optuna ====================

def build_and_evaluate(
    trial: optuna.Trial,
    esm_mmap,           # (N, L, 480) mmap
    labels: np.ndarray,
    device: str,
) -> float:
    """
    Optuna objective：5 折交叉验证平均 F1（最优阈值下）

    每个 trial 流程：
      1. AE 在采样 token 上训练（一次）
      2. AE 编码全量序列 → (N, L, bn) 存入 RAM
      3. 5折 CV：每 fold 独立训练 FE + 集成分类器
      4. 清理临时文件和内存

    注：AE 不进 fold 循环（AE 是无监督，泄露量极小，且一次训练节省大量时间）
        FE 每 fold 独立训练（有监督，严格避免数据泄露）
    """
    # ── 超参数搜索空间 ─────────────────────────────────────────
    bottleneck_dim = trial.suggest_categorical("bottleneck_dim", [64, 128])
    ae_hidden_key  = trial.suggest_categorical("ae_hidden", ["128", "256,128"])
    cnn_filters    = trial.suggest_categorical("cnn_filters",    [32, 64, 128])
    se_reduction   = trial.suggest_categorical("se_ratio",       [4, 8, 16])
    xgb_depth      = trial.suggest_int("xgb_max_depth", 3, 6)
    focal_gamma    = trial.suggest_categorical("focal_gamma",    [1, 2, 3])
    w1 = trial.suggest_float("w_rf",  0.1, 0.5)
    w2 = trial.suggest_float("w_xgb", 0.1, 0.5)
    w3 = max(0.2, 1.0 - w1 - w2)          # MLP 至少 0.2
    s  = w1 + w2 + w3
    w1, w2, w3 = w1/s, w2/s, w3/s
    hidden_dims = [int(x) for x in ae_hidden_key.split(",")]

    # ── 步骤1：训练 AE（每 trial 一次）───────────────────────
    ae_tokens = sample_tokens_for_ae(esm_mmap, max_samples=config.AE_TOKEN_SAMPLE)
    ae_path   = os.path.join(config.CHECKPOINT_DIR, f"ae_t{trial.number}.pt")
    ae_model  = train_autoencoder(
        ae_tokens, bottleneck_dim=bottleneck_dim,
        hidden_dims=hidden_dims, save_path=ae_path, device=device,
    )

    del ae_tokens   # 释放采样数据

    # ── 步骤2：AE 编码全量序列（每 trial 一次）───────────────
    all_encoded = encode_all_sequences(ae_model, esm_mmap, device=device)
    # all_encoded: (N, L, bottleneck_dim)，存入 RAM

    # ── 步骤3：5 折 CV ────────────────────────────────────────
    skf = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True,
                          random_state=config.RANDOM_STATE)
    f1s = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(all_encoded, labels)):
        X_tr  = all_encoded[tr_idx]   # (N_tr, L, bn)  numpy 拷贝
        X_val = all_encoded[val_idx]  # (N_val, L, bn)
        y_tr  = labels[tr_idx]
        y_val = labels[val_idx]

        # FE：每 fold 独立训练（有监督，严格 CV）
        fe_path = os.path.join(config.CHECKPOINT_DIR,
                               f"fe_t{trial.number}_f{fold}.pt")
        fe_model = train_feature_extractor(
            X_tr, y_tr,
            bottleneck_dim=bottleneck_dim, cnn_filters=cnn_filters,
            se_reduction=se_reduction, device=device, save_path=fe_path,
        )

        # 提取 2D 特征
        feat_tr  = extract_features(fe_model, X_tr,  device)  # (N_tr,  64)
        feat_val = extract_features(fe_model, X_val, device)  # (N_val, 64)

        # 集成分类器（无 SMOTE，各分类器内部处理不平衡）
        clf = EnsembleClassifier(
            w_rf=w1, w_xgb=w2, w_mlp=w3,
            xgb_max_depth=xgb_depth, focal_gamma=focal_gamma,
            device=device,
        )
        clf.fit(feat_tr, y_tr)

        proba   = clf.predict_proba(feat_val)
        best_f1 = max(
            f1_score(y_val, (proba >= t).astype(int), zero_division=0)
            for t in np.arange(0.3, 0.7, 0.02)
        )
        f1s.append(best_f1)

        del X_tr, X_val, fe_model, clf, feat_tr, feat_val
        if os.path.exists(fe_path): os.remove(fe_path)
        torch.cuda.empty_cache()

    # 清理 AE 临时文件和编码特征
    del ae_model, all_encoded
    if os.path.exists(ae_path): os.remove(ae_path)
    torch.cuda.empty_cache()

    mean_f1 = float(np.mean(f1s))
    print(
        f"  Trial {trial.number}  F1={mean_f1:.4f} | "
        f"bn={bottleneck_dim}, ae={ae_hidden_key}, cnn={cnn_filters}, "
        f"se={se_reduction}, xgb_d={xgb_depth}, gamma={focal_gamma}",
        flush=True,
    )
    return mean_f1


def run_optuna(esm_mmap, labels: np.ndarray, device: str) -> dict:
    storage = f"sqlite:///{config.OPTUNA_DB_PATH}"
    study   = optuna.create_study(
        direction="maximize", study_name="escAMPpred",
        storage=storage, load_if_exists=True,
    )
    completed = len([t for t in study.trials
                     if t.state == optuna.trial.TrialState.COMPLETE])
    remaining = max(0, config.OPTUNA_N_TRIALS - completed)
    print(f"[Optuna] 已完成 {completed} / 目标 {config.OPTUNA_N_TRIALS}，"
          f"还需 {remaining} 个")

    if remaining == 0:
        print(f"[Optuna] 所有 trial 已完成")
        print(f"[Optuna] 最优 F1: {study.best_value:.4f}")
        print(f"[Optuna] 最优参数: {study.best_params}")
        return study.best_params

    study.optimize(
        lambda t: build_and_evaluate(t, esm_mmap, labels, device),
        n_trials=remaining, show_progress_bar=True,
    )
    print(f"\n[Optuna] 最优 F1: {study.best_value:.4f}")
    print(f"[Optuna] 最优参数: {study.best_params}")
    with open(config.OPTUNA_STUDY_PATH, "wb") as f:
        pickle.dump(study, f)
    return study.best_params


# ==================== 4. 最终模型训练 ====================

def train_full_model(
    train_sequences: list,
    train_labels: np.ndarray,
    best_params: dict,
    device: str,
):
    """用最优参数在全量训练集上训练最终模型"""
    print("\n[Train] 用最优参数训练最终模型 ...")

    bn      = best_params.get("bottleneck_dim", config.AE_BOTTLENECK_DIM)
    ae_key  = best_params.get("ae_hidden",      "256,128")
    cnn_f   = best_params.get("cnn_filters",    config.CNN_FILTERS)
    se_r    = best_params.get("se_ratio",        config.SE_REDUCTION)
    xgb_d   = best_params.get("xgb_max_depth",  config.XGB_MAX_DEPTH)
    gamma   = best_params.get("focal_gamma",    config.MLP_FOCAL_GAMMA)
    hdims   = [int(x) for x in ae_key.split(",")]
    w1 = best_params.get("w_rf",  1/3)
    w2 = best_params.get("w_xgb", 1/3)
    w3 = max(0.2, 1.0 - w1 - w2)
    s  = w1 + w2 + w3
    w1, w2, w3 = w1/s, w2/s, w3/s

    # ESM-2 特征（mmap 加载）
    cache    = os.path.join(config.ESM_CACHE_DIR, "train_esm_features.npy")
    esm_mmap = extract_esm_features(train_sequences, device=device, cache_path=cache)

    # AE 训练
    ae_tokens = sample_tokens_for_ae(esm_mmap, max_samples=config.AE_TOKEN_SAMPLE)
    ae_model  = train_autoencoder(
        ae_tokens, bottleneck_dim=bn, hidden_dims=hdims,
        save_path=config.AUTOENCODER_PATH, device=device,
    )
    ae_model.eval()  # ← 加这一行，确保后续所有操作都在 eval 模式下
    del ae_tokens

    # AE 全量编码
    all_encoded = encode_all_sequences(ae_model, esm_mmap, device=device)
    # (N, L, bn)

    # FE 全量训练
    all_idx  = np.arange(len(train_labels))
    fe_model = train_feature_extractor(
        all_encoded, train_labels,
        bottleneck_dim=bn, cnn_filters=cnn_f, se_reduction=se_r,
        device=device, save_path=config.FE_MODEL_PATH,
    )

    # 提取 2D 特征
    deep = extract_features(fe_model, all_encoded, device=device)
    print(f"[Train] 深度特征 shape: {deep.shape}")

    # 集成分类器（无 SMOTE）
    clf = EnsembleClassifier(
        w_rf=w1, w_xgb=w2, w_mlp=w3,
        xgb_max_depth=xgb_d, focal_gamma=gamma, device=device,
    )
    clf.fit(deep, train_labels)
    clf.save(config.ENSEMBLE_PATH)

    with open(config.BEST_PARAMS_PATH, "wb") as f:
        pickle.dump(best_params, f)

    print("[Train] 完成，所有权重已保存")
    return ae_model, fe_model, clf


# ==================== 5. 评估 ====================

def evaluate(clf, ae_model, fe_model, test_sequences, test_labels, device):
    print("\n[Eval] 评估独立测试集 ...")
    cache    = os.path.join(config.ESM_CACHE_DIR, "test_esm_features.npy")
    esm_mmap = extract_esm_features(test_sequences, device=device, cache_path=cache)
    encoded  = encode_all_sequences(ae_model, esm_mmap, device=device)
    deep     = extract_features(fe_model, encoded, device=device)

    t0    = time.time()
    preds = clf.predict(deep)
    proba = clf.predict_proba(deep)
    elapsed = time.time() - t0

    # 阈值扫描
    pre, rec, thr = precision_recall_curve(test_labels, proba)
    f1s = 2*pre*rec / (pre+rec+1e-8)
    bi  = f1s.argmax()
    i05 = np.searchsorted(thr, 0.5)
    print(f"\n[阈值扫描]")
    print(f"  默认 0.50：P={pre[i05]:.4f}  R={rec[i05]:.4f}")
    print(f"  最优 {thr[bi]:.3f}：P={pre[bi]:.4f}  R={rec[bi]:.4f}  F1={f1s[bi]:.4f}")

    pb = (proba >= thr[bi]).astype(int)
    print(f"\n[最优阈值评估]")
    print(f"  准确率: {accuracy_score(test_labels, pb):.4f}")
    print(f"  召回率: {recall_score(test_labels, pb):.4f}")
    print(f"  F1:     {f1_score(test_labels, pb):.4f}")
    print(classification_report(test_labels, pb, target_names=["non-AMP","AMP"]))

    acc = accuracy_score(test_labels, preds)
    f1  = f1_score(test_labels, preds)
    auc = roc_auc_score(test_labels, proba)
    rec = recall_score(test_labels, preds)

    print("="*50)
    print("独立测试集评估（默认阈值 0.50）")
    print("="*50)
    print(f"  准确率 : {acc:.4f}")
    print(f"  召回率 : {rec:.4f}")
    print(f"  F1     : {f1:.4f}")
    print(f"  AUC    : {auc:.4f}")
    print(f"  单序列预测时间: {elapsed/len(test_labels)*1000:.1f} ms")
    print("="*50)
    print(classification_report(test_labels, preds, target_names=["non-AMP","AMP"]))
    return {"accuracy":acc, "recall":rec, "f1":f1, "auc":auc}


# ==================== 主入口 ====================

if __name__ == "__main__":
    log_path = setup_logger()
    device   = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")

    print("\n[数据] 加载训练集 ...")
    train_seqs, train_labels = load_dataset(config.TRAIN_DATA_DIR)
    print(f"  训练集: {len(train_seqs)} 条 "
          f"(正:{train_labels.sum()}, 负:{(train_labels==0).sum()})")

    print("\n[数据] 加载测试集 ...")
    test_seqs, test_labels = load_dataset(config.TEST_DATA_DIR)
    print(f"  测试集: {len(test_seqs)} 条 "
          f"(正:{test_labels.sum()}, 负:{(test_labels==0).sum()})")

    train_seqs, train_labels = remove_overlap(train_seqs, train_labels, test_seqs)

    # ESM-2 特征提取（mmap 加载）
    cache     = os.path.join(config.ESM_CACHE_DIR, "train_esm_features.npy")
    train_esm = extract_esm_features(train_seqs, device=device, cache_path=cache)
    print(f"[ESM-2] 训练集特征 shape: {train_esm.shape}")

    # Optuna 搜索
    print("\n[Optuna] 超参数搜索 ...")
    best_params = run_optuna(train_esm, train_labels, device)

    # 最终模型训练
    ae_model, fe_model, clf = train_full_model(
        train_seqs, train_labels, best_params, device
    )

    # 评估
    evaluate(clf, ae_model, fe_model, test_seqs, test_labels, device)

    print(f"\n{'='*60}")
    print(f"完成：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"日志：{log_path}")
    print(f"{'='*60}")
