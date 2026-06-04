"""
ensemble.py
三模型集成分类器：
  - 随机森林 RF（抗噪声）
  - XGBoost（决策边界优化）
  - MLP（非线性捕获，Focal Loss）
加权软投票融合，权重由 Optuna 自动搜索。
"""

import os
import sys
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ==================== Focal Loss ====================

class FocalLoss(nn.Module):
    """
    二分类 Focal Loss
    FL(p) = -alpha * (1 - p)^gamma * log(p)
    用于缓解正负样本不平衡问题
    """

    def __init__(self, gamma: float = 1.0, alpha: float = 0.5, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        loss = focal_weight * bce
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ==================== MLP 分类器 ====================

class MLPClassifier(nn.Module):
    """两层全连接 MLP，使用 Focal Loss 训练"""

    def __init__(self, input_dim: int, hidden_dims: list = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = config.MLP_HIDDEN_DIMS
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(0.3)]
            prev = h
        layers.append(nn.Linear(prev, 1))  # 输出 logit（不加 Sigmoid，Focal Loss 内部处理）
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  # (B,)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    focal_gamma: float = config.MLP_FOCAL_GAMMA,
    device: str = None,
) -> MLPClassifier:
    """训练 MLP 分类器"""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    input_dim = X_train.shape[1]
    model = MLPClassifier(input_dim).to(device)
    criterion = FocalLoss(gamma=focal_gamma)
    optimizer = optim.Adam(model.parameters(), lr=config.MLP_LR)

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(
        dataset,
        batch_size=config.MLP_BATCH_SIZE, shuffle=True,
        num_workers=config.DATALOADER_NUM_WORKERS,
        pin_memory=True,
    )

    best_loss, patience_counter, best_state = float("inf"), 0, None

    print(f"[MLP] 开始训练，设备：{device}")
    for epoch in range(1, config.MLP_MAX_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= len(dataset)

        if epoch % 20 == 0:
            print(f"  Epoch {epoch:3d}  Loss: {epoch_loss:.5f}")

        if epoch_loss < best_loss - 1e-6:
            best_loss = epoch_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.MLP_PATIENCE:
                print(f"  [早停] Epoch {epoch}")
                break

    model.load_state_dict(best_state)
    model.eval()
    print(f"[MLP] 训练完成，最佳 Loss: {best_loss:.5f}")
    return model


# ==================== 集成分类器 ====================

class EnsembleClassifier:
    """
    三模型集成：RF + XGBoost + MLP
    soft_vote: 最终概率 = w1*RF + w2*XGB + w3*MLP
    """

    def __init__(
        self,
        w_rf: float = 1 / 3,
        w_xgb: float = 1 / 3,
        w_mlp: float = 1 / 3,
        xgb_max_depth: int = config.XGB_MAX_DEPTH,
        focal_gamma: float = config.MLP_FOCAL_GAMMA,
        device: str = None,
    ):
        self.w_rf = w_rf
        self.w_xgb = w_xgb
        self.w_mlp = w_mlp
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.rf = RandomForestClassifier(
            n_estimators=config.RF_N_ESTIMATORS,
            class_weight=config.RF_CLASS_WEIGHT,
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )
        self.xgb = XGBClassifier(
            scale_pos_weight=config.XGB_SCALE_POS_WEIGHT,
            max_depth=xgb_max_depth,
            n_estimators=400,
            eval_metric="logloss",
            random_state=config.RANDOM_STATE,
            tree_method="hist",       # 支持 GPU（device='cuda'）
        )
        self.mlp: MLPClassifier = None
        self.focal_gamma = focal_gamma
        self._input_dim = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """训练三个子分类器"""
        self._input_dim = X_train.shape[1]
        print("[Ensemble] 训练随机森林 RF ...")
        self.rf.fit(X_train, y_train)
        print("[Ensemble] RF 训练完成")

        print("[Ensemble] 训练 XGBoost ...")
        self.xgb.fit(X_train, y_train)
        print("[Ensemble] XGBoost 训练完成")

        print("[Ensemble] 训练 MLP ...")
        self.mlp = train_mlp(X_train, y_train, focal_gamma=self.focal_gamma, device=self.device)
        print("[Ensemble] MLP 训练完成")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """返回正类（AMP）的概率，shape=(N,)"""
        p_rf = self.rf.predict_proba(X)[:, 1]
        p_xgb = self.xgb.predict_proba(X)[:, 1]

        self.mlp.eval()
        x_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            p_mlp = self.mlp.predict_proba(x_t).cpu().numpy()

        return self.w_rf * p_rf + self.w_xgb * p_xgb + self.w_mlp * p_mlp

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """返回类别标签"""
        return (self.predict_proba(X) >= threshold).astype(int)

    def score_auc(self, X: np.ndarray, y: np.ndarray) -> float:
        """计算 AUC"""
        proba = self.predict_proba(X)
        return roc_auc_score(y, proba)

    def save(self, path: str = config.ENSEMBLE_PATH):
        """保存集成分类器（MLP 单独保存 state_dict）"""
        mlp_state = self.mlp.state_dict() if self.mlp else None
        payload = {
            "rf": self.rf,
            "xgb": self.xgb,
            "mlp_state": mlp_state,
            "mlp_input_dim": self._input_dim,
            "w_rf": self.w_rf,
            "w_xgb": self.w_xgb,
            "w_mlp": self.w_mlp,
            "focal_gamma": self.focal_gamma,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"[Ensemble] 已保存至: {path}")

    @classmethod
    def load(cls, path: str = config.ENSEMBLE_PATH, device: str = None) -> "EnsembleClassifier":
        import io as _io

        # 拦截 torch.storage._load_from_bytes，强制所有内嵌tensor走CPU
        class CPUUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch.storage" and name == "_load_from_bytes":
                    return lambda b: torch.load(
                        _io.BytesIO(b),
                        map_location="cpu",
                        weights_only=False,
                    )
                return super().find_class(module, name)

        with open(path, "rb") as f:
            payload = CPUUnpickler(f).load()

        target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        obj = cls(
            w_rf=payload["w_rf"],
            w_xgb=payload["w_xgb"],
            w_mlp=payload["w_mlp"],
            focal_gamma=payload["focal_gamma"],
            device=target_device,
        )
        obj.rf = payload["rf"]
        obj.xgb = payload["xgb"]
        obj._input_dim = payload["mlp_input_dim"]

        if payload["mlp_state"] is not None:
            obj.mlp = MLPClassifier(payload["mlp_input_dim"]).to(target_device)
            state_dict = {k: v.to(target_device) for k, v in payload["mlp_state"].items()}
            obj.mlp.load_state_dict(state_dict)
            obj.mlp.eval()

        print(f"[Ensemble] 已加载: {path}，设备: {target_device}")
        return obj

# ==================== 单元测试 ====================
if __name__ == "__main__":
    print("=== Ensemble 单元测试 ===")
    np.random.seed(42)
    N, D = 300, 64
    X = np.random.randn(N, D).astype(np.float32)
    # 模拟 1:7 不平衡
    y = np.zeros(N, dtype=int)
    y[:N // 8] = 1

    clf = EnsembleClassifier(w_rf=0.3, w_xgb=0.4, w_mlp=0.3)
    clf.fit(X, y)

    proba = clf.predict_proba(X)
    auc = clf.score_auc(X, y)
    print(f"训练集 AUC: {auc:.4f}")

    clf.save(os.path.join(config.CHECKPOINT_DIR, "ensemble_test.pkl"))
    clf2 = EnsembleClassifier.load(os.path.join(config.CHECKPOINT_DIR, "ensemble_test.pkl"))
    auc2 = clf2.score_auc(X, y)
    print(f"加载后 AUC: {auc2:.4f}")
    assert abs(auc - auc2) < 1e-6, "保存/加载后 AUC 不一致"
    print("✓ Ensemble 测试通过")