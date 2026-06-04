"""
feature_extractor.py
CNN + 通道注意力（SE-Net）+ 自注意力

数据流（维度完整注释）：
  输入:  (B, L, bottleneck_dim)  ← L = 真实序列位置数（非填充）
  permute(0,2,1) → (B, bn, L)
  Conv1d(in=bn, out=filters, k=3, pad=1) → (B, filters, L)   ← 长度不变
  SE-Net 通道注意力 → (B, filters, L)
  permute(0,2,1) → (B, L, filters)
  自注意力 + 加权聚合 → (B, ATTN_OUTPUT_DIM)
  输出:  (B, ATTN_OUTPUT_DIM)   = (B, 64)
"""
import os, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ==================== SE-Net 通道注意力 ====================

class ChannelAttention(nn.Module):
    """
    SE-Net 风格通道注意力
    输入: (B, C, L)
    输出: (B, C, L)  通道维度加权
    """
    def __init__(self, num_channels: int, reduction: int = config.SE_REDUCTION):
        super().__init__()
        r = max(1, num_channels // reduction)
        self.fc1 = nn.Linear(num_channels, r)
        self.fc2 = nn.Linear(r, num_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 3, f"ChannelAttention 期望 (B,C,L)，收到 {x.shape}"
        z = x.mean(dim=-1)                           # (B, C)  全局平均池化
        z = F.relu(self.fc1(z))                      # (B, r)
        z = torch.sigmoid(self.fc2(z))               # (B, C)  通道权重
        return x * z.unsqueeze(-1)                   # (B, C, L)


# ==================== 加权聚合（替代简单均值池化） ====================

class AggregateLayer(nn.Module):
    """
    可学习权重聚合：对序列 L 个位置加权求和
    输入: (B, L, D)
    输出: (B, D)

    漏洞3修复：Softmax 之前对 padding 位置填 -inf，
    确保 padding 的聚合权重严格为 0，不稀释真实特征。
    原实现使用 nn.Sequential + nn.Softmax 无法插入掩码，已重构。
    """
    def __init__(self, d_model: int):
        super().__init__()
        self.norm   = nn.LayerNorm(d_model)
        self.fc     = nn.Linear(d_model, 1, bias=False)
        self.drop   = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor,
                padding_mask: torch.Tensor = None) -> torch.Tensor:
        """
        x            : (B, L, D)
        padding_mask : (B, L) bool，True = padding 位置，None = 不掩码
        return       : (B, D)
        """
        assert x.dim() == 3, f"AggregateLayer 期望 (B,L,D)，收到 {x.shape}"
        w = self.drop(self.fc(self.norm(x)))        # (B, L, 1)
        if padding_mask is not None:
            # padding 位置权重置 -inf，softmax 后为 0
            w = w.masked_fill(padding_mask.unsqueeze(-1), float('-inf'))
        w = torch.softmax(w, dim=1)                 # (B, L, 1)
        # 防止全序列为 padding（极端边界情况）产生 NaN
        w = torch.nan_to_num(w, nan=0.0)
        return torch.bmm(x.transpose(1, 2), w).squeeze(2)  # (B, D)


# ==================== 自注意力 ====================

class SelfAttention(nn.Module):
    """
    单头自注意力
    输入: (B, L, embed_dim)
    输出: (B, output_dim)  经过 AggregateLayer 聚合

    漏洞2修复：在 Softmax 之前对 padding key 位置填 -inf，
    确保真实 token 不把注意力分配给 padding 位置，
    同时把 padding_mask 传给 AggregateLayer 继续保护聚合阶段。
    """
    def __init__(self, embed_dim: int, output_dim: int = config.ATTN_OUTPUT_DIM):
        super().__init__()
        self.Wq = nn.Linear(embed_dim, output_dim, bias=False)
        self.Wk = nn.Linear(embed_dim, output_dim, bias=False)
        self.Wv = nn.Linear(embed_dim, output_dim, bias=False)
        self.scale    = output_dim ** -0.5
        self.out_proj = nn.Linear(output_dim, output_dim)
        self.agg      = AggregateLayer(output_dim)

    def forward(self, x: torch.Tensor,
                padding_mask: torch.Tensor = None) -> torch.Tensor:
        """
        x            : (B, L, embed_dim)
        padding_mask : (B, L) bool，True = padding 位置
        return       : (B, output_dim)
        """
        assert x.dim() == 3, f"SelfAttention 期望 (B,L,D)，收到 {x.shape}"
        Q = self.Wq(x); K = self.Wk(x); V = self.Wv(x)   # (B, L, output_dim)
        scores = torch.bmm(Q, K.transpose(1, 2)) * self.scale  # (B, L, L)

        if padding_mask is not None:
            # padding_mask: (B, L) → (B, 1, L) 广播到 key 维度
            # 每个 query 位置都不应关注 padding key
            scores = scores.masked_fill(padding_mask.unsqueeze(1), float('-inf'))

        attn = F.softmax(scores, dim=-1)
        # 防止某行全为 -inf（query 为 padding 自身）产生 NaN
        attn = torch.nan_to_num(attn, nan=0.0)

        out = self.out_proj(torch.bmm(attn, V))   # (B, L, output_dim)
        return self.agg(out, padding_mask)         # (B, output_dim)


# ==================== FeatureExtractor ====================

class FeatureExtractor(nn.Module):
    """
    CNN + 通道注意力（SE-Net）+ 自注意力

    输入必须是 3D: (B, L, bottleneck_dim)
      L = 序列真实位置数（MAX_SEQ_LEN=64，含 padding 的位置信息）
      bottleneck_dim = AE 编码后的特征维度

    输出: (B, ATTN_OUTPUT_DIM) = (B, 64)
    """
    def __init__(
        self,
        bottleneck_dim: int = config.AE_BOTTLENECK_DIM,
        cnn_filters: int    = config.CNN_FILTERS,
        se_reduction: int   = config.SE_REDUCTION,
        output_dim: int     = config.ATTN_OUTPUT_DIM,
    ):
        super().__init__()
        # CNN: in_channels=bottleneck_dim（真实特征通道）
        #      kernel=3, padding=1 → 输出长度 = 输入长度 L（不变）
        self.cnn = nn.Sequential(
            nn.Conv1d(
                in_channels  = bottleneck_dim,
                out_channels = cnn_filters,
                kernel_size  = config.CNN_KERNEL_SIZE,       # 3
                padding      = config.CNN_KERNEL_SIZE // 2,  # 1
            ),
            nn.BatchNorm1d(cnn_filters),
            nn.ReLU(inplace=True),
        )
        self.se   = ChannelAttention(cnn_filters, se_reduction)
        self.attn = SelfAttention(cnn_filters, output_dim)
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(
                f"FeatureExtractor 需要 3D 输入 (B, L, bottleneck_dim)，"
                f"收到 {x.dim()}D shape={tuple(x.shape)}\n"
                f"请检查 AE 编码输出是否正确（encode_all_sequences 返回 3D）"
            )
        # ──────────────────────────────────────────────────────
        # Padding mask 推导（漏洞1已保证：padding 位置 AE 输出为全零）
        #   x: (B, L, bn)，padding 位置为全零向量
        #   padding_mask: (B, L) bool，True = padding，后续填 -inf
        # 必须在 CNN 之前计算，因为 CNN 会改变各位置的值
        # ──────────────────────────────────────────────────────
        padding_mask = (x.abs().sum(dim=-1) == 0)   # (B, L)

        # (B, L, bn) → (B, bn, L)  Conv1d 期望 (B, C_in, L)
        x = x.permute(0, 2, 1)
        # CNN → (B, filters, L)
        x = self.cnn(x)
        # SE 通道注意力 → (B, filters, L)
        x = self.se(x)
        # (B, filters, L) → (B, L, filters)  自注意力期望 (B, L, D)
        x = x.permute(0, 2, 1)
        # 自注意力 + 聚合 → (B, output_dim)，同时传入 padding_mask
        return self.attn(x, padding_mask)


# ==================== 有监督训练 ====================

def train_feature_extractor(
    X_3d: np.ndarray,        # (N_tr, L, bottleneck_dim)  已在 RAM 中
    y: np.ndarray,           # (N_tr,)
    bottleneck_dim: int,
    cnn_filters: int,
    se_reduction: int,
    device: str,
    save_path: str,
) -> FeatureExtractor:
    """
    有监督训练 FeatureExtractor。
    输入 X_3d 已经是 AE 编码后的 3D 特征，直接训练不需要再调 AE。
    类别不平衡用 pos_weight=FE_POS_WEIGHT（适度，避免过度补偿）。
    """
    assert X_3d.ndim == 3, \
        f"train_feature_extractor 需要 3D 输入 (N, L, bn)，收到 {X_3d.shape}"
    assert X_3d.shape[2] == bottleneck_dim, \
        f"X_3d 的第3维 {X_3d.shape[2]} 与 bottleneck_dim {bottleneck_dim} 不匹配"

    fe  = FeatureExtractor(bottleneck_dim, cnn_filters, se_reduction).to(device)
    clf_head = nn.Linear(fe.output_dim, 1).to(device)

    pos_weight = torch.tensor([config.FE_POS_WEIGHT], dtype=torch.float32).to(device)
    criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer  = torch.optim.Adam(
        list(fe.parameters()) + list(clf_head.parameters()),
        lr=config.FE_LR, weight_decay=1e-4,
    )

    x_t = torch.tensor(X_3d, dtype=torch.float32)  # (N, L, bn)
    y_t = torch.tensor(y,    dtype=torch.float32)   # (N,)
    loader = DataLoader(
        TensorDataset(x_t, y_t),
        batch_size=config.FE_BATCH_SIZE, shuffle=True,
        num_workers=config.DATALOADER_NUM_WORKERS,
        pin_memory=True,
    )

    best_loss, patience, best_state = float("inf"), 0, None
    print(f"  [FE训练] 设备={device}，样本={len(y)}，"
          f"输入shape=({X_3d.shape[1]},{bottleneck_dim})，filters={cnn_filters}")

    for epoch in range(1, config.FE_MAX_EPOCHS + 1):
        fe.train(); clf_head.train()
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            # xb: (B, L, bn)  → fe → (B, 64)  → clf_head → (B,)
            logits = clf_head(fe(xb)).squeeze(-1)
            loss   = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(fe.parameters()) + list(clf_head.parameters()), 1.0
            )
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
        epoch_loss /= len(y)

        if epoch % 10 == 0:
            print(f"  [FE] Epoch {epoch:3d}  Loss: {epoch_loss:.5f}")

        if epoch_loss < best_loss - 1e-5:
            best_loss  = epoch_loss
            best_state = {k: v.clone() for k, v in fe.state_dict().items()}
            patience   = 0
        else:
            patience += 1
            if patience >= config.FE_PATIENCE:
                print(f"  [FE早停] Epoch {epoch}  最佳 Loss: {best_loss:.5f}")
                break

    fe.load_state_dict(best_state)
    fe.eval()
    torch.save(fe.state_dict(), save_path)
    return fe


# ==================== 特征提取 ====================

@torch.no_grad()
def extract_features(
    fe: FeatureExtractor,
    X_3d: np.ndarray,        # (N, L, bn)
    device: str,
    batch_size: int = 128,
) -> np.ndarray:             # (N, ATTN_OUTPUT_DIM) = (N, 64)
    """(N, L, bn) → (N, 64)  FE 推理"""
    assert X_3d.ndim == 3, \
        f"extract_features 需要 3D 输入，收到 {X_3d.shape}"
    fe.eval().to(device)
    results = []
    for i in range(0, len(X_3d), batch_size):
        batch = torch.tensor(X_3d[i: i + batch_size], dtype=torch.float32).to(device)
        results.append(fe(batch).cpu().numpy())
    return np.concatenate(results, axis=0)


def load_feature_extractor(
    save_path: str,
    bottleneck_dim: int,
    cnn_filters: int,
    se_reduction: int,
    device: str = None,
) -> FeatureExtractor:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    fe = FeatureExtractor(bottleneck_dim, cnn_filters, se_reduction).to(device)
    fe.load_state_dict(torch.load(save_path, map_location=device))
    fe.eval()
    print(f"[FE] 已加载: {save_path}")
    return fe


# ==================== 单元测试 ====================
if __name__ == "__main__":
    print("=== FeatureExtractor 单元测试 ===")
    B, L, bn = 16, 64, 64
    dummy = torch.randn(B, L, bn)

    fe = FeatureExtractor(bottleneck_dim=bn, cnn_filters=64, se_reduction=8)
    out = fe(dummy)
    assert out.shape == (B, 64), f"期望 ({B},64)，得到 {out.shape}"
    print(f"输入 {tuple(dummy.shape)} → 输出 {tuple(out.shape)}  ✓")

    # 验证 2D 输入被正确拦截
    try:
        fe(torch.randn(B, bn))
        raise AssertionError("应该抛出 ValueError")
    except ValueError:
        print("2D 输入正确拦截  ✓")

    # 验证 padding mask：把后半段位置全部清零（模拟短序列）
    dummy_padded = dummy.clone()
    dummy_padded[:, L//2:, :] = 0.0    # 后 32 个位置为 padding
    out_masked = fe(dummy_padded)
    assert out_masked.shape == (B, 64), f"期望 ({B},64)，得到 {out_masked.shape}"
    assert not torch.isnan(out_masked).any(), "有 NaN，padding mask 处理有误"
    print(f"padding mask（后半段清零）：输出无 NaN  ✓")

    # 验证极端情况：全序列非 padding 和全序列 padding（长度=1的序列）
    dummy_single = torch.zeros(4, L, bn)
    dummy_single[:, 0, :] = torch.randn(4, bn)   # 只有第0位是真实token
    out_single = fe(dummy_single)
    assert not torch.isnan(out_single).any(), "单 token 序列有 NaN"
    print(f"单 token 序列（L=1 有效）：输出无 NaN  ✓")

    # 验证 extract_features
    X_np = np.random.randn(100, L, bn).astype(np.float32)
    feats = extract_features(fe, X_np, "cpu")
    assert feats.shape == (100, 64), f"期望 (100,64)，得到 {feats.shape}"
    print(f"extract_features: {X_np.shape} → {feats.shape}  ✓")

    print("\n所有测试通过 ✓")