"""
autoencoder.py
自编码器：对每个 token 位置独立降维
  train_autoencoder    : 在采样的 2D token 特征上训练
  encode_all_sequences : (N, L, 480) → (N, L, bn)，全量编码存入 RAM
  sample_tokens_for_ae : 从 mmap 分块采样真实 token，不创建大内存副本
"""
import os, sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ==================== 网络结构 ====================

class Encoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list, bottleneck_dim: int):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True)]
            prev = h
        layers.append(nn.Linear(prev, bottleneck_dim))  # 瓶颈层不加激活
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, bottleneck_dim: int, hidden_dims: list, output_dim: int):
        super().__init__()
        layers, prev = [], bottleneck_dim
        for h in reversed(hidden_dims):
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True)]
            prev = h
        layers.append(nn.Linear(prev, output_dim))  # 输出层不加激活
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int = config.AE_INPUT_DIM,
                 hidden_dims: list = None,
                 bottleneck_dim: int = config.AE_BOTTLENECK_DIM):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = config.AE_HIDDEN_DIMS
        self.bottleneck_dim = bottleneck_dim
        self.encoder = Encoder(input_dim, hidden_dims, bottleneck_dim)
        self.decoder = Decoder(bottleneck_dim, hidden_dims, input_dim)

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        return self.decoder(z), z

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def freeze_decoder(self):
        for p in self.decoder.parameters():
            p.requires_grad = False


# ==================== token 采样 ====================

def sample_tokens_for_ae(
    esm_mmap,                        # (N, L, D) numpy mmap 或普通数组
    train_idx: np.ndarray = None,    # 只采样这些序列；None=全部
    max_samples: int = config.AE_TOKEN_SAMPLE,
    chunk_size: int = 500,           # 每次从 mmap 读取的序列数
) -> np.ndarray:                     # (M, D)，M <= max_samples
    """
    从 mmap 数组分块采样真实 token（非 padding 全零行）。
    chunk_size 控制单次内存峰值：500×64×480×4 = 58MB，安全。
    """
    D   = esm_mmap.shape[2]
    idx = train_idx if train_idx is not None else np.arange(len(esm_mmap))
    rng = np.random.RandomState(config.RANDOM_STATE)
    idx = rng.permutation(idx)       # 打乱保证均匀采样

    collected, buckets = 0, []
    for i in range(0, len(idx), chunk_size):
        if collected >= max_samples:
            break
        batch_idx = idx[i: i + chunk_size]
        chunk = np.array(esm_mmap[batch_idx], dtype=np.float32)   # 小块读入内存
        flat  = chunk.reshape(-1, D)
        mask  = flat.sum(axis=1) != 0    # 去 padding（全零行）
        tokens = flat[mask]
        need   = max_samples - collected
        if len(tokens) > need:
            tokens = tokens[:need]
        buckets.append(tokens)
        collected += len(tokens)

    result = np.concatenate(buckets, axis=0)
    print(f"[AE采样] 真实 token: {len(result):,} / 上限 {max_samples:,}")
    return result


# ==================== 训练 ====================

def train_autoencoder(
    tokens: np.ndarray,              # (N, D) 2D，采样后的真实 token
    bottleneck_dim: int = config.AE_BOTTLENECK_DIM,
    hidden_dims: list = None,
    save_path: str = config.AUTOENCODER_PATH,
    device: str = None,
) -> Autoencoder:
    """
    训练自编码器。
    输入必须是 2D (N, D)，N = 采样的 token 数，D = ESM_OUTPUT_DIM。
    """
    assert tokens.ndim == 2, \
        f"train_autoencoder 需要 2D 输入 (N, D)，收到 {tokens.shape}"
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if hidden_dims is None:
        hidden_dims = config.AE_HIDDEN_DIMS

    model  = Autoencoder(tokens.shape[1], hidden_dims, bottleneck_dim).to(device)
    loader = DataLoader(
        TensorDataset(torch.tensor(tokens)),
        batch_size=config.AE_BATCH_SIZE, shuffle=True,
        num_workers=config.DATALOADER_NUM_WORKERS,
        pin_memory=True,
    )
    opt  = optim.Adam(model.parameters(), lr=config.AE_LR)
    crit = nn.MSELoss()

    best_loss, patience, best_state = float("inf"), 0, None
    print(f"[Autoencoder] 训练：设备={device}，样本={len(tokens):,}，瓶颈={bottleneck_dim}")

    for epoch in range(1, config.AE_MAX_EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            x_rec, _ = model(batch)
            loss = crit(x_rec, batch)
            opt.zero_grad(); loss.backward(); opt.step()
            epoch_loss += loss.item() * batch.size(0)
        epoch_loss /= len(tokens)

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}/{config.AE_MAX_EPOCHS}  Loss: {epoch_loss:.6f}")

        if epoch_loss < best_loss - 1e-5:   # 阈值从1e-6放宽到1e-5，避免AE过早停止
            best_loss  = epoch_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience   = 0
        else:
            patience += 1
            if patience >= config.AE_PATIENCE:
                print(f"  [早停] Epoch {epoch}  最佳 Loss: {best_loss:.6f}")
                break

    model.load_state_dict(best_state)
    model.freeze_decoder()
    torch.save(model.state_dict(), save_path)
    print(f"[Autoencoder] 完成，已保存: {save_path}")
    model.eval()  # ← 加这一行
    return model


def load_autoencoder(
    save_path: str = config.AUTOENCODER_PATH,
    input_dim: int = config.AE_INPUT_DIM,
    hidden_dims: list = None,
    bottleneck_dim: int = config.AE_BOTTLENECK_DIM,
    device: str = None,
) -> Autoencoder:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if hidden_dims is None:
        hidden_dims = config.AE_HIDDEN_DIMS
    model = Autoencoder(input_dim, hidden_dims, bottleneck_dim).to(device)
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.freeze_decoder()
    model.eval()
    print(f"[Autoencoder] 已加载: {save_path}")
    return model


# ==================== 全量编码 ====================

@torch.no_grad()
def encode_all_sequences(
    ae_model: Autoencoder,
    esm_mmap,                  # (N, L, D) mmap 或普通数组
    device: str = None,
    batch_size: int = 256,     # 每次处理 batch_size 条序列
) -> np.ndarray:               # (N, L, bottleneck_dim)，存入 RAM
    """
    将全量 ESM-2 序列特征通过 AE 按位置编码。

    流程：
      每次读取 batch_size 条序列
      → 展平 (B, L, D) → (B*L, D)
      → AE encode → (B*L, bn)
      → 还原 (B, L, bn)
      → 写入预分配的输出数组

    内存峰值：
      输出数组 (N, L, bn) = 590MB (bn=64) / 1.18GB (bn=128)
      每批次临时变量 = 256×64×480×4 ≈ 31MB
    """
    assert esm_mmap.ndim == 3, \
        f"encode_all_sequences 需要 3D 输入 (N, L, D)，收到 {esm_mmap.shape}"
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ae_model.eval().to(device)
    N, L, D = esm_mmap.shape
    bn = ae_model.bottleneck_dim

    # 预分配输出数组（在 RAM 里）
    result = np.zeros((N, L, bn), dtype=np.float32)
    mem_gb = result.nbytes / 1e9
    print(f"[AE编码] 开始编码 {N} 条序列，输出 shape=({N},{L},{bn})，占用 {mem_gb:.2f} GB")

    for i in range(0, N, batch_size):
        chunk = np.array(esm_mmap[i: i + batch_size], dtype=np.float32)  # (B, L, D)
        B_cur = chunk.shape[0]
        flat  = chunk.reshape(B_cur * L, D)                              # (B*L, D)
        flat_t = torch.tensor(flat).to(device)
        enc    = ae_model.encode(flat_t)                                  # (B*L, bn)
        encoded_batch = enc.cpu().numpy().reshape(B_cur, L, bn)          # (B, L, bn)

        # ──────────────────────────────────────────────────────
        # 漏洞1修复：强制清零 padding 位置的 AE 输出
        #
        # 原始 ESM 特征中 padding 位置为全零向量，但 AE 的 Linear(bias=True)
        # + BatchNorm1d 会把零向量映射为非零的"幽灵特征"。
        # 用原始 chunk 的零行判断 padding，对应输出强制置零。
        # ──────────────────────────────────────────────────────
        real_mask = (chunk.sum(axis=-1) != 0)           # (B, L)  True=真实token
        encoded_batch[~real_mask] = 0.0                 # padding 位置清零

        result[i: i + B_cur] = encoded_batch

    print(f"[AE编码] 完成")
    return result