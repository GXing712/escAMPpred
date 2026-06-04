# escAMPpred — 抗菌肽预测平台

基于 ESM-2 + 深度学习集成模型的抗菌肽（AMP）预测 Web 系统。

---

## 目录

- [系统要求](#系统要求)
- [第一步：安装基础软件](#第一步安装基础软件)
- [第二步：安装项目依赖](#第二步安装项目依赖)
- [第三步：配置数据库与 Redis](#第三步配置数据库与-redis)
- [第四步：修改配置文件](#第四步修改配置文件)
- [第五步：初始化数据库](#第五步初始化数据库)
- [第六步：准备模型文件](#第六步准备模型文件)
- [第七步：启动服务](#第七步启动服务)
- [常见问题](#常见问题)

---

## 系统要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Windows 10/11 或 Linux |
| Python | 3.10 |
| GPU（可选）| NVIDIA GPU，CUDA 12.x（无 GPU 也可运行，速度较慢）|
| 内存 | ≥ 8GB（推荐 16GB）|
| 磁盘 | ≥ 5GB 空闲空间（模型权重 + 依赖）|

---

## 第一步：安装基础软件

### 1.1 安装 Python 3.10

从 [python.org](https://www.python.org/downloads/release/python-3100/) 下载并安装 Python 3.10。（直接使用conda创建环境，可跳过此步）

> ⚠️ 安装时勾选 **"Add Python to PATH"**

### 1.2 安装 MySQL

从 [MySQL 官网](https://dev.mysql.com/downloads/installer/) 下载 MySQL 5.7或8+安装包并安装。

**安装时记住 root 密码**，后续配置会用到。

### 1.3 安装 Redis（Windows）

推荐使用 **Memurai**（Windows 原生 Redis 兼容版）：

1. 下载：https://www.memurai.com/get-memurai
2. 安装后自动注册为 Windows 服务，开机自启，无需手动启动

> Linux 用户：`sudo apt install redis-server`

---

## 第二步：安装项目依赖

首先确认已安装 [Anaconda](https://www.anaconda.com/download) 或 [Miniconda](https://docs.conda.io/en/latest/miniconda.html)（推荐 Miniconda，体积更小）。

打开 **Anaconda Prompt**（Windows）或普通终端（Linux），进入项目根目录，依次执行：

```bash
# 创建名为 escamppred 的虚拟环境，同时指定 Python 3.10
conda create -n escamppred python=3.10 -y

# 激活环境
conda activate escamppred

# 安装 PyTorch（有 NVIDIA GPU 用这条）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 安装 PyTorch（无 GPU 用这条）
pip install torch torchvision torchaudio

# 安装其余依赖
pip install -r requirements.txt
```

> ⚠️ PyTorch 包体积较大（约 2GB），网络较慢时耐心等待。

**后续每次使用前**，都需要先激活环境：

```bash
conda activate escamppred
```

---

## 第三步：配置数据库与 Redis

### 确认 MySQL 正在运行

Windows 按 `Win + R` 输入 `services.msc`，找到 **MySQL80** 服务，确认状态为"正在运行"。

### 确认 Redis 正在运行

Windows 按 `Win + R` 输入 `services.msc`，找到 **Memurai** 服务，确认状态为"正在运行"。

---

## 第四步：修改配置文件

用文本编辑器打开项目根目录下的 **`config.py`**，修改以下内容：

```python
# 第 ~60 行，填入你的 MySQL root 密码
DB_PASSWORD = "你的MySQL密码"

# 其他配置一般不需要改动
# 如果 MySQL 端口不是默认 3306，同时修改：
DB_PORT = 3306
```

---

## 第五步：初始化数据库

首次运行时在项目根目录执行（虚拟环境已激活状态下）：

```bash
python init_db.py --create-user admin 123456
```

此命令会自动：
- 创建 `escamppred` 数据库
- 创建所需数据表
- 创建初始账号（用户名 `admin`，密码 `123456`）

看到 `初始化完成！` 提示即为成功。

---

## 第六步：准备模型文件

预测功能需要以下 4 个模型文件，放入项目的 `checkpoints/` 目录：

```
checkpoints/
├── autoencoder.pt
├── feature_extractor.pt
├── ensemble.pkl
└── best_params.pkl
```

**如果已有训练好的模型文件**，直接复制到 `checkpoints/` 目录即可。

**如果需要重新训练**，先准备好数据集（见下），再执行：

```bash
# 数据集放置路径：
# data/train/positive.fasta  ← 训练集正样本
# data/train/negative.fasta  ← 训练集负样本
# data/test/positive.fasta   ← 测试集正样本
# data/test/negative.fasta   ← 测试集负样本

python model/train.py
# 预计耗时：3~6 小时（首次运行需下载 ESM-2 模型权重）
```

> **注意**：ESM-2 预训练权重首次运行时自动从 Meta 服务器下载。

---

## 第七步：启动服务

需要打开 **3 个命令行窗口**，每个窗口都先进入项目目录，并执行 `conda activate escamppred` 激活环境。

**窗口 1 — 确认 Redis 运行**（如果已安装 Memurai 服务，此步可跳过）

```bash
redis-server
```

**窗口 2 — 启动 Celery 异步任务队列**

```bash
celery -A tasks.celery_app worker --loglevel=info --pool=solo
```

> `--pool=solo` 是 Windows 必须加的参数，Linux 可不加。

**窗口 3 — 启动 Flask Web 服务**

```bash
python app.py
```

看到 `Running on http://0.0.0.0:5000` 即为成功。

**打开浏览器访问：** http://127.0.0.1:5000

---

## 功能说明

| 功能 | 说明 |
|------|------|
| 注册 / 登录 | 支持多用户，历史记录独立 |
| 序列输入 | 手动粘贴单条序列，或粘贴 / 上传 FASTA 格式多序列 |
| 批量预测 | 单次最多 100 条序列 |
| 结果展示 | 每条序列显示 AMP / non-AMP 标签及置信度 |
| 历史记录 | 查看所有历史提交任务及结果 |
| 结果导出 | 一键导出 CSV 文件 |

### FASTA 输入示例

```
>seq1
GIGKFLHSAKKFGKAFVGEIMNS
>seq2
ACDEFGHIKLMNPQRSTVWY
```

也可以直接输入单条氨基酸序列（不加 `>` 行）。

---

## 常见问题

**Q：安装依赖时报错 `ERROR: Could not find a version that satisfies the requirement`**

A：确认已执行 `conda activate escamppred` 激活了正确的环境，且环境中 Python 版本为 3.10（可用 `python --version` 确认）。

---

**Q：Celery 启动报错 `ValueError: not enough values to unpack`**

A：Windows 下必须加 `--pool=solo`：
```bash
celery -A tasks.celery_app worker --loglevel=info --pool=solo
```

---

**Q：启动时报 `ModuleNotFoundError: No module named 'web'`**

A：在 `tasks.py` 文件最顶部添加以下两行：
```python
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
```

---

**Q：MySQL 连接失败 `Access denied for user 'root'`**

A：检查 `config.py` 中的 `DB_PASSWORD` 是否和 MySQL 安装时设置的密码一致。

---

**Q：提交序列后一直显示"等待处理"**

A：检查 Celery 窗口是否正常运行，没有报错。如果 Celery 报 `ModuleNotFoundError`，参考上面的修复方案。

---

**Q：预测时报 `FileNotFoundError: checkpoints/autoencoder.pt`**

A：`checkpoints/` 目录缺少模型文件。需要先训练模型（`python model/train.py`）或从其他设备复制模型文件。

---

**Q：显存不足 `CUDA out of memory`**

A：在 `config.py` 中减小批量大小：
```python
AE_BATCH_SIZE  = 32   # 原来 512
FE_BATCH_SIZE  = 32   # 原来 64
MLP_BATCH_SIZE = 32   # 原来 64
```

---

## 目录结构

```
escAMPpred/
├── config.py           ← 配置文件（数据库密码在这里改）
├── app.py              ← Flask 主程序
├── tasks.py            ← Celery 异步任务
├── init_db.py          ← 数据库初始化脚本
├── requirements.txt    ← Python 依赖列表
│
├── model/              ← 模型核心代码
│   ├── autoencoder.py
│   ├── feature_extractor.py
│   ├── ensemble.py
│   ├── train.py        ← 运行此文件训练模型
│   └── predict.py
│
├── web/                ← Web 后端
├── templates/          ← HTML 页面
├── data/               ← 数据集（训练用，需手动放置）
├── checkpoints/        ← 模型权重（训练后自动生成）
└── esm_cache/          ← ESM-2 特征缓存（训练后自动生成）
```

---

## 快速检查清单

部署前逐项确认：

- [ ] Python 3.10 已安装，`python --version` 输出 `3.10.x`
- [ ] 虚拟环境已创建并激活
- [ ] 所有依赖已安装（`pip install -r requirements.txt` 无报错）
- [ ] MySQL 服务正在运行
- [ ] Redis / Memurai 服务正在运行
- [ ] `config.py` 中数据库密码已修改
- [ ] `python init_db.py` 执行成功
- [ ] `checkpoints/` 目录下有 4 个模型文件
- [ ] Celery Worker 窗口无报错
- [ ] Flask 窗口显示 `Running on http://0.0.0.0:5000`
