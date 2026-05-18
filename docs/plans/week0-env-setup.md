# Week 0 · 预备：环境与目录骨架

> 周期：1–2 天 · 强制前置，不可跳过

## 整体架构（Colab 训练-本地部署）

> 本项目采用 **「Google Colab T4 训练 → ONNX 导出 → Homelab 本地转 TensorRT → 本地 GPU 部署」** 架构。Week 0 要把两端环境都搭好：
>
> - **本地（Arch Linux + Homelab）**：数据梳理、标注、推理 demo、最终部署
> - **云端（Google Colab 免费 T4 16GB）**：训练、调参、ONNX 导出，**零费用**
>
> 关键纪律：
> 1. **TensorRT engine 不可跨机器**。Colab 转的 `.engine` 拿回 Homelab 大概率不可用，**engine 只在 Homelab 本地构建**。
> 2. **Google Drive 才是持久盘**。所有数据/权重/runs 必须写入 `/content/drive/MyDrive/yolov8_learn/`，Colab session 断连后 `/content/` 内容全部丢失。
> 3. **save_period=5 保命**。每 5 个 epoch 自动存 checkpoint 到 Drive，断连后 resume 继续跑。

## 学习目标

- 拿到一个 **可复现、能跑 CUDA、ultralytics 装好** 的 **本地** Python 环境。
- 在 Colab 上跑通一次 `yolo predict`，证明云端 T4 可用，Drive 挂载成功。
- 拿到一个 **后续 6 周不需要再调整** 的项目目录骨架。
- 第一次提交 commit，建立 Conventional Commits 节奏。

## 时间预算

| 模块 | 预估 |
|------|------|
| **本地侧** 修 pyproject + 重建 venv | 30 min |
| **本地侧** 装 ultralytics + 验证 | 30 min |
| **本地侧** 验证 CUDA / 跑一次 predict | 30 min |
| 目录骨架 + .gitignore + 首次 commit | 30 min |
| **云端侧** Colab + Drive 环境配置 + 验证 | 30 min |
| **合计** | **2.5 小时** |

## 任务清单（本地侧）

### 1. 修复 Python 版本约束（必做第一步）

`pyproject.toml` 当前 `requires-python = ">=3.14"`，torch/torchvision **没有** 3.14 的 wheel，必须降到 3.11 或 3.12。

```toml
# pyproject.toml
requires-python = ">=3.11,<3.13"
```

然后：

```bash
rm -rf .venv
uv venv --python 3.12
source .venv/bin/activate
```

### 2. 安装依赖（用 uv add 写入 pyproject.toml）

```bash
uv add ultralytics opencv-python onnx onnxruntime-gpu
uv add fastapi uvicorn pydantic jupyter
uv add --dev ruff pytest
```

> 注意：`onnxruntime-gpu` 需要本机有 CUDA 12+；如果失败先装 `onnxruntime`，Week 6 再升级。

### 3. CUDA 验证（必须全部 True）

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
nvidia-smi
```

期望：torch 输出 `True` + GPU 型号；`nvidia-smi` 能看到驱动版本和 CUDA 版本。

### 4. 安装即验证（30 秒拿到正反馈）

```bash
yolo predict model=yolov8n.pt source='https://ultralytics.com/images/bus.jpg'
```

期望：在 `runs/detect/predict/` 看到画了 bbox 的 `bus.jpg`，类别有 `person`、`bus`。**只要这一步通过，Week 0 主体就稳了。**

### 5. 建立项目目录骨架

```bash
mkdir -p docs notebooks data/{raw,labeled,yolo_dataset} configs scripts runs app deploy tests
touch docs/.gitkeep notebooks/.gitkeep configs/.gitkeep scripts/.gitkeep app/.gitkeep deploy/.gitkeep tests/.gitkeep
```

### 6. `.gitignore`（关键，避免把数据和模型权重塞进 git）

```gitignore
.venv/
__pycache__/
*.pyc
.ipynb_checkpoints/

data/raw/
data/labeled/
data/yolo_dataset/
runs/
*.pt
*.onnx
*.engine
*.plan
```

### 7. 首次 commit

```bash
git add .
git commit -m "chore: bootstrap project skeleton and pin python 3.12"
```

## 任务清单（云端侧 · Google Colab）

> 目标：在 Colab 上拿到一个 **T4 GPU 可用、Drive 挂载成功、能跑 `yolo predict`** 的 notebook 环境，验证云端链路。本周只跑预测，不开始训练。

### 8. 打开 Colab 并挂载 Drive

1. 访问 [colab.research.google.com](https://colab.research.google.com)，新建 notebook，**Runtime → Change runtime type → T4 GPU**。
2. 使用 Cursor 的 Jupyter 插件连接 Colab 内核（参考 Colab 连接文档）。
3. 第一个 cell 固定写法，挂载 Drive 并建立项目目录：

```python
from google.colab import drive
drive.mount('/content/drive')

import os
DRIVE_ROOT = '/content/drive/MyDrive/yolov8_learn'
os.makedirs(f'{DRIVE_ROOT}/runs', exist_ok=True)
os.makedirs(f'{DRIVE_ROOT}/data', exist_ok=True)
print("Drive mounted, project dir ready:", DRIVE_ROOT)
```

### 9. 云端安装依赖

Colab 每次新 session 都需要重新安装（约 1–2 分钟），这是正常现象：

```python
# 每次 session 开始时执行
!pip install -q ultralytics opencv-python-headless onnx wandb
```

### 10. 云端 CUDA + predict 验证

```python
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
# 期望: True + Tesla T4
```

```python
!yolo predict model=yolov8n.pt \
  source='https://ultralytics.com/images/bus.jpg' \
  project='/content/drive/MyDrive/yolov8_learn/runs' \
  name=week0_test
```

期望：输出 `True` + `Tesla T4`；Drive 的 `runs/week0_test/` 下有结果图（可在 Drive 网页确认）。

> **重要**：预测结果写到 Drive，断开 session 也不会丢失。这是后续训练的核心模式。

### 11. 将 week0 验证 notebook 存档

把该 notebook 文件（`.ipynb`）保存到 `notebooks/week0_colab_setup.ipynb`（通过 Drive 同步或手动下载后 commit 到本地仓库）。

## 输出物（DoD）

**本地侧**：
- [ ] `pyproject.toml` 的 `requires-python` 已改为 `>=3.11,<3.13`
- [ ] `.venv` 已重建，`uv sync` 无报错
- [ ] `torch.cuda.is_available()` 返回 `True`
- [ ] `yolo predict ... bus.jpg` 成功输出带 bbox 的图
- [ ] 目录骨架就位（docs / notebooks / data / configs / scripts / runs / app / deploy / tests）
- [ ] `.gitignore` 屏蔽掉 `data/`、`runs/`、`*.pt`、`*.onnx`
- [ ] 完成首个 commit

**云端侧（Colab）**：
- [ ] Colab notebook Runtime 切换为 T4 GPU 成功
- [ ] Drive 挂载成功，`/content/drive/MyDrive/yolov8_learn/` 目录已建
- [ ] Colab 内 `torch.cuda.is_available()` 返回 `True`，GPU 显示 `Tesla T4`
- [ ] `yolo predict bus.jpg` 成功，结果写入 Drive
- [ ] `notebooks/week0_colab_setup.ipynb` commit 到仓库

## 风险与对策

| 风险 | 对策 |
|------|------|
| `pip install ultralytics` 卡在 nvidia-* 包下载 | 用 `-i https://pypi.tuna.tsinghua.edu.cn/simple` 切清华源；或 `pip install --no-cache-dir ultralytics` 重试 |
| `onnxruntime-gpu` 装不上 | 先装 CPU 版 `onnxruntime`，Week 6 再处理 |
| 本机没有 GPU / 驱动旧 | 本地只做标注/推理，训练全程上 Colab |
| Colab 分配不到 T4（显示"No GPU available"） | 换时间段重试（避开 US 工作日白天）；或切换账号 |
| Colab 每日计算单元耗尽 | 停止当天 GPU 使用；次日重置后继续（或用 Colab Pro $10/月作备用） |
| session 断连数据丢失 | **铁律**：所有输出一律写 Drive，`project` 参数必须指向 Drive 路径 |

## 与 Week 1 的衔接

Week 0 跑通 `yolo predict` 后，**保留这条 notebook cell**，Week 1 项目侧会用它在自己的巡检图上做"零标注预览"，作为后续标注的参考。

Colab session 本周用完即关，Week 1 全程在本地处理数据，**不会消耗 Colab 计算单元**。
