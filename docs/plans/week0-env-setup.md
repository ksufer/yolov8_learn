# Week 0 · 预备：环境与目录骨架

> 周期：1–2 天 · 强制前置，不可跳过

## 整体架构（云训-本部）

> 本项目采用 **「AutoDL 训练 → ONNX 导出 → Homelab 本地转 TensorRT → 本地 GPU 部署」** 架构。Week 0 要把两端环境都搭好：
>
> - **本地（Arch Linux + Homelab）**：数据梳理、标注、推理 demo、最终部署
> - **云端（AutoDL A100 40GB）**：训练、调参、ONNX 导出
>
> 关键纪律：
> 1. **TensorRT engine 不可跨机器**。AutoDL 转的 `.engine` 拿回 Homelab 大概率不可用，**engine 只在 Homelab 本地构建**。
> 2. **autodl-tmp 才是持久盘**。所有数据/权重/runs 必须放 `/root/autodl-tmp/`，系统盘关机清空。
> 3. **训完立刻关机**。AutoDL 按秒计费，A100 40GB 约 6–8 元/小时。

## 学习目标

- 拿到一个 **可复现、能跑 CUDA、ultralytics 装好** 的 **本地** Python 环境。
- 在 AutoDL 上跑通一次 `yolo predict`，证明云端环境可用。
- 拿到一个 **后续 6 周不需要再调整** 的项目目录骨架。
- 第一次提交 commit，建立 Conventional Commits 节奏。

## 时间预算

| 模块 | 预估 |
|------|------|
| **本地侧** 修 pyproject + 重建 venv | 30 min |
| **本地侧** 装 ultralytics + 验证 | 30 min |
| **本地侧** 验证 CUDA / 跑一次 predict | 30 min |
| 目录骨架 + .gitignore + 首次 commit | 30 min |
| **云端侧** AutoDL 注册 + 实例 + SSH 配置 | 45 min |
| **云端侧** 装 ultralytics + 验证 | 30 min |
| **合计** | **3–3.5 小时** |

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

## 任务清单（云端侧 · AutoDL）

> 目标：在 AutoDL 上拿到一个 **能 SSH 登录、能跑 `yolo predict`** 的 A100 实例，验证云端链路。本周只跑预测，不开始训练。

### 8. 创建 AutoDL 实例

1. 注册账号 → 充值 50–100 元起
2. 选择实例：
   - **GPU**：A100 40GB（推荐） / RTX 4090（省钱）
   - **镜像**：`PyTorch 2.3 / Python 3.10 / CUDA 12.1`（或 `2.5 / CUDA 12.4`）
   - **数据盘**：默认 50GB `/root/autodl-tmp/`（持久，关机不丢）
   - **计费方式**：**按量计费**（用完关机不计费）
3. **重要**：实例创建后立刻确认 `/root/autodl-tmp/` 存在，所有数据必须放这里。系统盘 `/root` 关机会被清空（除了你装的软件，autodl 会做镜像保留）。

### 9. SSH 配置（用 VSCode/Cursor Remote 最舒服）

AutoDL 控制台 → 实例详情 → 复制 SSH 命令：

```bash
ssh -p <PORT> root@<HOST>
```

写进 `~/.ssh/config` 方便后续使用：

```
Host autodl-yolov8
    HostName <HOST>
    Port <PORT>
    User root
    IdentityFile ~/.ssh/id_rsa
    ServerAliveInterval 60
```

测试：`ssh autodl-yolov8` 直接登录成功。

### 10. 云端环境配置

实例内一次性跑完：

```bash
# 开启 AutoDL 学术加速（github/pypi 翻墙）
source /etc/network_turbo

# 在持久盘 clone 仓库
cd /root/autodl-tmp
git clone <你的仓库地址> yolov8_learn
cd yolov8_learn

# 创建虚拟环境（用 conda 自带的也行，但隔离更干净）
python -m venv .venv
source .venv/bin/activate

# 装依赖（云端不需要 jupyter/标注工具，最小集）
pip install -U pip
pip install ultralytics opencv-python-headless onnx wandb tensorboard
```

> 注意：云端用 `opencv-python-headless`（不带 GUI），比 `opencv-python` 小且无 Qt 依赖。

### 11. 云端 CUDA + predict 验证

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
yolo predict model=yolov8n.pt source='https://ultralytics.com/images/bus.jpg' project=/root/autodl-tmp/runs
```

期望：输出 `True` + `NVIDIA A100-PCIE-40GB`；`runs/` 下有结果图。

### 12. 关机！

```bash
# 在 AutoDL 网页控制台点「关机」，或：
shutdown -h now
```

**当前账户立即停止计费**。本周 0 实际只花你 ~半小时机时，约 3–4 元。

## 输出物（DoD）

**本地侧**：
- [ ] `pyproject.toml` 的 `requires-python` 已改为 `>=3.11,<3.13`
- [ ] `.venv` 已重建，`uv sync` 无报错
- [ ] `torch.cuda.is_available()` 返回 `True`
- [ ] `yolo predict ... bus.jpg` 成功输出带 bbox 的图
- [ ] 目录骨架就位（docs / notebooks / data / configs / scripts / runs / app / deploy / tests）
- [ ] `.gitignore` 屏蔽掉 `data/`、`runs/`、`*.pt`、`*.onnx`
- [ ] 完成首个 commit

**云端侧**：
- [ ] AutoDL 账号 + A100 实例创建成功
- [ ] `~/.ssh/config` 配置完成，可直接 `ssh autodl-yolov8`
- [ ] 仓库 clone 到 `/root/autodl-tmp/yolov8_learn`
- [ ] 云端 `yolo predict bus.jpg` 成功
- [ ] **实例已关机**（不计费）

## 风险与对策

| 风险 | 对策 |
|------|------|
| `uv add ultralytics` 卡在 nvidia-* 包下载（你现在就遇到了） | 用 `UV_INDEX_URL` 切清华/阿里源；或者直接 `uv pip install -U ultralytics` 重试 |
| `onnxruntime-gpu` 装不上 | 先装 CPU 版 `onnxruntime`，Week 6 再处理 |
| 本机没有 GPU / 驱动旧 | 本地只做标注/推理，训练全程上 AutoDL |
| AutoDL 实例选不到 A100 | 改 4090（24GB），后续训练 `batch` 减半即可 |
| AutoDL 关机后 conda/pip 装的东西消失 | 装东西尽量装到 `/root/autodl-tmp/.venv`；或者把实例做成镜像（控制台→保存镜像） |
| 误把数据放系统盘 → 关机丢失 | **铁律**：数据/权重/runs 一律放 `/root/autodl-tmp/`，绝不放 `/root/` |

## 与 Week 1 的衔接

Week 0 跑通 `yolo predict` 后，**保留这条命令**，Week 1 项目侧会用它在自己的巡检图上做"零标注预览"，作为后续标注的参考。

云端实例本周保持关机，Week 1 全程在本地处理数据，**不会产生云端费用**。
