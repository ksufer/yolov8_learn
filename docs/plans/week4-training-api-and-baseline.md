# Week 4 · 理论：训练 API 与超参 / 项目：Baseline 训练 + ONNX dry-run

> 周期：7 天 · 每天 1.5–2 小时

## 学习目标

- **理论**：能讲清楚 `ultralytics.YOLO().train()` 的全部关键参数（学习率/optimizer/EMA/增强/early stopping/resume），并能改自定义 `data.yaml` 接私有数据。
- **项目**：
  1. **跑通云端 baseline**：在 **Google Colab T4** 上用 YOLOv8n 训练完一轮，拿到第一份 mAP 数字（**不追求精度，追求管线打通**）。
  2. **错误分析**：写 notebook，把 FP/FN 可视化，明确"Week 5 要优化什么"。
  3. **本地 TensorRT dry-run（提前防雷）**：在 **Homelab 本地** 做一次 ONNX → engine 转换，确认 Week 6 部署不会临门翻车。**TRT engine 必须在最终部署机器上构建**，不要在 Colab 上转。

## 关键工作流

```
[Google Colab T4]                [Homelab GPU]
   ├── notebook cell 训练           ├── 从 Drive 同步权重
   ├── checkpoint 写 Drive      ←── │
   ├── wandb 远程查看               ├── ONNX export 验证
   └── 断连后 resume 继续  ──────→  ├── TRT engine dry-run（本周末）
                                      └── 错误分析 notebook
```

## 时间预算

| 天 | 内容 | 预估 | 是否云端 |
|----|------|------|---------|
| D1 | 理论：train() 全参数（lr/optimizer/EMA） | 1.5h | 本地 |
| D2 | 理论：增强超参 + close_mosaic + 断点续训 | 1.5h | 本地 |
| D3 | 理论：写 docs/04 + 准备训练 notebook + 配置 wandb | 2h | 本地 |
| D4 | 项目：Colab smoke test（3 epoch）+ 正式 baseline（50 epoch） | 2.5h | **Colab T4** |
| D5 | 项目：从 Drive 取权重 + 本地评估 + 错误分析 notebook | 2h | 本地 |
| D6 | 项目：**Homelab 本地** TensorRT dry-run | 2h | 本地 |
| D7 | 项目：总结 + commit | 1.5h | 本地 |

**云端费用：¥0**（Colab 免费 T4，约消耗 1–2 个 session 的计算单元）。

## 理论模块（产出 `docs/04-training.md`）

### `YOLO().train()` 关键参数表（按使用频率排序）

| 参数 | 默认 | 含义 | 调整建议 |
|------|------|------|---------|
| `data` | - | 指向 `data.yaml` | 必填 |
| `model` | `yolov8n.pt` | 预训练权重或 `.yaml` 结构 | baseline 用 `yolov8n.pt` |
| `epochs` | 100 | 训练轮数 | baseline 50 即可 |
| `batch` | 16 | batch size | 看显存：8G 用 16，12G 用 32 |
| `imgsz` | 640 | 输入尺寸 | 标准 640；小目标多可上 960 |
| `device` | None | `0` / `cpu` / `0,1` | 单卡填 `0` |
| `optimizer` | `auto` | SGD/Adam/AdamW | auto 默认选 SGD |
| `lr0` | 0.01 | 初始学习率（SGD） | 小数据集可降到 0.005 |
| `lrf` | 0.01 | 最终学习率因子（`lr0 × lrf`） | 默认即可 |
| `momentum` | 0.937 | SGD momentum | 默认 |
| `weight_decay` | 0.0005 | L2 正则 | 默认 |
| `warmup_epochs` | 3 | 学习率 warmup | 默认 |
| `cos_lr` | False | 余弦衰减 | 试 True 看效果 |
| `patience` | 100 | early stopping | 设为 20–30 |
| `save_period` | -1 | 每 N epoch 存 ckpt | 设为 5 便于恢复 |
| `resume` | False | 断点续训 | 续训时填权重路径 |
| `pretrained` | True | 加载预训练权重 | 必开 |
| `amp` | True | 混合精度 | 默认开 |
| `cache` | False | 缓存图到内存/磁盘 | 数据少时开 `ram` |
| `mosaic` | 1.0 | mosaic 概率 | baseline 不调 |
| `close_mosaic` | 10 | 最后 N epoch 关 mosaic | 默认 |

### 增强超参（在 `data.yaml` 同级或单独 `hyp.yaml`）

```yaml
hsv_h: 0.015
hsv_s: 0.7
hsv_v: 0.4
degrees: 0.0       # 旋转角度
translate: 0.1
scale: 0.5
shear: 0.0
perspective: 0.0
flipud: 0.0
fliplr: 0.5
mosaic: 1.0
mixup: 0.0
copy_paste: 0.0
```

### 断点续训

```python
from ultralytics import YOLO
model = YOLO("runs/detect/train/weights/last.pt")
model.train(resume=True)
```

### 自测题

1. `epochs=100, patience=20` 是什么意思？
2. `imgsz=960` 和 `imgsz=640` 的训练时间差异大概是多少倍？
3. `close_mosaic=10` 关掉 mosaic 后，模型在做什么？
4. 为什么 `resume=True` 不需要再传 `data` 参数？

## 项目模块

### 1. 训练 Notebook `notebooks/week4_baseline_training.ipynb`

这是 Week 4 的核心交付物。在 Colab 中逐 cell 执行，**每次 session 开始必须从 Cell 1 重跑**。

```python
# ── Cell 1：挂载 Drive（每次 session 第一步）──────────────────────
from google.colab import drive
drive.mount('/content/drive')
import os

DRIVE_ROOT = '/content/drive/MyDrive/yolov8_learn'
os.makedirs(f'{DRIVE_ROOT}/runs', exist_ok=True)
print("Drive mounted:", DRIVE_ROOT)
```

```python
# ── Cell 2：安装依赖（每次 session 重装，约 60s）────────────────────
!pip install -q ultralytics wandb
```

```python
# ── Cell 3：解压数据集到本地 SSD（Drive IO 慢，必须先解压）──────────
import os
if not os.path.exists('/content/yolo_dataset'):
    print("Extracting dataset from Drive...")
    !tar -xzf {DRIVE_ROOT}/data/yolo_dataset_v1.tar.gz -C /content/
    print("Done.")
else:
    print("Dataset already extracted.")
```

```python
# ── Cell 4：验证 GPU ──────────────────────────────────────────────
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
# 期望: True  Tesla T4
```

```python
# ── Cell 5：wandb 登录（首次粘 token，后续 Secrets 里配置）──────────
import wandb
wandb.login()   # 或: os.environ['WANDB_API_KEY'] = 'your-key'
```

```python
# ── Cell 6：Baseline 训练（含 resume 逻辑，可安全重跑）────────────
from ultralytics import YOLO
from pathlib import Path

DRIVE_ROOT = '/content/drive/MyDrive/yolov8_learn'
last_pt = Path(f'{DRIVE_ROOT}/runs/baseline_yolov8n_v1/weights/last.pt')

model = YOLO(str(last_pt) if last_pt.exists() else 'yolov8n.pt')

model.train(
    data='/content/yolo_dataset/data.yaml',
    epochs=50,
    imgsz=640,
    batch=16,               # T4 16GB 安全值，yolov8n 约用 6GB
    device=0,
    patience=20,
    save_period=5,          # 每 5 epoch 写一次 checkpoint 到 Drive
    project=f'{DRIVE_ROOT}/runs',
    name='baseline_yolov8n_v1',
    resume=last_pt.exists(),
    seed=42,
    deterministic=True,
    cache='disk',           # T4 内存 12GB，用磁盘缓存避免 OOM
)
print("Training complete. Weights saved to Drive.")
```

> **断连后续跑**：重新打开 Colab，从 Cell 1 开始重跑，Cell 6 会自动检测 `last.pt` 存在，以 `resume=True` 继续。

### 2. Colab 训练工作流（关键 SOP）

```
步骤 1：打开 notebooks/week4_baseline_training.ipynb
步骤 2：Runtime → Change runtime type → T4 GPU
步骤 3：按顺序执行 Cell 1~5（Drive 挂载 + 依赖 + 解压 + 验证）
步骤 4：smoke test（先把 epochs=3 临时确认管线通）
步骤 5：改回 epochs=50，执行 Cell 6 开始正式训练（约 1.5~2h on T4）
步骤 6：在本地 wandb 网页实时看训练曲线
步骤 7：训练结束，Drive 里已有 best.pt / last.pt，session 自然断开即可
```

### 3. wandb 配置

为什么必须用：
- Colab session 随时可能断连，wandb 在云端持续记录指标
- 自动记录指标曲线、超参、系统资源
- Week 5 多组实验自动对比

在 Colab Notebook 的 **Secrets**（🔑 图标）中配置 `WANDB_API_KEY`，训练 cell 中读取：

```python
from google.colab import userdata
import os
os.environ['WANDB_API_KEY'] = userdata.get('WANDB_API_KEY')
```

ultralytics 训练自动集成 wandb，无需改训练代码。

### 4. smoke test → baseline 的两阶段

**阶段 1：smoke test（3 epoch，约 5 分钟）**

临时修改 Cell 6 中的 `epochs=3`，验证：loss 下降、val 跑得动、checkpoint 写入 Drive、wandb 有数据。

**阶段 2：正式 baseline（50 epoch，T4 约 1.5–2 小时）**

smoke test 通过后改回 `epochs=50`，重新运行 Cell 6，挂着浏览器等结果。

> T4 vs A100：yolov8n 50epoch 在 T4 约 1.5–2h，A100 约 1h。差距可接受，**费用差距是 ¥10 vs ¥0**。

### 5. 权重同步回本地

训练结束后，从 Google Drive 下载到本地（Drive 同步客户端或直接下载）：

```bash
# 方式一：rclone（推荐）
rclone copy gdrive:yolov8_learn/runs/detect/baseline_yolov8n_v1/ \
  ./runs/detect/baseline_yolov8n_v1/

# 方式二：Drive 网页 → 右键下载 zip
```

**关键文件**：`weights/best.pt` + `weights/last.pt` + `results.png` + `confusion_matrix.png`。

### 6. 评估 `scripts/eval.py`（本地或 Colab 都可）

```python
from ultralytics import YOLO
model = YOLO("runs/detect/baseline_yolov8n_v1/weights/best.pt")
metrics = model.val(data="configs/data.yaml", split="val")
print(metrics.box.map, metrics.box.map50)  # mAP@0.5:0.95, mAP@0.5
```

记录 baseline 数字到 `docs/experiments.md`：

```markdown
| Exp ID | Model | Data | Epochs | mAP@0.5 | mAP@0.5:0.95 | 训练耗时 | 费用 | 备注 |
|--------|-------|------|--------|---------|--------------|----------|------|------|
| baseline-v1 | yolov8n | v1 | 50 | 0.XX | 0.XX | 1.5h on T4 | ¥0 | 首次跑通 |
```

### 7. 错误分析 notebook `notebooks/04_error_analysis.ipynb`（本地跑）

至少做 4 件事：

1. **混淆矩阵**：直接用 ultralytics 输出 `confusion_matrix.png`，分析哪两类容易混
2. **FP/FN 可视化**：自己写一段逐图可视化，红框 = FP，蓝框 = FN
3. **按 bbox 尺寸分桶看 mAP**：小目标是不是显著差？
4. **结论写入 `docs/04-baseline-analysis.md`**：「Week 5 要优化的 3 件事」

### 8. ★ TensorRT dry-run（**在 Homelab 本地执行**）

> **核心原则**：TRT engine 与 GPU 型号 + 驱动 + CUDA + TRT 版本强耦合。Colab T4（sm_75）转的 engine **不能**在 Homelab（RTX 4060/4090，sm_89）上跑。因此 engine 必须在 **最终部署机器**（Homelab）上构建。

```bash
# 步骤 1：在 Homelab 本地导出 ONNX（不依赖云）
# 用从云端同步回来的 best.pt
yolo export model=runs/detect/baseline_yolov8n_v1/weights/best.pt \
  format=onnx imgsz=640 opset=12 simplify=True

# 步骤 2：拉 TensorRT 容器（匹配你 Homelab 的 CUDA 版本）
# 查 Homelab CUDA：nvidia-smi 看 CUDA Version
docker pull nvcr.io/nvidia/tensorrt:24.10-py3   # CUDA 12.6
# 如果驱动较旧，用 24.05（CUDA 12.4）或更早

# 步骤 3：容器内 trtexec 转 engine
docker run --rm --gpus all \
  -v "$(pwd)/runs/detect/baseline_yolov8n_v1/weights:/workspace" \
  nvcr.io/nvidia/tensorrt:24.10-py3 \
  trtexec --onnx=/workspace/best.onnx \
          --saveEngine=/workspace/best.engine \
          --fp16
```

成功标志：
- `.engine` 文件生成（几十 MB）
- `trtexec` 输出 `PASSED` + 推理时延（应该 < 5ms/图）

只要这三步**任何一步**报错，立刻记到 `docs/04-trt-dryrun.md`，Week 6 重点解决。常见坑：
- **驱动版本不支持容器内 TRT 版本** → 换更早的镜像（如 23.12-py3）
- **`nvidia-container-toolkit` 没装** → `sudo pacman -S nvidia-container-toolkit && sudo systemctl restart docker`
- **`--gpus all` 报错** → 检查 `docker info | grep nvidia`

**dry-run 不要求性能调优**，只验证可执行性。

## 输出物（DoD）

- [ ] `docs/04-training.md` 完成
- [ ] `notebooks/week4_baseline_training.ipynb` 完成（含 Drive 挂载 + resume + wandb 逻辑）
- [ ] `scripts/eval.py`
- [ ] **Colab** wandb 登录完成，能远程看曲线
- [ ] **Colab** smoke test（3 epoch）通过，checkpoint 写入 Drive
- [ ] **Colab** baseline（50 epoch）训练完成，`best.pt` 在 Drive
- [ ] **本地**已从 Drive 同步 `runs/detect/baseline_yolov8n_v1/`（含 `best.pt`、`results.png`、`confusion_matrix.png`）
- [ ] `docs/experiments.md` 记录 baseline 数字 + 训练耗时（T4 时间）+ 费用（¥0）
- [ ] `notebooks/week4_error_analysis.ipynb` 完成
- [ ] `docs/04-baseline-analysis.md` 列出 Week 5 优化方向
- [ ] **Homelab 本地** TRT dry-run 完成，`docs/04-trt-dryrun.md` 记录结果
- [ ] commit：`feat(train): baseline yolov8n trained on colab t4, mAP@0.5=X.XX` + `chore(deploy): verify local trt build pipeline`

## 风险与对策

| 风险 | 对策 |
|------|------|
| T4 显存爆（OOM） | yolov8n batch=16 安全；若爆降到 batch=8；imgsz 不要超过 640 |
| Loss 爆炸 / NaN | 关闭 amp 验证；学习率减半 |
| mAP 接近 0 | 99% 是 `data.yaml` 路径错（path 写的是本地路径，Colab 找不到）或类别 id 对不上 |
| Colab session 断连 | 正常现象；从 Cell 1 重跑，Cell 6 自动 resume，**不丢进度** |
| Colab 当日计算单元耗尽 | 停止，次日 GPU 配额重置；smoke test 少用额度，50epoch 一口气跑完最省 |
| Drive 写入速度慢导致训练卡顿 | `cache='disk'`（写本地 `/content/`）；`save_period=5` 而非每 epoch |
| Homelab TRT 容器拉不下来 | 用 `daocloud.io/nvcr.io/...` 或 docker 配置阿里云镜像加速器 |
| Homelab 驱动版本太老 | `nvidia-smi` 查 CUDA Version，对照选 `nvcr.io/nvidia/tensorrt` 版本表 |
| 想在 Colab 转 ONNX 验证 | 可以，但**只测可行性**；engine 永远在 Homelab 转 |

## 与 Week 5 的衔接

Week 4 拿到：
- baseline 数字（地板线）
- 错误分析报告（要优化什么）
- TRT 可行性（提前知道部署难度）
- `notebooks/week4_baseline_training.ipynb`（可直接复用为 Week 5 的实验 notebook 模板）

Week 5 上来就能直接开 4–6 组对比实验，**不会浪费时间在管线 debug 上**。
