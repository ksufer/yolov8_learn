# Week 4 · 理论：训练 API 与超参 / 项目：Baseline 训练 + ONNX dry-run

> 周期：7 天 · 每天 1.5–2 小时

## 学习目标

- **理论**：能讲清楚 `ultralytics.YOLO().train()` 的全部关键参数（学习率/optimizer/EMA/增强/early stopping/resume），并能改自定义 `data.yaml` 接私有数据。
- **项目**：
  1. **跑通云端 baseline**：在 **AutoDL A100** 上用 YOLOv8n 训练完一轮，拿到第一份 mAP 数字（**不追求精度，追求管线打通**）。
  2. **错误分析**：写 notebook，把 FP/FN 可视化，明确"Week 5 要优化什么"。
  3. **本地 TensorRT dry-run（提前防雷）**：在 **Homelab 本地** 做一次 ONNX → engine 转换，确认 Week 6 部署不会临门翻车。**TRT engine 必须在最终部署机器上构建**，不要在 AutoDL 上转。

## 关键工作流

```
[AutoDL A100]                   [Homelab GPU]
   ├── tmux 训练                    ├── 接收同步过来的权重
   ├── wandb 远程查看             ←── │
   ├── 训练结束自动关机             ├── ONNX export 验证
   └── 同步权重回本地    ──────────→├── TRT engine dry-run（本周末）
                                      └── 错误分析 notebook
```

## 时间预算

| 天 | 内容 | 预估 | 是否云端 |
|----|------|------|---------|
| D1 | 理论：train() 全参数（lr/optimizer/EMA） | 1.5h | 本地 |
| D2 | 理论：增强超参 + close_mosaic + 断点续训 | 1.5h | 本地 |
| D3 | 理论：写 docs/04 + 准备训练脚本 + 配置 wandb | 2h | 本地 |
| D4 | 项目：AutoDL 上 smoke test（10 epoch）+ 正式 baseline（50 epoch） | 2.5h | **云端** |
| D5 | 项目：同步权重回本地 + 评估 + 错误分析 notebook | 2h | 本地 |
| D6 | 项目：**Homelab 本地** TensorRT dry-run | 2h | 本地 |
| D7 | 项目：总结 + commit | 1.5h | 本地 |

**预估云端费用**：A100 40GB × baseline 训练 ~1.5h × 7 元/h ≈ **10–15 元**（含 smoke test 失败重跑）。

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

### 1. 训练脚本 `scripts/train_baseline.py`（云端运行）

```python
"""
YOLOv8n baseline training on AutoDL A100.

Run on AutoDL inside tmux:
    cd /root/autodl-tmp/yolov8_learn
    source .venv/bin/activate
    python scripts/train_baseline.py
"""
import os
from ultralytics import YOLO


def main() -> None:
    os.environ.setdefault("WANDB_PROJECT", "yolov8-defect")
    os.environ.setdefault("WANDB_NAME", "baseline_yolov8n_v1")

    model = YOLO("yolov8n.pt")
    model.train(
        data="configs/data.yaml",
        epochs=50,
        imgsz=640,
        batch=32,                          # A100 40GB 用大 batch
        device=0,
        patience=20,
        save_period=5,
        project="/root/autodl-tmp/runs",   # 写到持久盘
        name="baseline_yolov8n_v1",
        seed=42,
        deterministic=True,
        cache="ram",                       # 数据少时直接缓存内存
    )


if __name__ == "__main__":
    main()
```

### 2. AutoDL 训练工作流（关键 SOP）

```bash
# 步骤 1：开机（控制台或 CLI）
# 步骤 2：SSH 进实例
ssh autodl-yolov8

# 步骤 3：进入项目
cd /root/autodl-tmp/yolov8_learn
git pull
source .venv/bin/activate

# 步骤 4：开学术加速 + wandb 登录
source /etc/network_turbo
wandb login           # 首次需要粘 token；token 写进 ~/.netrc 后免登录

# 步骤 5：开 tmux（防止断网中断训练）
tmux new -s train

# 步骤 6：smoke test（先验证管线，3-5 分钟）
python scripts/train_baseline.py  # 改 epochs=3 跑一次

# 步骤 7：正式 baseline（50 epoch，约 1-1.5h）
python scripts/train_baseline.py

# 步骤 8：训练结束，tmux 内自动关机（见下方训练脚本扩展）
# Ctrl+B D 退出 tmux（保留进程）
# 在本地 wandb 网页看进度，到点回来取结果
```

#### 训练后自动关机（推荐）

修改 `train_baseline.py` 末尾加：

```python
if __name__ == "__main__":
    main()
    # 训练完成后等 60 秒，给同步留时间，然后关机
    import os, time
    time.sleep(60)
    os.system("shutdown -h now")
```

这样跑完不需要手动关机，**绝不会因为忘关被刷夜费**。

### 3. wandb 配置（云端训练几乎必需）

为什么必须用：
- 本地无法 SSH 看进度（关电脑/换网络都不影响云端跑）
- 自动记录指标曲线、超参、系统资源
- 多组实验自动对比

操作：

```bash
# 本地或云端任意位置
pip install wandb
wandb login   # 登录后会写 ~/.netrc，云端一次性配置
```

ultralytics 训练自动集成 wandb，不需要改代码——只要 `wandb login` 过，训练曲线就会自动同步。

> **数据敏感性提醒**：训练图像不会上传 wandb，只有曲线和指标。如果你的数据极其敏感想完全本地，改用 `tensorboard --logdir runs/`，但要做端口转发：`ssh -L 6006:localhost:6006 autodl-yolov8`。

### 4. smoke test → baseline 的两阶段

**阶段 1：smoke test（3 epoch，5 分钟，~0.5 元）**

```bash
# 临时把 epochs 改 3
python scripts/train_baseline.py
```

验证：loss 下降、val 跑得动、能存 ckpt、wandb 有数据。

**阶段 2：正式 baseline（50 epoch，~1.5h，~10 元）**

成功后改回 50 epoch 跑全量，挂 tmux + 自动关机。

### 5. 权重同步回本地

实例关机前（或下次开机后），把 `runs/` 同步回本地：

```bash
# 在本地跑（rsync 远程同步）
rsync -avzP -e "ssh -p <PORT>" \
  root@<HOST>:/root/autodl-tmp/runs/detect/baseline_yolov8n_v1/ \
  ./runs/detect/baseline_yolov8n_v1/
```

**关键文件**：`weights/best.pt` + `weights/last.pt` + `results.png` + `confusion_matrix.png`。

### 6. 评估 `scripts/eval.py`（本地或云端都可）

```python
from ultralytics import YOLO
model = YOLO("runs/detect/baseline_yolov8n_v1/weights/best.pt")
metrics = model.val(data="configs/data.yaml", split="val")
print(metrics.box.map, metrics.box.map50)  # mAP@0.5:0.95, mAP@0.5
```

记录 baseline 数字到 `docs/experiments.md`：

```markdown
| Exp ID | Model | Data | Epochs | mAP@0.5 | mAP@0.5:0.95 | 训练耗时 | AutoDL 费用 | 备注 |
|--------|-------|------|--------|---------|--------------|----------|-------------|------|
| baseline-v1 | yolov8n | v1 | 50 | 0.XX | 0.XX | 1.5h | ~10 元 | 首次跑通 |
```

### 7. 错误分析 notebook `notebooks/04_error_analysis.ipynb`（本地跑）

至少做 4 件事：

1. **混淆矩阵**：直接用 ultralytics 输出 `confusion_matrix.png`，分析哪两类容易混
2. **FP/FN 可视化**：自己写一段逐图可视化，红框 = FP，蓝框 = FN
3. **按 bbox 尺寸分桶看 mAP**：小目标是不是显著差？
4. **结论写入 `docs/04-baseline-analysis.md`**：「Week 5 要优化的 3 件事」

### 8. ★ TensorRT dry-run（**在 Homelab 本地执行**）

> **核心原则**：TRT engine 与 GPU 型号 + 驱动 + CUDA + TRT 版本强耦合。AutoDL（可能 A100 + CUDA 12.4）转的 engine **不能**在 Homelab（可能 RTX 4060 + CUDA 12.1）上跑。因此 engine 必须在 **最终部署机器**（Homelab）上构建。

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
- [ ] `scripts/train_baseline.py`（含训练完自动关机逻辑）
- [ ] `scripts/eval.py`
- [ ] **AutoDL** 上 `wandb login` 完成，能远程看曲线
- [ ] **AutoDL** smoke test（3 epoch）通过
- [ ] **AutoDL** baseline（50 epoch）训练完成，实例已关机
- [ ] **本地**已同步 `runs/detect/baseline_yolov8n_v1/`（含 `best.pt`、`results.png`、`confusion_matrix.png`）
- [ ] `docs/experiments.md` 记录 baseline 数字 + 训练耗时 + AutoDL 费用
- [ ] `notebooks/04_error_analysis.ipynb` 完成
- [ ] `docs/04-baseline-analysis.md` 列出 Week 5 优化方向
- [ ] **Homelab 本地** TRT dry-run 完成，`docs/04-trt-dryrun.md` 记录结果
- [ ] commit：`feat(train): baseline yolov8n trained, mAP@0.5=X.XX` + `chore(deploy): verify local trt build pipeline`

## 风险与对策

| 风险 | 对策 |
|------|------|
| 显存爆（OOM） | A100 40GB 几乎不会爆，除非 imgsz=1280；4090 24GB 把 batch 改 16 |
| Loss 爆炸 / NaN | 关闭 amp 验证；学习率减半 |
| mAP 接近 0 | 99% 是 `data.yaml` 路径错（云端 `path:` 写成本地绝对路径了） 或 类别 id 对不上 |
| AutoDL 训练中途断网 | 用 tmux 守护；wandb 不会中断；`shutdown -h` 在脚本末尾兜底 |
| 训完忘关机 → 凌晨刷夜费 | `train_baseline.py` 末尾必须有 `os.system("shutdown -h now")` |
| Homelab TRT 容器拉不下来 | 用 `daocloud.io/nvcr.io/...` 或 docker 配置阿里云镜像加速器 |
| Homelab 驱动版本太老 | `nvidia-smi` 查 CUDA Version，对照选 `nvcr.io/nvidia/tensorrt` 版本表 |
| AutoDL 转 ONNX 也想试 | 可以，但**只测可行性**；engine 永远在 Homelab 转 |

## 与 Week 5 的衔接

Week 4 拿到：
- baseline 数字（地板线）
- 错误分析报告（要优化什么）
- TRT 可行性（提前知道部署难度）

Week 5 上来就能直接开 4–6 组对比实验，**不会浪费时间在管线 debug 上**。
