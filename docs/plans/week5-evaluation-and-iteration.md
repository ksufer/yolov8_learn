# Week 5 · 理论：评估与调参 / 项目：模型迭代

> 周期：7 天 · 每天 1.5–2 小时

## 学习目标

- **理论**：彻底搞懂 mAP@0.5 / mAP@0.5:0.95 / PR 曲线 / 混淆矩阵，能解读 ultralytics 自动产出的全部评估图；能讲清楚 `n/s/m/l/x` 的精度-速度权衡；能用「类别不平衡处理 + 困难样本挖掘」改进模型。
- **项目**：
  1. **冻结数据集 v1**（**重要纪律**），在 AutoDL 上跑 4–6 组对比实验
  2. 升级到 `YOLOv8s` 甚至 `YOLOv8m`
  3. 针对错误类别**有针对性补标**，建立 v2 数据集（v2 上传 AutoDL）
  4. **锁定最终权重 `best_final.pt`** 并同步回本地

## 费用预算

| 项 | 平台 | 费用 |
|---|------|------|
| baseline（已在 Week 4 完成） | Colab T4 | ¥0 |
| exp1-3 模型尺寸对比（n/s，~1.5h/组） | Colab T4 | ¥0 |
| exp4-5 超参对比（~1.5h/组） | Colab T4 | ¥0 |
| exp6 v2 数据集 | Colab T4 | ¥0 |
| **本周合计** | | **¥0** |

**控制要点**：
- 所有实验写在同一 notebook（`notebooks/week5_experiments.ipynb`），同一 Colab session 内串行跑，节省 session 启动时间
- 每组实验的 `project` 路径写 Drive，checkpoint 自动持久化
- 若某组明显发散，**中断该 cell，直接跑下一组**，无需担心费用

## 时间预算

| 天 | 内容 | 预估 |
|----|------|------|
| D1 | 理论：mAP@0.5 vs mAP@0.5:0.95，PR 曲线 | 1.5h |
| D2 | 理论：混淆矩阵 + 类别不平衡 + 困难样本挖掘 | 1.5h |
| D3 | 理论：n/s/m/l/x 对比 + 写 docs/05 | 2h |
| D4 | 项目：实验 1–3（同数据集，模型尺寸对比） | 2h |
| D5 | 项目：实验 4–6（超参 / 增强 / 类别权重对比） | 2h |
| D6 | 项目：针对错误类别补标 → v2 数据集 | 2.5h |
| D7 | 项目：v2 上跑最终模型，写实验报告 | 2h |

## 理论模块（产出 `docs/05-evaluation-and-tuning.md`）

### 1. 评估指标深挖

| 指标 | 含义 | 何时关心 |
|------|------|---------|
| **mAP@0.5** | IoU 阈值 0.5 时的 mAP | 业务粗筛（"检测到 + 框大致对"） |
| **mAP@0.5:0.95** | IoU 阈值 0.5→0.95 步长 0.05 取均值 | 论文/严格场景（要框得准） |
| **Precision** | TP / (TP + FP) | 误报代价高时（误报 → 误派工） |
| **Recall** | TP / (TP + FN) | 漏报代价高时（漏报 → 安全事故） |
| **F1** | P 和 R 的调和均值 | 综合 |

**配网缺陷检测的偏好**：通常 **Recall 优先**，漏报一个鸟巢可能炸变压器；FP 可以靠人工二次复核。

### 2. PR 曲线读图

- 横轴 Recall，纵轴 Precision
- 曲线越靠右上越好
- **AP = 曲线下面积**
- ultralytics 自动出 `PR_curve.png` 和 `F1_curve.png`，必须每个实验都看

### 3. 混淆矩阵

- 对角线越亮越好
- **重点看非对角元素**：哪两类容易互相误判？
- 配网场景常见混淆：`rust` ↔ `wire_broken`（都是金属退化）

### 4. n / s / m / l / x 对比

| 模型 | 参数量 | mAP@0.5:0.95 (COCO) | 推理速度（V100，640） |
|------|--------|---------------------|----------------------|
| yolov8n | 3.2M  | 37.3 | 0.99 ms |
| yolov8s | 11.2M | 44.9 | 1.20 ms |
| yolov8m | 25.9M | 50.2 | 1.83 ms |
| yolov8l | 43.7M | 52.9 | 2.39 ms |
| yolov8x | 68.2M | 53.9 | 3.53 ms |

**部署侧 RTX 30/40 系**：建议 `s` 或 `m`，再大就部署费劲。

### 5. 类别不平衡处理

1. **过采样**：少数类多复制 N 倍（简单粗暴有效）
2. **类别权重**：YOLOv8 默认有 `cls_pw`，可以手调
3. **Focal Loss**：调 `fl_gamma`（默认 0）
4. **重采样 + 数据增强**：少数类样本多做 mosaic/copy-paste

### 6. 困难样本挖掘

简单做法：
1. baseline 在 train 集上跑预测
2. 找 IoU < 0.5 或漏检的样本
3. 这些样本下一轮 **加权采样 / 重新标注 / 直接加入下一版**

### 自测题

1. mAP@0.5 = 0.85，mAP@0.5:0.95 = 0.42，问题是什么？（提示：定位差）
2. PR 曲线在 Recall=0.8 处掉下来，说明什么？
3. 为什么 yolov8x 的 mAP 比 yolov8n 高 17 个点，但工业部署反而很少用 x？
4. 类别 A 有 1000 box，类别 B 有 30 box，会发生什么？怎么救？

## 项目模块

### ★ 实验纪律（必读）

开始对比实验**之前**，必须：

1. **冻结数据集 v1**——所有对比实验用同一份 `data.yaml` 和同一份 split
2. **固定随机种子**（`seed=42`）
3. **统一 epoch**（建议都 50）
4. **统一硬件**（同一 Colab 账号下的 T4，不要混用不同账号）
5. **统一 imgsz**（建议都 640）
6. **wandb project 固定为 `yolov8-defect-w5`**，每个实验 name 用 `exp1`/`exp2`...

**只允许变化的维度**：模型尺寸 / 学习率 / 增强超参 / loss 权重 / 类别权重。

每组实验跑完后立刻填进 `docs/experiments.md`，**不要堆到周末再补**。

### ★ Colab 多实验工作流

所有实验写在 `notebooks/week5_experiments.ipynb` 中，**同一 session 内顺序执行**，避免重复挂载 Drive 和安装依赖。

#### Notebook 结构（week5_experiments.ipynb）

```python
# ── Cell 1：挂载 Drive + 安装依赖（每次 session 只跑一次）────────────
from google.colab import drive, userdata
drive.mount('/content/drive')
import os
os.environ['WANDB_API_KEY'] = userdata.get('WANDB_API_KEY')
!pip install -q ultralytics wandb

DRIVE_ROOT = '/content/drive/MyDrive/yolov8_learn'

# ── Cell 2：解压数据集（已有则跳过）────────────────────────────────
if not os.path.exists('/content/yolo_dataset'):
    !tar -xzf {DRIVE_ROOT}/data/yolo_dataset_v1.tar.gz -C /content/
```

```python
# ── Cell 3~8：各实验 cell（每组一个 cell，可单独重跑）────────────────
# 通用训练函数
from ultralytics import YOLO

def run_exp(name, model_name, lr=0.01, batch=16, extra_kwargs=None):
    """Run one experiment, saving checkpoints to Drive."""
    extra_kwargs = extra_kwargs or {}
    last_pt = f'{DRIVE_ROOT}/runs/{name}/weights/last.pt'
    resume = os.path.exists(last_pt)
    model = YOLO(last_pt if resume else model_name)
    model.train(
        data='/content/yolo_dataset/data.yaml',
        epochs=50,
        imgsz=640,
        batch=batch,
        lr0=lr,
        device=0,
        patience=20,
        save_period=5,
        project=f'{DRIVE_ROOT}/runs',
        name=name,
        resume=resume,
        seed=42,
        deterministic=True,
        **extra_kwargs,
    )
    print(f"[{name}] Done. Weights in Drive.")

# exp1
run_exp('exp1', 'yolov8s.pt', lr=0.01)
```

```python
# exp2（yolov8m，batch 需降到 8 避免 T4 OOM）
run_exp('exp2', 'yolov8m.pt', lr=0.01, batch=8)
```

```python
# exp3 ~ exp6（以此类推）
run_exp('exp3', 'yolov8s.pt', lr=0.005)
run_exp('exp4', 'yolov8s.pt', lr=0.01, extra_kwargs={'mixup': 0.1})
run_exp('exp5', 'yolov8s.pt', lr=0.01)   # 类别权重在 data.yaml 里配
```

#### 实验结果同步回本地

```bash
# 用 rclone 一次性拉回所有 runs
rclone copy gdrive:yolov8_learn/runs/detect/ ./runs/detect/
```

### 实验矩阵（6 组）

> 模型上限为 yolov8s（yolov8m T4 可跑但 batch 需降到 8，接受精度换显存的代价）。yolov8l/x T4 显存不足，不做。

| Exp ID | Model | Data | LR | batch | 增强 | 备注 |
|--------|-------|------|----|----|------|------|
| exp1 | yolov8s | v1 | 0.01 | 16 | 默认 | s 升级，对比 baseline |
| exp2 | yolov8m | v1 | 0.01 | 8 | 默认 | m 升级（T4 可跑，慢 ~2x） |
| exp3 | yolov8s | v1 | 0.005 | 16 | 默认 | 小学习率 |
| exp4 | yolov8s | v1 | 0.01 | 16 | mosaic+mixup0.1 | 强增强 |
| exp5 | yolov8s | v1 | 0.01 | 16 | 默认 + 类别权重 | 处理长尾 |
| exp6 | yolov8s | **v2** | 0.01 | 16 | 默认 | 补标后 |

**v2 数据集**：D6 针对 exp1–5 共同的弱点类别补标 100–200 张（例如 `rust` 频繁误判 → 补 50 张 rust 正例 + 50 张 wire 负例）。

### 训练脚本通用化 `scripts/train_exp.py`

本脚本保留用于本地运行（评估/debug）。Colab 训练直接在 notebook cell 中用 `run_exp()` 函数。

```python
"""
Run one experiment locally.

Usage:
    python scripts/train_exp.py --exp exp1 --model yolov8s.pt --epochs 50 --lr 0.01
"""
import argparse
from ultralytics import YOLO


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True)
    p.add_argument("--model", default="yolov8s.pt")
    p.add_argument("--data", default="configs/data.yaml")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()

    YOLO(args.model).train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr,
        device=0,
        seed=42,
        deterministic=True,
        project="runs/detect",
        name=args.exp,
    )


if __name__ == "__main__":
    main()
```

### 实验对比表 `docs/experiments.md`

```markdown
# Experiment Log

| ID | Model | Data | LR | batch | 增强 | Epochs | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | 平台 | 备注 |
|----|-------|------|----|----|------|--------|---------|--------------|-----------|--------|------|------|
| baseline | yolov8n | v1 | 0.01 | 16 | def | 50 | … | … | … | … | Colab T4 | Week 4 |
| exp1 | yolov8s | v1 | 0.01 | 16 | def | 50 | … | … | … | … | Colab T4 | s升级 |
| ... |
```

### v2 数据集冻结 + 增量上传

```bash
# 在 v1 基础上补标，新增标注存到 data/labeled/round2_v2/
# 重新转换 + 合并
python scripts/convert_to_yolo.py --extra data/labeled/round2_v2
python scripts/split_dataset.py --version v2
find data/yolo_dataset/labels -name "*.txt" | sort | xargs sha256sum | sha256sum > data/yolo_dataset/VERSION_v2.txt

# 打包 + 上传到 AutoDL
python scripts/pack_dataset.py    # 改为打包 v2
rsync -avzP -e "ssh -p <PORT>" \
  data/yolo_dataset_v2.tar.gz \
  root@<HOST>:/root/autodl-tmp/

# 云端解压（覆盖 v1，或并存）
ssh autodl-yolov8 "cd /root/autodl-tmp && tar -xzf yolo_dataset_v2.tar.gz --transform 's|^yolo_dataset|yolo_dataset_v2|'"
```

`configs/data.yaml` 切换 v2 训练：把 `path: ../yolo_dataset` 改为 `path: ../yolo_dataset_v2`。

### 锁定最终权重

实验跑完后：

```bash
mkdir -p models/final
cp runs/detect/<best_exp>/weights/best.pt models/final/best_final.pt
cp runs/detect/<best_exp>/results.png models/final/
```

**git commit 时把 `models/final/` 加进去**（但 .gitignore 之前默认排除了 *.pt，要 `git add -f`，或者改用 LFS）。

## 输出物（DoD）

- [ ] `docs/05-evaluation-and-tuning.md` 完成
- [ ] `notebooks/week5_experiments.ipynb` 完成（含 Drive 挂载 + 6 组实验 cell）
- [ ] `scripts/train_exp.py` 完成（本地用）
- [ ] Drive 内 `runs/detect/exp{1..6}/` 全部跑完，已同步回本地
- [ ] `docs/experiments.md` 表格填满（含平台列和费用列）
- [ ] `data/yolo_dataset/VERSION_v2.txt` 冻结 v2
- [ ] `models/final/best_final.pt` 锁定
- [ ] `docs/05-final-report.md`：选定的最终模型 + 选择理由 + 已知短板
- [ ] commit：`feat(model): finalize best model (yolov8X, mAP@0.5=X.XX)`

## 风险与对策

| 风险 | 对策 |
|------|------|
| 6 组实验跑不完 | 优先级砍掉 exp4/5；至少完成 exp1/2/6 |
| Colab 当日计算单元耗尽 | 次日继续；notebook resume 自动续跑，不浪费已跑进度 |
| 实验数字波动大（同一配置跑两次差很多） | 检查是否真的固定了 `seed=42` 和 `deterministic=True` |
| T4 显存不足（yolov8m OOM） | 把 batch 从 8 再降到 4；若仍 OOM 放弃 exp2 |
| session 断连导致实验中断 | 正常，重新打开 notebook 从 Cell 1 跑，断点 resume 继续 |
| v2 数据集补标后整体掉点 | 100% 不要慌；查 v2 是否引入标签噪声；不行就回滚到 v1 |
| best_final.pt 太大不能 commit | 用 Git LFS 或者只 commit `model_card.md`（写 Drive 下载链接） |

## 与 Week 6 的衔接

Week 5 锁定的 `best_final.pt` 是 Week 6 的部署对象。

**强烈建议 D7 末尾**在 **Homelab 本地**做一次（`best_final.pt` 已从 Drive 同步回本地）：

```bash
yolo export model=models/final/best_final.pt format=onnx imgsz=640
```

把 `best_final.onnx` 也存到 `models/final/`，Week 6 第一天直接进 TensorRT 转换（本地构建 engine）。

> **再次强调**：engine 永远在 Homelab 本地容器内构建，不要在 Colab 上转 engine 拿回来用。
