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

| 项 | 单价 | 数量 | 小计 |
|---|------|------|------|
| baseline（已在 Week 4 花） | - | - | ~10 元 |
| exp1-3 模型尺寸对比（s/m，~1.5h/组） | 7 元/h | 3 组 | ~30 元 |
| exp4-5 超参对比（~1.5h/组） | 7 元/h | 2 组 | ~20 元 |
| exp6 v2 数据集 | 7 元/h | 1 组 | ~10 元 |
| **本周合计** | | | **~60 元** |

**控制要点**：
- 每组实验必跑 `shutdown -h now`
- 同一时段批量跑（避免反复开/关机的等待时间也在计费）
- 若某组明显发散，**立刻 Ctrl+C 杀掉**，不要硬撑 50 epoch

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
4. **统一硬件**（**同一型号 AutoDL 实例**，建议全程 A100 40GB）
5. **统一 imgsz**（建议都 640）
6. **wandb project 固定为 `yolov8-defect-w5`**，每个实验 name 用 `exp1`/`exp2`...

**只允许变化的维度**：模型尺寸 / 学习率 / 增强超参 / loss 权重 / 类别权重。

每组实验跑完后立刻填进 `docs/experiments.md`，**不要堆到周末再补**。

### ★ AutoDL 多实验工作流

为了不浪费机时（开关机 + 镜像拉取要几分钟），**批量跑** 比 一组一组跑划算。

#### 串行批跑脚本 `scripts/run_experiments.sh`

```bash
#!/bin/bash
# Run multiple experiments sequentially on AutoDL, then shutdown.
set -e
cd /root/autodl-tmp/yolov8_learn
source .venv/bin/activate
source /etc/network_turbo

python scripts/train_exp.py --exp exp1 --model yolov8s.pt --lr 0.01
python scripts/train_exp.py --exp exp2 --model yolov8m.pt --lr 0.01
python scripts/train_exp.py --exp exp3 --model yolov8s.pt --lr 0.005

# 全部跑完关机
shutdown -h now
```

启动：

```bash
tmux new -s exp -d "bash scripts/run_experiments.sh > /root/autodl-tmp/exp.log 2>&1"
```

退出 tmux，本地 wandb 看进度，到点回来取结果。

#### 中途监控

随时 SSH 进去看：

```bash
tmux attach -t exp     # 进 tmux 看实时
tail -f /root/autodl-tmp/exp.log
nvidia-smi             # GPU 用率
```

#### 实验结果同步回本地

```bash
# 全部跑完后，本地一次性拉回所有 runs
rsync -avzP -e "ssh -p <PORT>" \
  root@<HOST>:/root/autodl-tmp/runs/detect/ \
  ./runs/detect/
```

### 实验矩阵（6 组）

| Exp ID | Model | Data | LR | 增强 | 备注 |
|--------|-------|------|----|----|------|
| exp1 | yolov8s | v1 | 0.01 | 默认 | s 升级，对比 baseline |
| exp2 | yolov8m | v1 | 0.01 | 默认 | m 升级 |
| exp3 | yolov8s | v1 | 0.005 | 默认 | 小学习率 |
| exp4 | yolov8s | v1 | 0.01 | mosaic+mixup0.1 | 强增强 |
| exp5 | yolov8s | v1 | 0.01 | 默认 + 类别权重 | 处理长尾 |
| exp6 | yolov8s | **v2** | 0.01 | 默认 | 补标后 |

**v2 数据集**：D6 针对 exp1–5 共同的弱点类别补标 100–200 张（例如 `rust` 频繁误判 → 补 50 张 rust 正例 + 50 张 wire 负例）。

### 训练脚本通用化 `scripts/train_exp.py`

```python
"""
Run one experiment.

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

| ID | Model | Data | LR | 增强 | Epochs | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | 备注 |
|----|-------|------|----|----|--------|---------|--------------|-----------|--------|------|
| baseline | yolov8n | v1 | 0.01 | def | 50 | … | … | … | … | Week 4 |
| exp1 | yolov8s | v1 | 0.01 | def | 50 | … | … | … | … | s升级 |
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
- [ ] `scripts/train_exp.py` 完成
- [ ] `runs/detect/exp{1..6}/` 全部跑完
- [ ] `docs/experiments.md` 表格填满
- [ ] `data/yolo_dataset/VERSION_v2.txt` 冻结 v2
- [ ] `models/final/best_final.pt` 锁定
- [ ] `docs/05-final-report.md`：选定的最终模型 + 选择理由 + 已知短板
- [ ] commit：`feat(model): finalize best model (yolov8X, mAP@0.5=X.XX)`

## 风险与对策

| 风险 | 对策 |
|------|------|
| 6 组实验跑不完 | 优先级砍掉 exp4/5；至少完成 exp1/2/6 |
| AutoDL 费用超预算 | 砍实验数 + 减 epoch（30 即可）；用 4090 替代 A100 |
| 实验数字波动大（同一配置跑两次差很多） | 检查是否真的固定了 `seed=42` 和 `deterministic=True` |
| AutoDL 训完忘关机 | `run_experiments.sh` 末尾必须 `shutdown -h now` |
| AutoDL 实例当前型号没货 | 切换到同档替代（A100 → A800 / 4090×2）；wandb 数据可继续追加 |
| v2 数据集补标后整体掉点 | 100% 不要慌；查 v2 是否引入标签噪声；不行就回滚到 v1 |
| best_final.pt 太大不能 commit | 用 Git LFS 或者只 commit `model_card.md`（写模型版本+下载链接） |

## 与 Week 6 的衔接

Week 5 锁定的 `best_final.pt` 是 Week 6 的部署对象。

**强烈建议 D7 末尾**在 **Homelab 本地**做一次：

```bash
# best_final.pt 必须已经从 AutoDL 同步回本地
yolo export model=models/final/best_final.pt format=onnx imgsz=640
```

把 `best_final.onnx` 也存到 `models/final/`，Week 6 第一天直接进 TensorRT 转换（本地构建 engine）。

> **再次强调**：engine 永远在 Homelab 本地容器内构建，不要在 AutoDL 上转 engine 拿回来用。
