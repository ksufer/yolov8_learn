# Week 3 · 理论：损失与样本分配 / 项目：批量标注 + 数据集成型

> 周期：7 天 · 每天 1.5–2.5 小时（**本周是 6 周里最累的一周，标注体力消耗大**）

## 学习目标

- **理论**：能讲清楚 YOLOv8 训练时"哪些 grid 点是正样本"（TaskAlignedAssigner）、损失三项 `BCE + DFL + CIoU` 各自管什么、Mosaic/Mixup/Copy-Paste 如何参与增强。
- **项目**：标注规模冲到 **第一版可训练集**，**冻结 v1 数据集**，跑出 `configs/data.yaml`，产出数据集统计报告。
- **节奏调整**：本周必须 **SAM 预标注 + 人工修正** 流水线作业，不要纯手标。

## 时间预算

| 天 | 内容 | 预估 |
|----|------|------|
| D1 | 理论：TaskAlignedAssigner（看论文 + 看 ultralytics 实现） | 2h |
| D2 | 理论：CIoU/DIoU + DFL + BCE 三项损失 | 2h |
| D3 | 理论：Mosaic/Mixup/Copy-Paste，写 docs/03 | 2h |
| D4 | 项目：批量标注（SAM 预标注 → 人工修正） | 2.5h |
| D5 | 项目：批量标注（继续） | 2.5h |
| D6 | 项目：写 `convert_to_yolo.py` + `split_dataset.py` + 数据集统计 | 2h |
| D7 | 项目：冻结 v1 数据集，写 data.yaml，commit | 1.5h |

## 理论模块（产出 `docs/03-loss-and-assigner.md`）

### 1. TaskAlignedAssigner（v8 的关键创新之一）

**问题**：anchor-free 后，每个 grid 点都可能是正样本，怎么选？

**老办法**（v5）：用 anchor IoU 阈值过滤。
**v8 办法**：根据 **「分类分数 × 定位质量」** 联合打分，每个 GT 选 top-k 个 grid 点作为正样本。

公式：

```
t = s^α × u^β
  s = 当前 grid 点对该 GT 类的分类置信度
  u = 当前预测 bbox 与 GT 的 IoU
  α=1, β=6（默认）
```

每个 GT 取 t 最大的 top-10 个 grid 点作为正样本。

**关键源码**：`ultralytics/utils/tal.py` 的 `TaskAlignedAssigner`。

### 2. 三项损失

| 损失 | 作用 | 形式 |
|------|------|------|
| **BCE Loss** | 分类（每类独立的二分类） | Binary CrossEntropy，每类 sigmoid |
| **CIoU Loss** | bbox 中心/宽高/纵横比 | `1 - IoU + 中心距惩罚 + 形状惩罚` |
| **DFL Loss** | bbox 边界的离散分布 | 让分布尽量集中在真实距离的两侧 bin |

总损失：`L = λ_cls·BCE + λ_box·CIoU + λ_dfl·DFL`，默认权重 `7.5 / 0.5 / 1.5`。

### 3. 数据增强

- **Mosaic**：4 张图拼成 1 张，强迫模型见各种上下文
- **Mixup**：两张图按 α 加权叠加（v8 默认不开）
- **Copy-Paste**：把 instance 复制粘贴到别的图（v8 默认不开）
- **HSV / 翻转 / 仿射**：标准操作

**关键超参**（Week 4 会用到）：

| 超参 | 默认 | 含义 |
|------|------|------|
| `mosaic` | 1.0 | mosaic 概率 |
| `mixup` | 0.0 | mixup 概率 |
| `copy_paste` | 0.0 | copy-paste 概率 |
| `close_mosaic` | 10 | 最后 N epoch 关闭 mosaic |
| `hsv_h/hsv_s/hsv_v` | 0.015/0.7/0.4 | 色彩抖动 |

### 自测题

1. 为什么 v8 没有 objectness 分支了？分类置信度怎么承担"是否为目标"的角色？
2. CIoU 比 IoU 多了哪两项惩罚？为什么需要？
3. DFL 为什么能比直接回归一个标量更稳定？
4. close_mosaic 为什么要在训练末期关闭？

## 项目模块

### 1. 批量标注流水线（重点）

不要再"打开一张图、画一个框、保存"——这种节奏一周只能标 200 张。

**正确流程**：

```
[一批 50 张图]
    ↓
SAM 预标注（每张 2 秒）
    ↓
导出粗 bbox + 默认类别
    ↓
进 X-AnyLabeling 批量审核：改类别 / 删错框 / 补漏框
    ↓
存盘（每张 ~30 秒，含审核）
```

**目标**：每小时审核 60–100 张，一周累计审核 500–800 张。

### 2. 数据集规模目标（务实）

| 类别 | 最少 box 数 | 备注 |
|------|------------|------|
| insulator_broken | 200+ | 主类 |
| bird_nest | 100+ | |
| rust | 100+ | |
| foreign_object | 50+ | 长尾，可先少 |
| wire_broken | 50+ | 长尾，可先少 |

**总 box 数 ≥ 500，图像数 ≥ 500**。比原 plan 的 1000 张更现实。

> 如果体力允许冲到 1000+，更好。但**质量 > 数量**。

### 3. 转换脚本 `scripts/convert_to_yolo.py`

将 X-AnyLabeling 的 LabelMe JSON 转为 YOLO txt 格式：

```
<class_id> <cx> <cy> <w> <h>   # 全部归一化到 [0,1]
```

要点：
- 读 `docs/annotation-schema.md` 里的类别映射表
- 处理图像找不到的情况（跳过 + 打 warning）
- 输出到 `data/yolo_dataset/labels/all/`，图像软链到 `data/yolo_dataset/images/all/`

### 4. 划分脚本 `scripts/split_dataset.py`

- 70 / 20 / 10 划分（train/val/test）
- **按图像哈希值排序后划分**，保证可复现
- **同一个视频抽出来的帧不能跨集合**（避免数据泄漏）→ 按"视频名前缀"分桶后再划分

输出结构：

```
data/yolo_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── splits/
    ├── train.txt    ← 列出所有 train 图像路径（含哈希，便于复现）
    ├── val.txt
    └── test.txt
```

### 5. `configs/data.yaml`

```yaml
path: /run/media/ksufer/本地磁盘/Superman/my_projects/yolov8_learn/data/yolo_dataset
train: images/train
val: images/val
test: images/test

nc: 5
names:
  0: insulator_broken
  1: bird_nest
  2: rust
  3: foreign_object
  4: wire_broken
```

### 6. 数据集统计 `scripts/dataset_stats.py`

至少出三张图（matplotlib + 保存为 png 进 `docs/`）：

1. **类别分布柱状图**（每类 box 数）
2. **bbox 尺度直方图**（按面积比例：tiny<0.01, small 0.01-0.05, medium 0.05-0.2, large>0.2）
3. **每图 box 数分布**

### 7. 冻结 v1 数据集

```bash
# 计算整个数据集的哈希作为版本指纹
find data/yolo_dataset/labels -name "*.txt" | sort | xargs sha256sum | sha256sum > data/yolo_dataset/VERSION.txt
git add data/yolo_dataset/VERSION.txt configs/data.yaml docs/03-*.md
git commit -m "data: freeze dataset v1 (N images, M boxes)"
```

**v1 冻结后，Week 4 的 baseline 训练必须基于这个版本**。任何补标都开 `v2`，不混在 v1 里。

### 8. 打包上传 Google Drive

> 本节是「Colab 训练-本部署」架构的关键一步。Week 4 起训练在 Colab 跑，必须先把数据搬到 Google Drive。

#### 8.1 打包脚本 `scripts/pack_dataset.py`

```python
"""
Pack YOLO dataset for cloud upload.

Output:
    data/yolo_dataset_v1.tar.gz  (in repo root, ~hundreds of MB)
    data/yolo_dataset_v1.sha256  (verify integrity after upload)
"""
import hashlib
import subprocess
from pathlib import Path


def main() -> None:
    src = Path("data/yolo_dataset")
    tar_path = Path("data/yolo_dataset_v1.tar.gz")
    sha_path = Path("data/yolo_dataset_v1.sha256")

    # tar + gzip
    subprocess.run(
        ["tar", "-czf", str(tar_path), "-C", "data", "yolo_dataset"],
        check=True,
    )

    # sha256
    h = hashlib.sha256()
    with open(tar_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha_path.write_text(f"{h.hexdigest()}  {tar_path.name}\n")
    print(f"Done. {tar_path}: {tar_path.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
```

#### 8.2 上传到 Google Drive

本地打包完成后，将 `tar.gz` 上传到 Google Drive：

| 方式 | 适用 | 操作 |
|------|------|------|
| **浏览器直接上传**（最简单） | <5GB | drive.google.com → 拖拽 tar.gz 到 `MyDrive/yolov8_learn/data/` |
| **rclone**（推荐，支持断点续传） | 任意大小 | `rclone copy data/yolo_dataset_v1.tar.gz gdrive:yolov8_learn/data/` |

> 如果还没配置 rclone，参考：`rclone config` → 选 Google Drive → OAuth 授权一次即可。

#### 8.3 Colab 内解压 + 校验

在 `notebooks/week3_dataset.ipynb` 中运行（Drive 已挂载）：

```python
import os

DRIVE_ROOT = '/content/drive/MyDrive/yolov8_learn'
TAR = f'{DRIVE_ROOT}/data/yolo_dataset_v1.tar.gz'
SHA = f'{DRIVE_ROOT}/data/yolo_dataset_v1.sha256'

# 从 Drive 解压到 /content/（提升训练 IO 速度）
if not os.path.exists('/content/yolo_dataset'):
    !tar -xzf {TAR} -C /content/

# 校验哈希
!sha256sum -c {SHA}
!ls /content/yolo_dataset/  # 期望: images/ labels/ splits/
```

#### 8.4 `configs/data.yaml` — Colab 路径写法

训练时数据解压到 `/content/yolo_dataset`（Drive IO 太慢，必须先解压到本地 SSD）：

```yaml
# configs/data.yaml
path: /content/yolo_dataset    # Colab 内的解压路径
train: images/train
val: images/val
test: images/test

nc: 5
names:
  0: insulator_broken
  1: bird_nest
  2: rust
  3: foreign_object
  4: wire_broken
```

> **注意**：`data.yaml` 的 `path` 是 Colab 内路径，本地跑时需改回本地绝对路径。Week 4 的训练 notebook 会在 cell 中自动用 `sed` 替换。

#### 8.5 Colab smoke test（1 epoch，2 分钟，验证数据集可加载）

```python
from ultralytics import YOLO

DRIVE_ROOT = '/content/drive/MyDrive/yolov8_learn'

model = YOLO('yolov8n.pt')
model.train(
    data='/content/yolo_dataset/data.yaml',
    epochs=1,
    imgsz=640,
    batch=16,
    device=0,
    project=f'{DRIVE_ROOT}/runs',
    name='smoke_test_w3',
)
print("smoke test passed!")
```

只要不报"label 文件找不到"、"类别 id 超 nc"，数据集就 OK。Session 用完关闭即可，Week 4 再正式训。

**v1 冻结后，Week 4 的 baseline 训练必须基于这个版本**。任何补标都开 `v2`，不混在 v1 里。

## 输出物（DoD）

- [ ] `docs/03-loss-and-assigner.md`（含 TaskAlignedAssigner 流程图）
- [ ] `notebooks/week3_dataset.ipynb` 完成（数据集构建 + Colab 解压 + smoke test）
- [ ] `scripts/convert_to_yolo.py` + 单元测试
- [ ] `scripts/split_dataset.py` + 单元测试
- [ ] `scripts/dataset_stats.py` + 3 张统计图
- [ ] `scripts/pack_dataset.py` 完成
- [ ] `data/yolo_dataset/` 完整结构就位
- [ ] `configs/data.yaml` 完成（path 指向 `/content/yolo_dataset`）
- [ ] `data/yolo_dataset/VERSION.txt` v1 指纹
- [ ] `data/yolo_dataset_v1.tar.gz` 已上传到 Google Drive `MyDrive/yolov8_learn/data/`
- [ ] **Colab 内 `/content/yolo_dataset/` 解压完毕，哈希校验通过**
- [ ] **Colab 上 1 epoch smoke test 跑通，结果写入 Drive**
- [ ] commit：`docs(loss): add loss and assigner notes` + `feat(data): build dataset v1 and drive upload pipeline`

## 风险与对策

| 风险 | 对策 |
|------|------|
| 标注体力扛不住 | 接受规模下调（200–500 张也能跑出有意义的 baseline）；周末集中标 |
| SAM 预标注质量差 | 切换到 YOLOv8n COCO 预标注（对鸟巢/异物有奇效）；混合用 |
| 跨集合泄漏（验证集和训练集都来自同一视频） | `split_dataset.py` 必须按视频名分桶；commit 前用脚本自查 |
| 类别极度不平衡（rust 只有 10 个 box） | 在数据集报告里**显式标红**，Week 4/5 决定是否过采样 / 加权 |

## 与 Week 4 的衔接

Week 3 结束时手上有：
- `configs/data.yaml`（路径写 `/content/yolo_dataset`，适用 Colab）
- `data/yolo_dataset/` v1 冻结
- Drive 上 `data/yolo_dataset_v1.tar.gz` 就位
- 类别分布数据 → Week 4 可以决定要不要 `class_weights` 或 `imbalanced sampler`

**Week 4 打开 Colab，挂 Drive，解压数据集（约 2 分钟），第一个 training cell 就能直接跑**。
