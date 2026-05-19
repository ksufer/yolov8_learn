# YOLOv8 全流程 Demo 设计方案

**日期:** 2026-05-19
**状态:** 已确认（审阅修订）

## 概述

在 `demo/` 目录下搭建一个最小化、端到端的 YOLOv8 目标检测全流程演示。检测 2-3 个自定义物体（如 水杯、手机、钥匙），流程：笔记本摄像头采集 → labelImg 标注 → AutoDL 训练 → 本地实时推理。

## 架构：独立脚本管道（方案 A）

五个阶段通过文件系统衔接。每个阶段是 `demo/scripts/` 下的一个独立 Python 脚本。两个手动步骤（labelImg 标注、scp 传输）在 README.md 中详细说明。

### 数据流

```
01_capture.py → data/raw/images/*.jpg
  → [labelImg 手动标注] → data/raw/annotations/*.xml
  → 02_convert_dataset.py → data/yolo_dataset/{train,val}/
  → [tar + scp → AutoDL] → 03_train.py → runs/best.pt
  → [scp ← AutoDL] → models/best.pt → 04_detect.py（实时检测窗口）
```

### 目录结构

```
demo/
├── scripts/
│   ├── 01_capture.py           # 摄像头图像采集
│   ├── 02_convert_dataset.py   # labelImg XML → YOLO txt + 训练/验证集划分
│   ├── 03_train.py             # AutoDL 训练脚本（在服务器上运行）
│   └── 04_detect.py            # 本地实时检测
├── data/                       # 采集图像和标注数据（gitignored）
│   ├── raw/
│   │   ├── images/             # 所有采集的图像
│   │   └── annotations/        # labelImg XML 标注文件，与图像同名
│   └── yolo_dataset/           # YOLO 格式数据集（由 02_convert_dataset.py 生成）
│       ├── data.yaml           # 数据集配置（生成于此以保证相对路径正确）
│       ├── train/
│       │   ├── images/
│       │   └── labels/
│       └── val/
│           ├── images/
│           └── labels/
├── models/                     # 训练好的权重文件（gitignored）
├── docs/
│   └── 2026-05-19-yolov8-pipeline-demo-design.md
├── requirements.txt
└── README.md                   # 分步操作指南
```

**为什么用 `images/` + `annotations/` 而非按类别分子目录：**
labelImg 把类别标签写在每个 XML 内部 —— 一张图像可以同时包含多个类别（如水杯 + 手机在同一帧）。扁平的 `images/` + `annotations/` 目录匹配 labelImg 的自然工作流：打开图像目录，设置标注目录，开始标注。类别名由 `02_convert_dataset.py` 从 XML 内容中提取，而非从目录名推断。

---

## 脚本设计

### `01_capture.py` — 数据采集

通过 OpenCV 打开笔记本摄像头，保存帧到 `data/raw/images/`。

**用法：**
```bash
python 01_capture.py                     # 交互模式：按 s 保存，按 q 退出
python 01_capture.py -n 100              # 采集 100 张后自动退出
python 01_capture.py --prefix cup_       # 文件名加前缀以便区分不同采集批次
```

**行为：**
- 摄像头预览窗口实时显示画面
- 按 `s` 保存当前帧 → `data/raw/images/frame_0001.jpg`（自动递增编号，不覆盖）
- 按 `q` 退出
- 预览窗口叠加显示：已保存数量、保存时闪烁 "Saved!" 提示
- `--prefix` 用于区分不同采集批次，文件名变为 `<prefix>frame_0001.jpg`

**参数：**
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-n, --num` | 0（无限制） | 目标采集帧数，达到后自动退出 |
| `--prefix` | `` | 可选文件名前缀 |
| `--width` | 640 | 摄像头采集宽度 |
| `--height` | 480 | 摄像头采集高度 |
| `--save-dir` | `data/raw/images` | 保存目录 |

### `02_convert_dataset.py` — 格式转换 + 数据集划分

扫描 `data/raw/annotations/` 中的 labelImg Pascal VOC XML 文件，转换为 YOLO txt 格式。按图像级别随机 80/20 划分训练/验证集。在同一目录下生成 `data/yolo_dataset/data.yaml`，保证相对路径正确解析。

**用法：**
```bash
python 02_convert_dataset.py
python 02_convert_dataset.py -r data/raw -o data/yolo_dataset -s 0.2
```

**行为：**
1. 扫描 `data/raw/annotations/` 中的 `.xml` 文件
2. 从 XML `<name>` 元素中收集所有唯一类别名，按字母排序分配 class ID
3. 逐个转换 `(图像, xml)` 对：VOC 边界框 → YOLO 归一化格式（class_id cx cy w h）
4. 没有对应 XML 的图像复制到 `unlabeled/` 并警告（不参与训练）
5. 按图像级别随机 80/20 划分训练/验证集（足够简单，适合 demo 规模）
6. 生成 `data/yolo_dataset/data.yaml` —— 与数据集同目录，ultralytics 会将相对路径（`train: train/images`, `val: val/images`）相对于 yaml 文件解析
7. 打印汇总：总图像数、每类实例数、训练/验证集数量

**参数：**
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-r, --raw` | `data/raw` | 原始数据根目录（查找 `images/` 和 `annotations/` 子目录） |
| `-o, --output` | `data/yolo_dataset` | 输出的 YOLO 数据集目录 |
| `-s, --split` | 0.2 | 验证集划分比例 |

### `03_train.py` — AutoDL 训练

在 AutoDL 服务器上运行。下载 YOLOv8 预训练权重，在已上传的数据集上训练。

**用法（在 AutoDL 服务器上）：**
```bash
python 03_train.py --model yolov8n.pt --data data.yaml --epochs 100
python 03_train.py --model yolov8s.pt --data data.yaml --epochs 100 --imgsz 640 --batch 32
```

**前提假设：**
- 脚本和数据集位于 `/root/autodl-tmp/`（AutoDL 持久化存储）
- 数据集目录结构与 `02_convert_dataset.py` 产出一致
- `data.yaml` 与数据集同目录，内部路径为相对路径

**行为：**
1. 加载 `--model` 指定的预训练模型（如本地未缓存则自动下载）
2. 使用指定超参数训练（默认值：epochs=100, imgsz=640, batch=16）
3. 将 best.pt 保存到 `runs/detect/train/weights/best.pt`

**参数：**
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `yolov8n.pt` | 预训练模型权重 |
| `--data` | （必填） | data.yaml 路径 |
| `--epochs` | 100 | 训练轮数 |
| `--imgsz` | 640 | 输入图像尺寸 |
| `--batch` | 16 | 批次大小 |
| `--device` | 0 | CUDA 设备号 |
| `--project` | `runs/detect` | 输出项目目录 |
| `--name` | `train` | 实验名称 |

### `04_detect.py` — 实时检测

加载训练好的模型，打开摄像头，运行实时推理并在画面中绘制检测框。

**用法：**
```bash
# CPU 推理（nano 模型）
python 04_detect.py --model models/best_nano.pt

# GPU 推理
python 04_detect.py --model models/best_small.pt --device 0

# 自定义置信度阈值
python 04_detect.py --model models/best.pt --conf 0.6
```

**行为：**
- 从 `--model` 路径加载模型
- 打开摄像头，在 OpenCV 窗口中显示实时画面
- 每帧运行推理，绘制边界框 + 类别名 + 置信度
- 左上角叠加显示实时 FPS
- 按 `q` 退出，按 `s` 截图保存当前帧

**参数：**
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | （必填） | 训练好的 .pt 模型路径 |
| `--device` | `cpu` | 设备：`cpu`、`0`（GPU 0）、`cuda:0` |
| `--conf` | 0.5 | 置信度阈值 |
| `--width` | 640 | 摄像头采集宽度 |
| `--height` | 480 | 摄像头采集高度 |

---

## 依赖

**Python 包**（`demo/requirements.txt`）：
```
opencv-python>=4.9.0
ultralytics>=8.0.0
```

`torch` 不单独列出 —— `ultralytics` 会自动拉取合适版本作为依赖。在 AutoDL 上，匹配预装的 CUDA 兼容 torch 版本由用户自行负责。

**手动安装：**
- labelImg: `pip install labelImg`

## README.md 大纲

1. 环境准备（`pip install -r requirements.txt`，安装 labelImg）
2. 第 1 步：采集数据（`python 01_capture.py`，按键：`s` 保存，`q` 退出）
3. 第 2 步：用 labelImg 标注（图像目录设为 `data/raw/images/`，标注目录设为 `data/raw/annotations/`，Pascal VOC 格式，快捷键说明）
4. 第 3 步：格式转换（`python 02_convert_dataset.py` → 生成 `data/yolo_dataset/`）
5. 第 4 步：上传到 AutoDL（`tar` + `scp` 上传 `data/yolo_dataset/` 和 `03_train.py`，AutoDL 环境配置 `pip install ultralytics`）
6. 第 5 步：训练（`python 03_train.py` + 参数说明）
7. 第 6 步：下载模型（`scp` 从 AutoDL 拉取 best.pt 到 `demo/models/`）
8. 第 7 步：实时检测（`python 04_detect.py --model models/best.pt`，按键：`q` 退出，`s` 截图）

## 本 Demo 不做的事

- 视频文件输入 —— 仅摄像头
- 模型评估脚本 —— 需要时可用内置的 `yolo val`
- 自定义数据增强 —— ultralytics 训练时自带
- GUI 界面 —— 仅 OpenCV 窗口
- 自动关机策略 —— AutoDL 自带"无卡自动关机"功能
- ONNX / TensorRT 导出 —— README 中提一句作为可选进阶即可
- 移动端 / Web 部署
