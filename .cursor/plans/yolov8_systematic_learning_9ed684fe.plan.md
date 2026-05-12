---
name: yolov8 systematic learning
overview: 围绕「电力配网设备缺陷识别」项目，以双线并行（理论主线 + 项目副线）方式系统学习 YOLOv8 目标检测，覆盖理论 → demo → 标注 → 训练 → 优化 → ONNX/TensorRT+FastAPI 部署的完整闭环，预计 6 周完成。
todos:
  - id: w0_env
    content: Week 0 预备：修正 pyproject.toml Python 版本（3.11/3.12）、重建 .venv、安装 ultralytics/opencv/onnx/fastapi 等、验证 CUDA、建立项目目录骨架
    status: pending
  - id: w1_theory
    content: Week 1 理论：目标检测基础、IoU/mAP 指标、一/两阶段对比、YOLO v1→v8 演进史，产出 docs/01-detection-basics.md
    status: pending
  - id: w1_project
    content: Week 1 项目：原始巡检图像/视频抽帧去重、按设备/缺陷类型粗分类、产出 data/raw/ 整理报告
    status: pending
  - id: w2_theory
    content: Week 2 理论：CSPDarknet+C2f Backbone、PAN-FPN Neck、Decoupled Anchor-Free Head、DFL，阅读 ultralytics 源码，产出 docs/02-yolov8-architecture.md
    status: pending
  - id: w2_project
    content: Week 2 项目：定义缺陷类别 schema、安装 X-AnyLabeling、试标 100-200 张、输出标注规范文档
    status: pending
  - id: w3_theory
    content: Week 3 理论：TaskAlignedAssigner、CIoU/DIoU、DFL+BCE、Mosaic/Mixup/Copy-Paste增强，产出 docs/03-loss-and-assigner.md
    status: pending
  - id: w3_project
    content: Week 3 项目：完成 ≥1000 张主体标注、编写转换与划分脚本、产出 data/yolo_dataset 与 configs/data.yaml、输出数据集统计报告
    status: pending
  - id: w4_theory
    content: Week 4 理论：ultralytics train() 全参数、LR/warmup/EMA、增强超参、data.yaml 自定义、断点续训，产出 docs/04-training.md
    status: pending
  - id: w4_project
    content: Week 4 项目：YOLOv8n baseline 训练跑通管线、首版 mAP 评估、错误分析 notebook（FP/FN 可视化）
    status: pending
  - id: w5_theory
    content: Week 5 理论：mAP@0.5 与 mAP@0.5:0.95、PR/混淆矩阵、类别不平衡、n/s/m/l/x 费率权衡、困难样本挖掘，产出 docs/05-evaluation-and-tuning.md
    status: pending
  - id: w5_project
    content: Week 5 项目：升级 YOLOv8s/m、错误类别补标、超参调优、多组实验对比表、锁定最终权重
    status: pending
  - id: w6_theory
    content: Week 6 理论：ONNX/TensorRT 导出与 FP16/INT8 量化、NMS 后处理、FastAPI vs Triton 选型，产出 docs/06-deployment.md
    status: pending
  - id: w6_project
    content: Week 6 项目：导出 ONNX/TensorRT engine、FastAPI /detect 服务、多阶段 Dockerfile + docker-compose（接 proxy_net）、FPS/P99 benchmark
    status: pending
isProject: false
---

# YOLOv8 系统化学习计划（双线并行 · 6 周）

## 目标

- **理论**：深入掌握 YOLOv8 的检测原理（Anchor-Free、Decoupled Head、TaskAlignedAssigner、DFL/CIoU Loss、Mosaic 等增强）。
- **实操**：在公开数据集上跑通官方 demo，并完成一个端到端的「电力配网设备缺陷识别」项目。
- **交付**：理论笔记（`docs/`）+ 可复现实验（`notebooks/`、`runs/`）+ 可服务化部署的模型（`app/` + `deploy/`）。

## 当前项目状态

- 项目位于 [`/run/media/ksufer/本地磁盘/Superman/my_projects/yolov8_learn`](.)，是 `uv init` 出来的空壳。
- [`pyproject.toml`](pyproject.toml) 的 `requires-python = ">=3.14"` 与 `ultralytics` 兼容窗口冲突，**Week 0 必须先降级**。
- 数据现状：有现场/无人机巡检的原始图像/视频，但**完全未标注**。
- 训练硬件：本地 RTX 30/40 系 GPU；部署目标：服务器 ONNX/TensorRT + FastAPI。

## 整体路径

```mermaid
flowchart LR
    W0[Week 0\n环境与目录] --> W1[Week 1\n检测基础 + 数据梳理]
    W1 --> W2[Week 2\nYOLOv8架构 + 标注规范]
    W2 --> W3[Week 3\n损失与Assigner + 批量标注]
    W3 --> W4[Week 4\n训练API + Baseline]
    W4 --> W5[Week 5\n评估调参 + 模型迭代]
    W5 --> W6[Week 6\n部署优化 + FastAPI上线]
```

## 项目目录结构（计划成型后落地）

```
yolov8_learn/
├── docs/                  # 理论笔记，按周 01-..06-... 命名
├── notebooks/             # Jupyter demo（COCO/VOC 子集快速验证）
├── data/
│   ├── raw/               # 原始巡检图像/视频（git-ignore）
│   ├── labeled/           # 标注产出（XML/JSON）
│   └── yolo_dataset/      # YOLO txt 格式 + data.yaml
├── configs/               # data.yaml、超参数 yaml
├── scripts/               # 抽帧、去重、格式转换、评估脚本
├── runs/                  # ultralytics 训练输出（git-ignore）
├── app/                   # FastAPI 推理服务
├── deploy/                # Dockerfile + docker-compose.yaml
├── tests/                 # 测试脚本（test/ 目录习惯）
├── pyproject.toml
└── README.md
```

## 每周内容（双线并行）

每周节奏：**理论模块产出 1 篇笔记 + 项目侧推进 1 个里程碑**，按每天 1–2 小时估算。

### Week 0 · 预备（1–2 天）

- 修复 [`pyproject.toml`](pyproject.toml) 的 Python 版本（`>=3.11,<3.13`），用 `uv venv` 重建虚拟环境。
- 通过 `uv add` 安装：`ultralytics`、`opencv-python`、`onnx`、`onnxruntime-gpu`、`fastapi`、`uvicorn`、`pydantic`、`jupyter`。
- 验证 `torch.cuda.is_available()` 与 `nvidia-smi`，确认 CUDA 工具链。
- 建立上文的目录骨架并初次 commit。

### Week 1 · 理论：检测基础与 YOLO 演进 / 项目：raw 数据梳理

- **理论**：目标检测任务定义、IoU/Precision/Recall/mAP 指标推导；两阶段 vs 一阶段；YOLO v1→v8 关键演进；输出 `docs/01-detection-basics.md`。
- **项目**：原始素材抽帧、去重（pHash）、按设备类型/缺陷类型粗分类，输出 `data/raw/` 整理报告。

### Week 2 · 理论：YOLOv8 架构 / 项目：标注规范与试标

- **理论**：CSPDarknet + C2f Backbone、PAN-FPN Neck、Decoupled Anchor-Free Head、DFL 输出形式；阅读 `ultralytics` 源码中 `nn/modules/`；输出 `docs/02-yolov8-architecture.md`。
- **项目**：定义缺陷类别 schema（如绝缘子破损/鸟巢/锈蚀/异物等）；安装 **X-AnyLabeling**（用 SAM/YOLO 预标注省力）；试标 100–200 张，沉淀标注规范文档。

### Week 3 · 理论：损失函数与样本分配 / 项目：批量标注 + 数据集划分

- **理论**：TaskAlignedAssigner（动态正负样本分配）、CIoU/DIoU、DFL + BCE 组合、Mosaic/Mixup/Copy-Paste 等增强；输出 `docs/03-loss-and-assigner.md`。
- **项目**：完成主体标注（目标 ≥1000 张）；写 `scripts/convert_to_yolo.py`、`scripts/split_dataset.py`；产出 `data/yolo_dataset/{images,labels}/{train,val,test}` 与 `configs/data.yaml`；产出数据集统计（类别分布、bbox 尺度直方图）。

### Week 4 · 理论：训练 API 与超参 / 项目：Baseline 训练

- **理论**：精读 `ultralytics` 的 `train()` 全参数，学习率/warmup/EMA、增强超参（hsv/translate/scale/mosaic/mixup）、自定义 `data.yaml`、断点续训；输出 `docs/04-training.md`。
- **项目**：用 `YOLOv8n` 跑通 baseline（验证管线 > 追求精度），评估首版 mAP；写错误分析 notebook（FP/FN 可视化）→ `notebooks/04_error_analysis.ipynb`。

### Week 5 · 理论：评估与调参 / 项目：模型迭代

- **理论**：mAP@0.5、mAP@0.5:0.95、PR 曲线、混淆矩阵的细节；类别不平衡处理；模型尺寸 n/s/m/l/x 的精度-速度权衡；困难样本挖掘；输出 `docs/05-evaluation-and-tuning.md`。
- **项目**：升级到 `YOLOv8s/m`；针对错误类别补标 + 数据增强配置调整；用脚本固化实验对比表（模型/超参/mAP/FPS）；确定最终模型权重。

### Week 6 · 理论：部署与推理优化 / 项目：FastAPI 服务化上线

- **理论**：PyTorch → ONNX → TensorRT（FP16/INT8）导出链路、NMS 与后处理、TensorRT 与 ONNXRuntime-GPU 对比、FastAPI vs Triton 选型；输出 `docs/06-deployment.md`。
- **项目**：
  - 导出 `best.onnx`、构建 `engine.plan`（TensorRT）。
  - `app/main.py`（FastAPI）+ `app/inference.py`：暴露 `POST /detect` 接收图片返回 `{boxes, scores, classes}`，并提供 `/health`。
  - `deploy/Dockerfile`（多阶段构建）+ `deploy/docker-compose.yaml`（`restart: unless-stopped`，接入 `proxy_net` 外部网络，按你的 homelab 规范）。
  - Benchmark：FPS、P99 延迟。

## 关键决策（已锁定）

- **环境**：Python 3.11/3.12 + uv，禁用 3.14。
- **标注工具**：X-AnyLabeling（首选）；备选 LabelImg、CVAT。
- **数据集格式**：YOLO txt + `data.yaml`；划分比例 70/20/10。
- **基线策略**：先 `yolov8n` 跑通流程，再向 `yolov8s/m` 升级。
- **部署链路**：ONNX → TensorRT（FP16 起步，必要时 INT8 校准）→ FastAPI；服务以 Docker Compose 接 `proxy_net`。
- **代码语言/类型规范**：服务端 Python + Pydantic 严格类型；脚本 Python；提交信息走 Conventional Commits。

## 风险与缓解

- **Python 版本不兼容** → Week 0 修正 `pyproject.toml`，禁止跳过。
- **标注体力 / 一致性** → 用 SAM 预标注 + 二人交叉抽审；早期定义清楚类别边界。
- **类别长尾** → Week 3 数据统计后调整采样/Loss 权重，Week 5 重点处理。
- **TensorRT 版本与显卡 CUDA 不匹配** → Week 6 提前在容器内固定 CUDA/TensorRT 版本组合。

## 验收标准（Definition of Done）

- 6 篇 `docs/0X-*.md` 笔记完整提交并互相 `[[wikilink]]` 引用。
- 公开数据集上 ≥1 个可复现 `notebooks/` demo。
- 自有数据集上至少 3 组对比实验（不同模型尺寸/超参），最终模型 mAP@0.5 ≥ 业务可接受阈值（具体由你定，建议 ≥0.7）。
- ONNX 与 TensorRT engine 文件可用，FastAPI 服务通过 `POST /detect` 返回正确结果。
- `deploy/` 下的 Compose 在 homelab 上 `docker compose up -d` 一键运行，反代网络 `proxy_net` 接通。
- 关键节点都有 git commit（Conventional Commits，英文）。