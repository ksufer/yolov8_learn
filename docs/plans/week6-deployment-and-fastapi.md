# Week 6 · 理论：部署与推理优化 / 项目：FastAPI 服务化上线

> 周期：7 天 · 每天 1.5–2.5 小时

## 学习目标

- **理论**：能讲清楚 PyTorch → ONNX → TensorRT 的导出链路，FP16/INT8 量化原理与代价，NMS 后处理在不同后端的差异，ONNXRuntime-GPU vs TensorRT vs Triton 的选型考量。
- **项目**：
  1. 把 Week 5 锁定的 `best_final.pt`（已从 AutoDL 同步回本地）→ 在 **Homelab 本地** 导出 `best.onnx` → 在 **Homelab 本地容器内**构建 `best.engine`（TensorRT FP16）
  2. 用 FastAPI 暴露 `POST /detect` + `GET /health`，请求图片返回 `{boxes, scores, classes}`
  3. 用多阶段 Dockerfile + docker-compose（接 homelab 的 `proxy_net`）打包
  4. Benchmark：CPU vs ONNX vs TensorRT 的 FPS / P99 延迟
- **交付**：在 homelab 上 `docker compose up -d` 一键启动，外部能通过反代访问。

## 架构总览（云训-本部）

```
[AutoDL A100]                     [Homelab GPU]
   ├─ 训练完毕                          │
   ├─ ONNX export 可选验证            │
   └─ best_final.pt ─── rsync ────→ models/final/best_final.pt
                                       │
                                       ├─ yolo export → best_final.onnx
                                       ├─ docker run trtexec → best_final.engine
                                       │      ↑ 在最终部署机上构建，CUDA 版本对齐
                                       │
                                       ├─ FastAPI 服务（TRT 后端）
                                       ├─ Docker Compose 接 proxy_net
                                       └─ Homelab 反代 → 对外提供 /detect
```

**关键决策已锁定**：
- 训练：AutoDL（费用约 60–100 元跑完整个项目）
- 推理 engine 构建：**Homelab 本地**（CUDA/驱动/SM 必须匹配部署机）
- 服务部署：**Homelab GPU + Docker Compose + proxy_net**

## 时间预算

| 天 | 内容 | 预估 | 位置 |
|----|------|------|------|
| D1 | 理论：ONNX 导出与 NMS 后处理 | 1.5h | 本地 |
| D2 | 理论：TensorRT FP16/INT8 + 选型对比 | 1.5h | 本地 |
| D3 | 项目：**Homelab 本地**导出 ONNX + 转 TRT engine（FP16） | 2h | Homelab |
| D4 | 项目：FastAPI 服务 + Pydantic 模型 + 测试 | 2.5h | Homelab |
| D5 | 项目：多阶段 Dockerfile + docker-compose | 2h | Homelab |
| D6 | 项目：在 Homelab 部署 + 反代验证 | 2h | Homelab |
| D7 | 项目：Benchmark + 写 docs/06 + 最终 commit | 2.5h | Homelab |

> 本周 **0 云端费用**——所有操作在 Homelab 完成。AutoDL 实例保持关机。

## 理论模块（产出 `docs/06-deployment.md`）

### 1. PyTorch → ONNX

```bash
yolo export model=models/final/best_final.pt format=onnx imgsz=640 opset=12 simplify=True
```

关键参数：

| 参数 | 含义 |
|------|------|
| `format=onnx` | 导出格式 |
| `imgsz=640` | 固定输入尺寸（动态尺寸会拖累 TRT） |
| `opset=12` | ONNX 算子集版本 |
| `simplify=True` | 用 onnxsim 化简图 |
| `dynamic=False` | 静态形状（部署推荐） |
| `half=False` | FP32 导出（量化交给 TRT） |

**坑点**：ultralytics 默认会把 NMS 也烤进 ONNX 图，简化部署但失去灵活性。如果想自己写 NMS，加 `nms=False`。

### 2. ONNX → TensorRT

```bash
docker run --gpus all -v $(pwd)/models/final:/models \
  nvcr.io/nvidia/tensorrt:24.10-py3 \
  trtexec \
    --onnx=/models/best_final.onnx \
    --saveEngine=/models/best_final.engine \
    --fp16 \
    --workspace=4096
```

**INT8 量化**（精度敏感时再做）：
- 需要校准集（建议 500–1000 张代表性图像）
- 用 `polygraphy convert` 或 TRT API 写校准器
- 可能掉 1–3 个点 mAP，但推理快 2 倍

### 3. NMS 后处理

YOLOv8 原始输出 `(B, 4+nc, 8400)` 含 8400 个候选框，必须 NMS：

1. 按类别分组
2. 按 score 降序
3. 贪心：取最高分 → 删除与其 IoU > `iou_thres` 的其他框
4. 重复直到没有候选

**实现位置选择**：
- **烤进 ONNX/TRT 图**（默认）：简单，但更新阈值要重导出
- **服务端 Python**：灵活，但损失一点速度
- **TRT EfficientNMS plugin**：极致性能，但配置复杂

### 4. 选型对比

| 后端 | 适用场景 | 优势 | 代价 |
|------|---------|------|------|
| **PyTorch + GPU** | 内网原型 | 改模型快 | 体积大、依赖重 |
| **ONNXRuntime-GPU** | 跨平台 | 部署简单、CPU/GPU 都行 | 比 TRT 慢 2–3x |
| **TensorRT** | NV GPU 极致性能 | 最快、最省显存 | 版本/CUDA 强耦合 |
| **Triton Inference Server** | 多模型 / 多客户端 | 自带 batching/调度/HTTP&gRPC | 学习曲线陡，单模型杀鸡用牛刀 |

**本项目结论**：FastAPI + TensorRT，先 FP16，必要时上 INT8；Triton 留作后续 V2。

### 自测题

1. `simplify=True` 简化了什么？为什么 ONNX 不简化 TRT 也能跑但速度更慢？
2. FP16 量化的"精度损失"主要发生在哪一步？
3. NMS 烤进图后，想线上调整 `iou_thres = 0.5 → 0.6` 要怎么办？
4. ONNXRuntime-GPU 比 TensorRT 慢 2–3 倍的根本原因是什么？

## 项目模块

### 0. 模型构建流程（Homelab 本地，D3 完成）

```bash
# 步骤 A：确认从 AutoDL 同步回来的权重在位
ls models/final/best_final.pt

# 步骤 B：本地导出 ONNX（不依赖 GPU）
yolo export model=models/final/best_final.pt \
  format=onnx imgsz=640 opset=12 simplify=True
mv models/final/best_final.onnx models/final/

# 步骤 C：本地容器内转 TRT engine（依赖 Homelab GPU + nvidia-container-toolkit）
docker run --rm --gpus all \
  -v "$(pwd)/models/final:/models" \
  nvcr.io/nvidia/tensorrt:24.10-py3 \
  trtexec \
    --onnx=/models/best_final.onnx \
    --saveEngine=/models/best_final.engine \
    --fp16 \
    --workspace=4096

# 步骤 D：验证 engine 可加载
docker run --rm --gpus all \
  -v "$(pwd)/models/final:/models" \
  nvcr.io/nvidia/tensorrt:24.10-py3 \
  trtexec --loadEngine=/models/best_final.engine --warmUp=2000 --duration=10
```

期望：`trtexec` 报告 `mean: ~5 ms`、`P99: ~10 ms`、无 error。

> 如果 Week 4 已经做过 dry-run，这步基本是复用同一套命令，几分钟搞定。

### 1. 项目结构

```
yolov8_learn/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI 入口
│   ├── inference.py         # TRT / ONNX 推理封装
│   ├── schemas.py           # Pydantic 请求/响应模型
│   └── config.py            # 配置（模型路径/阈值）
├── deploy/
│   ├── Dockerfile
│   ├── docker-compose.yaml
│   └── .dockerignore
└── models/final/
    ├── best_final.pt
    ├── best_final.onnx
    └── best_final.engine
```

### 2. `app/schemas.py`

```python
"""FastAPI request/response models."""
from pydantic import BaseModel, Field


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = Field(ge=0.0, le=1.0)
    class_id: int = Field(ge=0)
    class_name: str


class DetectResponse(BaseModel):
    image_id: str
    width: int
    height: int
    inference_ms: float
    boxes: list[Box]


class HealthResponse(BaseModel):
    status: str
    model: str
    backend: str  # "tensorrt" / "onnxruntime" / "pytorch"
```

### 3. `app/inference.py`

```python
"""Inference wrapper. Auto-select backend by available files."""
from pathlib import Path
import time

import cv2
import numpy as np

from app.config import settings


class Detector:
    def __init__(self) -> None:
        # 优先级：engine > onnx > pt
        if Path(settings.engine_path).exists():
            self._init_trt()
            self.backend = "tensorrt"
        elif Path(settings.onnx_path).exists():
            self._init_onnx()
            self.backend = "onnxruntime"
        else:
            self._init_pytorch()
            self.backend = "pytorch"

    def _init_trt(self) -> None: ...
    def _init_onnx(self) -> None: ...
    def _init_pytorch(self) -> None:
        from ultralytics import YOLO
        self.model = YOLO(settings.pt_path)

    def detect(self, image: np.ndarray) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        # ... 推理 + NMS + 反归一化 ...
        boxes = []  # TODO
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return boxes, elapsed_ms


detector = Detector()
```

### 4. `app/main.py`

```python
"""FastAPI entrypoint."""
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile

from app.inference import detector
from app.schemas import Box, DetectResponse, HealthResponse

app = FastAPI(title="YOLOv8 Defect Detection API")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", model="best_final", backend=detector.backend)


@app.post("/detect", response_model=DetectResponse)
async def detect(file: UploadFile = File(...)) -> DetectResponse:
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="invalid image")

    boxes, elapsed = detector.detect(img)
    return DetectResponse(
        image_id=str(uuid.uuid4()),
        width=img.shape[1],
        height=img.shape[0],
        inference_ms=elapsed,
        boxes=[Box(**b) for b in boxes],
    )
```

### 5. 多阶段 Dockerfile `deploy/Dockerfile`

```dockerfile
# ---- builder ----
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN pip install uv && uv venv /opt/venv && \
    uv pip install --python /opt/venv/bin/python \
      ultralytics opencv-python-headless onnxruntime-gpu fastapi uvicorn[standard] pydantic

# ---- runtime ----
FROM nvcr.io/nvidia/tensorrt:24.10-py3 AS runtime
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY app/ ./app/
COPY models/final/best_final.engine ./models/best_final.engine
COPY models/final/best_final.onnx   ./models/best_final.onnx

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 6. `deploy/docker-compose.yaml`（按 homelab 规范）

```yaml
services:
  yolo-defect:
    build:
      context: ..
      dockerfile: deploy/Dockerfile
    image: yolo-defect:latest
    container_name: yolo-defect
    restart: unless-stopped
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - MODEL_PATH=/app/models/best_final.engine
      - LOG_LEVEL=info
    networks:
      - proxy_net

networks:
  proxy_net:
    external: true
```

### 7. Benchmark `scripts/benchmark.py`

```python
"""Benchmark different backends on the same image set."""
import time
from pathlib import Path

import cv2
import requests

URL = "http://localhost:8000/detect"
IMAGES = list(Path("data/yolo_dataset/images/test").glob("*.jpg"))[:100]

times = []
for img in IMAGES:
    with open(img, "rb") as f:
        t0 = time.perf_counter()
        r = requests.post(URL, files={"file": f})
        times.append((time.perf_counter() - t0) * 1000)

import statistics
print(f"Mean: {statistics.mean(times):.2f} ms")
print(f"P50:  {statistics.median(times):.2f} ms")
print(f"P99:  {statistics.quantiles(times, n=100)[98]:.2f} ms")
print(f"FPS:  {1000 / statistics.mean(times):.2f}")
```

期望结果（RTX 4060，yolov8s，imgsz=640，FP16）：
- ONNX: ~15 ms / 65 FPS
- TRT FP16: ~5 ms / 200 FPS

### 8. 反代验证

在 homelab nginx-proxy / Traefik 配置里加一条：

```
yolo.your-domain.local → yolo-defect:8000
```

测试：

```bash
curl -F "file=@test.jpg" https://yolo.your-domain.local/detect
curl https://yolo.your-domain.local/health
```

## 输出物（DoD）

- [ ] `docs/06-deployment.md` 完成
- [ ] `models/final/best_final.onnx` 和 `best_final.engine` 就位
- [ ] `app/` 目录完整，本机 `uvicorn app.main:app` 能跑
- [ ] `tests/test_api.py` 包含 `/health` 和 `/detect` 集成测试
- [ ] `deploy/Dockerfile` 多阶段构建成功（`docker build` 无报错）
- [ ] `deploy/docker-compose.yaml` 接入 `proxy_net`
- [ ] homelab 上 `docker compose up -d` 启动，反代能访问
- [ ] `scripts/benchmark.py` 输出 FPS / P50 / P99
- [ ] `docs/06-benchmark.md` 记录三种后端对比
- [ ] **`README.md` 更新**：项目概述 / 数据准备 / 训练命令 / 部署命令
- [ ] commit：`feat(deploy): add fastapi service with tensorrt backend and docker compose`

## 风险与对策

| 风险 | 对策 |
|------|------|
| **想偷懒从 AutoDL 把 engine 拷回来用** | **不行**。AutoDL（A100, sm_80）转的 engine 在 Homelab（4060/4090, sm_89）上加载会报 `Engine deserialization failed` 或 `Target GPU does not match`。永远在 Homelab 本地构建 engine |
| Week 4 TRT dry-run 已暴露的问题这周还没解决 | 降级到 ONNXRuntime-GPU；先把服务跑起来，TRT 留 V2 |
| Dockerfile 镜像体积爆（>5GB） | 多阶段构建；运行时镜像不要装 ultralytics 训练依赖，只装 onnxruntime/tensorrt 推理需要的 |
| 容器内 GPU 不可见 | 检查 `nvidia-container-toolkit` 安装；compose 文件里 `deploy.resources` 是 v2 写法（旧版用 `runtime: nvidia`） |
| FastAPI 上传大图慢 | 默认 1 MB 上限要调；考虑流式接收或限制 max image size |
| 反代 502 | 先 `docker exec` 进容器 curl localhost:8000/health 排除服务问题；再排查反代规则 |
| Benchmark FPS 低于预期 | 检查是否真的用了 TRT 引擎（`/health` 返回的 backend 字段）；批量 vs 单图差距大 |
| Homelab 升级驱动后 engine 失效 | engine 与驱动版本强耦合；记录构建时的 `nvidia-smi` 版本到 `models/final/MODEL_CARD.md`，驱动一升级就重转 |

## 最终交付总览

到第 6 周结束，你应该有：

1. **6 篇理论笔记** `docs/01-...md` → `docs/06-...md`，互相用 `[[wikilink]]` 引用
2. **可复现的数据流水线**：从 raw 视频 → YOLO 数据集
3. **多组对比实验** 记录在 `docs/experiments.md`
4. **生产可用模型** `models/final/best_final.{pt,onnx,engine}`
5. **可服务化的 API**：FastAPI + TensorRT，Docker Compose 一键启动，接入 homelab 反代
6. **Benchmark 报告**：FPS / P99 数字
7. **干净的 git 历史**：Conventional Commits，每个里程碑一个 commit

## 后续可选（V2 规划，不在 6 周内）

- INT8 量化校准
- 视频流实时检测（rtsp + opencv-cuda）
- 多模型切换（不同设备类型用不同 ckpt）
- Triton Inference Server 替换 FastAPI
- 主动学习（线上的低置信度样本回流标注）
- 模型卡 / 数据卡 / 决策记录（DRR）规范化
