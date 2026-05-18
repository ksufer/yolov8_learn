# Week 1 · 理论：检测基础与 YOLO 演进 / 项目：raw 数据梳理

> 周期：7 天 · 每天 1–2 小时

## 学习目标

- **理论**：能用自己的话解释「什么是目标检测」「IoU/Precision/Recall/mAP 怎么算」「一阶段 vs 两阶段差在哪」「YOLO 从 v1 到 v8 改了什么」。
- **项目**：把现有的巡检原始素材（图/视频）整理成"可以开始标注"的状态——抽帧、去重、按设备类型分桶。
- **正反馈**：用 `yolov8n.pt` 对自己的巡检图做一次零标注预测，作为后续标注的视觉参考。

## 时间预算

| 天 | 内容 | 预估 |
|----|------|------|
| D1 | 理论：检测任务定义 + IoU | 1.5h |
| D2 | 理论：Precision/Recall/AP/mAP 推导 | 1.5h |
| D3 | 理论：一/两阶段对比 + YOLO v1→v5 演进 | 1.5h |
| D4 | 理论：YOLOv5→v8 演进，开始写 docs/01 | 2h |
| D5 | 项目：写 `scripts/extract_frames.py` + `scripts/dedup_phash.py` | 2h |
| D6 | 项目：批量抽帧、去重、按设备类型分桶 | 2h |
| D7 | 项目：跑 yolov8n.pt 预测 + 写 raw 整理报告 + commit | 2h |

## 理论模块（产出 `docs/01-detection-basics.md`）

### 必读

1. **目标检测任务定义**：分类 + 定位；输入图 → 输出 `(class, score, x, y, w, h)` 列表。
2. **IoU**：`IoU = Area(A∩B) / Area(A∪B)`，手算两个 box 的 IoU 至少一次。
3. **Precision / Recall**：
   - TP/FP/FN 的定义（IoU 阈值 + 类别匹配）
   - `P = TP/(TP+FP)`，`R = TP/(TP+FN)`
4. **AP & mAP**：
   - 按置信度排序 → 画 PR 曲线 → 计算曲线下面积
   - mAP@0.5 与 mAP@0.5:0.95（COCO 标准）的差异
5. **一阶段 vs 两阶段**：Faster R-CNN（先 RPN 再分类） vs YOLO（一次回归全搞定）；权衡：精度 vs 速度。
6. **YOLO 演进**：
   - v1：grid + 直接回归 bbox
   - v2/v3：anchor-based + 多尺度
   - v4/v5：CSP + PANet + 工程优化
   - v6/v7：RepVGG / E-ELAN
   - **v8**：anchor-free + decoupled head + DFL（Week 2 详细展开）

### 推荐资料

- 原始论文：YOLOv1（`You Only Look Once`）必读引言部分
- 综述：[A Comprehensive Review of YOLO](https://arxiv.org/abs/2304.00501)
- 视频：B 站搜「Bubbliiiing YOLO 系列」前两讲（中文，节奏快）

### 自测题（写进 docs 末尾）

1. 两个 box 中心相同，但宽高完全不同，IoU 可能为 0 吗？为什么？
2. mAP@0.5 = 0.8 比 mAP@0.5:0.95 = 0.5 哪个模型更好？看任务。
3. 为什么 YOLO 比 Faster R-CNN 快？
4. YOLOv8 相比 v5 最关键的两个变化是什么？

## 项目模块（产出 `data/raw/` 整理报告）

### 1. 抽帧脚本 `scripts/extract_frames.py`

输入：`data/raw/videos/*.mp4`
输出：`data/raw/frames/<视频名>/<视频名>_<帧号>.jpg`

要点：
- 用 OpenCV 按固定间隔抽（建议 `fps=2`，即每秒 2 帧，可调）
- 跳过过暗/过曝帧（用直方图均值过滤，可选）

### 2. 去重脚本 `scripts/dedup_phash.py`

依赖：`uv add imagehash pillow`

算法：
- 计算每张图的 pHash（perceptual hash）
- 汉明距离 < 5 视为重复，保留第一张

输出：去重后图存入 `data/raw/dedup/`，并打印保留/删除数。

### 3. 按设备类型分桶（人工 + 简单脚本）

目录约定：

```
data/raw/dedup/
├── insulator/      # 绝缘子
├── tower/          # 杆塔
├── transformer/    # 变压器
├── wire/           # 导线
└── _unsorted/      # 待分类
```

只做粗分类，不做缺陷分类（缺陷分类留到 Week 2 定 schema）。

### 4. yolov8n.pt 零标注预测（正反馈）

```bash
yolo predict \
  model=yolov8n.pt \
  source=data/raw/dedup/insulator \
  save=True \
  project=runs/raw_preview \
  name=insulator
```

意义：COCO 预训练的 `yolov8n.pt` **看不懂"绝缘子破损"**，但能识别"person/car/bird"等通用类。这一步是为了：
- 直观感受 YOLOv8 的输出长什么样
- 检查图像质量是否够（清晰度/光照）
- 评估"鸟巢"这类缺陷是否能借助 `bird` 预训练知识做迁移

### 5. 整理报告 `data/raw/REPORT.md`

模板：

```markdown
# Raw Data Report (YYYY-MM-DD)

## 来源
- 视频：N 个，总时长 X 分钟
- 静态图：M 张

## 抽帧 & 去重
- 抽帧策略：fps=2
- 抽帧总数：A
- 去重后：B（淘汰率 (A-B)/A）

## 设备类型分布
| 类型 | 图片数 |
|------|--------|
| 绝缘子 | … |
| 杆塔 | … |
| …   | …   |

## 初步缺陷观察（肉眼）
- 绝缘子破损：约 X 张
- 鸟巢：约 X 张
- 锈蚀：约 X 张
- …
```

## 输出物（DoD）

- [ ] `docs/01-detection-basics.md` 完成，包含定义/指标/演进/自测题
- [ ] `notebooks/week1_detection_basics.ipynb` 完成（理论笔记 + 脚本演示）
- [ ] `scripts/extract_frames.py` 能跑、有 `--help`
- [ ] `scripts/dedup_phash.py` 能跑、有 `--help`
- [ ] `data/raw/dedup/<设备类型>/` 至少 4 个目录就位，图片就位（git-ignore，不入库）
- [ ] `data/raw/REPORT.md` 完成（**这个要提交 git**）
- [ ] `runs/raw_preview/insulator/` 有预测结果图（不入库）
- [ ] commit：`docs(detection): add basics and metrics notes` + `feat(scripts): add frame extraction and dedup`

## 风险与对策

| 风险 | 对策 |
|------|------|
| 抽帧太多（几万张）后续标注扛不住 | 这周先把 fps 调小（0.5–1）；Week 3 再二次采样 |
| 视频编码 ffmpeg 缺依赖 | `sudo pacman -S ffmpeg`，OpenCV 会调用 |
| 理论部分过于深入纠结公式推导 | 卡住就跳过，先记"工程怎么用"，公式 Week 3 损失函数那里会再次出现 |

## 数据上云的边界（提前明确）

本项目走「云训-本部」架构，Week 3/4 数据会传到 AutoDL。原则：

- **`data/raw/` 永远不上云**：抽出来的原始帧太大、太多，上传费时且没必要
- **只上传 `data/yolo_dataset/` v1**（Week 3 冻结后）
- 上传方式：`tar` 打包 → `scp -P <port>` 或 AutoDL 文件传输页面（小于 8GB 用网页足够）

## 与 Week 2 的衔接

Week 1 完成"原料就位 + 基础认知"，Week 2 进入"YOLOv8 内部结构"+"开始标注"。建议 D7 收尾时已经看过一遍 `data/raw/dedup/` 的样本，对"缺陷长什么样"有手感，Week 2 定 schema 时不会拍脑袋。
