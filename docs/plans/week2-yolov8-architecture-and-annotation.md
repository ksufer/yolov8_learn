# Week 2 · 理论：YOLOv8 架构 / 项目：标注规范与试标

> 周期：7 天 · 每天 1–2 小时

## 学习目标

- **理论**：能画出 YOLOv8 的整体结构图（Backbone / Neck / Head），讲清楚 C2f、PAN-FPN、Decoupled Head、Anchor-Free、DFL 是什么以及为什么这么改。
- **项目**：拿出一份 **「拍出来就能照着标」** 的缺陷类别 schema 和标注规范文档；用 X-AnyLabeling + SAM 预标注，**试标 100–200 张**，跑通"标注 → 导出 → 检查"的工作流。
- **本周不追求多**，追求**标注质量稳定 + 后续可批量**。

## 时间预算

| 天 | 内容 | 预估 |
|----|------|------|
| D1 | 理论：Backbone（CSPDarknet + C2f） | 1.5h |
| D2 | 理论：Neck（PAN-FPN）+ Head（Decoupled + Anchor-Free） | 1.5h |
| D3 | 理论：DFL 输出形式 + 读 ultralytics 源码 `nn/modules/` | 2h |
| D4 | 理论：写 docs/02 + 画结构图 | 2h |
| D5 | 项目：定义缺陷类别 schema + 写标注规范 | 1.5h |
| D6 | 项目：装 X-AnyLabeling + 配 SAM 模型，试标 50 张 | 2h |
| D7 | 项目：补标至 100–200 张 + 导出 + commit | 2h |

## 理论模块（产出 `docs/02-yolov8-architecture.md`）

### 核心结构

```
Input (640x640x3)
   ↓
Backbone: CSPDarknet + C2f          ← 特征提取
   ↓ (P3, P4, P5 三个尺度)
Neck: PAN-FPN                        ← 多尺度融合
   ↓ (P3, P4, P5 融合后)
Head: Decoupled Anchor-Free + DFL    ← 分类/回归分支分离
   ↓
Output: (B, 4+nc, 8400)              ← 4 个 bbox 坐标 + nc 个类别 logit
```

### 必须理解的 4 个细节

1. **C2f vs C3**（v5→v8 的关键升级）：
   - C3：两条分支 → concat → conv
   - C2f：split → n 个 Bottleneck → 把每一层的输出都 concat（"密集连接"）
   - 好处：梯度流更丰富，参数量小幅下降

2. **Anchor-Free**（v8 vs v5）：
   - v5：每个 grid 预设 3 个 anchor box（需要 K-means 聚类先验）
   - v8：直接预测每个 grid 点到 4 条边的距离（top/bottom/left/right）
   - 好处：减少超参，对小目标更友好

3. **Decoupled Head**：
   - v5：cls/reg/obj 共享同一个卷积分支
   - v8：cls 和 reg 各走独立的 1×1 conv，**没有 objectness 分支**（cls 最大值即置信度）

4. **DFL（Distribution Focal Loss）输出形式**：
   - 每条边不直接回归一个标量，而是回归一个 **离散分布**（默认 16 bin），取期望
   - 好处：缓解"边界模糊"问题，回归更平滑
   - Loss 形式：`BCE(cls) + DFL(reg分布) + CIoU(bbox)`（Week 3 详细讲）

### 源码阅读路径（限时 1.5h）

按这个顺序读，不要乱跳：

```
ultralytics/nn/modules/
├── block.py        ← 找 class C2f / Bottleneck
├── conv.py         ← Conv = Conv2d + BN + SiLU
└── head.py         ← class Detect，看 forward 怎么吐 (B, 4+nc, 8400)
```

只看 `__init__` 和 `forward`，不要陷进去看每一行。

### 自测题（写进 docs 末尾）

1. YOLOv8 的输出 shape 为什么是 `(B, 4+nc, 8400)`？8400 是怎么来的？
2. Anchor-Free 取消了 anchor 后，靠什么知道 grid 点应该负责哪个目标？（提示：留给 Week 3 的 TaskAlignedAssigner）
3. C2f 和 ResNet 的 Bottleneck 区别？
4. 为什么 Head 要 decoupled？v5 不 decoupled 慢了哪里？

## 项目模块

### 1. 缺陷类别 schema（产出 `docs/annotation-schema.md`）

**核心原则**：宁少勿多。10 个类别比 30 个类别好训练 10 倍。

建议初版（按业务调整）：

| id | 类别 (en) | 中文 | 定义 / 标注边界 | 备注 |
|----|-----------|------|----------------|------|
| 0 | insulator_broken | 绝缘子破损 | 任何可见的瓷釉破裂、伞裙缺失 | 单个绝缘子单独框 |
| 1 | bird_nest | 鸟巢 | 杆塔/横担上的鸟巢，含半成型 | 整个鸟巢一个框 |
| 2 | rust | 锈蚀 | 金具/螺栓显著锈斑（面积 > 10%） | 不框整根杆 |
| 3 | foreign_object | 异物 | 风筝/塑料袋/气球挂在线路上 | 不含鸟 |
| 4 | wire_broken | 断股 | 导线散股、断股可见 | … |

**关键决策**：
- 类别 id 一旦确定，**全周期不能改**（否则历史标注全废）
- "可疑但不确定的"统一放 `_doubt` 子目录，不进训练集

### 2. 标注规范（产出 `docs/annotation-guideline.md`）

至少写清楚这 6 件事：

1. **bbox 紧贴原则**：框边距离目标 ≤ 3 像素
2. **遮挡处理**：>50% 遮挡不标；<50% 按可见部分外推（标整体）
3. **多目标**：N 个绝缘子破损 = N 个 box，不要合并
4. **截断**：贴边的目标，框到图像边即可
5. **困难样本**：模糊/小到 < 10×10 像素的不标
6. **统一术语**：贴几张"正例图 + 错例图"对照说明

### 3. 安装 X-AnyLabeling + SAM 预标注

```bash
# 装到独立 venv，避免污染主项目
python -m venv ~/.venvs/xlabel
source ~/.venvs/xlabel/bin/activate
pip install x-anylabeling
```

下载 SAM-ViT-B 模型（约 350MB）：

```bash
mkdir -p ~/.x-anylabeling/models
# 按 X-AnyLabeling 文档操作，配置 sam_vit_b.yaml
```

工作流：
1. 加载一张图
2. 点 SAM 自动分割 → 获得 mask
3. 转 bbox（X-AnyLabeling 内置功能）
4. 改类别 → 保存为 PascalVOC XML 或 LabelMe JSON

### 4. 试标 100–200 张

**只标 1–2 个主类**（建议先 `insulator_broken` 和 `bird_nest`），不要一上来就全类。

输出存到：`data/labeled/round1_v2_xanylabeling/<图名>.json`

### 5. 抽审（关键）

试标完后必须自检：
- 随机抽 20 张回看一遍
- 统计每张图平均 box 数、平均 box 尺寸
- 如发现规则要改 → **修规范文档** → 重新标这 20 张

## 输出物（DoD）

- [ ] `docs/02-yolov8-architecture.md`（含手绘结构图截图或 mermaid）
- [ ] `notebooks/week2_architecture.ipynb` 完成（架构理论 + 源码阅读笔记）
- [ ] `docs/annotation-schema.md`（类别表 + 编号锁定）
- [ ] `docs/annotation-guideline.md`（含正例/错例对照图）
- [ ] X-AnyLabeling + SAM 在你机器上能用
- [ ] `data/labeled/round1_*/` 至少 100 张标注
- [ ] commit：`docs(arch): add yolov8 architecture notes` + `docs(label): add annotation schema and guideline`

## 风险与对策

| 风险 | 对策 |
|------|------|
| X-AnyLabeling 装不上 / SAM 模型下载慢 | 备选 LabelImg（最简单，不带 SAM）；SAM 模型用国内镜像 |
| 类别边界模糊（绝缘子部分破损算不算？） | **不要纠结**，按规范"≥10% 釉面缺失才算"，写进 guideline |
| 标注速度 < 30 张/小时 | 检查是不是没用 SAM；如果是手画 bbox，速度肯定上不去 |
| 想标 8 类一起标 | 先标 2 类，跑通 Week 4 baseline 验证管线，**再回头补类** |

## 与 Week 3 的衔接

Week 2 拿到的产出：
1. 标注 schema 锁定（**Week 3 起不能再改**）
2. SAM 预标注工作流跑通

Week 3 进入"批量标注 + 数据集成型"，目标是 **训练集第一版冻结**。如果 Week 2 SAM 流程没跑通，Week 3 必爆。
