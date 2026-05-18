# YOLOv8 学习项目 · 费用预算

> 本项目已从 AutoDL 付费方案迁移到 **Google Colab 免费 T4 方案**。
> 训练平台：Colab 免费 T4 16GB。部署在 Homelab 本地 GPU。

---

## 方案对比一览

| 维度 | 原方案（AutoDL A100） | **当前方案（Colab T4 免费）** |
|------|----------------------|-------------------------------|
| GPU | A100 40GB | T4 16GB |
| 费用 | ¥7/h，预期 ¥131 | **¥0（免费额度内）** |
| 持久存储 | `/root/autodl-tmp/` | Google Drive |
| 连接方式 | SSH + tmux | Cursor Jupyter 插件 / 浏览器 |
| 断连恢复 | tmux 保活 | Drive checkpoint + resume=True |
| batch size | 32（A100） | 16（T4，yolov8n/s）/ 8（yolov8m） |
| 单组实验耗时 | ~1h on A100 | ~1.5–2h on T4 |
| 备用方案 | RTX 4090 ~¥3/h | Colab Pro $10/月 |

---

## Colab 免费额度说明

| 限制 | 数值 | 影响 |
|------|------|------|
| GPU 型号 | T4 16GB | yolov8l/x 不可跑（显存不足） |
| 单 session 最长 | ~12h | 足够跑完 50 epoch |
| 无操作断连 | ~90min | 训练中不会断；浏览器挂着即可 |
| 每日计算单元 | ~4–6h GPU | 单日跑完 2 组实验；多日完成全部 |
| 计算单元耗尽后 | 降为 CPU | 停止当日，次日恢复 |

---

## 周级费用明细（Colab 方案）

| 周期 | 主题 | Colab GPU 消耗 | 费用 | 备注 |
|------|------|---------------|------|------|
| Week 0 | 环境预备 | ~0.1h（predict 验证） | **¥0** | T4 免费 |
| Week 1 | 数据梳理 | 0（全程本地） | **¥0** | 无云端 |
| Week 2 | 架构 + 试标 | 0（全程本地） | **¥0** | 无云端 |
| Week 3 | 批量标注 + 数据集 | ~0.1h（smoke test） | **¥0** | T4 免费 |
| Week 4 | Baseline 训练 | ~2–3h（smoke+baseline） | **¥0** | T4 免费 |
| Week 5 | 多组对比实验 | ~10–15h（6 组 × 2h） | **¥0** | T4 免费，分多日跑 |
| Week 6 | 部署上线 | 0（全程 Homelab） | **¥0** | 无云端 |
| **合计** | | ~12–18h | **¥0** | |

> Week 5 的 10–15h 分布在多日内（每日 ~4–6h 配额），约需 3–4 天跑完 6 组实验。

---

## 实验级明细（Week 3–5）

| 实验 | 所在周 | 模型 | 数据集 | 估计时长（T4） | 是否 resume | 费用 |
|------|--------|------|--------|--------------|------------|------|
| 1-epoch smoke test | Week 3 | yolov8n | v1 | ~5min | 否 | ¥0 |
| 3-epoch smoke test | Week 4 | yolov8n | v1 | ~10min | 否 | ¥0 |
| **Baseline（50 epoch）** | Week 4 | yolov8n | v1 | ~1.5–2h | 支持 resume | ¥0 |
| exp1 模型升级 | Week 5 | yolov8s | v1 | ~2h | 支持 resume | ¥0 |
| exp2 模型升级 | Week 5 | yolov8m | v1 | ~3h（batch=8） | 支持 resume | ¥0 |
| exp3 小学习率 | Week 5 | yolov8s | v1 | ~2h | 支持 resume | ¥0 |
| exp4 强增强 | Week 5 | yolov8s | v1 | ~2h | 支持 resume | ¥0 |
| exp5 类别权重 | Week 5 | yolov8s | v1 | ~2h | 支持 resume | ¥0 |
| exp6 v2 补标数据 | Week 5 | yolov8s | v2 | ~2h | 支持 resume | ¥0 |

---

## 风险事件 · 额外费用

| 风险事件 | 概率 | 额外费用 | 缓解措施 |
|---------|------|---------|---------|
| **Colab 每日配额耗尽** | 🔴 高（Week 5） | ¥0（次日恢复） | 分多日跑；resume 续跑不浪费进度 |
| T4 显存 OOM（yolov8m） | 🟡 中 | ¥0（降 batch 重跑） | batch=8 兜底；5 epoch 不收敛立刻停 |
| data.yaml 路径错误 | 🟡 中 | ¥0（重跑 1 epoch） | smoke test 强制验证 |
| session 断连丢进度 | 🟡 中 | ¥0 | `save_period=5` + Drive 写入兜底 |
| 免费额度长期耗尽 | 🟢 低 | Colab Pro $10/月 | 正常用量不会触发；作为备用方案 |
| 想跑 yolov8l/x | 🟢 低 | ¥0（用 yolov8s 替代） | T4 显存 16GB，l/x OOM；s 精度够用 |

---

## 节费 SOP

### 1. 所有输出必须写 Drive（最重要）

```python
model.train(
    project='/content/drive/MyDrive/yolov8_learn/runs',
    save_period=5,   # 每 5 epoch 写一次 checkpoint
)
```

### 2. smoke test 强制前置

每次修改 `data.yaml` / 换数据集 / 换模型，先跑 1–3 epoch，确认 loss 下降、checkpoint 写 Drive。

### 3. 同一 session 批量跑实验

Week 5 的 6 组实验写在同一 notebook 的顺序 cell 中，一次 session 跑完尽量多组，减少环境安装和数据解压开销（每次约 5 分钟）。

### 4. 5 epoch 不收敛立刻停

wandb 监控，loss 在第 5 epoch 仍高于 epoch 1，中断该 cell，排查配置后再重跑。

### 5. 免费额度快耗尽时的应对

- 停止当日训练，次日配额自动重置
- 或切换 Google 账号（每个账号独立配额）
- 最后手段：Colab Pro $10/月（够完成整个 6 周项目）

---

## 充值策略建议（Colab 方案）

| 情景 | 建议 | 费用 |
|------|------|------|
| 正常推进 | 免费额度足够 | **¥0** |
| 遇到配额瓶颈（Week 5） | Colab Pro 一个月 | ~$10（约 ¥73） |
| **最终合计（乐观）** | | **¥0** |
| **最终合计（悲观，含 Pro）** | | **~¥73** |

> 对比原 AutoDL 方案预期 ¥131–170，**Colab 方案节省 ¥58–170**。

---

> 预算更新于 2026-05-18，从 AutoDL A100 方案迁移到 Colab T4 免费方案。
