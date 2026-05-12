# YOLOv8 学习项目 · AutoDL 云端费用预算

> 训练在 AutoDL A100 40GB（约 ¥7/h），部署在 Homelab 本地 GPU。
> 预算分三档：**乐观**（一次成功）/ **预期**（含常规重跑 buffer）/ **悲观**（多次失败 + 忘关机）。

---

## 三档情景汇总

| 情景 | 说明 | 累计机时 | 总费用 |
|------|------|---------|--------|
| **乐观** | 一次成功，无重跑 | 11.7 h | **¥83** |
| **预期** | 含常规容错 buffer | 20.9 h | **¥131** |
| **悲观** | 多次重跑 + 忘关机 | ~27 h | **¥170** |

> 悲观情景 = 预期 × 1.3，覆盖多数风险叠加场景。

---

## 周级预算明细

| 周期 | 主题 | 基准机时 | Buffer 机时 | 基准费用 | Buffer | **预期合计** | 容错原因 |
|------|------|---------|------------|---------|--------|------------|---------|
| Week 0 | 环境预备 | 0.5 h | +0.5 h | ¥4 | +¥4 | **¥8** | 依赖下载失败重试 / 换源 / 镜像拉取慢 |
| Week 1 | 数据梳理 | — | — | ¥0 | — | **¥0** | 全程本地，无云端费用 |
| Week 2 | 架构 + 试标 | — | — | ¥0 | — | **¥0** | 全程本地，无云端费用 |
| Week 3 | 批量标注 + 数据集 | 0.4 h | +0.8 h | ¥3 | +¥6 | **¥9** | data.yaml 路径出错重跑 / 标签 id 超范围重转换 |
| Week 4 | Baseline 训练 | 1.8 h | +3.0 h | ¥13 | +¥21 | **¥34** | smoke test 失败 2 次重跑 + baseline OOM/NaN 后重跑 |
| Week 5 | 多组对比实验 | 9.0 h | +4.5 h | ¥63 | +¥32 | **¥95** | ~3 组发散实验重跑 + v2 数据集路径出错调试 |
| Week 6 | 部署上线 | — | — | ¥0 | — | **¥0** | engine 必须在 Homelab 构建，全程本地 |
| **合计** | | **11.7 h** | **+9.2 h** | **¥83** | **+¥63** | **¥146** | |

> **⚠ 注意**：TRT engine 不可跨机器复用。AutoDL（A100, sm_80）转出的 `.engine` 无法在 Homelab RTX 4060/4090（sm_89）上运行，engine 只在 Homelab 本地构建，Week 6 零云端费用。

---

## 实验级明细（Week 3–5，含重跑预算）

| 实验 | 所在周 | 模型 | 数据集 | 基准 (h) | 重跑次数 | 重跑 (h) | 预期费用 |
|------|--------|------|--------|---------|---------|---------|---------|
| 1-epoch smoke test | Week 3 | yolov8n | v1 | 0.4 | ×2 | +0.8 | ¥8 |
| 3-epoch smoke test | Week 4 | yolov8n | v1 | 0.3 | ×2 | +0.6 | ¥6 |
| **Baseline（50 epoch）** | Week 4 | yolov8n | v1 | 1.5 | ×1（OOM/NaN 预留） | +1.5 | ¥21 |
| exp1 模型升级 | Week 5 | yolov8s | v1 | 1.5 | ×1 | +1.5 | ¥21 |
| exp2 模型升级 | Week 5 | yolov8m | v1 | 1.5 | ×0 | — | ¥11 |
| exp3 小学习率 | Week 5 | yolov8s | v1 | 1.5 | ×0 | — | ¥11 |
| exp4 强增强 | Week 5 | yolov8s | v1 | 1.5 | ×1 | +1.5 | ¥21 |
| exp5 类别权重 | Week 5 | yolov8s | v1 | 1.5 | ×0 | — | ¥11 |
| exp6 v2 补标数据 | Week 5 | yolov8s | v2 | 1.5 | ×0 | — | ¥11 |

---

## 风险事件 · 额外费用一览

| 风险事件 | 概率 | 额外机时 | 额外费用 | 缓解措施 |
|---------|------|---------|---------|---------|
| **训练完忘关机（刷夜费）** | 🔴 高 | +8.0 h | **+¥56** | 脚本末尾必须写 `shutdown -h now`；AutoDL 设置余额预警（低于 ¥50 发短信） |
| data.yaml 路径写成本地绝对路径 | 🔴 高 | +0.5 h | +¥4 | Week 3 改成相对路径；上传前 1-epoch smoke test 强制验证 |
| 实验发散（Week 5 某组 loss 不降） | 🟡 中 | +3.0 h | +¥21 | 5 epoch 不收敛立刻 Ctrl+C；配置文件 diff 检查才重跑 |
| v2 数据集引入标签噪声，整体掉点 | 🟡 中 | +1.5 h | +¥11 | 补标前抽审 20 张；回滚 v1 对照实验定位问题 |
| Baseline OOM（显存爆炸） | 🟡 中 | +1.5 h | +¥11 | 先用 batch=16 smoke test；A100 40GB 基本不 OOM，4090 降 batch |
| Baseline Loss 爆炸 / NaN | 🟡 中 | +1.5 h | +¥11 | smoke test 先跑 3 epoch 看 loss 趋势；关闭 amp 验证 |
| wandb 登录失败 / 网络不通 | 🟡 中 | +0.3 h | +¥2 | 先 `source /etc/network_turbo`；用 tensorboard 作备选 |
| AutoDL 实例被抢占（中断） | 🟢 低 | +1.5 h | +¥11 | 用按量付费实例（非竞价）；`save_period=5` 保证 checkpoint |
| 数据集 tar.gz 上传损坏，需重传 | 🟢 低 | +0.3 h | +¥2 | 上传后 sha256sum 校验；用 rsync 支持断点续传 |
| AutoDL A100 实例缺货 | 🟢 低 | ±0 h | ±¥0 | 换 RTX 4090（约 ¥3/h），batch 32→16，费用反而更低 |

---

## 节费 SOP（标准操作流程）

### 1. 训练脚本末尾加 shutdown（最重要）

```python
# train_baseline.py / run_experiments.sh 末尾必须加
import os, time
time.sleep(60)          # 给 wandb 同步留 1 分钟
os.system("shutdown -h now")
```

一次忘关机 = ¥56，相当于多跑 3 组对比实验。

### 2. AutoDL 设置余额告警

控制台 → 账户 → 告警设置，**余额低于 ¥50 发短信**。  
充值上限建议 ¥100/次，超出需手动补充，强制止损。

### 3. smoke test 强制前置

每次修改 `data.yaml` / 换数据集 / 换实例型号后，**必须先跑 1-epoch smoke test**，不允许直接 50 epoch。

### 4. 5 epoch 不收敛立刻杀

用 wandb 实时监控。loss 在第 5 epoch 仍高于 epoch 1，`Ctrl+C` 杀掉，排查配置后再重跑。

### 5. 批量串行，减少开关机次数

Week 5 写 `scripts/run_experiments.sh` 一次性跑完 6 组。每次开关机约 3–5 分钟也在计费。

```bash
#!/bin/bash
set -e
cd /root/autodl-tmp/yolov8_learn && source .venv/bin/activate && source /etc/network_turbo
python scripts/train_exp.py --exp exp1 --model yolov8s.pt
python scripts/train_exp.py --exp exp2 --model yolov8m.pt
# ... 其余实验
shutdown -h now
```

### 6. A100 缺货时切 4090

RTX 4090（约 ¥3/h），`batch` 从 32 改 16，训练时间略长但总费用反而更低。

---

## 充值策略建议

| 时机 | 充值金额 | 用途 |
|------|---------|------|
| Week 0 前 | ¥100 | 覆盖 Week 0–4（预期 ¥42） |
| Week 5 前 | ¥100 | 覆盖 Week 5 实验（预期 ¥95） |
| 备用金 | ¥50 | 容错 / 补跑 |
| **合计** | **¥250** | 覆盖悲观情景（¥170）并有余量 |

分批充值，好处是不会因为忘关机一口气亏空，账户余额清晰反映当周预算消耗。

---

> 预算基于 AutoDL A100 40GB ¥7/h 估算，实际价格以控制台为准。生成于 2026-05-12。
