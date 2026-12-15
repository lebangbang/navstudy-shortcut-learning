# 分布偏移下生成式决策模型的捷径学习与抑制机制研究

雷振洋 · 华东师范大学数学科学学院 · 本科研究项目（AI 协作）

**[5 页科研作品集（第 14 版）](docs/portfolio-v14.pdf)** · [39 页综合报告](docs/report.pdf) · [复现指南](docs/reproduction.md) · [研究分工](docs/contributions.md)

真实目标始终可见，专家也始终根据真实位移行动。训练时，另一条输入却几乎总与目标位移同向。我们利用二维导航的可控设定，在固定任务和动力学的条件下旋转或反转辅助标记，分别测量**固定状态下的标记响应**和**闭环导航成功率**。这让我们能够追问捷径为何形成、为何消退缓慢，以及哪一种干预能缩短依赖时间。

## 三条核心结果

| 研究问题 | 结果与适用条件 | 对照证据 |
|---|---|---|
| **Stage 10 · 局部曲率能预测消退时间吗？** | 固定 MLP 的交换方向曲率近似随标记噪声方差下降。用第 100 步曲率的倒数预测消退时间时，五个按训练种子留出的检验中，常数基线均更准。平均绝对对数误差为 **0.904 对 0.510**，比较只覆盖观测到消退的 70 个模型。 | [逐种子预测误差图](figures/stage10/holdout_errors.png) · [逐种子误差](results/stage10/stats/folds.csv) · [数学分析](docs/stage10-math.md) |
| **Stage 11 · 改变 Adam 位移或训练数据，能否加速消退？** | 在低尺度、无正则设定下，标记响应峰后首次降至阈值的平均步数为 **1,710 → 1,130（交换位移加倍）或 185（半批标记替换）**。只改变首层更新方向或长度均有影响。在完全共线的无增强对照中，调整交换位移仍未恢复反转导航。 | [配对达标步数图](figures/stage11/paired_thresholds.png) · [逐种子事件](results/stage11/stats/events.csv) · [方向与长度对照](results/stage11/norm/results.csv) · [等输入量对照](results/history/formal/stages/stage5/thresholds_summary.csv) |
| **Stage 12 · 换成条件流，增强仍有作用吗？** | 同为低尺度、无正则、训练 2,600 步，高斯策略反转成功率为 100%，条件流为 0%。加上半批标记替换，条件流恢复至 **100%**，标记响应从 **0.5678 降至 0.0168**。在低尺度无增强组，完整终点 Jacobian 与只累计直接项的范数比约为 0.416。 | [训练曲线](figures/stage12/01_transfer.png) · [终点统计](results/stage12/stats/checks_summary.csv) · [生成反馈](figures/stage12/03_feedback.png) · [数学分析](docs/stage12-math.md) |

![六组条件下的条件高斯与条件流训练曲线，左侧为标记响应，右侧为反转成功率](figures/stage12/01_transfer.png)

六条曲线对应两种策略各三组，即正常尺度无增强、低尺度无增强、低尺度均匀半批替换。反转成功率来自六次闭环评估。主要训练种子为 17、31、47、61、89。标记响应阈值为峰后首次 $S\leq0.1$，导航阈值为旋转与反转首次同时达到 95%。

## 在 CPU 上快速验证

使用 Python 3.12，在仓库根目录运行。建议新建虚拟环境。

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m tools.quick_demo
python -m tools.check_results
python -m tools.plot_core_results
```

`quick_demo` 从新生成的专家日志训练两个小规模条件流，输出标记响应和三种导航成功率。`check_results` 根据随仓 CSV 逐种子复算正式结果。`plot_core_results` 用公开 CSV 重绘 Stage 10 和 Stage 11 的两张图，PNG 和 SVG 保存在 `runs/core-figures/`。两张图仅需 Matplotlib。完整多种子实验的依赖见[复现指南](docs/reproduction.md)。

## 研究分工与边界

雷振洋负责研究问题的提出与取舍、关键实验对照思路和结论审查。项目记录了等输入量对照、改变生成策略形式以及独立归档闭环角度预测等研究判断。Codex 协助数学推导、代码框架、实验运行、数据分析及文档整理。具体分工见[贡献说明](docs/contributions.md)。

项目的实证范围是目标始终可见的单任务二维导航。线性梯度流结论有明确的模型和初始化假设。这里的条件流结果仍需在视觉输入、多任务和跨本体模型中检验。
