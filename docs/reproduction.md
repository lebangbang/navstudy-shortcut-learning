# 从公开仓库复现

## 运行小规模配对实验

使用 Python 3.12，在仓库根目录安装 [README 中的 CPU 依赖](../README.md#在-cpu-上快速验证)。运行：

```bash
python -m tools.quick_demo --out runs/demo.json
```

默认 seed 17，两组共享一个新生成的专家日志、批次顺序、时间采样和动作噪声。两组均为低尺度条件流，各训练 300 次，每批 192 条。均匀增强对照替换半批标记。原始组及增强组使用配对的 128 个测试起点。输出 `S` 为反事实标记响应，`id`、`rotate`、`reverse` 为正常、旋转和反转标记下的成功率，按 0 至 1 表示。此路径为教学演示，其规模、日志及评估条件与正式实验有差异。

如需额外验证敏感度实现和事前筛选记录，可运行：

```bash
python -m unittest tests.test_stage12.FlowChecks.test_oracle tests.test_stage12.FlowChecks.test_autograd_and_midpoint tests.test_stage12.FlowChecks.test_screen -v
```

## 核对正式结果与重绘图表

```bash
python -m tools.check_results
python -m tools.plot_core_results
python -m navstudy.stage12_plots --root results/stage12 --out runs/stage12-figures
```

`check_results` 从留出折、逐种子事件、方向和长度对照、终点评估及 Jacobian 数据复算 README 中的关键数字。`plot_core_results` 仅依赖 Matplotlib（`python -m pip install matplotlib==3.10.3`），默认在 `runs/core-figures/` 保存以下两张图的 PNG 和 SVG，可用 `--out` 指定输出目录。Stage 12 绘图脚本读取现有汇总 CSV，会输出 5 组 PNG 和 SVG 图表。

| 公开版重绘图 | 数据筛选与统计口径 |
|---|---|
| Stage 10 预测误差（[PNG](../figures/stage10/holdout_errors.png) · [SVG](../figures/stage10/holdout_errors.svg)） | 读取 [folds.csv](../results/stage10/stats/folds.csv) 中 `subset=all` 的五个留出折。每个种子在相同的留出模型上比较曲率倒数与常数基线的平均绝对对数误差。共 70 个观测到消退事件的模型，底行对五个种子的误差取平均。 |
| Stage 11 配对达标步数（[PNG](../figures/stage11/paired_thresholds.png) · [SVG](../figures/stage11/paired_thresholds.svg)） | 读取 [events.csv](../results/stage11/stats/events.csv) 中标记噪声标准差为 0.025 的 Adam、交换位移加倍、半批标记替换三组。各组真实特征尺度为 0.15、无 L2、每步处理 192 条输入。横轴取观测峰值后首次测得 $S\leq0.1$ 的更新步数。五个配对种子在三组中均达到此标记响应阈值。双 OOD 成功率阈值及其他方法见[原始达标图](../figures/stage11/04_times.png)。 |

| 要核对的现象 | 入口 |
|---|---|
| 线性代理的慢模态及独立替换 | [理论与条件](spectral-math.md) · [谱数据](../results/spectral/linear/spectrum.csv) |
| Stage 10 曲率预测失败 | [逐模型预测与删失](../results/stage10/stats/prediction.csv) · [留出误差](../results/stage10/stats/folds.csv) · [Fisher 推导](stage10-math.md) |
| Stage 11 位移与增强 | [事件表](../results/stage11/stats/events.csv) · [步长对照](../results/stage11/norm/results.csv) · [完整分析](stage11-report.md) |
| Stage 12 跨策略结果与生成反馈 | [终点逐种子表](../results/stage12/stats/checks.csv) · [局部导数](../results/stage12/stats/local.csv) · [完整分析](stage12-report.md) |

## 重跑完整实验

冻结诊断、逐步训练复放及完整测试套件需要专家日志、抽样顺序、历史对照和模型检查点。它们保存在 D 盘主项目归档 `navigation-shortcuts-flow-stage12-final.zip` 中。手头有完整包时，解压后依照包根目录的 `docs/reproduction.md` 操作。第 12 阶段还有[逐条命令与数据字典](stage12-reproduction.md)。公开仓库内保留的 `tests/` 含归档级测试，运行全部测试前需要解压完整数据。

完整归档中的 39 页报告、实验设置和原始结果可用于核对。公开版数据与归档逐文件核对，快速演示另行输出到 `runs/`。
