# 复现条件流实验

在主包根目录配置 [Python 3.12 与项目依赖](reproduction.md)。不需要 GPU。正式实现使用单线程 CPU 工作进程，开发与正式实验都使用固定种子，结果写入一个新目录。以下为 Windows PowerShell 命令。

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -m navstudy.stage12_train --out runs/s12 --workers 5
python -m navstudy.stage12_eval --root runs/s12 --out runs/s12/eval --workers 5
python -m navstudy.stage12_diagnostics --root runs/s12 --out runs/s12/diag --workers 4
python -m navstudy.stage12_followup --root runs/s12 --out runs/s12/followup
python -m navstudy.stage12_summary --root runs/s12 --out runs/s12/stats
python -m navstudy.stage12_plots --root runs/s12 --out runs/figures12
python tools/check_stage12.py runs/s12
python -m unittest discover -s tests -p test_stage12.py -v
```

训练模块自动先检查两个开发种子，按 [本地事前方案](stage12-plan.md) 决定是否执行仅早、仅晚增强。原实验触发了两组。若在不同环境中复跑，先核对 `screen.csv` 和 `decision.json`。正式训练直接读取随包 `results/spectral/network/seeds` 下的原日志、批次、基线损失和六个旧权重，不会覆盖它们。高斯低尺度组严格核对历史逐步损失和六个权重，硬件和数学库改变可能导致逐位检查失败。可调低进程数。不要用优化模式 -O 运行。

最后的比较脚本默认按复跑目录中实际存在的文件逐一匹配，完整复跑应匹配 456 个数值文件。接受部分复跑时，分子会低于分母。比较忽略训练及导航墙钟时间，不检查容器时间戳、元数据和图片。单元测试读取随包结果。只重画图时执行 `python -m navstudy.stage12_plots --root results/stage12 --out runs/figures12`，输出路径须未创建。

## 数据和随机流

- `config.json` 记录训练设置、方案指纹与种子偏移。正式训练使用旧批次索引，初始权重为 975000+seed，替换标记为 976000+seed，流的源和时间分别为 1212000、1213000 加种子。开发组种子 101、109 使用新专家日志，开发数据和模型另存 dev，未合并为正式训练重复。
- 高斯策略使用原 4→48→48→4 条件高斯似然。流策略 7→48→48→2，输入按 (cx,m,z,τ) 排列。源与动作独立，回归逐坐标速度均方误差。原有界动作全部通过 atanh 安全区间断言。不同目标的末期损失不跨模型比较。
- normal 为 c=1，其他组 c=0.15。uniform、early、late 分别为均匀、仅早、仅晚增强。每次就地替换 96 条标记，使用原函数的二维独立均匀噪声 U([-1,1]²) 加 0.025 高斯扰动，专家动作不动。流的每个半批各抽 48 个前段和 48 个后段时刻，段内均匀。与高斯增强相同，均匀组只替换前 96 条。仅早与仅晚按时间定位样本。不同组共享基础样本、源、时间与替换值序列，具体被替换的行随组改变。
- `fits/种子/组名` 含 2600 个单步损失、63 组权重和训练计时。流另存每步两半段替换数量。每次处理 192 条训练输入，累计 499200 条。正式 40 次训练共 104000 次优化更新。训练计时排除探针和文件保存，包含取批与更新。并行负载影响耗时，不能由此推断跨架构的稳定速度排序。
- `eval/config.json` 记录全新导航起点、动作源及诊断源。每个环境步重新采样，三种标记共享对应步的源和标记噪声。正常、旋转、反转分别为 x、逆时针旋转 90° 的 x、−x，再加标记噪声。与原动力学代数等价，直接更新相对位移 x←x−0.2a，首次成功后冻结。历史起点仅用于 650、2600 步复查，不等于重放原中心动作。
- `eval/input*.npz` 保存六检查点评估输入。各组 raw.npz 中 arrivals 的轴为六检查点、三标记、320 场景，0 表示 15 步未成功。latent 的轴为六检查点、32 个正负配对源、两个端点、256 位移、2 坐标。63 点小探针可用 sources(seed,128,8,False) 重建。模型检查点外不插值断言首次穿越。
- `diag/input*.npz` 保存独立诊断输入。propagation.npz 以检查点作键后缀，保留 Jparts、direct、fd 及含起点的 9 个路径时刻。前 256 行为 m=x，后 256 行为 m=−x。field 指标在专家插值上比较，使用配对有噪标记。path 指标在无标记噪声的实际生成路径上比较。二者不能互换。

## 阅读统计表

[汇总目录](../results/stage12/stats/) 以基础名给出逐种子表。后缀 _summary 为均值、样本标准差和实际可用样本数，_paired 为种子内左减右，_contrasts 为配对差汇总。表中比率以 0 至 1 记录。空的 first、sustained 不填入 2600。稳定穿越要求余下至少三个记录点且全部达标。事件基于小探针，六处大探针独立复核，不能混算。

| 表 | 查什么 |
|---|---|
| trace、events | 63 点 S、首次及持续达标、删失 |
| checks | 大探针、采样导航、单次生成的网络调用次数和 320×3 场景的 15 步耗时 |
| robust、solver | 历史场景与求解步数检查，n=0 表示高斯。64 步仅是数值参照 |
| local、times | 完整与直接导数、八段贡献、理论场与路径误差 |
| finite | 正确到反转的四种扰动幅度，潜在空间绝对及相对误差、动作一阶误差 |
| channels | 事后追加的物理位移和标记两通道，在完全相同路径上求偏导 |
| runs | 参数量、处理输入量、单次训练计时、末 100 步平均损失及历史匹配状态 |

coupled_gap 为同源动作距离的样本均值，mean_gap 为先按源平均动作后再取距离。sd_id、sd_rev、sd_gap 和 sd_err 是潜在采样标准差的描述量，配对源不独立。S 不等于分布距离。之前高斯实验主要使用中心动作，本阶段的主导航指标来自采样，不能直接拼接两种口径。
