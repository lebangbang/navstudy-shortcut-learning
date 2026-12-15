# 近共线特征下捷径的形成、持续与消退

四个命题均讨论固定数据分布上的二次风险。记 $t$ 为连续优化时间，导航步数与神经网络的 Adam 更新次数另计。证明可以只依赖二阶矩，不要求输入正态。线性响应对应潜在动作均值的一维分量。训练神经网络时状态相关方差、tanh 和有限日志都会改变问题。

## 一、可辨识性与建模假设

固定 $c>0,k>0$。$x,\xi$ 独立、中心化且方差为一，训练标记 $m=x+\sigma\xi$，目标 $y=kx$。若叠加条件均值为零的独立标签噪声，总体平方风险只多一个常数。所有无正则命题采用参数 $w=(w_x,w_m)$、零初值和欧氏梯度流，真通道在输入端乘 $c$。定义

$$L(w)=\tfrac12\mathbb E(cw_xx+w_mm-y)^2
=\tfrac12(cw_x+w_m-k)^2+\tfrac12\sigma^2 w_m^2.$$

令 $a=(c,1)^\top$，$e_1,e_2$ 是标准基。Hessian 与更新方程为

$$H=aa^\top+\sigma^2 e_2e_2^\top,\quad b=ka,\quad \dot w=b-Hw,\quad w(0)=0.$$

当 $\sigma=0$ 时，所有 $cw_x+w_m=k$ 都最优，零初值梯度流始终留在 $\operatorname{span}(a)$。当 $\sigma>0$ 时，$\det H=c^2\sigma^2>0$，唯一最优解为 $w_*=(k/c,0)^\top$。沿归一化的 $(1,-c)$ 方向，第一项完全不变，二次型为 $c^2\sigma^2/(1+c^2)$。这解释了训练能够很快拟合总响应，却很慢地重新分配两条通道。

为防止混淆，本文令 $S=w_m/k$。以下假设下 $S\ge0$。它刻画固定真实输入、把标记从 $x$ 换为 $-x$ 时，潜在预测半差相对 $kx$ 的倍数。它没有概率含义。

## 二、命题一 · 暂时性捷径及唯一峰值

若 $\sigma>0$，记 $D=1+c^2+\sigma^2$，特征值为

$$\lambda_\pm=\tfrac12(D\pm\sqrt{D^2-4c^2\sigma^2}),\qquad 0<\lambda_-<\lambda_+.$$

由于非对角元为正，两特征值不同。设 $\Delta=\lambda_+-\lambda_-$，则

$$S(t,\sigma)=\frac{e^{-\lambda_-t}-e^{-\lambda_+t}}{\Delta},
\qquad t_*=\frac{\log(\lambda_+/\lambda_-)}{\Delta}.$$

$S$ 在 $(0,t_*)$ 严格递增，在 $(t_*,\infty)$ 严格递减且趋于零。最大值是 $e^{-\lambda_-t_*}/\lambda_+$。在 $\sigma=0$ 的边界情形，$S$ 单调上升至 $1/(1+c^2)$，上确界不会在有限时间取得。

**证明。** 对两种噪声情形，$Hw_*=b$ 都成立。因此 $w(t)=(I-e^{-Ht})w_*$，即使 $H$ 奇异也无需求逆。谱投影给出

$$e^{-Ht}=e^{-\lambda_+t}\frac{H-\lambda_-I}{\Delta}
+e^{-\lambda_-t}\frac{\lambda_+I-H}{\Delta}.$$

取第 2 行第 1 列并乘 $-1/c$ 即得表达式。导数符号由 $\lambda_+e^{-\Delta t}-\lambda_-$ 决定，它从正值严格减至负值，仅有一个零点。将零点条件代回得峰值。$\sigma=0$ 时直接取 $\lambda_-=0,\lambda_+=1+c^2$。非零初始化会增加一个 $e^{-Ht}w(0)$ 项，严格单峰结论不自动保留。

**离散对照。** 固定步长 $\eta$ 的全梯度下降由 $e^{-Ht}$ 换成 $(I-\eta H)^n$ 得到：

$$S_n=\frac{(1-\eta\lambda_-)^n-(1-\eta\lambda_+)^n}{\Delta}.$$

在 $0<\eta<1/\lambda_+$ 时，差分符号由 $\lambda_+(1-\eta\lambda_+)^n-\lambda_-(1-\eta\lambda_-)^n$ 决定，至多发生一次从正到负的变化，离散峰可有相邻两点并列。数值程序用 $\eta=0.1$，采用三维齐次坐标对一步仿射更新做矩阵快速幂，避免对每个大步数逐次循环。

## 三、命题二 · 正噪声逐点消退与非一致收敛

固定 $c>0$ 和 $\sigma_0>0$。在参数集 $0<\sigma\le\sigma_0$ 上，$S(t,\sigma)$ 随 $t\to\infty$ 逐点趋零，但不一致趋零。具体地，

$$\lim_{\sigma\downarrow0}\lim_{t\to\infty}S(t,\sigma)=0,\qquad
\lim_{t\to\infty}\lim_{\sigma\downarrow0}S(t,\sigma)=\frac1{1+c^2}.$$

**证明。** 第一式由命题一得到。固定任意有限 $t$，特征值表达式关于 $\sigma$ 在零点连续，于是 $S(t,\sigma)$ 在 $\sigma\downarrow0$ 时趋于 $(1-e^{-(1+c^2)t})/(1+c^2)$。这也给出第二式。更直接地，对每个 $t$，

$$\sup_{0<\sigma\le\sigma_0} S(t,\sigma)\ge\frac{1-e^{-(1+c^2)t}}{1+c^2}.$$

右端随时间趋向正数，故不存在对全部正噪声统一有效的消退时刻。若限制 $\sigma\ge\sigma_{\min}>0$，由 $H(\sigma)\succeq H(\sigma_{\min})\succ0$ 立即恢复统一指数界。问题来自允许训练分布无限接近共线。

**对角路径。** 令 $\sigma(t)=1/t$，这表示在各个时间点分别考察不同的固定分布，单次训练中噪声恒定。由下一节的渐近式可知 $\lambda_-(1/t)t\to0$，因此这条全由正噪声组成的路径仍有 $S(t,1/t)\to1/(1+c^2)$。有限曲线是对证明的数值示例。

## 四、命题三 · 消退时间的精确首项

取固定相对阈值 $0<\delta<1/(1+c^2)$。对充分小的 $\sigma>0$，定义 $T_\delta$ 为峰后第一次到达 $S\le\delta$ 的时刻。则

$$\boxed{\lim_{\sigma\downarrow0}\sigma^2 T_\delta=
\frac{1+c^2}{c^2}\log\frac1{(1+c^2)\delta}.}$$

**证明。** $\lambda_+\to1+c^2$，利用行列式得 $\lambda_-=c^2\sigma^2/\lambda_+\sim c^2\sigma^2/(1+c^2)$。由命题一，$t_*\to\infty$，同时 $\lambda_-t_*\to0$，故峰值趋于 $1/(1+c^2)>\delta$。充分小的噪声下只有一个下降穿越，且 $T_\delta\ge t_*\to\infty$。利用穿越时的等式

$$e^{-\lambda_-T_\delta}=\Delta\delta+e^{-\lambda_+T_\delta}\to(1+c^2)\delta,$$

对正极限取对数，再乘 $\sigma^2/\lambda_-$ 得结论。由此 $T_\delta(\sigma/2)/T_\delta(\sigma)\to4$。若用未归一化阈值 $\varepsilon$，需将 $\delta$ 换为 $\varepsilon/k$。结论固定 $c$，没有对趋于零的 $c$ 宣称统一余项。

离散情形中，以 $\eta n$ 为时间，利用 $-\log(1-\eta\lambda_-)/\eta\sim\lambda_-$，且相邻探针时间差为 $\eta$，乘 $\sigma^2$ 后差趋零，可得同一首项。程序将过峰后的首次穿越定位到整数更新。峰值未高于阈值时标为 below，零噪声无增强为 no_decay。

## 五、命题四 · 独立替换恢复关于噪声的一致指数界

令 $B$ 为独立 Bernoulli 变量，$\mathbb P(B=1)=p$，$m'=(1-B)m+B\zeta$。$\zeta$ 独立、中心化且方差 $v>0$。给定 $0\le\sigma\le\sigma_0$，固定 $c>0$、$p\in(0,1]$。置 $d=(1-p)(1+\sigma^2)+pv$。则

$$H_p=\begin{pmatrix}c^2&c(1-p)\\c(1-p)&d\end{pmatrix},\quad
b_p=k(c,1-p)^\top,\quad H_pw_*=b_p.$$

$$\det H_p=c^2[(1-p)\sigma^2+p(1-p)+pv].$$

**证明。** 利用 $B(1-B)=0$、独立性和二阶矩直接展开可得上式。最大特征值不超过迹，故

$$\lambda_{\min}(H_p)\ge
\gamma=\frac{c^2p(1-p+v)}{c^2+(1-p)(1+\sigma_0^2)+pv}>0.$$

谱定理给出

$$\|w(t)-w_*\|_2\le e^{-\gamma t}\|w(0)-w_*\|_2,\qquad
\sup_{0\le\sigma\le\sigma_0}|S(t,\sigma)|\le c^{-1}e^{-\gamma t}$$

其中第二式用零初始化。因而 $t\ge\gamma^{-1}\log(1/(c\delta))$ 是统一消退的保守充分时间，若右端为负则取零。对于 $p<1$，命题一的响应公式分子乘 $1-p$ 并改用 $H_p$ 的谱。$p=1$ 时标记通道没有驱动力，零初值下恒为零。固定增强率可以恢复一致性，不能由此推得任意增强比例下训练速度都单调改善。若 $c$ 或 $p$ 也趋零，需重新分析。替换方差由项目的独立均匀标记加 0.025 倍标准高斯确定，$v=1/3+0.025^2$。

## 六、与 L2 及生成策略的关系

添加普通 $\lambda\|w\|^2/2$ 后，梯度流收敛到 $(H_p+\lambda I)^{-1}b_p$。用二阶矩阵求逆可得

$$S_\infty=\frac{(1-p)\lambda}{(c^2+\lambda)(d+\lambda)-c^2(1-p)^2}.$$

$\lambda>0,p<1$ 时极限为正。正则化使两个特征值同时增加，却改变了收敛目标。训练时间增加可以缩小优化误差，无法消除这种总体目标带来的残余。实际网络惩罚涵盖所有权重与偏置，数值相同的 $\lambda$ 在两个问题中没有等强度含义。

对四维条件高斯策略，在 512 个固定新位移上取 $d_i=[\mu(x_i,x_i)-\mu(x_i,-x_i)]/2$，网络内部对真通道乘 $c$。记录

$$S_{\rm NN}=\frac{\sqrt{\sum_i\|d_i\|^2}}{k\sqrt{\sum_i\|x_i\|^2}},\quad
P_{\rm NN}=\frac{\sum_i x_i^\top d_i}{k\sum_i\|x_i\|^2}.$$

在线性各向同性潜在均值下二者恰为 $|w_m|/k$ 和 $w_m/k$。在真实网络中它们只测固定状态下标记翻转导致的均值变化。另报 tanh 中心动作差与对称 KL，以检查方差通道及饱和影响。零噪声不可辨识反例也说明翻转探针是在支撑外查询。模型使用随机初值、有限相关轨迹、可学习方差、随机批次与 Adam。网络的实测时间没有换算为梯度流时间，神经网络结论限定于指定检查点、训练预算和测试分布。
