# 用 LieSpline-DP 改进 UR5e π0.5 一致性蒸馏的四种方案

这份设计回答两个问题。第一，少步生成的抖动发生在动作块内部，还是相邻动作块的交接处？第二，能否复用已有的 π0.5 teacher，让两步 student 生成更平稳的动作，同时保留转向、抓取时机和末端精度？

**更新（2026-12-15）**　方案一已在独立分支实现并完成本地合成验证。见[三组部署和配对方法](ur5e_vap_reproduction.md#方案一部署与多次实验)与[实测记录](../progress.md)。方案三已完成[训练、重载和独立部署入口](ur5e_vap_reproduction.md#方案三训练重载与独立部署)及本地小模型验证，真实权重效果待评估。方案二和四仍处于设计阶段。

**设计时状态（2026-12-13）**　基于 openpi `95b3464` 与 [LieSpline-DP `e27997c`](https://github.com/Ironkid-lzy/LieSpline-DP/tree/e27997c4a9dc6bfbfa57917ea750a262715da83c) 的源码设计。四种迁移方案均待实现和评估。现有 teacher 已完成 SFT 和重载。纯 CM 的本地测试、真实训练状态与命令分别见 [进度记录](../progress.md) 和 [UR5e VAP 复现指南](ur5e_vap_reproduction.md)。历史 VAP 数据来自另一模型与任务，π0.5 的退化幅度要用本项目配对实验测定。

建议先固定 Euler 8 步、直接 Euler 2 步和纯 CM 2 步基线，再开独立实验分支。先用方案一量化样条拟合的收益与失真。若有收益，用方案二检验能否让网络直接学出容易拟合的轨迹。方案三研究端点参数化，方案四保留为重新微调 teacher 的备选。文末有[优势与代价汇总](#四种方案的优势与代价)。

## 先核对生成过程

### 三种索引，两个动作空间

| 量 | 在本项目中的含义 | 实现时的检查 |
|---|---|---|
| 生成时间 $t,s$ | 同一观测条件下，整块动作的噪声水平 | $t=1$ 是纯噪声，$t=0$ 是干净端点。训练取 32 格中的相邻两点 |
| 动作帧 $i$ | 观测后第 $i$ 个控制目标 | openpi 每块 10 帧，记录频率 15 Hz。首个目标与预动作观测共用数据行 |
| 控制点 $k$ | 决定连续曲线形状的参数 | 控制位姿一般不落在采样曲线上。步距 2 表示相邻样条段边界相隔两个动作周期 |
| $A$、$x_t$ | 干净、带噪的 openpi 归一化动作块 | 形状 `[B,10,32]`。前 6 维为位姿，第 7 维为绝对夹爪开度，其余是填充通道 |
| $C$、$Q$ | 样条局部坐标、绝对控制位姿 | 形状分别为 `[B,K,6]` 和 `[B,K,4,4]`。$K$ 由窗口、步距和边界条件决定 |

[π0.5 的 FM 训练与采样](../src/openpi/models/pi0.py)一次预测整个动作块的生成速度。令 $o$ 为固定观测，$\epsilon$ 为标准高斯噪声。训练路径和逐样本回归目标为

$$
x_t=(1-t)A+t\epsilon,\qquad u_t=\epsilon-A.
$$

冻结 teacher 估计条件速度场 $v_T(x_t,t,o)$。沿噪声时间递减方向积分。这个速度的自变量是生成时间，机器人 TCP 的线速度和角速度要沿物理时间另算。

LieSpline-DP 的 UR5e 默认配置用 DDIM 在局部控制位姿和夹爪变量上去噪，网络每次预测噪声 $\epsilon$。最终将控制位姿解码为稠密动作。三次样条、共享边界和时间对齐也可以配合 Flow Matching 使用。方案四就采用这种组合。实现依据见 [噪声配置](https://github.com/Ironkid-lzy/LieSpline-DP/blob/e27997c/liespline_dp/config/common/workspace.yaml)、[UR5e 时间与动作配置](https://github.com/Ironkid-lzy/LieSpline-DP/blob/e27997c/liespline_dp/config/task/real_robot/_bspline_se3.yaml) 和 [策略训练与推理](https://github.com/Ironkid-lzy/LieSpline-DP/blob/e27997c/liespline_dp/policy/bspline_se3/bspline_se3_policy.py)。

### 现有纯 CM 怎样得到相邻状态

```mermaid
flowchart TD
    A["真实动作块 A 加噪"] --> X["带噪动作 x_t"]
    X --> T["冻结 FM teacher 局部积分"]
    T --> Y["同一观测下的相邻状态 x_s"]
    X --> S["在线 student 预测干净动作"]
    Y --> B{"s 为零？"}
    B -->|是| E["直接使用 x_s"]
    B -->|否| M["EMA student 预测干净动作"]
    E --> L["停止目标梯度，计算一致性损失"]
    M --> L
    S --> L
```

[`ur5e_cm.py`](../src/openpi/training/ur5e_cm.py) 的 `teacher_step` 在普通区间做 Heun，在末段 $s=0$ 做 Euler。令 $\Delta=s-t=-1/32$，则

$$
\begin{aligned}
v_t &= v_T(x_t,t,o),\qquad y=x_t+\Delta v_t,\\
x_s &=
\begin{cases}
y, & s=0,\\
x_t+\frac{\Delta}{2}\big(v_t+v_T(y,s,o)\big), & s>0.
\end{cases}
\end{aligned}
$$

在线端点为 $F_\theta(x,t)=x-t v_\theta(x,t,o)$。目标为停止梯度的 $F_{\bar\theta}(x_s,s)$，其中 $\bar\theta$ 是 student 的 EMA。`consistency_loss` 对两端点计算逐元素 pseudo-Huber，按 $1/(t-s)$ 加权。末段有 $F(x,0)=x$。冻结 teacher 只提供相邻状态，EMA 随优化器更新。

部署用两次端点预测。第一次从 $z$ 得到 $\hat A_1=F_\theta(z,1)$，再用独立噪声 $z'$ 构造 $x_{0.5}=0.5\hat A_1+0.5z'$，输出 $F_\theta(x_{0.5},0.5)$。第二次输入来自重加噪，训练配对则来自 teacher 局部积分。两者用途不同。

### 为什么不能直接把带噪动作拟合成控制点

设 $P_o$ 将干净动作拟合成控制点。非线性拟合、固定边界和降维都会影响噪声分布。一般有

$$
P_o\big((1-t)A+t\epsilon_A\big)
\ne (1-t)P_o(A)+t\epsilon_C.
$$

即便沿原轨迹计算 $J_{P_o}(x_t)v_T(x_t,t,o)$，结果也可能依赖拟合时丢失的信息。不能据此把它当成仅以控制点为输入的标准高斯 FM 速度场。方案一至三都在原动作空间配对。方案四单独学习控制点空间的速度场。

## 四种方案共用的几何接口

以下 $P_o$、$D_o$ 和 $\Pi_o$ 是拟议的接口。后续代码应让离线评估、训练和部署共用相同的坐标与时间约定。

1. **还原物理动作。** 用 teacher checkpoint 的统计量反归一化动作和观测状态，取同一个预动作实测 TCP 作为锚点 $T_o=(R_o,p_o)$。训练批中的 `observation.state` 已经变换过。按 [UR5e 输入输出转换](../src/openpi/policies/ur5e_single_camera_policy.py) 还原 $p_i=p_o+\Delta p_i$、$R_i=\operatorname{Exp}(\phi_i)R_o$。所有帧共用一个锚点。若直接读取 `Policy.infer` 的输出，已得到物理动作，只需另外保留原始观测锚点。
2. **拟合 $P_o$。** 输入绝对目标序列 $T_{1:H}$，拟合绝对控制位姿 $Q_k$，再计算 $\xi_k=\operatorname{Log}(T_o^{-1}Q_k)=(\rho_k,\phi_k)$。这里 $\rho_k$ 与旋转耦合，直接复制 openpi 的 xyz 位移会引入误差。拟合目标来自命令，锚点来自实测状态。
3. **解码 $D_o$。** 用 $Q_k=T_o\operatorname{Exp}(\xi_k)$ 恢复绝对控制位姿，依次右乘相邻控制位姿增量。按原动作时间戳采样后，使用 $p_i-p_o$ 和 $\operatorname{Log}(R_iR_o^{-1})$ 转回原表示，按原统计量归一化。对于直接输出物理动作的后处理，可在绝对位姿采样后结束。
4. **组合 $\Pi_o=D_o\circ P_o$。** 在原动作空间返回拟合重建结果。首轮仅替换位姿通道，夹爪及填充通道由原端点传递。几何损失只使用物理位姿。确定拟合初值、迭代次数、权重、相位和边界，并记录失败样本。$\Pi_o$ 是重建映射，无需假设重复拟合严格幂等。

累计李群样条在相位 $u$ 的计算为

$$
T(u)=Q_0\prod_{k=1}^{K-1}
\operatorname{Exp}\!\left(
\Lambda_k(u)\operatorname{Log}(Q_{k-1}^{-1}Q_k)
\right).
$$

$\Lambda_k$ 是累计基函数。乘法顺序影响结果。参考 [`bspline_se3_util.py`](https://github.com/Ironkid-lzy/LieSpline-DP/blob/e27997c/liespline_dp/common/bspline_se3_util.py) 的 `fit_cumulative_lie_lsq_se3_spline`、`eval_se3_cumulative_bspline`、`get_execution_phase` 和 [`se3_util.py`](https://github.com/Ironkid-lzy/LieSpline-DP/blob/e27997c/liespline_dp/common/se3_util.py)。训练侧应按 [`Normalize` 与 `Unnormalize`](../src/openpi/transforms.py) 的实际分支实现 JAX 版本。先在物理单位做几何运算，最后才回到模型空间。

### 10 帧动作怎样对应控制点

**首轮建议先做独立窗口实验。** 取 $H=10$、次数 $p=3$、步距 $r=2$，锚点相位为 3，第 $i$ 个目标的相位为 $u_i=3+i/2$，$i=1,\ldots,10$。上游拟合器以 `start_pose=T_obs` 和 10 个目标为输入，返回的 `fit.phase` 为 3.5 到 8.0，包含 10 个采样点。直接复用该相位可避免首帧错位。

| 输入或输出 | 上游独立拟合此窗口时的含义 |
|---|---|
| `Q[0:3]` | 固定为实测锚点 |
| `Q[3:5]` | 两个由最小二乘优化的控制位姿 |
| `Q[5:8]` | 重复最后一个目标位姿。拟合预测时取预测末帧 |
| 方案三、四可学习的紧凑表示 | 预测两个内部位姿和一个末位姿，共 `[B,3,6]`。解码时补齐前三个锚点并复制末位姿 |

上表的尺寸和相位已用上游函数在一条带旋转的合成轨迹上核对。固定两端会影响起停速度，尤其容易在短块上产生反复减速。先对示范和 teacher 输出做重建，检查转向、首尾速度和接缝，再决定是否采用这套边界。可比较更密的节点或放松尾端约束，变更时重新匹配拟合与解码。

LieSpline-DP 原生 UR5e 路径先拟合整条子示范，再切控制点窗口。默认 3 个前缀加 8 个未来控制位姿，每次输出 8 个动作，执行 6 个动作后提前 2 帧发起下一次推理。该配置与上述 10 帧独立拟合属于两套实验条件。[真实数据转换](https://github.com/Ironkid-lzy/LieSpline-DP/blob/e27997c/liespline_dp/scripts/real_robot_bspline_se3_dataset_conversion.py) · [仿真回放约定](https://github.com/Ironkid-lzy/LieSpline-DP/blob/e27997c/liespline_dp/sim/ur5e_motion_replay/README.md)

## 方案一　两步 CM 后做样条拟合

**要回答的问题**　给定同一条已经生成的轨迹，单靠几何拟合能减少多少抖动，代价是多少位姿失真和额外时延？

```mermaid
flowchart TD
    A["π0.5 单相机 SFT teacher"] --> B["纯 CM 蒸馏"]
    B --> C["两次端点预测和中间重加噪"]
    C --> D["恢复 10 帧绝对目标和夹爪"]
    D --> E["仅对 TCP 目标拟合 SE(3) 样条"]
    E --> F["按原 10 个相位采样"]
    D --> G["保留逐帧夹爪"]
    F --> H["合并并与原始预测配对评估"]
    G --> H
```

**实现顺序**

1. 用 [`create_policy`](../src/openpi/policies/ur5e_vap_policy.py) 载入原模型。首次在离线评估中保存观测锚点、物理动作、预测对应的 episode 和起始帧，每条预测只生成一次。
2. 在 [策略输出变换](../src/openpi/policies/policy_config.py) 完成后，对保存的 `[10,7]` 物理动作逐块拟合。组装 `[10,4,4]` 绝对变换矩阵，传入下面的参考函数。将 `smoothed` 恢复为基座系 xyz、旋转向量，再拼回原夹爪。
3. 对 Euler 2 步和 CM 2 步使用完全相同的拟合设置。保留原始与处理后两份动作，单独报告拟合耗时、失败率和拟合前后差异。若要部署，测量包含数据搬运和非线性求解的端到端延迟。

```python
# LieSpline-DP 离线参考实现。poses 和 anchor 分别为绝对目标序列与实测锚点。
from liespline_dp.common.bspline_se3_util import eval_se3_cumulative_bspline
from liespline_dp.common.bspline_se3_util import fit_cumulative_lie_lsq_se3_spline

fit = fit_cumulative_lie_lsq_se3_spline(
    poses=poses, start_pose=anchor, degree=3, control_point_stride=2
)
smoothed = eval_se3_cumulative_bspline(fit.control_poses, fit.phase, degree=3)
```

**损失与验收**　这里有拟合器最小化的几何残差，平滑后的结果不回传给 CM 网络。LieSpline-DP 原训练还会用拟合标签监督控制点去噪。检查输出帧数、夹爪逐帧一致性、旋转合法性、静止保持、目标末帧和转向幅度。若拟合真实示范就明显切弯或损失抓取时机，先修正相位、节点与边界，再训练依赖该拟合器的模型。

## 方案二　在 CM 训练中加入样条拟合残差

**要回答的问题**　用训练正则能否让模型直接生成容易被样条表示的轨迹，并减少推理后处理带来的偏移？

```mermaid
flowchart TD
    X["原动作空间 x_t"] --> T["冻结 teacher 得到 x_s"]
    T --> M["EMA 端点或末段 x_s"]
    X --> S["在线 student 端点"]
    S --> L["原始 CM 损失"]
    M --> L
    S --> P["反归一化、拟合、采样"]
    P --> R["位姿重建残差"]
    S --> R
    R --> W["乘以正则权重"]
    W --> J["联合优化在线参数"]
    L --> J
```

令 $\hat A=F_\theta(x_t,t)$。把 $\hat A$ 与 $\Pi_o(\hat A)$ 还原为物理位姿，分别记为 $(p_i,R_i)$ 和 $(\tilde p_i,\tilde R_i)$。可用以下无量纲损失作为起点，$\sigma_p$ 和 $\sigma_R$ 分别为以米、弧度表示的正尺度。

$$
\begin{aligned}
\mathcal L_{\mathrm{spline}} &=
\frac{1}{H}\sum_{i=1}^H
\left(
\frac{\|p_i-\tilde p_i\|_2^2}{\sigma_p^2}
+\frac{\|\operatorname{Log}(R_i^\top\tilde R_i)\|_2^2}{\sigma_R^2}
\right),\\
\mathcal L &=\mathcal L_{\mathrm{CM}}+\lambda\,\mathcal L_{\mathrm{spline}}.
\end{aligned}
$$

**实现顺序**

1. 从 `ur5e_cm.make_loss_and_grad` 取出在线 `_endpoint` 和原目标，保留原 `consistency_loss` 及 teacher、EMA、末段 Euler 逻辑。将 checkpoint 统计量和观测锚点提供给几何分支。只对在线端点的前六维施加正则。
2. 首轮可对重建目标 `stop_gradient`，让梯度从直接预测一侧进入在线模型。这是近似梯度。若使用可微 JAX 求解器且允许梯度穿过拟合，则是另一项消融。上游拟合依赖 NumPy、SciPy 和 Torch，不能在 JIT 内直接传入 tracer。可先用固定基矩阵做切空间线性拟合与累计李群解码，再对照上游非线性拟合误差。两种拟合器分开记录。
3. 在 [训练入口](../scripts/train_ur5e_cm.py) 的实验配方中记录 $\lambda$、两种尺度、边界、步距、梯度策略与拟合器。原 CM 的 $1/(t-s)$ 权重只用于原损失。先测两项的量级与梯度范数，再在训练集内部选权重。
4. 分别评估直接输出和再加方案一后处理的结果。前者测网络本身是否改善，后者测推理再拟合造成的位姿偏移是否更小。

**验收**　$\lambda=0$ 时跳过几何分支，同随机输入的损失、梯度和采样应与纯 CM 一致。正权重时用可拟合曲线与带交替扰动的曲线检查残差方向、梯度有限性及 teacher 冻结。拟合残差小也可能来自运动幅度缩小，须同时看相对示范的误差、路径长度和转向。

## 方案三　保留动作空间配对，让 student 预测样条端点

**要回答的问题**　能否复用原 FM teacher，通过控制点输出头和可微解码器，使两次端点预测都具有显式的样条结构？

```mermaid
flowchart TD
    X["带噪离散动作 x_t"] --> T["原 FM teacher 局部积分"]
    T --> Y["相邻带噪离散动作 x_s"]
    X --> G["在线 student 预测局部控制位姿"]
    G --> D["解码并恢复归一化动作"]
    Y --> B{"s 为零？"}
    B -->|否| M["EMA student 预测局部控制位姿"]
    M --> E["用相同锚点和相位解码"]
    B -->|是| P["拟合并重建末段 x_s"]
    P --> Z["停止目标梯度"]
    E --> Z
    D --> L["在原动作空间计算一致性损失"]
    Z --> L
```

### 配对发生在哪里

两次 student 前向的输入分别是 $x_t$ 和 teacher 从它积分得到的 $x_s$。两者在数值积分精度内沿同一条条件 ODE 轨迹，锚点和观测缓存相同。student 预测的是这条轨迹对应的干净控制位姿。两个控制点输出都是端点估计，不承担 $t\to s$ 的积分任务。训练无需构造 $c_t,c_s$，也无需证明两个空间的速度场重合。

设原 ODE 从 $x_t$ 积分到零时刻得到 $x_0$。若控制点有限，$x_0$ 可能落在解码器可表达的集合之外。为此本方案拟学习同一条生成轨迹对应的**样条重建端点**，理想关系为

$$
F_{\mathrm{LS}}(x_t,t,o)
=F_{\mathrm{LS}}(x_s,s,o)
=\Pi_o(x_0).
$$

这是理想目标。训练中的 $x_s$ 是一步局部估计，$s>0$ 时通过 EMA 传递端点目标。这里的 $x_0$ 指 teacher 轨迹的终点，不能直接用构造 $x_t$ 的示范 $A$ 替代。

### 零时间边界与训练目标

原 CM 使用 $F(x,0)=x$。方案三采用 $F_{\mathrm{LS}}(x,0,o)=\Pi_o(x)$，因此属于改动边界条件的蒸馏变体。仅在 $t=0$ 把预测与输入做恒等混合，无法消除有限控制点对任意原始终点的表达误差。

令 $G_\theta$ 输出相对锚点的控制位姿坐标。下式的 $D_o$ 包含解码、归一化和与辅助通道的合并，省略了夹爪及填充支路的记号。

$$
\begin{aligned}
\hat A_\theta &= D_o(G_\theta(x_t,t,o)),\\
Y_s &=
\begin{cases}
\Pi_o(x_s), & s=0,\\
D_o(G_{\bar\theta}(x_s,s,o)), & s>0,
\end{cases}\\
\mathcal L_{\mathrm{LS\text{-}CM}} &=
d_{\mathrm{CM}}\big(\hat A_\theta,\operatorname{sg}(Y_s);t,s\big).
\end{aligned}
$$

**末段必须单独处理。** `teacher_step` 已给出到零时刻的 Euler 结果。使用该结果的物理位姿拟合再重建，只替换前六维，保留其余通道。若直接复用原 `_ema_endpoint` 的零时刻分支，就会把原始 $x_s$ 当成监督。若对每个非末段 EMA 结果再次拟合，则会引入重复投影偏差。混合 batch 按样本选择分支，避免查询零时间速度。

### 怎样接入 π0.5

1. 在 [`Pi0.predict_action_velocity`](../src/openpi/models/pi0.py) 中定位 `action_out_proj` 之前的动作专家隐藏状态。让原速度头与新增控制点头共用同一次前向。teacher 保持原速度接口，student 输入仍为 `[B,10,32]`。可先把 10 个动作 token 沿时间维映射到 3 个槽位，每槽回归 6 个局部坐标。这里的三个槽位对应两个内部位姿和一个末位姿。
2. 用 JAX 在 FP32 下实现 `Exp`、`Log`、累计基函数解码和归一化。用预测末位姿补齐尾部，推理时没有未来真实动作。对零角、小角和接近 $\pi$ 的旋转检查值和梯度。上游 SciPy 拟合可作数值参照。在线预测只需可微解码，末段目标拟合可停止梯度。
3. 用原速度支路的 $x_t-t v_\theta$ 提供夹爪与填充，拼成完整归一化动作端点。让控制点头和动作专家 LoRA 一起进入优化器及 EMA。若随机头初始化导致早期 EMA 目标退化，可先在训练集用拟合控制点或解码重建预热，再同步初始化 EMA，并单独记录该消融。
4. 修改实验版 `make_loss_and_grad`、`sample_consistency` 和 `make_inference_model`，共享同一套端点函数。把新增头纳入 online、EMA 的保存和重载。原 `split_backbone` 只选择动作专家 LoRA，不能仅靠它收集新头。保持每个噪声时间一次网络前向。

### 两步推理和分布检查

```mermaid
flowchart TD
    N["原动作空间噪声 z"] --> A["t=1 预测并解码"]
    A --> R["动作空间中重加噪到 0.5"]
    Z["独立噪声 z'"] --> R
    R --> B["t=0.5 再预测并解码"]
    B --> O["还原 10 帧物理动作"]
```

第一次解码后得到归一化动作 $\hat A_1$，再取 $x_{0.5}=0.5\hat A_1+0.5z'$。重加噪发生在 `[B,10,32]` 原动作空间。训练时 $x_t$ 仍来自真实动作加噪，推理第二步却接收重建动作加噪。两种输入分布可能不同，修改端点边界也会改变理想输出分布。

**验收**　固定 $(o,x_t,t,s)$ 验证方案三与原 CM 的 `teacher_step` 结果相同。分别检查 $s=0$、$s>0$ 和混合批目标。用少量样本将同一条 teacher 轨迹数值积分至零，比较各时间点的预测与 $\Pi_o(x_0)$，并记录 $\Pi_o(x_0)$ 相对 $x_0$ 的拟合偏差。分别报告第一次、第二次解码的精度与动态指标。如果第二次持续恶化，先查重加噪分布与辅助通道，再调整采样时间。

### 方案三实现记录

[训练和部署命令](ur5e_vap_reproduction.md#方案三训练重载与独立部署) · [端点与采样](../src/openpi/training/ur5e_cm.py) · [几何实现](../src/openpi/training/ur5e_spline.py)

- **控制点头。** 同一次动作专家前向得到十个隐藏向量。独立的可训练时间矩阵 $P$ 形状为 $3\times10$。初始末行取最后一帧，前两行用固定锚点和末帧的三次基函数最小二乘解。读出矩阵 $W$ 和偏置 $b$ 复制 SFT 速度头前六列及对应偏置，转 FP32，与原头分开更新。三个槽的归一化计算为 $P x_t^{pose}-t[(P h)W+(P\mathbf{1})b^\top]$。将分位数反变换的偏移量也乘以各行权重和，使初始化等价于对 SFT 估计的物理相对位移和旋转向量做线性组合。该初始化保留 SFT 信号，避免从随机端点启动 EMA。它只近似非线性拟合，未做额外预热。训练后末行也可学习，末位姿来自预测。
- **局部表示。** 每个槽的基座系位移与左相对旋转向量先乘 $R_o^\top$，再按 SE(3) 对数映射求局部控制坐标。锚点平移在相对位移中相消。解码用 FP32 四元数、左雅可比及其逆，小角度分支用级数。累计右乘后旋回基座系并按 teacher 分位数归一化。原速度头提供同一次前向的夹爪与全部填充通道。主值对数在恰好 $\pi$ 处存在分支歧义。
- **监督。** 共用原 32 格相邻配对和 pseudo-Huber。正时间直接用 EMA 解码。仅含末段的批次跳过 EMA，混合批对末段用正时间占位并丢弃相应 EMA 输出。只对末段 Euler 样本调用停止梯度的 CPU SciPy 拟合，复用方案一的 TRF、等权残差和 100 次函数评估上限，保留末帧和辅助通道。拟合失败中止训练，不回退到恒等边界。需在 GPU 实测主机回调及同步开销。推理不调用 SciPy 求解器。
- **产物与评估。** 动作专家 LoRA 和控制点头共同进入 AdamW、FP32 EMA 及 v2 产物。固定预处理后的观测和两份噪声，模型级调用 `student.sample_actions(key, obs, noise=z, renoise=z2, return_both=True)` 返回两个归一化端点。分别做原输出逆变换后再算物理指标。线上只返回第二次结果。独立窗口不保证跨块连续性。

## 方案四　先微调控制点 FM teacher，再做同空间 CM

**要回答的问题**　如果改用控制点作为整个生成过程的状态，能否保留原 CM 的恒等边界，并在两步采样时获得更平稳的轨迹？这条路线需要新的 SFT 和独立的 teacher 基线。

```mermaid
flowchart TD
    A["UR5e 训练示范和实测锚点"] --> B["拟合 SE(3) 控制位姿并生成局部标签"]
    B --> C["计算训练集统计量，微调 π0.5 FM"]
    C --> D["冻结控制点 teacher"]
    D --> E["在控制点空间从 c_t 积分到 c_s"]
    E --> F["训练控制点 CM student"]
    F --> G["两次控制点端点预测，中间重加噪"]
    G --> H["解码为 10 帧动作并评估"]
```

令 $C_0$ 表示归一化后的自由控制变量，省略并行夹爪支路。在新空间训练

$$
c_t=(1-t)C_0+t\epsilon_C,\qquad
\mathcal L_{\mathrm{FM\text{-}CP}}=
\mathbb E\left[\|v_\psi(c_t,t,o)-(\epsilon_C-C_0)\|^2\right].
$$

冻结新 teacher 后，用它的速度从 $c_t$ 积分至相邻 $c_s$。student 按 $F_\theta^C(c_t,t)=c_t-t v_\theta^C(c_t,t,o)$ 预测控制点端点，末段目标直接取 $c_s$，满足 $F^C(c,0)=c$。两步推理在同一控制点空间重加噪，最后解码一次。

**实现顺序**

1. **构造标签。** 从相同的 43 条训练示范和 5 条保留示范出发，先按源 episode 划分，再拟合、切窗或增强。记录 episode、窗口起点、锚点、相位、控制点数量和拟合误差。首轮可用上文的独立窗口以便与方案三对照。若改为整条示范拟合，则重新定义前缀、未来窗口和有效帧，避免用未来信息作输入。
2. **定义张量。** 一种最小改动的实验布局是沿用 `[B,10,32]` 容器，`[:, :3, :6]` 存三个独立控制位姿，`[:, :, 6]` 存十帧夹爪。前六维的槽位索引与夹爪的帧索引语义不同，必须在数据和模型接口中显式标记。对无效槽用统一掩码，在加噪、FM 损失、局部积分、CM 损失、采样与重加噪中保持固定，并按有效元素数归一。这个布局是候选实现，原生 LieSpline 的零阶保持夹爪可另做消融。
3. **微调新 teacher。** 从 [`pi05_ur5e_single_camera_lora_teacher`](../src/openpi/training/config.py) 派生新配置，保留 `pi05_base` 初始化、单相机、状态 token 与原划分，新增控制点数据变换。只在有效训练标签上重新计算统计量，避免无效零槽混入分位数。核对 [统计入口](../scripts/compute_norm_stats.py) 和 [JAX 训练入口](../scripts/train.py) 的数据路径，给新配置独立的统计量、日志和权重目录。
4. **验证后蒸馏。** 先通过单批量反向、短跑、重载和控制点解码检查。分别评估新 teacher 的 8 步、直接 2 步，再做 2 步 CM。为 [`load_teacher`](../src/openpi/training/ur5e_distillation.py) 增加显式配置选择，并把控制点解码接到输出变换。现有加载器固定使用原 UR5e 配置，相同张量形状无法证明语义兼容。

**验收**　检查有效槽归一化往返、无效槽与固定前缀在每次积分后恒定、夹爪时序、末段恒等边界、重新加载后的同噪声输出。分别比较新旧 teacher 的误差及各自蒸馏前后的变化，避免把新 SFT 的收益全部归给 CM。

## 跨块接续作为独立消融

先固定每块实际执行多少帧、提前多少帧请求新计划，以及新计划从哪个物理时刻开始。当前 openpi 客户端交还 10 帧目标，实际采用哪些帧由控制程序决定。LieSpline 回放的 8 帧计划和第 6 帧后提前推理仅供参考。

```mermaid
flowchart TD
    A["上一块的绝对控制位姿"] --> B["按实际交接相位取三个共享位姿"]
    B --> C["用新观测锚点重新表达局部前缀"]
    C --> D["固定前缀，拟合或生成后续控制位姿"]
    D --> E["沿同一节点与时间尺度解码下一块"]
```

以三次样条、步距 2、实际推进 8 帧为例，边界移动 4 个样条段，按零基索引继承 `Q[4:7]`。参考 [`get_next_control_point_prefix`](https://github.com/Ironkid-lzy/LieSpline-DP/blob/e27997c/liespline_dp/policy/bspline_se3/bspline_se3_utils.py)。若边界落在段内，需要携带分数相位或重新安排交接，直接取整会错位。缓存绝对位姿，每次按新锚点重编码。每条 episode 和每个独立会话分别重置。

方案一、二若在输出端接续，需把独立拟合器的三个起点约束换成共享控制位姿。方案三、四若显式以历史前缀为条件，训练时也要提供同一执行时序下可获得的前缀，区分真实历史与预测缓存。共享边界控制位姿、节点、相位与时间尺度一致时，三次样条的计划曲线可实现 $C^2$ 接续。仍须测量三阶 jerk 和实际跟踪误差。

## 实施与评估顺序

### 代码和产物

- **训练与保存。** [`ur5e_distillation.py`](../src/openpi/training/ur5e_distillation.py) 的 `_training_batches` 只取完整窗口。`run_training`、`save_artifact`、`load_artifact` 负责参数与清单。实验配方写清方法、表示版本、几何参数、梯度策略、边界、可训练参数、teacher 与统计量哈希。方案三、四使用可识别的新产物格式，加载时校验表示及参数树，保留旧纯 CM 产物的加载路径。
- **推理与复现。** [`ConsistencyPolicyModel.sample_actions`](../src/openpi/training/ur5e_cm.py) 可传 `noise` 和 `renoise`。[`Policy.infer`](../src/openpi/policies/policy.py) 只暴露初始 `noise`。离线配对可直接走模型级采样并复用相同的输入输出变换。跨不同动作表示仅配对观测、示范和种子，在各自空间内部共享实际噪声。
- **单测与短跑。** 从现有小模型、终端区间、权重重载和策略测试扩展。补齐非平凡锚点、时间错位、夹爪事件、配对噪声和跨 episode 重置检查。按变更范围运行下面的本地回归，再在服务器用真实训练样本验证损失、梯度、参数更新和 checkpoint 重载。

```bash
JAX_PLATFORMS=cpu HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  uv run --no-sync --offline python -m pytest -q \
  src/openpi/training/ur5e_cm_test.py \
  src/openpi/training/ur5e_distillation_test.py \
  src/openpi/policies/ur5e_vap_policy_test.py \
  examples/real_robot/ur5e_vap_client_test.py
```

### 配对实验

固定 `teacher_lora_30k_43ep/29999`、相同预处理与保留 episode `0, 10, 20, 30, 40`。原始示范、原始预测、拟合后命令和可获得的实测 TCP 分开保存。调参使用训练集内部划分，按 episode 汇总保留集结果。

| 实验 | 比较对象 | 要回答的问题 |
|---|---|---|
| E0 | 原始示范、示范拟合重建 | 样条表示本身损失了多少动作细节？ |
| E1–E3 | 原 teacher Euler 8 步、直接 Euler 2 步、纯 CM 2 步 | 减步与蒸馏分别造成多少退化？ |
| E4–E5 | 对 E2、E3 分别做方案一 | 同一后处理对两种两步模型是否同样有效？ |
| E6 | 方案二，推理后处理关闭与开启 | 正则本身的收益有多少？ |
| E7 | 方案三，分别记录第一次与第二次端点 | 学习样条端点能否超过直接拟合，重加噪是否有益？ |
| E8 | 方案四的新 teacher 8 步、直接 2 步、同空间 CM 2 步 | 动作表示与蒸馏的收益分别来自哪里？ |

### 如何判定动作更加稳定

- **块内与接缝分开。** 块内差分只使用同一块中的有效帧。跨块评估按真实执行顺序截取每块的已用帧，在同一绝对坐标系中计算跨边界差分。重叠窗口先按执行计划去重。
- **动态指标。** 等间隔数据使用 $\Delta\tau=1/15$ 秒。平移 jerk 为 $\Delta^3 p_i/\Delta\tau^3$，单位 $\mathrm{m/s^3}$。基座系角速度为 $\omega_i=\operatorname{Log}(R_{i+1}R_i^{-1})/\Delta\tau$，角加速度为 $(\omega_{i+1}-\omega_i)/\Delta\tau$，单位 $\mathrm{rad/s^2}$。报告向量模长的 RMS 与高分位值。实际采样不均匀时按时间戳处理。LieSpline 的旋转 jerk 与这里的角加速度分别列报。
- **精度与代价。** 同时报告相对示范的位置 RMSE、SO(3) 测地角、末帧偏差、转向幅度、路径长度、夹爪切换时机和拟合失败数。记录动作网络调用数、预热后模型耗时、拟合与解码耗时和端到端延迟。平滑收益需结合任务动作是否保留来判断。闭环任务另报成功次数与总次数。

## 四种方案的优势与代价

| 对比项 | 方案一　推理后处理 | 方案二　样条正则 | 方案三　样条端点 | 方案四　控制点 FM |
|---|---|---|---|---|
| 主要优势 | 最快量化平滑与失真 | 可让网络本身更易拟合 | 复用 teacher，显式约束端点结构 | 整个生成过程使用统一表示 |
| 复用现有 teacher | 是 | 是 | 是 | 重新微调 |
| 重新训练 student | 无需 | 需要 | 需要 | 需要 |
| teacher 局部积分 | 原动作空间 | 原动作空间 | 原动作空间 | 控制点空间 |
| student 输出结构改动 | 无 | 无 | 增加控制点头与解码器 | 重定义动作槽位与掩码，增加解码器 |
| student 输出 | 原动作端点 | 原动作端点 | 局部控制位姿，解码为动作端点 | 控制点空间速度，换算为端点 |
| 平滑约束方式 | 最终输出拟合 | 训练时软约束 | 端点由样条解码 | 生成变量直接决定样条 |
| 零时间边界 | 原动作恒等 | 原动作恒等 | 原动作的样条重建 | 控制点恒等 |
| 推理额外开销 | 最后拟合与解码 | 可选后处理 | 每次端点预测后解码 | 最后解码一次 |
| 主要风险 | 切弯、起停失真、拟合时延 | 正则过强或拟合自由度过高 | 边界改动、拟合偏差、重加噪分布 | SFT 成本和归因难度 |
| 工程成本 | 低 | 中 | 较高 | 高 |
| 建议用途 | 必做对照 | 首个训练消融 | 验证端点参数化假设 | 完整备选方案 |
