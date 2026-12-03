---
title: "RealSimLoop: Online Real-to-Sim Adaptation via Differentiable Reduced-Order Simulation with Vision Feedback"
authors:
  - "Zhihao Cen"
  - "Chuhua Xian"
  - "Hailin Sun"
  - "yuliang Liufu"
  - "Zhen Zhang"
  - "Xiangyu Chu"
  - "Hongmin Cai"
  - "Yunbo Zhang"
  - "Guoxin Fang"
category: "Animation & Simulation"
track: "Conference"
source: "arxiv"
institution:
  - "South China University of Technology"
  - "The Chinese University of Hong Kong"
  - "Chinese Academy of Sciences"
tags:
  - "Real-to-Sim"
  - "Differentiable Simulation"
  - "Reduced-Order Simulation"
  - "Deformable Body"
  - "3D Gaussian Splatting"
  - "System Identification"
links:
  paper: "https://doi.org/10.1145/3829340.3842376"
  project: "https://online-r2s.github.io/"
---
## 一句话总结
RealSimLoop 把神经子空间降阶可微仿真和 3D Gaussian Splatting 可微渲染串成闭环，用多视角图像作为反馈，在滑动时间窗内在线更新软体材料参数，以准实时速度持续消除真实与仿真之间的差距。

## 研究背景
- 领域现状：软体的真实观测（动捕标记点、相机图像）通常只给出稀疏或表面的几何信息，而机器人操作、结构分析等下游任务需要内部变形、应力场、接触力这类隐藏物理量。物理仿真可以补出这些量，前提是仿真参数与真实物体对齐（Real-to-Sim）。
- 核心痛点：传统 Real-to-Sim 多为离线做法，用整段预录数据拟合一组固定材料参数。一是理想本构模型与真实超弹性材料不完全吻合，长时程仿真误差会累积（开环漂移）；二是无法跟踪随时间变化的材料属性（温度、老化）；三是全空间可微仿真的前向与反向都太贵，做不到在线。另一方面，纯视觉的动态重建方法能恢复表面几何，却得不到应力、受力、材料参数等力学信息。
- 本文 idea：用滑动窗口目标函数做在线辨识，让材料参数随时间更新；用神经子空间降阶仿真加速前向和伴随反向；用 3DGS 可微渲染把像素级误差直接回传到材料参数。降阶模型带来的近似误差也由持续的视觉反馈在线补偿。

## 方法
**整体框架**：物体用四面体网格离散。每个时间步，降阶仿真在低维隐空间 $$\boldsymbol{z}_t$$ 中做隐式时间积分，经解码器 $$\phi$$ 映射回全空间顶点位置；3D Gaussian 的中心用所在四面体顶点的重心插值绑定在网格上，随网格同步运动，再渲染出各相机视角的图像与真实图像比较。窗口 $$\{T_e-w+1,\dots,T_e\}$$ 内的损失经可微渲染、子空间映射和伴随法回传，更新材料参数 $$\boldsymbol{\theta}=[E,\nu]$$（杨氏模量、泊松比）和 Gaussian 朝向，然后窗口向前滑动。

```mermaid
flowchart LR
  A["材料参数 θ"] --> B["降阶隐式积分<br/>求解隐变量 z_t"]
  B --> C["解码 φ(z_t) 得到全空间网格"]
  C --> D["重心插值得到 Gaussian 中心"]
  D --> E["3DGS 可微渲染"]
  F["多视角相机图像"] --> G["窗口内 L1 图像损失"]
  E --> G
  G --> H["渲染梯度 → 状态梯度"]
  H --> I["伴随法反传至 θ"]
  I --> A
```

**关键设计**：

1. **神经子空间降阶可微仿真**。全空间隐式积分残差为 $$\boldsymbol{r}(\boldsymbol{x}_t,\boldsymbol{y}_t,\boldsymbol{\theta}) = \frac{1}{\Delta t^2}\boldsymbol{M}(\boldsymbol{x}_t-\boldsymbol{y}_t) - \boldsymbol{f}(\boldsymbol{x}_t,\boldsymbol{\theta})$$。作者沿用 Fulton 等人的自编码器子空间，令 $$\boldsymbol{x}=\phi(\boldsymbol{z})$$，把残差投影到子空间切空间上求解 $$\boldsymbol{J}(\boldsymbol{z}_t)^\top \boldsymbol{r} = 0$$，其中 $$\boldsymbol{J}=\partial\phi/\partial\boldsymbol{z}$$。子空间维度 $$r$$ 只有 10 到 100，前向和反向都大幅变快。为让子空间覆盖在线阶段可能出现的变形，训练数据由不同材料参数与随机交互序列组合生成，材料参数在物理先验范围内逐帧线性采样。

2. **滑动窗口在线目标**。窗口内的视觉损失为 $$\mathcal{L} = \sum_{t}\sum_{c=1}^{K} \lVert \mathcal{R}(\mathcal{G}_t) - I^c_{real} \rVert_1$$，$$K$$ 是相机数。窗口是最近观测的滚动缓冲：离线方法相当于窗口覆盖全序列，在线则刻意限制窗口长度。窗口需要足够长，才能约束材料特性和时间动态；也需要足够短，才能满足计算速度并跟上材料变化。窗口小则更新快但对噪声敏感，窗口大则更稳但响应慢。

3. **视觉到状态的梯度与降阶伴随法**。先用链式法则 $$\frac{\partial\mathcal{L}}{\partial\boldsymbol{z}_t} = \frac{\partial\mathcal{L}}{\partial I_t}\frac{\partial I_t}{\partial\mathcal{G}_t}\frac{\partial\mathcal{G}_t}{\partial\boldsymbol{x}_t}\boldsymbol{J}(\boldsymbol{z}_t)$$ 把像素梯度投到子空间。由于 $$\boldsymbol{y}_t$$ 依赖前两步状态，每步残差 $$\boldsymbol{h}_t$$ 与 $$\boldsymbol{z}_t,\boldsymbol{z}_{t-1},\boldsymbol{z}_{t-2}$$ 相关，伴随变量 $$\boldsymbol{\lambda}_t\in\mathbb{R}^r$$ 在窗口内从后往前解线性系统，系数矩阵是降阶切线刚度矩阵的转置（含解码器 Hessian 项）。最后累加 $$\frac{d\mathcal{L}}{d\boldsymbol{\theta}} = \sum_t \boldsymbol{\lambda}_t^\top\left(-\boldsymbol{J}^\top\frac{\partial\boldsymbol{f}}{\partial\boldsymbol{\theta}}\right)$$，在每个窗口结束时做一次梯度下降更新。这样避免显式构造轨迹对参数的稠密雅可比。

4. **物理约束下的 GS 映射**。Gaussian 中心由网格驱动，渲染出的外观变化天然服从物理动力学，作者认为这能缓解稀疏视角下纯 GS 重建的伪影。辨识出参数后，由变形梯度算 Cauchy 应力和 von Mises 应力，再写回 Gaussian 属性，就可以在任意新视角下可视化应力场。

实现上，仿真模块用 JAX 写，采用 stable neo-Hookean 本构，子空间 Hessian 由自动微分得到；3DGS 部分用 PyTorch；真实数据用 SAM 2 做分割；全部实验在单张 RTX 4090 上完成。

## 实验结果
主实验是各场景下每帧在线辨识的耗时，比较子空间与全空间：

| 场景 | 全空间 DOF | 子空间维度 r | 窗口 w | 相机数 | 子空间每帧总耗时 (s) | 全空间每帧耗时 (s) | 加速比 |
|------|-----------|-------------|--------|--------|------------------|------------------|--------|
| 双臂操作硅胶方条 | 10K | 30 | 3 | 4 | 0.53 | 3.30 | 6.23x |
| 多材料埃菲尔铁塔（线驱动） | 12K | 10 | 3 | 2 | 0.18 | 1.36 | 7.56x |
| 恐龙（虚拟随机交互） | 15K | 100 | 5 | 8 | 1.01 | 7.77 | 7.69x |
| 姜饼人（变温刚度） | 3.6K | 80 | 15 | 1 | 0.58 | 1.46 | 2.52x |
| 高速弹球 | 3.4K | 不适用 | 20 | 1 | 降阶不收敛 | 1.75 | 不适用 |

其他结果：
- **双臂操作方条**：平均重建误差 4.6 mm，约为模型尺寸的 2.3%。用辨识后的参数在仿真里做 MPC 形状控制，控制指令直接用到真实双臂上，结果与目标形状吻合，扫描点云对比显示做了 Real-to-Sim 之后几何误差更小。PSNR 为 25.91，离线基线为 24.42。
- **多材料与受力预测**：埃菲尔铁塔模型由 Dragon Skin 30A 和 10A 两种硅胶构成（真实 E 约 0.74 MPa 和 0.24 MPa），两个分区的模量都能辨识出来。由重建应力场求出的线缆拉力与力传感器读数吻合。
- **时变材料**：姜饼人试件内嵌 PCL 桁架，从 45℃ 降到 27℃ 时变硬，在线方法能跟踪推力和杨氏模量的上升。在虚拟材料老化实验中，离线基线几乎估出一个常数刚度，在线方法逐帧 L2 误差比离线低约 3 到 5 倍。
- **高速碰撞**：高速弹球（初速 27 m/s）退回全空间仿真，在线方法的关键帧 PSNR 从离线的 18.0 提到 22.6。
- **消融**（恐龙场景）：子空间维度从 30 增到 90 时误差快速下降，之后趋于平稳，因此取 r=100，误差约 0.025 m；窗口超过 5 以后收益变小；相机数增加到覆盖大部分几何后精度不再明显提升，而耗时都随参数近似线性增长。
- **视觉与标记点对比**：在恐龙场景用 40 个标记点做对照，平均顶点 L2 误差从标记点的 0.052 m 降到视觉的 0.026 m，参数收敛也更快。
- **本构与子空间选择**：四参数的 Yeoh 模型在大变形下比 neo-Hookean 更不稳定，误差更大。在同一恐龙场景中，AE 子空间比线性 / LBS 类子空间把平均重建误差从 24.34 降到 20.15（原文未写单位）。

## 亮点与局限
- 亮点：
  - 系统层面把降阶仿真、伴随法和 3DGS 可微渲染接成在线闭环，单卡每帧 0.2 到 1 秒，实现准实时辨识。
  - 用滑动窗口代替全序列拟合，能跟踪随温度或老化变化的材料参数，也能吸收降阶误差和未建模动力学。
  - 真实实验覆盖面广，包括机器人操作、多材料、变温和力传感器验证，并给出应力重建、受力预测、MPC 控制等下游用途。
- 局限：
  - 只能辨识少量分区材料参数，扩展到逐单元材料分布会让参数空间暴涨，作者认为需要更强的正则或神经表示。
  - 降阶模型在高速动态下不收敛，对未见过的变形模式和超出范围的材料参数外推能力有限，高速弹球只能退回全空间。
  - 子空间需针对每个物体预先生成数据并训练，r、w、c 也要逐模型调；论文没有报告子空间训练成本。
  - "在线"的含义是窗口末尾更新一次参数，每帧耗时最多约 1 秒，离真正的实时（几十毫秒）还有距离。
  - 在线更新参数本身也可能把模型误差"吃"进材料参数里：辨识出的 E 随时间变化，未必都是真实的材料变化，论文对这一点的区分主要靠有真值的虚拟实验。

## 延伸思考
- 与 PhysTwin、Vid2Sim、PAC-NeRF、GIC 等"视频→物理参数"的离线工作相比，本文的核心差别在于在线和降阶。把窗口辨识换成卡尔曼滤波或贝叶斯估计等递推方法，可能得到更平滑、带不确定度的参数轨迹。
- 降阶子空间依赖预训练数据的覆盖范围。作者提到可以引入无监督子空间或自适应细化，在高速或强接触场景下按需切回全空间，这是自然的下一步。
- 机器人侧的价值在于"辨识后直接用于 MPC"。若把辨识与控制放在同一个在线循环里，每步边控制边修正参数，就能闭合 Real-Sim-Real 的完整环路。
- 应力写回 Gaussian 做新视角可视化的思路，可延伸到结构健康监测、手术软组织数字孪生等需要看见内部受力的场景。
