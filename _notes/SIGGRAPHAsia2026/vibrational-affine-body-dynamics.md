---
title: "Vibrational Affine Body Dynamics"
authors:
  - "Haoyang Shi"
  - "Yumeng He"
  - "Sheldon Andrews"
  - "Chenfanfu Jiang"
  - "Kui Wu"
  - "Yin Yang"
category: "Animation & Simulation"
track: "Journal"
source: "author-page"
institution:
  - "University of Utah"
  - "University of Southern California"
  - "École de technologie supérieure"
  - "University of California, Los Angeles"
  - "LIGHTSPEED"
tags:
  - "Affine Body Dynamics"
  - "Reduced Simulation"
  - "Medial Axis Transform"
  - "Collision Detection"
  - "Rigid Body Simulation"
  - "Quasi-Newton Method"
links:
  paper: "https://doi.org/10.1145/3842507"
  project: "https://vibrational-affine-body-dynamics.github.io/"
---

## 一句话总结

在仿射刚体动力学（ABD）之上叠加一组旋转等变、与仿射子空间正交的"非均匀仿射"振动子空间，再配合基于中轴变换（MAT）的交替 CCD/DCD 碰撞处理、神经网络预测的变形中轴，以及 Newton 与拟 Newton 交替的求解器，让硬质物体在剧烈碰撞下呈现高频振动，同时比全空间或降阶 FEM 快几十到上千倍。

## 研究背景

- 领域现状：刚体动力学（RBD）每个物体只有 6 个自由度，效率高；ABD 把它推广到 12 自由度的仿射子空间，并用一个大刚度能量惩罚偏离旋转的部分，可以和 IPC（增量势能接触）配合，保证无穿透。
- 核心痛点：RBD/ABD 只能表达极低频的整体运动。硬物在高速碰撞或冲击载荷下会出现局部高频振动（尖刺抖动、薄结构弯曲），要捕捉这些就得用高分辨率、高杨氏模量的 FEM 和很小的时间步，系统求解与碰撞检测的开销都会暴涨。直接把传统位移模态挂在 ABD 坐标系上，又会带来随状态变化的基、昂贵的子空间投影，以及位移模态对大旋转不具备旋转不变性的问题。
- 本文 idea：硬物"大位移、小变形"。把振动看成"仿射场在空间上非均匀作用"，用标量权重场构造一组异质仿射子空间，使整体仿射变换可以直接作用在广义坐标上，基矩阵保持常量，并与 ABD 子空间关于静息 Hessian 正交，从而让仿射与振动两部分在求解中解耦。碰撞则改用少量中轴基元做代理，按频率分层处理。

## 方法

整体框架：预计算阶段，对每个物体先用线性模态分析得到与仿射基正交的振动位移模态，再把它们转成旋转不变的权重模态，构造异质仿射子空间并预计算其约化 Hessian；同时用 Q-MAT 生成简化中轴网格，并训练一个小 MLP 学习"振动坐标 → 变形后中轴球心与半径"的映射。仿真阶段，每个时间步用中轴 DCD 加指数型障碍处理振动引起的碰撞，每隔若干步用中轴 CCD 保证底层仿射运动无穿透；非线性系统在 CCD 步用精确 Newton 求解，其余步用只追踪碰撞 Hessian 变化的改进 L-BFGS 求解。

```mermaid
flowchart LR
  A["四面体网格"] --> B["线性模态分析: 与仿射基正交的振动模态"]
  B --> C["平移分量 + 旋度分量 -> PCA -> 权重模态 W"]
  C --> D["异质仿射子空间 + 预计算约化 Hessian"]
  A --> E["Q-MAT 简化中轴网格"]
  E --> F["训练神经 MAT: 振动坐标 -> 球心/半径"]
  D --> G["每步: 中轴 DCD + 改进 L-BFGS"]
  F --> G
  G --> H["每 5 步: 中轴 CCD + 精确 Newton"]
  H --> G
```

关键设计：

1. **异质仿射子空间（振动子空间）**。ABD 中所有节点共享同一个仿射变换，作者称之为同质仿射子空间。本文把局部振动写成 $$r$$ 个仿射场按节点权重叠加：$$\tilde{\boldsymbol{u}}_i=\sum_{j=1}^{r} w_{ij}\big((\boldsymbol{A}_j-\boldsymbol{I}_3)\bar{\boldsymbol{x}}_i+\boldsymbol{t}_j\big)$$。由于权重是标量，这组基满足旋转等变性，整体仿射矩阵 $$\boldsymbol{A}$$ 可以从基向量"挪到"广义坐标上，定义世界系振动坐标 $$\boldsymbol{q}_V=\mathrm{diag}_{4r}(\boldsymbol{A})\,\tilde{\boldsymbol{q}}_V$$，于是位移 $$\boldsymbol{u}=\boldsymbol{U}_A\boldsymbol{q}_A+\tilde{\boldsymbol{U}}_V\boldsymbol{q}_V$$ 的基矩阵与当前坐标系无关。这样做避开了"随仿射帧旋转的振动基"带来的三类开销：耦合导数、基的坐标变换、每步重新做子空间投影。思路上它和 Fast Complementary Dynamics（FCD）的蒙皮特征模态同形，ABD 相当于单关节、权重恒为 1 的绑定。

2. **位移模态到权重模态的闭式转换**。对每个振动位移模态 $$\boldsymbol{\phi}$$，取它在 x/y/z 三个方向的分量作为 3 个平移权重，再算位移场的旋度 $$\boldsymbol{\omega}=\nabla\times\boldsymbol{\phi}$$（每个节点取相邻单元 $$\tfrac{1}{2}(\boldsymbol{F}-\boldsymbol{F}^\top)$$ 的体积加权平均）作为 3 个旋转权重；剪切和拉伸被刻意忽略，因为它们本就被 ABD 能量强烈惩罚。$$6r$$ 个权重向量经 PCA 取前 $$r$$ 个，再用广义 Gram-Schmidt 使其对应的位移模态与 $$\boldsymbol{U}_A$$ 关于静息 Hessian $$\bar{\boldsymbol{H}}$$ 正交。与 FCD 需要给定协方差并对每列求解 $$N$$ 维优化不同，这里对任意给定的位移模态（包括用户指定的目标姿态）都有闭式解。

3. **解耦的约化求解**。借助等变性和 warped stiffness 近似 $$\boldsymbol{H}(\boldsymbol{A})\approx \mathrm{diag}_N(\boldsymbol{A})\bar{\boldsymbol{H}}\,\mathrm{diag}_N(\boldsymbol{A}^\top)$$（误差随仿射刚度 $$k_A$$ 增大按 $$1/k_A$$ 衰减），约化 Hessian 的非对角块近似为零，振动块 $$\boldsymbol{H}_{VV}=\mathrm{diag}_{4r}(\boldsymbol{A})\,\bar{\boldsymbol{H}}_{VV}\,\mathrm{diag}_{4r}(\boldsymbol{A}^\top)$$，其中 $$\bar{\boldsymbol{H}}_{VV}$$ 可预计算，运行时只需 $$O(r^2)$$ 的矩阵乘法；仿射块则用 ABD 能量代替完整材料能量。完整材料 Hessian 在仿真中从不显式组装。

4. **神经 MAT 与交替碰撞处理**。碰撞代理是中轴网格上的锥（cone）和板（slab）基元，基元数远少于三角形，因此省掉了宽相剔除。仿射部分的中轴更新有闭式解（球心随 $$\boldsymbol{A}$$、$$\boldsymbol{t}$$ 变换，半径近似不变）；振动部分没有闭式解，于是训练一个 3 层、每层 64 宽、sigmoid 激活的 MLP，从 $$\tilde{\boldsymbol{q}}_V$$ 回归球心和半径，sigmoid 保证 $$\partial\boldsymbol{p}/\partial\tilde{\boldsymbol{q}}_V$$ 可微，用来把碰撞力投影回约化坐标。训练数据是在静息附近 Poisson 盘采样的 2000 个低能量姿态，用 SQEM 拟合最优中轴作为标签，约 6 分钟收敛。碰撞上，中轴 DCD 每步执行，使用在负距离下仍有定义的指数型障碍；中轴 CCD 默认每 5 步执行一次（$$h=1/500$$ s 时为 100 Hz），只针对仿射运动算碰撞时刻并回退重积分，以保证同质仿射部分无穿透。作者称中轴 DCD 比中轴 CCD 快约 20 倍，比三角形级 CCD 快 200 到 500 倍。

5. **NQN 求解器**。弹性 Hessian 组装和分解都很便宜，真正的瓶颈是碰撞障碍 Hessian。CCD 步做精确 Newton；其余步用改进 L-BFGS：每次迭代精确组装弹性 Hessian，只用割线历史追踪障碍 Hessian 的变化（存 $$\tilde{\boldsymbol{y}}=\boldsymbol{y}(B)+\boldsymbol{H}(E)\boldsymbol{s}$$），初始矩阵取当前弹性 Hessian 加最近一次精确的障碍 Hessian，并复用符号分解。

## 实验结果

主实验选两把交叉放置的音叉在重力下滑落、互相碰撞的场景（每把 11,082 个单元），比较本文、模态导数（Modal Derivative，20 个模态）降阶方法和全空间 FEM 真值。本文用 10 个模态，中轴代理 15 个基元。下表取自论文的耗时统计（单位 ms）：

| 方法 | 碰撞 Hessian | 线性求解 | CCD | 平均每帧 | FPS | 运动是否正确 |
|------|-------------|---------|-----|---------|-----|-------------|
| 本文 VABD | 1.3 | 6.3 | 2.1 | 27.2 | 36.7 | 与 FEM 一致 |
| 模态导数 | 12.7 | 103.2 | 82.0 | 893.7 | 1.1 | 音叉 B 倒向错误一侧 |
| 全空间 FEM | 18.1 | 50.5 | 69.5 | 647.6 | 1.5 | 真值 |

位移型模态不具备旋转不变性，被旋转 90 度的音叉 B 在没有对应力矩的情况下反向翻倒；本文的运动与真值一致，碰撞处理快约 30 倍。

其余实验：
- 与 FCD 对比：在长方体梁的弯曲、扭转、剪切三种姿态上，两者都用 8 个权重模态时重建误差相当，加入旋度权重后本文误差进一步下降；在 42 根尖刺的刺球上，用 42 个权重模态时两者都能表达尖刺局部变形。在动态刺球场景中换用 FCD 权重也稳定，性能相近。作者明确表示无意宣称优于 FCD，定位是互补。
- 神经 MAT：在埃菲尔铁塔模型上，非线性弯曲和扭转下 medial IPC 式的重心插值更新把 Hausdorff 误差从静息时的 1.8e-2 抬到 7.2e-2 和 7.1e-2，神经 MAT 分别只有 3.6e-2 和 1.5e-2，推理在 1 ms 内完成。
- 收敛：在两条硬质龙滑下楼梯的场景中，改进 L-BFGS（历史长度 8）比 Newton 迭代省约 90% 计算时间，比标准 L-BFGS 最多快约 20%。
- 与 ABD 对比：刺球穿过略窄的漏斗时，ABD 下球卡在入口，VABD 的尖刺弯曲后通过；系统规模是 ABD 的 10 倍，但每帧只多 25% 时间，仍超过 60 FPS。海盗船、风车与 60 只兔子、吊车与链条等场景展示了薄结构振动和能量储存与传递，ABD 则显得过硬或阻尼过大。
- 规模：356 个刺球落入层叠玻璃碗，全分辨率网格有 506 万四面体、170 万顶点，作者称比刚性 FEM 快约 1500 倍、比降阶 FEM 快约 46 倍，平均每步约 4 到 5 秒。
- 声音合成：振动信息让碰撞声音明显更丰富，单纯缩小 ABD 时间步做不到这一点。

## 亮点与局限

- 亮点：
  - 振动子空间用标量权重场表达，基矩阵与仿射帧无关，又与 ABD 子空间正交，约化 Hessian 近似块对角且大部分可预计算，这是整套方法高效的根本；
  - 位移模态到权重模态有闭式转换，能接入现有模态构造流程或用户指定的目标姿态，比 FCD 更灵活；
  - 按频率分层处理碰撞：低频仿射运动用中轴 CCD 保证无穿透，高频振动用便宜的中轴 DCD，在精度和速度之间做了明确取舍；
  - 用小 MLP 学习变形中轴，补上了振动坐标与中轴自由度之间缺失的可微映射；
  - NQN 求解器抓住"弹性 Hessian 便宜、碰撞 Hessian 贵且变化慢"这一结构，只对后者做拟 Newton 近似。

- 局限：
  - 中轴基元对是暴力两两检测，复杂度为平方级，大规模场景（如 356 个刺球）中碰撞处理占用大量时间，作者计划接入空间哈希等宽相剔除；
  - 中轴 DCD 不提供严格无穿透保证，只有仿射部分在 CCD 间隔上受保证；
  - 方法本质是线性子空间降阶，大变形下仍可能出现体积损失等降阶方法固有的问题，只适合"硬而可变形"的物体；
  - 神经 MAT 需要对每个模型单独采样训练，训练数据只覆盖静息附近的低能量姿态；
  - 子空间维度增加时 Hessian 组装和稠密求解成本超线性增长，模态数从 40 增到 160，重建误差下降约 50%，每步时间从 39 ms 涨到 977 ms。

## 延伸思考

这篇工作把 FCD 的"蒙皮特征模态"思路从角色二次动画搬到了接触密集的刚体仿真中，并和 Medial IPC 的中轴碰撞代理、同组 M-ABD 等多仿射体工作衔接起来，形成"ABD + 振动 + 中轴代理"的完整管线。值得追问的几点：一是 DCD 的"实践中足够"缺少定量的穿透统计，在更高速的碰撞或更薄的结构上，CCD 每 5 步一次是否仍够用；二是神经 MAT 是否能跨形状泛化，而不必逐模型训练，类似 Shape Space Spectra 那样在参数化形状空间上学习；三是作者提到要推广到铰接多体，铰链约束与振动模态如何交互（例如关节处的局部应力集中）是个自然问题。另外，振动信息直接提升了声音合成质量，这让 VABD 可能成为视听联合仿真的一个廉价前端。
