---
title: "Domain-Varying 2D Green’s Functions for Cage-based Deformation"
authors:
  - "Dong Xiao"
  - "Renjie Chen"
  - "Bailin Deng"
category: "Geometry & Modeling"
track: "Conference"
source: "arxiv"
institution:
  - "University of Science and Technology of China"
  - "Cardiff University"
tags:
  - "Cage-Based Deformation"
  - "Green Coordinates"
  - "Harmonic Coordinates"
  - "Green's Function"
  - "Shape Editing"
links:
  paper: "https://doi.org/10.1145/3829340.3842236"
  code: "https://github.com/Submanifold/DVGC"
---

## 一句话总结

把 Green 坐标里用的"全平面基本解"换成任意包含笼子的区域 $$\Theta$$ 上的 Green 函数，得到一族 Domain-Varying Green Coordinates（DVGC）：$$\Theta$$ 等于笼子区域时就是调和坐标，$$\Theta$$ 扩张到全平面时收敛到 Green 坐标，中间的区域大小成为一个连续调节"贴合笼子"与"保形"之间平衡的新控制量。

## 研究背景

- 领域现状：笼形变形（cage-based deformation）里，用户拖动包住物体的粗糙多边形笼子，物体内部点用笼子顶点（及法向）的线性组合来表示并随之变形。两类经典方法是调和坐标（Harmonic Coordinates, HC）和 Green 坐标（Green Coordinates, GC）。HC 解 Laplace 方程的 Dirichlet 边值问题，只用顶点；GC 基于 Green 第三恒等式，同时用顶点和边法向，2D 下保角。
- 核心痛点：HC 紧贴目标笼子，但没有法向控制，粗糙的单纯形笼子会带来明显剪切、折痕和分段线性的生硬效果；GC 保形好，但保角约束太强，结果常明显偏离目标笼子，而且效果完全由源/目标笼子决定，没有额外参数可调。两者在理论上一直被当作两条独立路线。
- 本文 idea：Green 第三恒等式的推导只依赖"核函数的 Laplacian 是 delta 函数"这一性质，而任何区域 $$\Theta$$ 上的 Green 函数 $$G_\Theta$$ 都满足它。于是可以对任意满足 $$\Omega \subseteq \Theta \subseteq \mathbb{R}^2$$ 的区域写出广义的 Green 第三恒等式，并据此定义坐标。区域 $$\Theta$$ 本身就成了一个新的控制空间，作者称这是近二十年来首次把 HC 与 GC 统一起来的尝试。

## 方法

整体思路：先证明对任意区域 $$\Theta$$ 成立的广义 Green 第三恒等式，代入 $$u(\eta)=\eta$$ 并在笼子顶点和边上离散，得到与 GC 形式相同、但核函数换成 $$G_\Theta$$ 的坐标；再证明两个极端情形分别退化为 HC 和 GC；最后选用 Green 函数有解析或半解析表达的区域（圆盘、矩形）实际计算，其中圆盘情形推出了闭式解。

```mermaid
flowchart LR
  A["源笼子 P 与其围成区域 Ω"] --> B["选择 Green 函数区域 Θ (Ω ⊆ Θ ⊆ R²)"]
  B --> C["广义 Green 第三恒等式"]
  C --> D["离散得到 DVGC 坐标 φ_i (顶点), ψ_j (边法向)"]
  D --> E["目标笼子顶点/法向 + 边长缩放 s_j"]
  E --> F["变形结果"]
  B -. "Θ=Ω → HC; Θ→R² → GC" .-> F
```

关键设计：

1. **区域广义的 Green 第三恒等式与 DVGC 坐标**。设 $$G_\Theta$$ 是区域 $$\Theta$$ 上的 Green 函数，即 $$G_\Theta(\cdot,\eta)$$ 减去基本解 $$\Phi(\xi,\eta)=\tfrac{1}{2\pi}\log\lVert\xi-\eta\rVert$$ 后在 $$\Theta$$ 内调和，并在 $$\partial\Theta$$ 上为零。对 $$\Omega\subseteq\Theta$$ 内的调和函数 $$u$$，作者证明 $$u(\eta)=\int_{\partial\Omega}u\,\tfrac{\partial G_\Theta}{\partial n}\,d\sigma-\int_{\partial\Omega}G_\Theta\,\tfrac{\partial u}{\partial n}\,d\sigma$$（补充材料给了分布论和 ε-δ 两种证明）。取 $$u(\eta)=\eta$$，在笼子上离散，得到 $$\eta=\sum_i\phi_i(\eta)v_i+\sum_j\psi_j(\eta)n_j$$，其中顶点坐标 $$\phi_i$$ 是分片线性帽函数乘 $$\partial G_\Theta/\partial n$$ 在相邻边上的积分，法向坐标 $$\psi_j=-\int_{f_j}G_\Theta\,d\sigma$$。变形时代入目标笼子的顶点和法向，并沿用 GC 的边长比 $$s_j$$ 保证尺度不变。这样线性重现是由恒等式自然保证的。

2. **两个极端情形的理论统一**。当 $$\Theta=\Omega$$ 时，Green 函数在笼子边界上恒为零，于是所有法向坐标 $$\psi_j\equiv 0$$；顶点坐标恰好是以帽函数为边界值的调和函数，由 Dirichlet 问题解的唯一性可知 DVGC 与 HC 完全等价。当 $$\Theta$$ 是半径 $$R$$ 的圆盘且 $$R\to\infty$$ 时，$$G_R=\Phi-\tfrac{1}{2\pi}\log R+O(R^{-2})$$，顶点坐标收敛到 GC 的顶点坐标；法向坐标多出一项 $$\tfrac{\lVert f_j\rVert}{2\pi}\log R$$，但它在变形公式里乘上 $$s_j\tilde n_j$$ 后对一个闭合目标笼子求和恰好为零，所以变形结果逐点收敛到 GC。因此让 $$\Theta$$ 从 $$\Omega$$ 逐步扩张到 $$\mathbb{R}^2$$，就能得到从 HC 过渡到 GC 的一族变形效果。

3. **圆盘区域的闭式解**。圆盘 $$B_R(0)$$ 的 Green 函数可用镜像法写出解析式，比基本解多一个与 $$\lVert\xi\rVert^2\lVert\eta\rVert^2-2R^2(\xi\cdot\eta)+R^4$$ 有关的对数项。把边参数化为 $$\xi(t)=a+tb$$ 后，积分里出现的都是关于 $$t$$ 的二次多项式 $$Q(t)$$（到 $$\eta$$ 的距离平方）和 $$S(t)$$（镜像项）。利用 $$\int\log Q\,dt$$ 与 $$\int\tfrac{pt+q}{Q}\,dt$$ 的初等原函数（对数加反正切），$$\phi_i$$ 和 $$\psi_j$$ 都写成了闭式表达，不需要数值积分。GC 的计算正是其中只取第一项的子集。

4. **矩形区域的半解析计算**。圆盘不适合长宽差异很大的笼子：即便取包住笼子的最小圆，区域也远大于笼子，结果几乎等同 GC。为此作者使用矩形区域的 Green 函数，它可写成二重 Fourier 正弦级数。实现上截断到 $$m=n=500$$ 项，用 96 点 Gauss-Legendre 求积计算坐标，并对相邻像素的坐标加一个小高斯核以防走样。

## 实验结果

实验都在 2D 图像/草图上进行，同一对源笼子和目标笼子下比较 HC、GC 与不同区域大小的 DVGC，主要是定性对比。量化部分是圆盘情形 6 个例子的运行时间（单位秒，2.40 GHz Intel CPU 笔记本）。HC 用图像网格上的五点有限差分求解，GC 与本文都用闭式解；$$\lvert V\rvert$$ 是笼子顶点数，$$\lvert P\rvert$$ 是需要计算的像素数。

| 例子 | 笼子顶点数 | 计算像素数 | HC | GC | 本文 |
|------|-----------|-----------|-----|-----|------|
| 1 | 13 | 1.14×10⁶ | 5.40 | 2.99 | 7.97 |
| 2 | 26 | 4.14×10⁵ | 2.40 | 1.98 | 5.81 |
| 3 | 24 | 5.54×10⁵ | 3.27 | 2.42 | 7.16 |
| 4 | 16 | 2.37×10⁵ | 1.46 | 0.70 | 1.21 |
| 5（草图） | 16 | 7.22×10⁴ | 1.32 | 0.14 | 0.34 |
| 6 | 7 | 2.86×10⁵ | 1.89 | 0.36 | 1.11 |

本文是边界积分方法，只需在关心的点上求值。在草图例子里只算笔画上的点，所以比 HC 快；需要逐像素计算的例子里，HC 能直接利用图像网格离散，本文反而更慢。

定性结果：随圆盘半径 $$R$$ 增大，变形从接近 HC（紧贴笼子但有折痕、剪切）逐渐过渡到接近 GC（平滑保形但偏离笼子），中间半径能在两者之间取得平衡。对非凸的月牙形笼子，凸的圆盘区域使凸边界附近更像 HC、凹边界附近更像 GC；HC 在这个例子里会产生明显剪切，把笑脸扭坏，DVGC 则保持了形状，同时比 GC 更贴近目标笼子。矩形区域方面，当最小包围矩形恰好等于笼子区域时，DVGC 的结果与 HC 几乎一致，在实验上验证了 $$\Theta=\Omega$$ 时退化为 HC 的定理。在塔形例子中，HC 在笼子弯折处产生大块尖锐形状，GC 偏离目标笼子较远，DVGC 避开了两者的问题。矩形情形依赖数值积分，最慢的例子约 31 秒。补充材料还和 MVC、双调和坐标做了对比。

## 亮点与局限

- 亮点：
  - 理论上干净地统一了 HC 与 GC：两者分别是 $$\Theta=\Omega$$ 和 $$\Theta=\mathbb{R}^2$$ 的特例，并给出了严格证明，包括 $$\log R$$ 发散项在闭合笼子上相互抵消的论证；
  - 把"Green 函数的定义域"变成了一个直观的连续控制参数，同一对笼子就能调出从"贴合笼子"到"局部保形"的一系列效果；
  - 圆盘区域有闭式解，实现简单，计算量只比 GC 多一个镜像项；
  - 边界积分形式只需在目标点上求值，不必像 HC 那样离散整个笼子内部。

- 局限：
  - 目前只做了 2D。理论可推广到 3D，但三角网格笼子上的闭式坐标推导并不容易；
  - 只有圆盘有闭式解。矩形需要截断级数加数值积分，存在时间与精度的折中，其他形状的区域更难算；
  - 实验以定性展示为主，没有量化"贴合度"或"保形程度"的指标，区域大小也靠人工挑选；
  - 逐像素计算时并不比基于网格的 HC 快。

## 延伸思考

这篇工作和 Walk on Stars 等蒙特卡洛 PDE 方法都利用了"换一个区域的 Green 函数"这一思路，但目的不同：后者为了求解 PDE，本文则把区域当作造型参数。一个自然的方向是用蒙特卡洛或边界元方法计算任意形状区域的 Green 函数，从而摆脱"只有圆盘、矩形可算"的限制，例如让区域贴着笼子做局部膨胀，实现空间上可变的 HC/GC 混合。另一个值得追问的问题是能否把区域大小或形状当作优化变量，按用户期望自动选取，而不是人工调参。月牙形例子已经表明，区域的凸性会在笼子的不同部位产生不同的偏向，这暗示区域形状本身就带有局部控制能力。往 3D 推广时，作者之前做的 Bézier 面片 Green 坐标、各向异性 Green 坐标等工作可以和本文的"区域维度"结合，问题在于如何保持闭式解和计算效率。
