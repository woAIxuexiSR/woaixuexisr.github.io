---
title: "Differentiable Rendering for Specular Materials via Projected Specular Manifolds"
authors:
  - "Ruizeng Li"
  - "Peiqi Wang"
  - "Beibei Wang"
  - "Ligang Liu"
category: "Rendering"
track: "Journal"
source: "author-page"
institution:
  - "University of Science and Technology of China"
  - "Laoshan Laboratory"
  - "Nanjing University"
tags:
  - "Differentiable Rendering"
  - "Specular Manifold"
  - "Inverse Rendering"
  - "Warped-Area Reparameterization"
  - "Boundary Integral"
links:
  paper: "https://doi.org/10.1145/3842514"
  project: "https://rhythm25.github.io/PSMpage/"
  code: "https://github.com/Rhythm25/PSM"
---

## 一句话总结
提出"投影镜面流形"（Projected Specular Manifold, PSM），把镜面 BSDF 中 Dirac delta 约束下的光路积分投影到镜面物体的参考曲面上，再用 warped-area 重参数化加一个直接插值的速度场，首次在完美镜面/折射材质下正确计算几何不连续带来的边界积分，并推广到 glossy 材质以降低导数噪声。

## 研究背景
- 领域现状：基于物理的可微渲染要对辐射量求场景参数的导数，难点在于不连续性。对遮挡引起的不连续，已有边界采样（edge sampling、PSDR、projective sampling）和重参数化（WAS、walk-on-spheres）两大类成熟方案，但它们都假设 BSDF 连续。
- 核心痛点：完美镜面反射/折射的 BSDF 含 delta 函数，把路径积分限制在由几何约束隐式定义的镜面流形上。已有处理镜面的方法（attached sampling、EPSM、可微光子映射 DPM）只能算内部积分，算不了边界积分；而镜面流形没有显式位置，物体边界、法向不连续边和遮挡边在流形上对应的不连续曲线无法直接定位。
- 本文 idea：镜面流形本身是二维的，可以把它"投影"成镜面物体参考曲面上的一个子区域（PSM）。这样不必精确找到不连续曲线，用 warped-area 重参数化把边界积分转成曲面上的面积分即可；所需的速度场则利用"镜面路径上各顶点到自身物体边界的距离和速度都已知"这一点直接插值得到。

## 方法
**整体框架**：从两次反弹（相机→漫反射点→镜面点→光源）出发，delta 函数把双重积分降成镜面流形上的单重积分；把该流形定义为镜面参考曲面 $$\mathcal{B}_s$$ 上能经半向量约束连到光源的点集，即 PSM $$\mathcal{S}_p$$。导数分成可由自动微分直接算的内部项和 PSM 上的边界项，边界项再按不连续类型分别处理：流形边界（物体边界、法向不连续边）用直接插值速度场，遮挡边界沿用 WAS 的采样插值。最后推广到多段镜面链、一般路径积分（单向/双向估计器）以及 glossy BSDF。

```mermaid
flowchart LR
  A["镜面路径<br/>delta 约束"] --> B["投影到镜面参考曲面<br/>得到 PSM"]
  B --> C["内部积分<br/>自动微分"]
  B --> D["流形边界<br/>直接插值速度场"]
  B --> E["遮挡边界<br/>PSM 上的 WAS 采样"]
  D --> F["散度定理<br/>边界积分转面积分"]
  E --> F
  C --> G["完整导数"]
  F --> G
```

**关键设计**：

1. **投影镜面流形 PSM**。材质形式（material-form）积分里，镜面点 $$\boldsymbol{p}_2 \in \mathcal{B}_s$$ 和光源点 $$\boldsymbol{p}_3 \in \mathcal{B}_e$$ 受二维半向量约束 $$\boldsymbol{h} = \boldsymbol{h}_0$$ 绑定，于是流形可等价表示为 $$\mathcal{B}_s$$ 上的子集 $$\mathcal{S}_p$$：在其内部被积函数取约束路径的贡献，外部为 0，换元的雅可比恰为 1。这样积分域变成固定的参考曲面，不连续曲线 $$\Delta\mathcal{S}_p$$ 分三类：镜面物体自身的边界 $$\Delta\mathcal{S}_p^s$$、光源（或下一物体）边界投影过来的 $$\Delta\mathcal{S}_p^e$$，以及遮挡边界 $$\partial\mathcal{S}_p^{wa}$$。后两类无法用 material-form 重参数化消掉，因为它们由多个物体在几何约束下共同决定。

2. **直接插值的速度场（流形边界）**。用散度定理把边界积分写成 $$\int_{\mathcal{S}_p} \nabla\cdot(\hat{F}\boldsymbol{v}_m)\,dA$$，需要一个光滑速度场 $$\boldsymbol{v}_m$$，在 $$\Delta\mathcal{S}_p^s$$ 上为 0（参考曲面静止），在 $$\Delta\mathcal{S}_p^e$$ 上等于由约束求导得到的边界速度 $$\boldsymbol{v}_e$$。WAS 要靠在路径周围撒辅助射线做蒙特卡洛插值，是因为它不知道遮挡物在哪；而这里每条有效路径到两类流形边界的"远近"和对应速度都能直接算出。于是取 $$\boldsymbol{v}_m = w\,\boldsymbol{v}_e$$，权重 $$w = B^k(\boldsymbol{p},\Delta\mathcal{S}_p^s) / \left(B^k(\boldsymbol{p},\Delta\mathcal{S}_p^s) + B^k(\boldsymbol{p},\Delta\mathcal{S}_p^e)\right)$$，$$k=6$$。边界测试函数 $$B$$ 取三者最小值：到开放边界的距离（网格顶点预计算后插值）、到法向不连续边的距离、以及入射方向与法向的点积绝对值（衡量是否掠射到轮廓）。散度中的 $$\nabla w$$、$$\nabla\cdot\boldsymbol{v}_e$$ 都用自动微分得到，整个边界项每条路径只多几步计算。

3. **PSM 上的遮挡边界**。在 $$\boldsymbol{v}_m$$ 基础上叠加 WAS 风格的修正：遮挡区域内定义不连续速度 $$\boldsymbol{v}_{dis} = \boldsymbol{v}_{vis} - \boldsymbol{v}_m$$，再用 Xu 等人的空间变化核加权平滑。不同之处在于辅助样本要在 $$\mathcal{B}_s$$ 上采样，并按镜面约束追踪反射/折射射线，判断样本是否落在 PSM 内、是否被遮挡（遮挡可能发生在相机侧或光源侧，取第一个遮挡物的速度）。

4. **推广到长镜面链与 glossy BSDF**。多段镜面链把 PSM 定义在第一个镜面的参考曲面上，权重扩展为多物体的乘积形式。对 glossy 材质，先把对光源的积分换元到局部半向量半球 $$\mathcal{H}$$，再交换积分次序，让每个固定半向量 $$\boldsymbol{h}$$ 下的内层积分都是一个 PSM 问题。由于 $$\boldsymbol{h}$$ 被固定，链式法则里的 NDF 导数 $$\partial D/\partial \boldsymbol{h}$$ 不再出现。低粗糙度下这个导数和 $$D$$ 本身形状差异大，正是传统方法噪声的主要来源。代价是速度场权重带来的少量噪声，但它集中在流形边界附近。

## 实验结果
实现基于 CPU 版 PSDR-Enzyme（Xu et al. 2023），对比 WAS、Projective sampling、DPM、Attached sampling，以有限差分（FD）为参考。主实验选等时间误差对比（镜面场景，约 180 秒预算，误差为相对 FD 参考的 MAE）：

| 方法 | 平台 | MAE↓ |
|------|------|------|
| 本文 | CPU | 0.071 |
| WAS | CPU | 0.291 |
| Projective | GPU | 0.295 |
| DPM | GPU | 0.295 |
| Attached | GPU | 0.429 |

其他实验要点：
- 等样本数（256 spp）的几何导数对比：本文在镜面和 glossy 下都与 FD 吻合。WAS 只能处理 glossy；Projective 在短镜面路径上有部分导数、长路径失效；DPM 和 Attached 不能处理几何不连续。代价是速度更慢，例如 Cup 场景本文 541.1s，WAS 420.8s，GPU 上的 Projective 为 26.1s。
- 直接插值对比"采样式"速度场：采样式方案在 64 spp 下需 1024 个辅助样本（624s）才接近参考，本文只需 8.76s。
- glossy（Beckmann，$$\alpha=0.01$$）下：等时间噪声明显低于 WAS，也低于 antithetic sampling；Projective 噪声更低但丢失小高光区域的导数。该优势在 BDPT 下同样成立。
- 反向模式梯度回传到光源网格顶点，与 FD 基本一致。
- 逆渲染：在 40 个视角下优化镜面/glossy 物体形状，以及优化被镜面看到的遮挡物形状，只有本文能收敛到目标。额外演示了点光源位置优化和凸透镜折射率（IOR）的导数与优化，这两类参数以往通常被设为不可微。

## 亮点与局限
- 亮点：
  - 首次给出镜面 BSDF 下几何边界积分的可计算形式，补上了 EPSM/DPM 只能算内部积分的空缺。
  - "投影到参考曲面 + warped-area 重参数化"绕开了在隐式流形上定位不连续曲线的难题；直接插值速度场利用了镜面路径的已知信息，几乎不增加采样成本。
  - 同一框架顺带降低了 glossy 材质的导数噪声，并能处理点光源、IOR 这类 delta 相关参数。
- 局限：
  - 理论上无偏，但两类流形边界交汇处权重数值不稳定，实际有偏；场景中有很多细小镜面物体时误差可能较大。
  - 速度场和散度计算有额外开销，长镜面链的矩阵运算更重；基于 CPU 实现，比 GPU 基线慢一个数量级以上。
  - 只支持表面，不支持体渲染；形状优化只用了 Nicolet 等人的方法，高频反射/折射目标的匹配仍依赖更强的优化器（如最优传输）。

## 延伸思考
- 作者把改用边界采样或 walk-on-spheres 实现无偏版本留作未来工作。WoS 需要到边界的距离，而 PSM 上的边界测试函数 $$B$$ 只是"远近度量"，能否构造真正的距离函数是关键。
- PSM 选在镜面参考曲面而非光源上，是因为正向求交简单。对焦散类路径（光源侧更集中），反向定义是否有方差优势值得验证。
- 与 path guiding、可微光子映射结合，可以同时解决镜面焦散的前向采样效率和边界导数，适合透明物体重建、焦散设计（caustic design）这类逆问题。
- 该方法目前是 CPU + Enzyme 实现，移植到 Mitsuba 3/Dr.Jit 这类 GPU 框架后，速度劣势是否还存在，是落地的关键。
