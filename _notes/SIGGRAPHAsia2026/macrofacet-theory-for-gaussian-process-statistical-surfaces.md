---
title: "Macrofacet Theory for Gaussian Process Statistical Surfaces"
authors:
  - "Minghao Huang"
  - "Yuang Cui"
  - "Beibei Wang"
  - "Lingqi Yan"
category: "Rendering"
track: "Journal"
source: "arxiv"
institution:
  - "UC Santa Barbara"
  - "Anhui Science and Technology University"
  - "Nanjing University"
  - "MBZUAI"
tags:
  - "Microfacet Theory"
  - "Microflake Theory"
  - "Gaussian Process"
  - "Implicit Surface"
  - "Participating Media"
  - "Volumetric Rendering"
links:
  paper: "https://doi.org/10.1145/3842571"
  code: "https://github.com/BakaSea/Macrofacet"
---
## 一句话总结
把微表面模型从微观尺度"拉伸"到宏观尺度，变成一个经典指数型参与介质，并在一个独立性假设下解析推导出其消光系数和相函数，使高斯过程隐式表面（GPIS）无需逐路径采样实现（realization）就能用任意体渲染算法渲染，在同等质量下比已有 GPIS 方法快一到两个数量级。

## 研究背景
- 领域现状：表面和体积在渲染中一直是两套体系。微表面理论描述粗糙表面，微片（microflake）理论描述各向异性介质，Dupuy 等人曾把微表面解释为各向异性介质，但只停留在微观尺度且仍受高度场假设限制。Seyb 等人 [2024] 和 Xu 等人 [2025] 用高斯过程隐式表面（高斯过程的零水平集）统一表示表面、体积和介于两者之间的"模糊"外观。
- 核心痛点：渲染 GPIS 要对每条路径现场生成高斯过程的实现，并用 ray marching 找零交点。完整条件化的代价是 $$O(m^3)$$（$$m$$ 为路径步数），Renewal/Renewal+ 模型和稀疏卷积噪声虽降低了代价，但仍要大量实现与暴力步进，收敛慢，也难以集成进现有渲染器。
- 本文 idea：作者观察到 Beckmann 微表面模型本质上就是 $$xy$$ 平面上的二维高斯过程（SE 核），只是忽略了沿宏观法线（$$z$$ 轴）的相关性；放到三维里，它就是 $$l_z = \infty$$ 的"完全各向异性"GPIS。微表面理论靠高度分布、NDF 和遮蔽函数做统计描述而不需要实现，于是作者用同样的统计视角描述一般三维 GPIS，称之为 Gaussian Process Statistical Surface（GPSS），并把它表示成经典指数型参与介质。

## 方法
**整体框架**：先把宏观表面沿几何法线上下各拉伸 $$3\sigma$$ 形成一个壳层体积，微表面变成壳内漂浮的微片，高度 $$h$$ 映射为 SDF 值 $$f$$；然后分两种情况给出该介质的消光系数和相函数：高度场情形（对应完全各向异性 GPSS）直接沿用 Smith 微表面公式，一般情形（$$l_z$$ 有限，存在孔洞和重叠）在独立性假设下解析推导。最终用 null-scattering 等标准体渲染方法渲染。

```mermaid
flowchart LR
  A["宏观表面 + 高度方差 σ²"] --> B["沿法线拉伸 ±3σ 成壳层体积"]
  B --> C["微表面 → 壳内微片<br/>高度 h → SDF f"]
  C --> D{"l_z 是否无穷"}
  D -->|"是"| E["高度场 macrofacet<br/>Smith Λ + 任意 NDF"]
  D -->|"否"| F["广义 macrofacet<br/>解析 σ_t 与 NDF"]
  E --> G["经典指数介质<br/>null-scattering 体渲染"]
  F --> G
```

**关键设计**

1. **高度场 macrofacet：微表面即完全各向异性 GPSS。** 高度分布取高斯 $$P_1(h)=\phi(h;0,\sigma^2)$$，因为高斯过程任意点的 SDF 分布就是高斯。壳层的密度为 $$\rho(f)=\phi(f;0,\sigma^2)/\Phi(f;0,\sigma^2)$$，投影面积为 $$\Lambda(\omega_o)\cos\theta_o$$，二者相乘就是消光系数。作者证明 Smith 遮蔽函数本身就是"射线从表面一点出发不被遮挡的概率"的极限，而 Smith 忽略起点与下一交点相关性后得到的消光系数正好等于这个壳层介质的消光系数，所以 Beckmann macrofacet 与 $$l_z=\infty$$ 的 GPSS 在透射率和相函数上一致。借助 Smith 假设，NDF 可以自由替换（例如用 GGX），艺术家调 NDF 即可，不必理解协方差核。当 $$\sigma \to 0$$ 时壳层退化为表面，外观回到普通微表面。

2. **广义 macrofacet 的消光系数。** 当 $$l_z$$ 有限时，沿同一竖线会有多个零交点，也会出现朝下的法线。作者把透射率写成微分方程，消光系数定义为"前面未被遮挡的条件下，在 $$\Delta t$$ 内被遮挡的条件概率"，即 SDF 在该区间由正变负且方向导数为负的概率。关键假设是：下一交点处的 SDF 和梯度与上一交点处的独立（Smith 假设的三维推广）。有了它，联合分布退化为 $$\phi(f;0,\sigma^2)\,\phi(g;(0,0,1)^\top,\sigma^2\,\mathrm{diag}(l_x^2,l_y^2,l_z^2)^{-1})$$，消光系数仍是"密度 × 投影面积"的形式，只是 Lambda 函数里多了一个 $$z$$ 轴"粗糙度" $$\alpha_z=\sqrt{2}\sigma/l_z$$；$$\alpha_z \to 0$$ 时退化为 Beckmann 的 Smith Lambda。这个假设让消光系数不再依赖射线起点，介质因而是经典指数型的。

3. **广义 NDF 与相函数。** 非高度场时法线分布在整个球面上，微表面理论里"微表面投影面积为 1"的等式不再成立。作者引入梯度分布函数（GDF），把它定义为面积加权的梯度分布 $$D_g(g)=t\,P(g)$$（$$t$$ 为梯度模长），对模长积分得到 $$D(\omega_m)=\int_0^\infty P(g)\,t^3\,\mathrm{d}t$$。代入"给定 $$f=0$$ 时的梯度高斯分布"，得到一个含 erfc 的闭式 NDF，$$\alpha_z \to 0$$ 时退化为 Beckmann NDF。数值验证显示：有符号投影面积等式仍成立（光不会穿透表面），vNDF 的归一化因子恰好等于消光系数里的投影面积，因此相函数保持互易，与微片理论一致。与 GPIS 生成的 vNDF 对比误差很小。

4. **采样。** 新 vNDF 含误差函数，无法直接用逆变换采样。目前用 Beckmann vNDF 重要性采样与以 $$-\omega_o$$ 为轴的均匀半球采样按比例 $$R$$ 混合。

## 实验结果
在 PBRT 中实现，CPU 为 Intel Core i9-9900K，体渲染用 null-scattering。与 GPIS 方法的对比都以 Xu 等人 [2025] 的收敛结果为参考，所以误差里还包含了独立性假设与 Renewal 系列假设不同带来的差异。

主实验选旋钮场景的等时对比（约 100 秒）：

| 方法 | spp | 时间 | MSE↓ |
|------|-----|------|------|
| Seyb et al. [2024] | 3 | 118s | 8.74e-3 |
| Xu et al. [2025] | 4 | 107s | 5.23e-3 |
| 本文 | 300 | 96s | 6.45e-4 |

其他实验：
- **与微表面一致性**：$$\sigma=0.01$$ 时，Beckmann macrofacet 在单次散射和多次散射（对照 Cui 等人 [2023] 的多次散射微表面）下都与 Beckmann 微表面吻合，粗糙度 0.1 到 1.0 均如此。GGX 版本同样吻合，只在模型边缘因壳层厚度不可忽略而有细微差异。
- **与 GPIS 外观一致性**：在不同方差与粗糙度组合下，广义 macrofacet 与各向同性 GPIS 外观相近。
- **空间变化核的龙场景**：等时约 22 分钟下，Seyb 等人只渲染了 1 spp，Xu 等人 14 spp，本文 750 spp；按 MSE 折算，本文相对 Seyb 的加速为 216.6× 到 419.5×，Xu 为 12.8× 到 17.8×。
- **等 spp（16 spp）**：本文 38 秒，Xu 等人 1320 秒，Seyb 等人 16979 秒，本文 MSE 也最低。
- **独立性假设的影响**：与真正的系综平均相比，差异只出现在高曲率区域。

## 亮点与局限
- 亮点：
  - 理论上把微表面模型、微片模型和 GPIS 串成一条线，说明以往微片化的微表面理论之所以只能处理高度场，是因为它们本质上是 $$l_z=\infty$$ 的二维 GPSS。
  - 完全不需要高斯过程的实现，任何经典指数介质渲染器都能直接用，实现简单，多次散射天然支持。
  - GDF 推导 NDF 的方法不依赖高斯过程，原则上可推广到其他随机过程隐式表面。
- 局限：
  - 独立性假设丢掉了"射线从上一交点出发"的信息，透射率随距离增大会偏离真实 GPSS，高曲率区域外观有差异。真实 GPSS 的透射率不满足乘性，本质上不是经典指数介质。
  - 广义 vNDF 没有精确的重要性采样，只能用混合采样近似。
  - 只处理了导体材质，介电材质留待后续。
  - 与 GPIS 的定量对比以 Xu 等人的收敛结果为参考，MSE 同时混入了噪声和模型假设差异，"更快"与"更准"不能完全分开解读。

## 延伸思考
- 作者提出可用非指数介质（Bitterli 等人、Jarabo 等人的工作）表达射线起点相关性，从而逼近 Renewal+ 甚至完整路径相关的外观，这是最自然的下一步。
- 壳层厚度由 $$3\sigma$$ 决定，方差大时这是一个真正的体积，能否与现有的体积降噪、实时体渲染技术结合，直接决定这类"表面-体积连续体"材质能否进入实时管线。
- GDF 视角也可能用于其他带孔洞、重叠的微几何，例如多孔材料或 Miller 等人 [2024] 基于马尔可夫过程的随机固体表示，值得对比两者在相关结构上的差异。
