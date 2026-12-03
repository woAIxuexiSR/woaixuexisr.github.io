---
title: "Diffusion Restore: Interactive Markov Chain Monte Carlo Light Transport"
authors:
  - "Sascha Holl"
  - "Gurprit Singh"
  - "Hans-Peter Seidel"
category: "Rendering"
track: "Conference"
source: "arxiv"
institution:
  - "Max Planck Institute for Informatics"
  - "Saarland University"
  - "AMD"
tags:
  - "Markov Chain Monte Carlo"
  - "Light Transport"
  - "Langevin Dynamics"
  - "Real-Time Rendering"
  - "GPU"
links:
  paper: "https://doi.org/10.1145/3829340.3842151"
---

## 一句话总结
在 Restore 连续时间 MCMC 框架里，把局部探索从 Metropolis-Hastings 换成不做 Metropolis 校正、带旋转漂移的非可逆 Langevin 扩散，并在 GPU 上实现，使 MCMC 光传输在 1/30 秒的交互帧预算下误差也低于路径追踪和此前所有 MCMC 方法。

（注：本笔记基于 arXiv 版全文，arXiv 版标题为 "Diffusion Restore: Real-Time Markov Chain Monte Carlo Light Transport"。）

## 研究背景
- 领域现状：光传输积分通常用蒙特卡洛估计，实时渲染几乎都建立在普通路径追踪（PT）之上，再配合自适应采样、降噪、超分辨率等后处理。MCMC 方法（如 Metropolis 光传输）能让采样集中在贡献大的区域，但一直主要用于离线渲染。
- 核心痛点：基于 MH 的方法因接受/拒绝步骤天然可逆，局部探索像随机游走，频繁回退；全局探索又依赖与目标密度无关的人工 "large step" 机制。作者此前提出的 Jump Restore 光传输（JRLT）用随目标密度变化的"杀死-重生"机制解决了全局探索，成为当前最优，但局部动力学仍是 MH，速度受可逆性拖累。
- 本文 idea：直接把扩散过程（Langevin SDE 的 Euler–Maruyama 离散）作为 Restore 的局部动力学，完全去掉 Metropolis 校正；再给漂移加一个反对称矩阵带来的旋转分量，让动力学非可逆、带"动量"，减少回退。离散化带来的不变性偏差由杀死率吸收，并对其近似给出理论偏差分析。

## 方法
**整体框架**：每个 GPU 线程维护一条"tour"（一次局部探索）。tour 从重生分布 $$\mu$$（本文用原始样本空间上的均匀分布）出生，按局部动力学（离散 Langevin 步）在原始样本空间（torus $$\mathbb{T}^d$$）上演化；每一步按持有率 $$h$$ 与杀死率 $$k$$ 抽两个指数时间，决定是继续走还是被杀死并在下一帧重生；每步把持有时间乘以 $$f/p$$ 原子累加到对应像素，最后由 resolve pass 用已完成 tour 数归一化输出图像。

```mermaid
flowchart LR
  A["从 μ 采样出生点"] --> B["计算 f、p 与像素索引"]
  B --> C["抽 Δτ1~Exp(h), Δτ2~Exp(k)"]
  C -->|"Δτ1 < Δτ2"| D["Langevin 局部步<br/>梯度漂移 + 旋转 + 高斯噪声"]
  C -->|"否则"| E["标记 killed<br/>tourCount+1"]
  D --> F["累加 Δτ·f/p 到像素"]
  E --> F
  F --> G["Resolve：按 k0/tourCount 归一化"]
  E -.下一帧.-> A
  D -.下一帧.-> B
```

**关键设计**

1. **Jump Restore 骨架与杀死率**。Jump Restore 过程的转移核是 $$\frac{h}{c}\kappa + \frac{k}{c}\mu$$（$$c = h + k$$），生成元为 $$A = L + kG$$。保证对目标分布 $$\pi$$ 不变的杀死率为 $$k^* = \frac{L^* p}{p} + \frac{u}{u_\lambda}\frac{k_0}{p}$$。当局部动力学本身就 $$\pi$$-不变时第一项为零；而离散 Langevin 不严格不变，$$L^* p$$ 是很贵的积分算子，交互帧率下算不起。作者干脆丢掉这一项，用 $$k = \frac{u}{u_\lambda}\frac{k_0}{p}$$。在 $$u$$ 为常数（均匀重生）时，偏差完全由 $$L^* p$$ 决定，即只取决于局部动力学离"自身不变"有多远。

2. **非可逆 Langevin 局部动力学**。SDE $$dY_t = b(Y_t)dt + \sigma(Y_t)dW_t$$ 以 $$\pi$$ 为不变分布的充要条件是漂移 $$b = (\Sigma + U)\nabla \ln p + \frac{\nabla\cdot\Sigma}{2}$$，其中 $$U$$ 反对称。$$U = 0$$ 时可逆，行为接近随机游走；$$U \neq 0$$ 时漂移获得绕模态旋转的分量，相当于引入动量，探索更有方向性。实现上取常数标量 $$\sigma$$，$$U$$ 由 2×2 旋转块组成对角块矩阵（因为路径采样子程序大多成对消耗随机数），强度由 $$\gamma$$ 控制。每步对每个二维块做：位置加上 $$\text{stddev}^2$$ 乘以得分（$$\nabla \ln p$$）、加上旋转后的得分、加上 $$\text{stddev}\cdot\xi$$ 高斯噪声，再在 torus 上取模回绕。梯度由 Slang 自动微分得到。

3. **偏差分析**。Euler–Maruyama 离散 $$\kappa(x,\cdot) = \mathcal{N}(x + \Delta t\, b(x), \Delta t\,\Sigma(x))$$ 只在 $$\Delta t \to 0^+$$ 时不变。取持有率 $$h = 1$$，由 Talay–Tubaro 弱误差展开 $$L^* p = \Delta t\, C^* p + O(\Delta t^2)$$。原始样本空间是紧的 torus，$$C^* p$$ 与 $$p$$ 有界，因此估计偏差为 $$O(\Delta t)$$。实验中取 $$\Delta t = 10^{-5}$$，偏差远小于 MC 方差。

4. **GPU 实现**。用 Slang 的 ray tracing 与 compute shader 实现，每帧发一次图像分辨率大小的 dispatch，tour 状态（Philox 随机数状态、当前点、像素索引、$$p$$、$$f/p$$、killed 标志）跨帧保存在全局 buffer 中；场景或相机变化时整体重新初始化。$$k_0 = p_\lambda / (m\Delta t)$$，使每条 tour 平均走 $$m = 64$$ 步。

## 实验结果
所有方法共用同一套路径采样例程，只在高层采样策略上不同；每帧采样数相同。分辨率 1024×768，误差在 100 次独立实现上平均，参考图为 PT 2^24 SPP，硬件为 RTX 4080 Super。主实验是 1/30 秒（30 FPS 单帧预算）等时间比较，下表摘取附录等时表中四种方法在各场景的误差（表注未写明具体误差指标，数值越低越好）：

| 场景 | PT | Metropolis Restore | MALA Restore | Diffusion Restore |
|------|----|----|----|----|
| Veach, Ajar | 0.0530 | 0.0091 | 0.0087 | **0.0073** |
| Swimming Pool | 0.0899 | 0.0239 | 0.0211 | **0.0200** |
| Torus | 0.5781 | 0.0570 | 0.0435 | **0.0397** |
| Transparent Machines | 0.0402 | 0.0071 | 0.0053 | **0.0048** |
| Glass of Water | 0.8173 | 0.3470 | 0.2933 | **0.2360** |
| Salle de Bain | 0.4383 | 0.1242 | 0.0862 | **0.0780** |
| Country Kitchen | 0.3133 | 0.1592 | 0.1502 | **0.1381** |

- 七个场景中 Diffusion Restore 都最低，相对 PT 误差大致降到 1/2 到 1/15；相对最强基线 MALA Restore 的提升在 5%~20% 左右，作者也承认短时间下某些场景的差距不大。
- 不带 Restore 的 Metropolis 和 MALA 在 1/30 秒时仍有明显偏差，部分场景（如 Transparent Machines、Kitchen、Glass）甚至不如 PT，原因是它们的全局发现机制需要先用 PT 做 bootstrap 估归一化常数。
- 偏差评估：渲染到 360 秒、2^18 SPP 时误差曲线仍持续下降、没有饱和，未观察到被偏差主导的阶段，所有方法最终 MSE 都低于 1e-5。
- 在全部状态空间（直接光与间接光）都用 MCMC 比只对间接光用 MCMC 效果更好。

## 亮点与局限
- 亮点：
  - 把"非可逆 + 无 Metropolis 校正"的 Langevin 动力学放进 Restore 框架，利用 Restore 的杀死机制替代 MH 的接受/拒绝来维持（近似）不变性，思路干净。
  - 对近似杀死率带来的偏差给出了 $$O(\Delta t)$$ 的理论刻画，并在长时间渲染中验证其可忽略。
  - 给出完整的 GPU 实现，首次让 MCMC 光传输在 30 FPS 预算下系统性地优于 PT，与 ReSTIR、降噪、超分等技术正交。
- 局限：
  - 方法严格说是有偏的（inexact MCMC），偏差只在实验场景中验证可忽略，没有对更极端的高频/高光场景给出保证。
  - 自研可微渲染器尚不支持纹理采样，材质只支持 PBRT-V4 的 conductor、dielectric、diffuse，光源只有面光源。
  - 实验只在静态相机的单帧收敛上量化；场景或相机一变就整体重置 tour，没有利用时域信息，交互视频对比留待后续发布的查看器。
  - 需要对原始样本空间坐标求梯度，每步开销高于纯 MH；步长、旋转强度、tour 长度等参数靠消融手调。

## 延伸思考
- 作者提到的两个方向值得跟进：设计更多形式的非可逆漂移 $$U$$；以及在交互场景里利用上一帧发现的模态来构造重生分布 $$\mu$$，例如用生成模型学习重生分布，这与路径引导（path guiding）和神经重要性采样的思路可以结合。
- 当前相机一动就丢弃全部 tour。如何像 ReSTIR 那样在时空上复用 tour 状态，同时维持不变性，是走向真正实时应用的关键问题。
- 1/30 秒、1024×768 下每像素样本很少，Diffusion Restore 输出与降噪器结合后的最终画质是否仍有优势，论文没有验证。
- 二阶或更高阶的 SDE 积分器（而非 Euler–Maruyama）能否在相同偏差下用更大步长，也是一个自然的追问。
