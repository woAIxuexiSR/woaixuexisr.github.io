---
title: "UltraTex: Unleashing 2K Multi-View Diffusion for 3D Texturing"
authors:
  - "Yibo Zhang"
  - "Ze Yuan"
  - "Nan Cao"
  - "Li Zhang"
  - "Yanpei Cao"
  - "Yuanchen Guo"
  - "Rui Ma"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "Jilin University"
  - "Shanghai Innovation Institute"
  - "The University of Hong Kong"
  - "Tongji University"
  - "Fudan University"
  - "VAST"
tags:
  - "3D Texturing"
  - "Multi-View Diffusion"
  - "Diffusion Model"
  - "Sparse Attention"
  - "Token Dropping"
links:
  paper: "https://doi.org/10.1145/3829340.3842299"
  project: "https://yiboz2001.github.io/UltraTex"
  code: "https://github.com/yiboz2001/UltraTex"
---
## 一句话总结

UltraTex 基于 FLUX 把图像引导的多视图扩散 3D 纹理生成推到 2048×2048 分辨率：在 DiT 之前丢掉背景 token，再对剩下的前景序列做块稀疏注意力，并配合前景感知的 VAE 解码，训练提速 20.6×–91.1×，端到端推理提速 22.3×–74.6×。

## 研究背景

- 领域现状：多视图扩散已是图像引导 3D 纹理生成的主流做法。方法借用预训练文生图或视频扩散模型的先验，在几何条件下生成多视图图像，再把它们反投影到网格表面。代表工作有 Hunyuan3D 2.1、LumiTex、UniTEX、Step1X-3D 等。
- 核心痛点：现有方法的工作分辨率通常只有 512 或 768，高分辨率参考图里的高频细节保不住，纹理容易发糊。直接升到 2048 时，目标噪声 token、几何条件 token 和参考图 token 拼成的统一序列有 $$6\times16384 + 6\times16384 + 16384 = 212992$$ 个 token，全注意力 DiT 在显存和时间上都撑不住。
- 本文 idea：以物体为中心的多视图渲染里有两类冗余。第一类是背景带来的序列冗余：前景往往只占画布的 5%–30%。第二类是前景 token 之间的注意力本身就很稀疏。针对这两点，分别在序列层面丢 token、在注意力层面做稀疏化，再在解码层面修补"只对前景去噪"带来的副作用。

## 方法

**整体框架**：以 FLUX（MM-DiT + Flow Matching）为骨干，采用 in-context 条件方式。参考图、六视图法线图和目标多视图 albedo 分别编码成 latent token 后拼接，只对目标 token 监督速度预测。在此基础上做三层优化：进 DiT 之前按几何掩码去掉背景 token；在保留下来的前景序列上使用 Top-K 块稀疏注意力；推理时只对前景去噪，并用前景感知的 VAE 解码得到 2K 多视图图像，最后反投影到网格上。

```mermaid
flowchart LR
  A["参考图 + 六视图法线图"] --> B[VAE 编码]
  B --> C["背景 Token 丢弃<br/>保留原 RoPE 索引"]
  C --> D["MM-DiT<br/>块稀疏注意力 Top-K"]
  D --> E[仅前景 Euler 更新]
  E --> F["背景替换为纯黑图的 latent"]
  F --> G[微调后的 VAE 解码器]
  G --> H[2K 多视图 albedo]
  H --> I[反投影到网格]
```

**关键设计**：

1. **背景 Token 丢弃（Background Token Dropping）**
   - 是什么：用渲染的 alpha 通道得到前景掩码，下采样到 token 网格并稍作膨胀，在进入 MM-DiT 之前直接删掉背景 token。六视图掩码同时作用于噪声目标 token 和几何条件 token，参考图用它自己的掩码。
   - 为什么可行：作者用预训练 FLUX 做了一个试验，删掉背景 token、只对不连续的部分序列去噪，仍能得到空间上合理的前景。这说明 DiT 靠 RoPE（旋转位置编码）理解空间布局，而不依赖 1D 序列是否连续。因此每个保留下来的 token 都带着原来的 RoPE 索引。
   - 怎么训练和推理：训练时先在完整 latent 上加噪，再按掩码 gather，损失只算前景，即 $$\mathcal{L}^{fg}_{FM} = \mathbb{E}\,\lVert \hat{v}^{fg}_\theta - \mathrm{Gather}_{M_{fg}}(\varepsilon - z_{tgt}) \rVert_2^2$$ 。推理时只对前景位置做 Euler 更新，背景一直保持初始高斯噪声。训练样本还按有效前景 token 数分桶，以减少数据并行时各卡的负载不均。

2. **块稀疏注意力（Block-Sparse Attention）**
   - 为什么需要：丢掉背景后，2K 分辨率下前景 token 之间的稠密注意力仍然占大头。作者在低分辨率的全注意力模型上可视化注意力图，发现双流块和单流块的注意力都明显稀疏。
   - 怎么做：把 Q、K、V 切成块，用块内均值池化后的 Q、K 算一个压缩分数矩阵 $$S_c = \mathrm{pool}(Q)\,\mathrm{pool}(K)^\top$$ 。每个查询块按行取 Top-K，保留 $$\lfloor \rho N_k \rfloor$$ 个键块，然后在选中的块上用未池化的原始 Q、K、V 做精确注意力。最终模型取保留比例 $$\rho = 0.2$$ 。

3. **前景感知 VAE 解码（Foreground-Aware VAE Decoding）**
   - 问题：只对前景去噪后，"干净前景 + 纯噪声背景"这种拼接 latent 直接送进 VAE 解码器，前景质量会明显下降。
   - 怎么做：分两步。第一步，用冻结的编码器编码一张纯黑 RGB 图，得到分布内的背景 latent，平铺到 2×3 网格上替换噪声背景。第二步，冻结 FLUX VAE 编码器，只微调解码器，重建损失只在前景像素上计算，用来纠正前景偏色。

4. **G-buffer TexVerse 数据集与训练**：数据基于 TexVerse 构建，经过筛选后包含 26.8 万多个资产，提供多视图 G-buffer、参考视图和多种光照下的着色图，最高 4096×4096。训练时只用法线图作几何条件，统一缩放到 2048。超过 85% 的资产前景占比落在 5%–30%。训练用 LoRA（rank 64）在 64 张 H200 上分三阶段进行：512 全注意力训 1 天，1024 全注意力训 8 天，2048 切到块稀疏注意力再训 9 天。

## 实验结果

主实验在 TexVerse 的 100 个未见测试物体上进行，分 Unshaded（albedo）、Shaded（与参考图同光照渲染）和 Relighting（随机环境贴图）三个赛道，每个赛道都在 32 个视角上与 GT 比较。Step1X-3D 和 UniTEX 的纹理烘焙了光照，所以不参与 Unshaded 赛道。下表摘取 Unshaded 和 Relighting 两个赛道：

| 方法 | Unshaded FID↓ | Unshaded CLIP-I↑ | Unshaded LPIPS↓ | Relighting FID↓ | Relighting CMMD↓ | Relighting LPIPS↓ |
|------|------|------|------|------|------|------|
| Step1X-3D | – | – | – | 160.7 | 0.600 | 0.154 |
| UniTEX | – | – | – | 133.4 | 0.458 | 0.113 |
| Hunyuan3D 2.1 | 153.48 | 0.908 | 0.136 | 126.0 | 0.409 | 0.117 |
| LumiTex | 147.31 | 0.914 | 0.138 | 114.5 | 0.316 | 0.105 |
| UltraTex | 125.13 | 0.929 | 0.082 | 96.4 | 0.333 | 0.062 |

UltraTex 在 FID、CLIP-I 和 LPIPS 上全面领先，LPIPS 的优势最大。CMMD 不是每项都最好：Unshaded 赛道上 UltraTex 为 0.810，优于 Hunyuan3D 2.1 的 1.150。Shaded 和 Relighting 赛道上 LumiTex 的 CMMD 略低。

其他实验：

- **效率**：在单张 H200 上以 2048 分辨率测试，前景占比为 10%–30% 时，BTD 加 $$\rho=20\%$$ 的稀疏注意力带来 20.6×–91.1× 的训练提速和 22.3×–74.6× 的端到端推理提速。不做背景丢弃的 Flash Attention 在训练中会超出 140 GB 显存上限（OOM）。
- **VAE 解码消融**（PSNR）：完整图像直接用 FLUX VAE 重建为 47.65。拼接噪声背景后降到 29.66。换成纯黑背景 latent 回升到 37.81，再微调解码器达到 50.26，SSIM 也最高。LPIPS 则是 FLUX 完整图像重建更低，0.0023 对比本文的 0.0038。
- **保留比例 ρ**：在低分辨率模型上测试，ρ 越小质量越差，ρ = 5% 时纹理明显退化。由于多数样本前景占比低于 30%，BTD 已经把序列压得很短，再降低 ρ 收益有限，因此选 20%。
- **测试时前景缩放（Test-Time Foreground Scaling）**：推理时可以调整前景在生成画面中占的面积，让前景占更多像素，为后续反投影提供更多纹理信息。
- 定性对比中还加入了 Meshy 6、Tripo v3.1 等商业模型。作者称 UltraTex 的局部高频细节更丰富。

## 亮点与局限

- 亮点：
  - 观察简单、收益直接。用显式几何掩码确定性地丢 token，不需要学习 token 重要性预测器，并且只在进 DiT 前丢一次，所有层都在短序列上运行。
  - 用试验验证了"RoPE 保留原索引即可维持空间理解"，为不连续序列上的去噪提供了依据。
  - 三层优化互相补足：序列层面去掉背景，注意力层面稀疏化，解码层面修补只对前景去噪带来的问题。
  - 发布 26.8 万资产、最高 4K 的 G-buffer 多视图数据集。
- 局限：
  - 作者承认的局限：高度重复的纹理图案容易失败；细节上限受 FLUX VAE 压缩 latent 限制；FLUX 的适用范围大约在 1K–2K，继续扩到 4K/8K 需要重新设计底座模型。
  - 提速倍数是相对不做背景丢弃的全序列基线、在常见前景占比下测得的。前景占比越大，收益越小。
  - ρ 的选择是在低分辨率模型上推理时替换注意力来验证的，没有直接在 2K 训练配置上做消融。
  - 评测集只有 100 个 TexVerse 物体，训练数据也来自 TexVerse，同分布评测可能对本文有利。
  - 生成的是 albedo，不预测 roughness/metallic 等 PBR 通道。着色评测统一用默认材质参数。

## 延伸思考

- 背景 token 丢弃本质上是"几何先验决定计算分配"。这个思路可以推广到 PBR 多通道生成、视频纹理或场景级纹理，任何有可靠掩码的条件生成都适用。
- 测试时前景缩放说明，多视图布局里每个视图占多大画面是一个可调的推理旋钮。后续可以考虑按视图难度或表面面积自适应分配 token 预算。
- 块稀疏注意力目前按块均值的点积选 Top-K。在多视图场景下，可以结合对极几何或网格对应关系先验地确定跨视图应关注哪些块，与这种数据驱动的选择方式互补。
- 作者指出的 VAE 瓶颈值得关注。到 2K 以上，纹理细节上限更多取决于 latent 压缩率而不是 DiT 本身，原生高分辨率 VAE 或像素空间细化可能是下一步。
