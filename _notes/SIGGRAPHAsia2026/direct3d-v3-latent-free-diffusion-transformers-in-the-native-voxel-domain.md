---
title: "Direct3D-V3: Latent-Free Diffusion Transformers in the Native Voxel Domain"
authors:
  - "Shuang Wu"
  - "Jiachen Qian"
  - "Youtian Lin"
  - "Feihu Zhang"
  - "Philip Torr"
  - "Yao Yao"
  - "Xun Cao"
category: "Neural & Generative"
track: "Journal"
source: "arxiv"
institution:
  - "Nanjing University"
  - "DreamTech"
  - "The University of Hong Kong"
  - "University of Oxford"
tags:
  - "Image-to-3D"
  - "Diffusion Transformer"
  - "Latent-Free Diffusion"
  - "SDF"
  - "3D Generation"
  - "Generative Reconstruction"
links:
  paper: "https://doi.org/10.1145/3842524"
  project: "https://dreamtechai.github.io/Direct3D-V3"
---

## 一句话总结

Direct3D-V3 彻底去掉 3D VAE，用"patch 级 + voxel 级"双粒度 DiT 直接在原生 SDF 体素网格上做 flow matching，配合隐式流形正则、渲染法线监督和相机预测分支，把单图生成 3D 网格推到 $$1536^3$$ 分辨率，并自然扩展到法线引导的生成式重建。

## 研究背景

- 领域现状：原生 3D 生成几乎都走 latent diffusion：先训练 VAE 把几何压进潜空间（vecset、triplane、稀疏体素等，如 CLAY、TripoSG、Direct3D、TRELLIS、Direct3D-S2），再在潜空间里训练扩散模型。近期工作主要在改进 VAE 和潜表示设计。
- 核心痛点：一是 VAE 重建本身就是信息瓶颈，编码时丢掉的细节扩散模型永远学不回来；二是两阶段目标不一致，VAE 为重建优化，扩散模型为分布匹配优化。图像领域已有 JiT、PixelDiT 等像素空间扩散的复兴，但 3D 的 SDF 体素稀疏、显存开销随分辨率立方增长、还要和 Marching Cubes 网格提取耦合，不能直接照搬；早期 SDF-Diffusion 只能做到 $$128^3$$。
- 本文 idea：直接在原始 SDF 体素上训练和采样 DiT。用表面稀疏 patch 加双粒度架构解决规模问题；用邻接体素的 Lipschitz 约束补上 VAE 解码器原本隐含的"流形先验"；既然输出就是 SDF，就能直接 Marching Cubes 出网格、渲染法线做监督，并在推理时做法线引导的重建。

## 方法

**整体框架**：沿用高分辨率 3D 生成常见的两阶段范式。第一阶段用一个 vecset DiT（按 Hunyuan3D 2.1 设置训练）快速生成低分辨率粗网格，只用来定位被表面占据的 patch 集合 $$\mathcal{S}$$。第二阶段是本文的 latent-free DiT：在这些稀疏 patch 上从高斯噪声出发，直接预测干净的截断 SDF 值；同时有一个相机分支回归条件图像的相机参数。

```mermaid
flowchart LR
  A[输入图像] --> B[DINOv2 图像 token]
  A --> C[第一阶段 VecSet DiT 粗网格]
  C --> D[表面 patch 索引 S]
  D --> E["稀疏 patch 上的噪声 SDF x_t"]
  E --> F[Patch-Level DiT 全局语义]
  B --> F
  F --> G[Voxel-Level DiT 局部细节]
  G --> H["干净 SDF 预测 x0"]
  F --> I[相机预测分支]
  B --> I
  H --> J[Marching Cubes 网格]
```

**关键设计**：

1. **原生体素域的 flow matching**：形状表示为截断 SDF 体素网格（截断阈值 1/64），按 $$p^3$$（默认 $$p=8$$）切成不重叠 patch，只对表面附近 patch 计算，序列长度 $$\lvert \mathcal{S} \rvert \ll (R/p)^3$$。训练采用线性插值路径 $$x_t = t\,x_0 + (1-t)\,\epsilon$$，按 JiT 的 $$x_0$$-prediction 方式让网络直接输出干净 SDF $$\hat{x}_0 = f_\theta(x_t, t, c)$$，再换算成速度 $$\hat{v}_t = (\hat{x}_0 - x_t)/(1-t)$$ 计算 flow matching 损失。作者刻意选最朴素的 SDF 体素表示，用来检验"不靠复杂表示设计，latent-free 也能追平 latent 方法"这一假设。

2. **双粒度 DiT**：patch 尺寸大时每个 token 维度是 $$p^3$$，单个 DiT 难以兼顾全局语义和细节；直接按体素做注意力又算不起。借鉴 DDT / PixelDiT 的频率解耦思路：
   - Patch-Level DiT（17 个 block，隐层 1536）在 patch token 上做自注意力、对 DINOv2 图像特征做交叉注意力，负责整体结构；
   - Voxel-Level DiT（2 个 block，体素隐层 $$D_v=8$$）把每个 SDF 标量投影成体素 token，用 patch 级输出预测逐体素的 AdaLN 调制参数；自注意力前先把 patch 内 $$p^3$$ 个体素 token 聚合成一个紧凑 token，算完再展开回去，以保持轻量。
   所有自注意力都用 3D 移位窗口注意力。整个模型是纯 Transformer，不依赖稀疏 3D 卷积库。

3. **隐式流形正则（IMR）**：VAE 解码器在训练中学到了"合法 SDF 场"的局部结构，即使潜码有噪声也常能解出无洞的表面；latent-free DiT 没有这个先验，SDF 上的小误差就会让 Marching Cubes 出现孔洞和非水密区域。作者发现 Eikonal 约束和截断 SDF 的真实分布冲突，会导致训练不稳甚至崩溃，于是改用离散 Lipschitz 约束：相邻体素的 SDF 差不应超过一个体素长度 $$\eta$$，损失为 $$\mathcal{L}_{imr} = \frac{1}{\lvert \mathcal{N} \rvert}\sum_{(i,j)\in\mathcal{N}} [\,\lvert \hat{X}_i - \hat{X}_j \rvert - \eta\,]_+^2$$，只惩罚突变，不限制合法变化。

4. **原生几何监督与相机分支**：因为输出就是 SDF，训练时可以对预测 $$\hat{x}_0$$ 做可微稀疏 Marching Cubes，用 Nvdiffrast 在随机相机下渲染法线图，和 GT 网格法线做 L1 损失。Hi3DGen 也做过法线监督，但它要先过 VAE 解码，只能到 $$256^3$$；本文直接在 $$1536^3$$ 上可行。相机分支用一个可学习 token 先后对 patch 特征和图像 token 做交叉注意力，再用 MLP 回归物体中心的 look-at 相机参数（方位角正余弦、俯仰角、对数距离、对数 tan FOV、主点偏移），用 L1 监督，作为辅助任务促使 DiT 学到图像到 3D 的对应关系。总损失为 $$\mathcal{L} = \mathcal{L}_{fm} + \lambda_{imr}\mathcal{L}_{imr} + \lambda_{geo}\mathcal{L}_{geo} + \lambda_{cam}\mathcal{L}_{cam}$$。训练采用 $$256^3 \to 512^3 \to 1024^3 \to 1536^3$$ 的渐进式分辨率方案。

**应用：生成式重建**。推理时用 Lotus-2 预测输入图的法线图，并取前景 mask。进入早期采样窗口（$$t < t_1 = 0.8$$）时，先固定几何、只优化相机，让渲染 mask 对齐输入 mask（50 步）；之后每个采样步都对 DiT 预测的干净 SDF 做 100 步梯度下降，让 mask 内渲染法线贴近预测法线，再按 flow matching 的线性路径重新加噪交回采样器。这样可见面由观测驱动修正，不可见部分由生成先验补全。因为优化变量就是 SDF 本身，不必每步都过一遍 VAE 解码器。

## 实验结果

主实验是单图生成 3D，在 102 张真实照片、网络图片和 AI 生成图上，用 Uni3D 和 ULIP-2 衡量输入图与生成形状在预训练 3D 特征空间中的一致性（越高越好）：

| 方法 | Uni3D ↑ | ULIP-2 ↑ |
|------|---------|----------|
| Michelangelo | 0.3404 | 0.3605 |
| Hunyuan3D 2.1 | 0.4187 | 0.4424 |
| Direct3D-S2 | 0.4190 | 0.4485 |
| UltraShape | 0.4185 | 0.4510 |
| TRELLIS2 | 0.4172 | 0.4405 |
| 本文（Objaverse-XL 320K） | 0.4198 | 0.4535 |
| 本文（再加约 200K 私有网格） | 0.4224 | 0.4547 |

数值差距很小，作者也承认这两个指标主要反映语义对齐，测不出几何精度。在 1~5 分的用户研究中，本文几何质量平均 4.66、图像-几何一致性 4.43，均为最高；第二名 TRELLIS2 分别为 3.81 和 3.65。

其他实验：

- **GSO 单视图生成式重建**：本文 CD 0.0131、F1@0.95 为 0.9600、F1@0.99 为 0.6043，三项最佳；Volume IoU 0.3815，略低于 TRELLIS2 的 0.3884。对比方法还有 TRELLIS、CUPID、ReconViaGen。作者还把方法扩展到多视图输入（拼接多视图 DINOv2 token，微调 20K 步），在 Tanks and Temples 场景上只给了定性对比。
- **核心组件消融**（$$256^3$$，留出的 Objaverse-XL 子集，Normal-FID）：只用 Patch DiT 为 92.96；加 Voxel DiT 降到 75.80；再加 IMR 为 73.24；再加法线监督为 68.97。
- **IMR 对孔洞的作用**：平均边界边数在 $$256^3$$ 下从 2,462 降到 196，在 $$1024^3$$ 下从 25,353 降到 898，剩余的小开口用常规补洞后处理即可封闭。
- **patch 尺寸**：$$p=4/8/12$$ 的 Normal-FID 依次为 57.63 / 68.97 / 76.21。patch 越小越好，但序列更长、开销更大，默认取 8。
- **第一阶段来源**（$$512^3$$）：dense latent-free DiT 为 80.61，Hunyuan3D 2.1 为 80.43，本文的 VecSet DiT 为 76.62，说明第二阶段对表面索引来源不太敏感。

## 亮点与局限

- 亮点：
  - 直接挑战"3D 生成必须先压潜空间"的默认前提，用最朴素的 SDF 体素表示做到 $$1536^3$$，并在语义指标和用户研究上不输最新的 latent 方法。
  - IMR 用一个简单的离散 Lipschitz 约束补回 VAE 解码器的隐式流形先验，边界边数降了一到两个数量级，针对性强。
  - SDF 原生输出让法线渲染监督和测试时几何优化都不再受 VAE 解码的显存限制，生成和重建共用同一个模型。
  - 纯 Transformer 架构，不依赖稀疏卷积基础设施，工程上更简单。
- 局限：
  - 仍依赖第一阶段提供表面 patch 索引，这一阶段本身是 latent 模型（VecSet DiT），所以"latent-free"只覆盖第二阶段。作者也指出，如果索引漏掉了图像中可见的结构，法线引导会过度更新 SDF，让网格扭曲，尤其在细结构和模糊轮廓处。
  - 只生成几何，纹理、材质、PBR 留给后续工作。
  - 主表中 Uni3D / ULIP-2 的差距都在千分位，几何质量优势主要靠用户研究和定性图支撑；消融只在 $$256^3$$ / $$512^3$$ 上做，最高分辨率下各模块的贡献没有单独量化。
  - IMR 之后网格仍不完全水密，需要后处理补洞。

## 延伸思考

- 这是图像领域"回到像素空间"（JiT、PixelDiT、DeCo）在 3D 的对应工作。核心观察是 3D 表面天然稀疏，所以"patch 语义 + 局部细节"的双粒度设计比在图像上更划算。
- 第一阶段若也换成 latent-free 的稀疏结构预测（文中 dense $$64^3$$ 索引预测器已接近默认方案），就能得到端到端无 VAE 的流水线，值得关注。
- 作者提出往体素里加颜色或材质通道来做几何与外观联合生成，这和 TRELLIS2 的 O-Voxel 走的是同一个方向。不同之处在于本文不经过编码器，难点会是不同通道的训练稳定性和一致性。
- 生成式重建的"采样中途优化 $$\hat{x}_0$$ 再重新加噪"类似 DPS 等扩散后验采样思路。由于优化变量是显式 SDF，同样可以接入深度、多视图光度等其他可微观测。
