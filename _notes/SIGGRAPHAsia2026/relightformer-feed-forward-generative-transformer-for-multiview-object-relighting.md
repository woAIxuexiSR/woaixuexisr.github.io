---
title: "RelightFormer: Feed-forward Generative Transformer for Multiview Object Relighting"
authors:
  - "Hejun Wang"
  - "Jinxi Li"
  - "Junwei Jiang"
  - "Shiwei Mao"
  - "Hu Cheng"
  - "Shouwang Huang"
  - "Bo Yang"
category: "Rendering"
track: "Conference"
source: "arxiv"
institution: "The Hong Kong Polytechnic University"
tags:
  - "Relighting"
  - "Diffusion Transformer"
  - "Flow Matching"
  - "Multi-View"
  - "Environment Map"
  - "Dataset"
links:
  paper: "https://doi.org/10.1145/3829340.3842292"
  project: "https://huggingface.co/vLAR/RelightFormer"
  code: "https://github.com/vLAR-group/RelightFormer"
---

## 一句话总结
把视频基础模型 Wan2.1 改造成一个前馈式生成 Transformer：输入任意数量的物体多视角图像和一张目标环境贴图，直接生成新光照下的图像，不做显式的几何/材质/光照分解；配套构建了 9 万物体、3.9 万种光照的 Laval Objaverse Dataset（LOD）。

## 研究背景
- 领域现状：物体重光照（relighting，在保持几何与材质不变的前提下改变光照）传统上走逆渲染路线：先从图像估计几何、反射率、光照，再用物理渲染在新光照下重渲。近来 Neural Gaffer、DiLightNet、IllumiNeRF 等用扩散模型直接以目标光照为条件生成重光照图，借助大数据先验，效果常超过逆渲染。
- 核心痛点：逆渲染本身病态（不同几何/材质组合可产生相同图像），且依赖逐场景长时间优化；生成式方法大多只处理单张图，或对多视角逐张独立处理，用不上多视角线索。少数多视角方法（如 LightSwitch、Reli3D）用 UNet 扩散模型把多视角信息沿通道维拼接，难以把全局光照与空间几何深度融合。
- 本文 idea：用大规模视频 DiT 作骨干，把多视角图像当作"无序帧"联合处理；用交叉注意力把环境贴图注入图像特征（类比渲染方程中对入射光的加权积分），并用基于相机的置换不变位置编码消除视频模型固有的时间顺序偏置。

## 方法
**整体框架**：参考图像、加噪的目标图像潜变量和环境贴图分别经 VAE 编码、叠加 Plücker 射线嵌入后切块成 token。参考 token 与噪声 token 沿序列维拼接，在每个 DiT 块中并行走两条注意力支路：多视角自注意力（几何感知注意力 GTA + PRoPE）和光照交叉注意力，两路输出相加后过 FFN。最后丢弃参考 token，用噪声 token 预测 rectified flow matching 的速度场，ODE 求解得到重光照图像。

```mermaid
flowchart LR
  A["多视角参考图像"] --> E1["VAE 编码 + 射线嵌入 + 切块"]
  N["噪声潜变量 z_t"] --> E2["射线嵌入 + 切块"]
  L["目标环境贴图<br/>log / LDR 两种色调映射"] --> E3["VAE 编码 + 射线嵌入 + 切块"]
  E1 --> C["序列拼接: 参考 token + 噪声 token"]
  E2 --> C
  C --> S["多视角自注意力<br/>GTA + PRoPE"]
  C --> X["光照交叉注意力<br/>Q=图像 token, K/V=光照 token"]
  E3 --> X
  S --> P["相加 → FFN<br/>× N 个 DiT 块"]
  X --> P
  P --> O["丢弃参考 token<br/>预测速度场 → 重光照图像"]
```

**关键设计**：

1. **潜空间光照模块（Latent Illumination Module）**
   - 是什么：每个 DiT 块里加一条交叉注意力支路，图像 token 作 query，环境贴图 token 作 key/value，结果与多视角自注意力的输出相加：$$x^{\text{cond}}_{t,\ell} = \text{GTA}(x^{\text{image}}_{t,\ell}) + \text{CrossAttn}(x^{\text{image}}_{t,\ell}; x^{\text{illum}})$$ 。
   - 为什么：作者指出渲染方程 $$L_o(\omega_o) = \int_\Omega f(\omega_i,\omega_o) L_i(\omega_i)(\omega_i \cdot n)\, d\omega_i$$ 与注意力"对 value 加权求和"在形式上相似，注意力权重可以隐式学习 BSDF 与余弦项的乘积，决定每个入射方向对外观的贡献。另外，环境贴图定义在球面方向域，和图像像素坐标并不对齐，先前方法按通道拼接隐含了"空间对齐"假设，这是不成立的。
   - 怎么做：参照 LuxDiT，把 HDR 环境贴图分别做 LDR 映射（$$M_{\text{ldr}}=16$$）和对数映射（$$M_{\text{log}}=10000$$）以压缩数值范围，再用同一个 VAE 编码；环境贴图也加上射线嵌入，让 key 携带入射方向信息。

2. **置换不变的多视角编码**
   - 是什么：把 Wan2.1 中按帧序号计算的 RoPE 换成 PRoPE（Cameras as Relative Positional Encoding），在几何感知注意力 GTA 框架下，把每个 token 的变换矩阵拆成投影部分（由归一化相机投影矩阵构成）和二维 patch 坐标的 RoPE 部分。
   - 为什么：视频模型默认帧有时间顺序，而多视角图像是无序集合，每个视角在融合全局光照时应被平等对待。
   - 怎么做：位置编码只依赖相机配置和 patch 空间位置，与输入 token 的排列顺序无关，因此天然置换不变。

3. **射线嵌入与参考/目标拼接**
   - 相机内外参转成 Plücker 坐标射线图（方向 + 矩），经一个轻量网络投影后直接加到对应潜变量上，为参考图、目标图和环境贴图注入三维空间信息。
   - 参照 ReCamMaster，参考 token 与噪声 token 沿序列维拼接共同过 Transformer，输出时只保留后半段（目标视角）。

4. **LOD 数据集与训练策略**
   - 数据：从 Neural Gaffer 筛选过的 90,545 个 Objaverse 物体，配合 Laval 室内/室外 HDR 库，每张 HDR 做 16 种水平旋转增广，得到 39,008 种光照；每个物体随机取 16 张环境贴图（8 室内 + 8 室外），用 Blender Cycles 渲染 16 个训练视角、200 个验证/测试视角。物体、光照、视角三者严格划分，避免数据泄漏。
   - 训练：每次迭代随机采 1~16 张参考图，单个模型同时支持单视角和多视角；256×256 分辨率，4 张 H200 训练 80K 步，batch size 128。
   - 新视角重光照：原训练只监督输入视角，另做 20K 步后训练（输入 1~16 张参考图，监督 16 个目标视角），得到 RelightFormer-Post 变体。

## 实验结果
主实验：在 LOD 测试集上做不同输入视角数的重光照（每个子任务 7,248 对），对比生成式方法（DiLightNet、Neural Gaffer 及其在 LOD 上微调的版本）和多视角方法（LightSwitch、Reli3D）。单视角方法在多视角设置下逐张独立处理。

| 方法 | 单视角 PSNR↑ / LPIPS↓ | 16 视角 PSNR↑ / LPIPS↓ | 32 视角 PSNR↑ / LPIPS↓ |
|------|------|------|------|
| DiLightNet | 15.95 / 0.232 | 15.00 / 0.316 | 15.06 / 0.298 |
| Neural Gaffer | 17.78 / 0.116 | 17.85 / 0.116 | 17.78 / 0.122 |
| Neural Gaffer（LOD 微调） | 20.25 / **0.095** | 20.26 / 0.096 | 20.26 / 0.099 |
| LightSwitch | 16.56 / 0.235 | 16.52 / 0.220 | 16.49 / 0.219 |
| Reli3D | 15.54 / 0.254 | 15.70 / 0.248 | 15.75 / 0.247 |
| RelightFormer | **21.16** / 0.112 | **22.62** / **0.084** | **22.83** / **0.080** |

RelightFormer 的指标随参考视角增多单调变好（sPSNR 从 23.80 升到 25.07），而逐张处理的单视角方法基本不随视角数变化，说明模型确实从多视角中提取了几何线索。单视角下 LPIPS 略逊于微调后的 Neural Gaffer。

其他实验：
- **真实数据零样本（OLATverse，42 个物体）**：环境贴图重光照下 RelightFormer 四项指标都最好（PSNR 17.23，SSIM 0.964）；旋转点光源重光照下 PSNR 29.39 明显领先，但 SSIM 和 LPIPS 不如原版 Neural Gaffer（0.900 / 0.122 对 0.826 / 0.209），作者承认快速变化的高光下感知细节仍难处理。按材质分层，RelightFormer 在多数材质（含光泽、毛发类）上 PSNR 最高；塑料和石材上 PSNR 不及微调版 Neural Gaffer，半透明和植物类 PSNR 也略低于原版 Neural Gaffer，但半透明类的 sPSNR 仍是最高。
- **新视角重光照（Stanford-ORB）**：RelightFormer-Post 与前馈方法 Reli3D 用时相当（约 2 分钟），PSNR-H 20.99 对 20.26、LPIPS 0.061 对 0.077；先用 3DGS 重建新视角再重光照的组合（约 10 分钟）PSNR-H 达 23.25。Neural-PBIR 等逐场景优化方法质量更高（PSNR-H 26.01），但需 1~20 小时。
- **消融（32 视角，子集训练）**：按通道拼接光照 PSNR 20.95→20.10；只用固定单视角训练降到 14.87；训练视角 1~8 为 20.17；去掉置换不变编码降到 15.98，影响仅次于固定单视角训练。

## 亮点与局限
- 亮点：
  - 把"渲染方程积分 ≈ 交叉注意力加权求和"的类比落成具体模块，并用消融说明它优于通道拼接，解释清楚了环境贴图与图像空间不对齐的问题。
  - 用 PRoPE 替换帧序号 RoPE，让视频骨干变成真正的无序多视角模型；消融中去掉它掉点很多，证明这不是细枝末节。
  - 单个模型支持 1~32 视角，训练只见过最多 16 视角，测试 32 视角仍更好，泛化性强。
  - 数据集规模大且声明完全开源，对该方向有独立价值。
- 局限：
  - 训练和测试分辨率只有 256×256。
  - 方法只对输入视角重光照，新视角需额外后训练或借助 3DGS 重建；在 Stanford-ORB 上与逐场景优化方法仍有明显差距。
  - 不显式建模物理，点光源下强烈的视角相关高光与阴影的感知质量不稳定，部分材质（塑料、石材、半透明）的 PSNR 不如基线。
  - 主实验在自建数据集上进行，微调后的 Neural Gaffer 是唯一同数据训练的基线；LightSwitch 和 Reli3D 用原权重，比较时数据分布差异的影响难以剥离。
  - 消融在训练子集上进行，与完整模型的数字不能直接对照。

## 延伸思考
- 交叉注意力"近似渲染积分"目前只是形式类比，可以检查注意力权重是否真的呈现类似 BRDF 波瓣的分布，或加入物理先验（如法线、粗糙度辅助头）约束它。
- 作者提到下一步做场景级重光照和视频重光照。场景级时环境贴图不再是远场光照，近场光源与互反射会打破当前"全局一张环境贴图"的条件设定，是更难的部分。
- 与 DiffusionRenderer、UniRelight 等同样基于视频扩散模型的工作相比，本文完全跳过本征分解；两条路线（显式 G-buffer 中间量 vs. 端到端）在可控性和可编辑性上的取舍值得对比。
- 潜空间条件化便于加入文本等其他模态，可以考虑用文本描述光照来替代环境贴图。
