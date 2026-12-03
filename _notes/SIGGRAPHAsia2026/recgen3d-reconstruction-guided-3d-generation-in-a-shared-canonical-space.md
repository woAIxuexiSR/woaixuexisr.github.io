---
title: "RecGen3D: Reconstruction-Guided 3D Generation in a Shared Canonical Space"
authors:
  - "Zhisheng Huang"
  - "Jiahao Chen"
  - "Cheng Lin"
  - "Chenyu Hu"
  - "Hanzhuo Huang"
  - "Zhengming Yu"
  - "Mengfei Li"
  - "Yuheng Liu"
  - "Zekai Gu"
  - "Zibo Zhao"
  - "Yuan Liu"
  - "Xin Li"
  - "Wenping Wang"
category: "Reconstruction"
track: "Conference"
source: "arxiv"
institution:
  - "Texas A&M University"
  - "Macau University of Science and Technology"
  - "HKUST"
  - "ShanghaiTech University"
  - "University of California Irvine"
tags:
  - "Sparse-View Reconstruction"
  - "3D Generation"
  - "Diffusion Model"
  - "Feed-Forward Reconstruction"
  - "Canonical Space"
  - "Pose-Free Reconstruction"
links:
  paper: "https://doi.org/10.1145/3829340.3842324"
  code: "https://github.com/zsh523/RecGen3D"
---

## 一句话总结
把前馈重建模型 VGGT 的输出改造到物体规范坐标系，再用这份规范点云和多视角特征去条件化原生 3D 扩散生成器 Hunyuan3D-Omni，从少量无位姿图像得到既贴合输入、又补全不可见区域的高质量网格。

## 研究背景
- 领域现状：稀疏视角 3D 建模有两条路线。一条是 DUSt3R / VGGT 这类前馈重建，一次前向就能回归相机和点图，忠于输入；另一条是 TRELLIS、Hunyuan3D 这类原生 3D 扩散生成，带有强物体先验，几何细节丰富。
- 核心痛点：前馈重建只靠局部特征，遮挡区域残缺、没有表面拓扑；扩散生成则容易"幻觉"，偏离输入图像里的真实细节。已有融合方案中，VIST3A、Gen3R 让 2D 视频扩散输出可被 3D 重建解码，但仍受 2D 到 3D 抬升的表示鸿沟拖累；ReconViaGen 把重建特征隐式注入生成器，引导不够直接。两者融合还有两个具体障碍：回归与随机去噪的训练动态不同，联合训练难收敛；重建在相机相对坐标系里输出显式几何，生成则在物体规范坐标系下的隐空间里工作，两边对不上。
- 本文 idea：走"先重建、再条件化"（reconstruct-then-condition）的路线。两个模块解耦分阶段训练，并让二者共享同一个规范空间：重建端只改点图头输出规范坐标，生成端直接以显式规范几何加上增强过的多视角 DINO 特征为条件。

## 方法
**整体框架**：分两阶段。第一阶段微调 VGGT，让点图头直接预测规范物体空间下的点图，再用更准的深度预测经相似变换对齐到规范空间，得到规范点云。第二阶段冻结重建模块，训练 Hunyuan3D-Omni：保留其点云控制通路，同时把单视图条件换成"多视角 DINO token + VGGT token + 相机 token"的组合，最终解码 SDF 并用 marching cubes 提取网格。

```mermaid
flowchart LR
  A["N 张无位姿图像"] --> B["VGGT 主干"]
  B --> C["相机头 / 深度头<br/>参考帧输出"]
  B --> D["点图头<br/>改为规范空间输出"]
  C --> E["Sim(3) 加权 Procrustes 对齐"]
  D --> E
  E --> F["规范点云 → 点编码器"]
  A --> G["DINO tokens"]
  B --> H["VGGT tokens + 相机 tokens"]
  G --> I["潜变量增强的多视角条件"]
  H --> I
  F --> J["VecSet DiT 流匹配去噪"]
  I --> J
  J --> K["VAE 解码 SDF → 网格"]
```

**关键设计**：

1. **分支改用（Branch Repurposing）做坐标规范化**。VGGT 的三个头都以第一个相机为参考帧。作者试了三种改法：所有头都直接用规范空间监督，会破坏预训练的 3D 先验；额外加 token 和头去回归参考帧到规范帧的变换，梯度信号弱、收敛慢，而且这个变换依赖语义，物体对称时本身就是病态问题；最终方案只让点图头输出规范空间点图 $$\boldsymbol{P}^{can}_i$$，相机头和深度头保持参考帧不变。这样后两者起正则作用、保住先验，点图监督又提供稠密梯度。

2. **用深度结果对齐到规范空间**。深度头比点图头更准，所以作者把由相机和深度反投影得到的 3D 点，用加权 Procrustes 求一个相似变换（旋转、平移、统一缩放）对齐到 $$\boldsymbol{P}^{can}$$：$$T = \arg\min_{T \in \mathrm{Sim}(3)} \sum_{j=1}^{M} w_j \lVert \boldsymbol{P}^{can}_j - T(\boldsymbol{D}^{ref}_j) \rVert^2$$ ，权重来自置信度。对应点先均匀采样 $$4M$$ 个，再用最远点采样挑出 $$M$$ 个，保证空间分布均匀。

3. **潜变量增强的多视角条件**。直接把 VGGT 点云喂给原版 Hunyuan3D-Omni 效果不好，原因有三：点云带噪声和离群点，是原模型训练时没见过的分布；点云不连续，给不出表面细节；原模型只支持单视图图像条件。作者保留点云控制嵌入 $$\beta$$ 不变，把条件改成 $$cond = [F^{MV}_1, \dots, F^{MV}_N, \beta]$$ ，每个视角的特征为 $$F^{MV}_i = F^D_i + \mathrm{MLP}_{view}(F^V_i) + \mathrm{MLP}_{cam}(\hat{t}^{cam}_i)$$ ，也就是在完整的 DINO token 上叠加 VGGT 几何 token 和相机 token 的投影。DiT 通过原生交叉注意力读取这串拼接序列，不改网络结构。备选方案是用点云去索引稀疏的 DINO 特征再加位置编码，但这样丢掉了稠密图像上下文，而 Hunyuan3D-Omni 源自图像到 3D 模型 Hunyuan3D 2.1，恰恰依赖稠密语义先验。

4. **解耦训练与 GT 对齐**。第一阶段沿用 VGGT 训练配方，去掉 tracking 损失，每次随机取 4 个视角；第二阶段冻结重建模块，用流匹配损失训练生成器。为了减少监督歧义，GT 点云先用相似变换对齐到预测的规范几何，再编码进隐空间。作者称在相同主干、数据和算力下联合训练会让所有几何指标变差（细节在补充材料中）。

## 实验结果
训练数据是 Objaverse-XL 筛出的 4 万个模型，每个渲染 50 个视角。测试在 GSO 和 Toys4K 上各取 100 个物体，每个物体从 24 个随机视角（相机平移带扰动）中随机挑 4 张作为输入。所有方法的网格都先用同一套 ICP 对齐 GT 再算指标。主实验是网格重建质量对比：

| 数据集 | 方法 | Chamfer-L2↓ | F-Score↑ | Normal↑ | IoU↑ |
|------|------|------|------|------|------|
| Toys4K | TRELLIS-S | 0.0309 | 0.5525 | 0.8324 | 0.6583 |
| Toys4K | SAM 3D | 0.0354 | 0.5711 | 0.8218 | 0.6061 |
| Toys4K | ReconViaGen | 0.0281 | 0.6105 | 0.8543 | 0.7229 |
| Toys4K | 本文 | 0.0175 | 0.7695 | 0.8785 | 0.8030 |
| GSO | TRELLIS-M | 0.0318 | 0.4918 | 0.8482 | 0.6489 |
| GSO | SAM 3D | 0.0296 | 0.5872 | 0.8535 | 0.6339 |
| GSO | ReconViaGen | 0.0290 | 0.6069 | 0.8751 | 0.6918 |
| GSO | 本文 | 0.0192 | 0.7384 | 0.9023 | 0.8155 |

LucidFusion 和 Hunyuan3D-MV 在两个数据集上都明显更差。本文的训练数据只有 4 万个物体，ReconViaGen 用了 39 万。

其他实验：
- **相机位姿与深度**：位姿方面，本文在 Toys4K 上 ATE 为 0.0255（ReconViaGen 为 0.0425，原版 VGGT 为 0.1209），GSO 上旋转 RPE 与 ReconViaGen 基本持平（2.16 对 2.12）。深度 Abs Rel 在 GSO 上为 0.0033，ReconViaGen 为 0.0051。
- **规范化策略消融**（2000 个物体训练、50 个测试的小规模设置）：分支改用的 ATE 为 0.0353，直接监督为 0.2517，显式回归变换为 0.5934；三者深度误差接近，显式回归略好。
- **多视角条件消融**：潜变量增强方案的 F-Score 为 0.7428，点索引采样方案为 0.7208；Chamfer 几乎相同，法向一致性反而略低（0.8350 对 0.8419）。
- **效率**：4 张输入在单张 RTX A6000 上约 40 秒、峰值显存约 16GB，原版 Hunyuan3D-Omni 约 27 秒。
- 补充材料还报告了 CO3D 真实拍摄数据上优于 ReconViaGen，以及把主干换成 $$\pi^3$$ 后方法依然适用。

## 亮点与局限
- 亮点：
  - 问题拆解清楚。坐标系不匹配只在点图头上做最小改动，主干先验基本保留，比回归全局变换更稳，消融中 ATE 差距明显。
  - 模块化。重建主干和生成器都可替换，作者已验证可换成 $$\pi^3$$。
  - 以显式规范几何为条件，比 ReconViaGen 的隐式特征注入更直观，并且只用约十分之一的训练数据就在所有几何指标上超过它。
- 局限：
  - 只训练于合成数据，重度遮挡、真实光照下的反光物体会退化。
  - 生成先验偏好光滑、连通的表面，很细或密集镂空的结构会被简化或断开。
  - 只输出几何，没有纹理，也只处理单个物体，不支持场景。
  - 多视角条件消融的差距不大，法向指标甚至略降，且只在小规模设置下做了这一组对比；"潜变量增强优于点索引"这一结论的分量有限。
  - 推理比原版 Hunyuan3D-Omni 慢约 50%。

## 延伸思考
- 规范空间本身由训练数据的朝向约定决定，对于对称或类别不明确的物体，规范点图头如何选定朝向？作者自己也指出这个变换在对称下是病态的，点图头可能只是在这类情况下"平均"了不确定性，值得看失败案例分布。
- 同一思路可以推广到其他"重建 + 生成"组合，例如用 Depth Anything 3 或 MapAnything 作重建端、TRELLIS 类结构化隐空间作生成端，检验"显式规范几何作条件"是否普遍优于特征注入。
- 生成器目前只看到重建的点云和 token，没有显式的重投影一致性约束；在推理时加入与输入视角的渲染一致性引导，可能进一步减少对细结构的过度平滑。
- 扩展到场景级时，"物体规范空间"不再存在，需要重新定义两端共享的坐标系，这是作者提到的未来方向中最难的一步。
