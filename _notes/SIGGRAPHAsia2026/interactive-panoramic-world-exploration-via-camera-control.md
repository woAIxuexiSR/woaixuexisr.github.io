---
title: "Interactive Panoramic World Exploration via Camera Control"
authors:
  - "Jiaming Tan"
  - "Zhen Li"
  - "Shuwei Shi"
  - "Minggui Teng"
  - "Siqi Yang"
  - "Yuwei Wu"
  - "Bo Zheng"
  - "Kaipeng Zhang"
  - "Chuanhao Li"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "Alaya Lab"
  - "Beijing Institute of Technology"
  - "Shanghai Innovation Institute"
tags:
  - "Panoramic Video Generation"
  - "Camera Control"
  - "Diffusion Model"
  - "Dataset"
  - "World Model"
links:
  paper: "https://doi.org/10.1145/3829340.3842301"
  project: "https://alaya-lab.github.io/MUGEN"
  code: "https://github.com/AlayaLab/MUGEN"
---

## 一句话总结
本文同时补齐数据和模型两块短板：构建了 1,300+ 小时、4K 以上、带相机轨迹等丰富标注的真实世界全景视频数据集 MUGEN，并在其上把透视相机控制视频模型 Wan2.2-Fun-5B-Control-Camera 微调成全景版 Wan360。适配靠三个不增加参数的 ERP 感知组件和一种全景 Plücker 相机编码，实现按用户轨迹生成动态 360° 视频。

## 研究背景
- 领域现状：全景视频生成的画质近年提升明显，但"交互式全景世界探索"要求模型同时做到三点：360° 内容高保真、时间与球面一致、跟随用户给定的相机轨迹。这件事仍不成熟。
- 核心痛点：
  - 数据侧：面向生成的数据集（WEB360、PANOVID 等）多为短片段，只有文字描述，没有相机轨迹；面向感知的数据集（360VOT、PanoVOS、Leader360V 等）有掩码或跟踪标注，但规模和时长有限，也不针对相机控制生成。
  - 模型侧：现有相机控制视频模型都为透视视频设计。全景通常用等距柱状投影（ERP，把球面展开成矩形）表示，它的经度是周期的，左右边界其实是同一条接缝，上下两行在极点处塌缩。把 ERP 当普通图像处理会出现接缝伪影、极点伪影和球面不一致。透视相机的针孔射线模型也不适用于全景。
  - 已有的相机控制全景方法（PanoWorld-X、CamPVG、OmniRoam）主要针对静态或准静态场景。
- 本文 idea：先做一个带相机轨迹的大规模真实动态全景视频数据集；再尽量复用预训练透视相机控制模型的先验，只用"无参数"的几何适配（位置编码、padding、数据增强、射线编码）把它改造成懂 ERP 几何的全景模型。

## 方法
**整体框架**：分两部分。MUGEN 数据集由一条自动流水线产出：YouTube 采集 → 格式过滤 → 切成一分钟片段 → 语义与几何标注 → 质量过滤 → 采样出 300 小时的高质量子集 MUGEN-HQ。Wan360 是全景图生视频模型，输入一张全景图、一段文本和目标相机轨迹，输出 ERP 视频。它从 Wan2.2-Fun-5B-Control-Camera 出发，在 MUGEN-HQ 上微调，改动集中在 RoPE、VAE padding、训练增强和相机条件这几处。

```mermaid
flowchart LR
  subgraph D["MUGEN 数据流水线"]
    A["YouTube 采集<br/>9,544 条候选视频"] --> B["格式过滤<br/>≥4K / ≥30FPS"]
    B --> C["去片头片尾 + 镜头切分<br/>切成 60s 片段"]
    C --> E["语义标注 Qwen3-VL / GPT-4o<br/>几何标注 ViPE"]
    E --> F["质量过滤<br/>亮度 / COVER / 叠加物 / 轨迹"]
    F --> G["MUGEN 1,318h → MUGEN-HQ 300h"]
  end
  subgraph M["Wan360"]
    H["全景图 + 文本 + 相机轨迹"] --> I["VAE 编码<br/>ERP 循环 padding"]
    I --> J["DiT<br/>周期经度 RoPE"]
    K["全景 Plücker 射线编码"] --> J
    J --> L["VAE 解码<br/>ERP 循环 padding"]
    L --> N["ERP 全景视频"]
  end
  G -->|"训练 + Random Roll Yaw 增强"| M
```

**关键设计**：

1. **MUGEN 数据集的构建与标注**
   - 是什么：从人工挑选的全景频道和 YouTube Data API 关键词搜索（如 "360 tour"）中收集真实场景视频，剔除渲染或仿真内容。过滤掉非全景、低于 30 FPS、低于 4K 或码率过低的视频后，剩 2,893 小时原始素材。
   - 怎么做：每个视频去掉首尾各一分钟。用 TransNetV2 检测镜头切换，只保留连续片段，再切成不重叠的 60 秒片段，共 137,209 段，约 2,287 小时。语义标注方面，ERP 难以被视觉语言模型直接理解，所以先投影成 6 个 90°×90° 的立方体面并标注面名，再让 Qwen3-VL-235B 写约 250 词的片段描述，以及 5s/10s 粒度的区间描述。天气、时段、人群密度、场景类别、动作等结构化属性同样由 Qwen3-VL 结合视频元数据预测，地理位置用 GPT-4o 从元数据提取。几何标注方面，作者对比了 VGGT、MegaSAM 和 ViPE，选用直接支持全景输入、轨迹更连贯的 ViPE，估计相机轨迹、实例掩码和深度。全量几何标注耗费超过 30,000 GPU 小时。
   - 质量过滤：平均亮度不在 [40, 215] 区间的片段去掉；COVER 画质分低于 0.7 的去掉；用 Qwen3-VL 识别字幕、水印和天底补丁（nadir patch，全景相机底部遮挡三脚架的贴片）；轨迹混乱、不连续或旋转异常的片段也去掉。最终 MUGEN 有 1,318 小时，来自 6,446 个源视频。MUGEN-HQ 先按 COVER 分取前 70%，再按场景类别、相机运动模式、动作和天气分层采样，得到 300 小时。

2. **周期经度 RoPE（Periodic Longitude RoPE）**
   - 为什么：透视模型把水平轴当有界坐标，ERP 左右边界在球面上却相邻，原 RoPE 会在接缝处制造人为的不连续。
   - 怎么做：只替换水平方向的位置编码，时间和纬度维保持不变以兼容预训练权重。宽度为 $$W$$ 的潜变量网格中，水平索引为 $$u$$ 的 token 映射到经度 $$\theta_u = 2\pi\frac{u+1/2}{W} - \pi$$，编码为 $$\rho_k(u) = (\cos(k\theta_u), \sin(k\theta_u))$$，其中 $$k$$ 为频率。由于 $$\rho_k(u+W) = \rho_k(u)$$，编码在接缝两侧完全连续。作者强调，与 PanoSplatt3R 用逐头滚动的线性 RoPE 近似周期性不同，这里每个注意力头都严格周期。

3. **ERP 感知 padding 与随机滚动偏航（Random Roll Yaw）**
   - ERP-Aware Padding：VAE 的局部卷积默认图像边缘外没有内容。作者在 VAE 编码和解码中对水平方向改用循环 padding，即 $$\tilde{z}_{t,v,u} = z_{t,v,\,u \,\mathrm{mod}\, W}$$，越过左右边界的卷积邻域会从全景另一侧取值，避免 VAE 在潜变量和解码帧里引入边界伪影。PAR 在全景图像生成里用过循环 padding，本文把它扩展到 3D 视频 VAE。
   - Random Roll Yaw：ERP 全景没有固定的偏航朝向，水平平移整幅全景等价于让世界绕竖直轴旋转。训练时把视频水平滚动 $$s$$ 列，即 $$I'_t(u,v) = I_t((u-s) \,\mathrm{mod}\, W, v)$$，同时对相机位姿施加相同的偏航旋转 $$T'_t = R_y(2\pi s/W)\,T_t$$。这样视频与控制信号保持几何对齐，同一场景能产生多种轨迹朝向，减少模型对数据集偏航分布的过拟合。与 PanoDiffusion 只旋转全景不同，这里相机轨迹同步旋转。

4. **全景 Plücker 嵌入（Panoramic Plücker Embedding）**
   - 为什么：透视相机控制方法用依赖内参的针孔射线描述相机运动，但 ERP 的每个像素对应观察球面上的一个方向。
   - 怎么做：对 ERP 像素 $$(u,v)$$ 计算经度 $$\lambda_u = 2\pi\frac{u+1/2}{W} - \pi$$ 和纬度 $$\phi_v = \frac{\pi}{2} - \pi\frac{v+1/2}{H}$$，得到相机系射线方向 $$\boldsymbol{d}_{cam} = (\cos\phi_v \sin\lambda_u,\ \sin\phi_v,\ \cos\phi_v\cos\lambda_u)$$。给定位姿 $$(\boldsymbol{R}_t, \boldsymbol{o}_t)$$，令 $$\boldsymbol{d}_t = \boldsymbol{R}_t \boldsymbol{d}_{cam}$$、$$\boldsymbol{m}_t = \boldsymbol{o}_t \times \boldsymbol{d}_t$$，Plücker 条件为 $$L_t(u,v) = [\boldsymbol{d}_t; \boldsymbol{m}_t]$$。这只是替换了基线中生成射线条件的部分，仍复用预训练的控制适配器，不需要相机内参。

训练设置：在 MUGEN-HQ 上生成 161 帧、1920×960、16 FPS 的视频，用 8 张 H200 训练 10 个 epoch，学习率 $$1\times10^{-5}$$。

## 实验结果
**数据集质量**：随机抽取 1,000 个片段，由 10 名志愿者逐一审核，至少 7 人认可才算有效。长文本描述准确率 94.7%，类别标签有效率 95.3%，相机轨迹可用率 92.4%。

**主实验：与现有全景视频生成方法对比**（同一个 100 段视频的留出测试集，按轨迹模式和场景类别分层选取；TransErr 是用 ViPE 重新估计生成视频的轨迹后，与输入轨迹之间的平移误差，只对支持相机控制的方法计算）：

| 方法 | FVD↓ | SSIM↑ | LPIPS↓ | Consistency↑ | Quality↑ | Dynamic↑ | PSNR↑ | TransErr↓ |
|------|------|-------|--------|--------------|----------|----------|-------|-----------|
| 4K4DGen | 1541 | 0.345 | 0.494 | **0.951** | 0.421 | 0.275 | 13.02 | – |
| DynamicScaler | 1941 | 0.269 | 0.641 | 0.886 | 0.423 | 0.397 | 10.84 | – |
| CubeComposer | 1579 | 0.305 | 0.579 | 0.918 | 0.395 | 0.100 | 11.46 | – |
| OmniRoam | 640.0 | 0.410 | 0.463 | 0.901 | 0.430 | **0.723** | 13.77 | 0.251 |
| **Wan360** | **476.6** | **0.449** | **0.377** | 0.915 | **0.463** | 0.720 | **14.86** | **0.184** |

Wan360 在 FVD、LPIPS、SSIM、PSNR 和 Quality 上都最好，TransErr 比唯一可比的相机控制方法 OmniRoam 低。4K4DGen 的一致性分最高，但它的 Dynamic 只有 0.275，画面动得很少，所以一致性高并不意外。OmniRoam 的 Dynamic 与 Wan360 基本持平。

**消融**：分别去掉周期经度 RoPE、ERP padding、Random Roll Yaw 后，FVD 依次变为 491.2、478.5、486.9（完整模型为 476.6）。去掉 Random Roll Yaw 时 TransErr 从 0.184 升到 0.215，在三项中对相机跟随影响最大。去掉 ERP padding 的退化很小，FVD 只差约 2。各组件的 Dynamic 有升有降，去掉 RoPE 时 Dynamic 反而更高（0.740）。

**模型与数据的解耦**：用相同训练配方、但改用 GenEX 或 ViewPoint 的数据训练 Wan360。两者都比各自的原方法好，例如 GenEX 数据下 FVD 从 1359 降到 999.5，ViewPoint 数据下从 1676 降到 952.3，但与 MUGEN-HQ 训练的 476.6 仍差很多。作者据此认为模型改动和数据都有贡献，数据规模与标注质量对最终效果尤其关键。

定性结果方面，作者指出 4K4DGen 运动幅度小，GenEX 在大运动下有伪影和几何畸变，CubeComposer 动态性弱，OmniRoam 受静态场景假设限制。Wan360 能较好地保持全景结构，并按指定轨迹生成动态的真实场景内容。

## 亮点与局限
- 亮点：
  - 数据集规模和标注都很全：1,300+ 小时、4K 以上、分钟级时长的真实动态全景视频，同时有相机轨迹、深度、实例掩码、长描述和结构化属性。作者称这是首个兼具这些特性的全景数据集。
  - 模型适配很克制：四处改动都不增加可训练参数，能最大程度复用透视相机控制模型的先验，工程上容易迁移到其他视频基座。
  - 解耦实验分开衡量了"数据"和"模型"各自的贡献，比只报最终对比更有说服力。
- 局限：
  - 作者承认不保证严格的 3D 一致性，动态场景中独立运动物体的情况尤其明显。Wan360 只能生成固定长度的片段，不支持实时或无限长的生成，误差累积问题没有解决。数据只有真实世界场景，不含动画、游戏等领域。
  - 各组件的消融增益普遍很小，例如 ERP padding 只让 FVD 改善约 2、SSIM 改善 0.003。测试集只有 100 段，论文没有报告方差，这些差异是否显著无法判断。
  - TransErr 依赖 ViPE 对生成视频的轨迹估计，而训练标注也来自 ViPE，评估和标注共用同一工具，可能存在偏差。评估只报告平移误差，没有旋转误差。
  - 对比的基线大多没有相机控制能力，在相机跟随上能直接比较的只有 OmniRoam。
  - 数据集质量的人工评估只给出"有效比例"，标准由志愿者主观判断。

## 延伸思考
- 周期 RoPE、循环 padding、偏航滚动增强都是从 ERP 的旋转对称性推出来的。纬度方向的极点畸变本文基本没有专门处理，极区的质量值得追问；可以考虑球面感知的注意力或纬度加权损失。
- 同一团队的 AlayaVista 用 MUGEN 做"全景状态 → 透视观测"的流式世界模型。Wan360 是固定长度生成，与 AlayaWorld 这类长时程、可交互的世界模型结合，自然的下一步是流式、自回归的全景生成。
- 生成视频已经能被 ViPE 重建出较稳定的结构，若在训练中加入显式几何一致性约束（深度、点云重投影），也许能缓解动态场景中的 3D 不一致。
- MUGEN 自带深度和实例掩码，除了用于生成，也可以服务全景深度估计、全景分割和具身导航等感知任务。
