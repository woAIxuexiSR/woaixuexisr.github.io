---
title: "DirtyMoCap: Robust Motion Capture from Unconstrained Markers"
authors:
  - "Long Wang"
  - "Shuting Zhao"
  - "Shen Yan"
  - "Siyuan Yu"
  - "Xiaoben Li"
  - "Zeyu Cai"
  - "Yumeng Hou"
  - "Yuliang Xiu"
category: "Animation & Simulation"
track: "Conference"
source: "arxiv"
institution:
  - "Zhejiang University"
  - "Westlake University"
  - "Fudan University"
  - "National University of Defense Technology"
  - "Nanjing University"
  - "National University of Singapore"
tags:
  - "Motion Capture"
  - "SMPL"
  - "Differentiable Solver"
  - "Gauss-Newton"
  - "Human Mesh Recovery"
  - "Point Cloud"
links:
  paper: "https://doi.org/10.1145/3829340.3842330"
  project: "https://wanglongzju.github.io/DirtyMoCap-Project-Page/"
  code: "https://github.com/WangLongZJU/DirtyMoCap"
---
## 一句话总结

DirtyMoCap 把无序、带噪、布局未知的光学动捕 marker 先映射到一组身份固定的"代理锚点"（SMPL-H 关节 + 体表点），再用一个可学习权重的可微 Gauss–Newton 求解器把锚点拟合成 SMPL-H 的姿态、平移和体型，单个模型就能适配任意 marker 布局。

## 研究背景

- 领域现状：Vicon、OptiTrack 等商业光学动捕精度高，但依赖精心设计的 marker 布局，并需要大量人工清理 marker。学习方法如 SOMA（给无序点打标签）、LocalMoCap / RoMo（利用 marker–关节图补全遮挡）、OpenMoCap（应对严重丢点）已经能自动处理一部分噪声。
- 核心痛点：真实数据常是"脏 marker"，具体表现为布局未知或多变、遮挡丢点、重新出现后标签错乱、离群点与抖动。现有方法大多与特定布局绑定，依赖预定义 marker 集、骨架关联或训练时的邻域结构。DAMO 支持任意布局，但它直接从稀疏带噪的 marker 回归人体参数，精度受限。此外，传统后处理拟合使用手调、固定不变的权重，无法随输入可靠性自适应。
- 本文 idea：引入一组身份固定的中间表示"代理锚点"。锚点和 marker 同处欧氏空间，可以直接比较；锚点与 SMPL-H 的对应关系又是固定的。因此网络只需从任意 marker 预测锚点轨迹，再交给一个端到端可训练的 Gauss–Newton 求解器，由它学习"该信哪个观测、平滑和先验各给多大权重"。

## 方法

**整体框架**：分三阶段。第一阶段在首帧由粗到细初始化 113 个锚点。第二阶段用循环滑窗网络逐窗跟踪并细化锚点轨迹。第三阶段在同样的滑窗内用可微 Gauss–Newton 求解器拟合 SMPL-H 的 pose $$\theta$$、平移 $$\tau$$ 和整段共享的 shape $$\beta$$，并用一个网络预测求解器每次迭代的权重。

```mermaid
flowchart LR
  M["无序带噪 marker 序列"] --> I["首帧锚点初始化<br/>6 个躯干锚点 → 规范空间 → 113 个锚点"]
  I --> T["滑窗锚点轨迹预测<br/>帧内 marker–锚点注意力 + 锚点时序注意力"]
  M --> T
  T --> W["权重网络 Ψ<br/>置信度 / 平滑 / 先验权重"]
  T --> S["可微 Gauss–Newton 求解器<br/>PCG 解线性系统, 10 次迭代"]
  W --> S
  S --> O["SMPL-H pose / translation / shape"]
```

**关键设计**：

1. **代理锚点（Proxy Anchors）**：锚点集包含 52 个 SMPL-H 身体与手部关节，以及 61 个绑定在固定网格顶点上的体表锚点。体表锚点从 86 点 Superset marker 布局中选出 51 个位置，再加上 10 个指尖顶点。只用关节时，绕骨骼轴的旋转几乎不改变关节位置，会产生扭转歧义，而且关节约束不了体型 $$\beta$$。离轴的体表锚点同时解决这两个问题。锚点身份固定，所以训练和推理都不需要知道 marker 布局。

2. **由粗到细的首帧初始化**：先把首帧 marker 减去中位数去平移，用 Point Transformer 编码无序点集，再用带可学习 query 的 Transformer 解码器预测 6 个稳定的躯干锚点（骨盆、颈、双髋、双肩）。由这 6 个点构造身体规范坐标系，去掉全局旋转和平移，然后在规范空间里用第二个 Point Transformer 预测全部 113 个锚点，最后变换回原坐标系。

3. **循环滑窗轨迹跟踪**：这一模块借鉴 CoTracker 等长程点跟踪方法。窗口长度 $$W=16$$，相邻窗口重叠一半，下一窗用上一窗的结果初始化，并在窗口间传递一个 768 维隐状态，因此内存有界，序列可以任意长。每个窗口先规范化，再把 marker 和锚点拼成一个点集联合编码。时序细化网络 $$\Phi$$ 交替做两种注意力：帧内注意力让锚点从同一帧的 marker 收集证据，锚点时序注意力沿时间方向对每条锚点轨迹做自注意力。时间信息只经由有序的锚点 token 传播，避免了在无序 marker 之间做不稳定的时序对齐。网络输出锚点偏移 $$\Delta \tilde{A}$$。

4. **可微、可学习的 Gauss–Newton 求解器**：目标函数为 $$E = E_{\text{obs}} + E_{\text{prior}} + E_{\text{smooth}}$$。观测项用逐锚点置信度 $$w^c$$ 加权对齐锚点。平滑项用 $$w^s$$ 加权二阶差分 $$\Delta^2 \hat{A}_i$$。先验项采用基于扩散模型的全身姿态先验 DPoser-X，它没有解析的残差和 Jacobian，作者把它给出的去噪方向乘以 $$w^p$$ 直接加到 GN 线性系统的右端。线性系统用并行共轭梯度（PCG）求解，整个迭代过程可微。权重网络 $$\Psi$$ 从锚点轨迹预测每一次迭代的 $$(w^c, w^s, w^p)$$，监督来自每次迭代结果的锚点误差，梯度穿过求解过程反传。作者还为 SMPL-H 运动链和 LBS 的导数写了 CUDA kernel，比 PyTorch 实现最多快约 100 倍。

训练分阶段进行：先训初始化模块，再加入轨迹模块并用 24 帧片段训练，然后把片段加长到 56 帧，最后接上求解器端到端训练。每个 batch 使用一种真实或随机生成的布局（38–175 个 marker），其中 75 种真实布局来自 SOMA 项目。数据增强包括打乱顺序、抖动、放置偏移、漂移、丢点、离群点和插入"幽灵点"。

## 实验结果

主实验在合成数据上进行，数据来自 CMU MoCap 身体动作与 GRAB 手部动作，共 2,068 段序列，按 8:2 划分训练和测试。基线都是布局专用的，只能在各自的布局上测试（配置 1/2/3 分别对应 SOMA、LocalMoCap、OpenMoCap 的布局）。本文用一个模型跑全部布局。下表为 MPJPE（mm，身体/手），数据同时包含遮挡和离群点：

| 方法 | 配置 1（SOMA 布局） | 配置 2（LocalMoCap 布局） | 配置 3（OpenMoCap 布局） |
|------|------|------|------|
| SOMA | 16.63 | – | – |
| LocalMoCap（需有序输入） | – | 11.30 / 28.12 | – |
| OpenMoCap（需有序输入） | – | – | 16.70 |
| 本文（单模型） | 8.48 | 8.55 / 9.07 | 10.06 |

只有遮挡的设置下，本文在配置 2 的身体 MPJPE 为 8.03，略逊于 LocalMoCap 的 7.80，但手部 MPJPE 是 7.47，LocalMoCap 为 16.08。MPVPE 方面，配置 1 上本文为 9.41 / 10.16，SOMA 为 20.81 / 24.85。

其他实验：

- **真实数据 SSM**：MoSh++ 获得了 marker 到人体的对应关系和 9.5 mm 的表面偏移约束，本文只拿到同样 67 个 marker 的无标签坐标。本文的对称 Chamfer 距离更高（15.3 对 11.3 mm），有效 marker 到网格的距离更低（7.5 对 10.0 mm）。这说明本文的结果更贴近原始 marker，MoSh++ 的结果更贴近扫描几何。SSM 布局没有手指 marker，手部会退回到先验给出的平均姿态。
- **分阶段**：MPJPE 在初始化后为 16.2 mm，轨迹预测后为 7.6 mm，求解器输出为 8.8 mm。求解器把误差略微抬高，换来的是时序平滑的 SMPL-H 参数。三个阶段合计耗时约 38.3 ms/帧。
- **可学习权重消融**：输入为真值锚点。稀疏离群点下，均匀权重的 LM 误差为 31.0 mm，学习置信度后降到 1.5 mm。稀疏加区域性离群点时，只学置信度为 11.5 mm，加上平滑权重和先验权重后为 1.9 mm。
- **与 LM 求解器比较**：本文求解器迭代 10 次的 MPJPE 为 8.76 mm。ETCH-X 使用的 LM 迭代 10 次为 38.63 mm，迭代 30 次为 8.91 mm，迭代 80 次才降到 7.64 mm。
- **锚点数量与初始化**：113 个锚点在关节和表面精度上的折中最好。逐帧独立初始化的误差为 22.2 mm，首帧初始化为 16.2 mm。由粗到细的初始化也优于一步直接预测。
- **未见布局**：对训练中未出现的布局直接测试，MPJPE 为 12.93 mm。用投票估计出的代理布局微调后降到 10.28 mm，用精确布局微调可到 7.57 mm。
- **HKMALA-Motion 数据集**：作者用 DirtyMoCap 处理了 134 段无布局信息、无 marker 标签的中国传统武术原始动捕录像，总长约 180 分钟，涵盖 22 种拳种，得到 SMPL-H 功夫动作数据集。这些参数由模型推出，没有经过人工校验。

## 亮点与局限

- 亮点：
  - "代理锚点"这一中间层把"布局可变的 marker"和"拓扑固定的参数化人体"解耦，从结构上消除了对 marker 布局和标签的依赖，一个模型覆盖 38–175 个 marker 的各种布局。
  - 把可微优化（在 DROID-SLAM、EPro-PnP 等位姿估计工作中已很成熟）推广到高维的人体运动链和 LBS。权重随输入和迭代次数自适应，消融显示这对离群点非常关键。
  - 把扩散先验的去噪方向直接写进 GN 线性系统右端，是处理"没有显式残差的先验"的一种实用做法。
  - 提供了真实场景应用和一个新的武术动作数据集。
- 局限：
  - 未见布局上精度明显下降（12.93 mm），需要代理布局微调；手部顶点密集，投票不可靠，有时要人工选点。
  - 真实数据只在 SSM 一个数据集上做了定量评估，对称 Chamfer 距离仍不如拿到对应关系的 MoSh++。
  - 求解器阶段的 MPJPE（8.8 mm）比轨迹预测阶段（7.6 mm）略高，说明最终输出的 SMPL-H 精度受求解器和先验约束。
  - 方法与 SMPL-H 强绑定，换成 MHR 等其他参数化模型需要重新定义锚点、推导残差和 Jacobian，并重新训练。
  - 方法目前不输出清理后的 marker 轨迹，作者把它列为未来工作。

## 延伸思考

- 代理锚点的思路与 ETCH、OmniFit 等"稠密 landmark 加拟合"的人体拟合工作一脉相承。本文把输入从扫描或图像换成稀疏无序点，并把拟合环节也做成了可学习的。同样的框架可以直接迁移到 IMU 与 marker 混合、甚至 LiDAR 点云的人体动捕。
- 可学习权重的 GN 求解器可以单独拿出来，作为通用的"鲁棒 SMPL 拟合层"用在其他 HMR 任务中，替代手调的鲁棒核与正则权重。值得追问的是，它在训练分布之外（比如极端姿态或非人体干扰物）是否仍能给出合理的置信度。
- 作者提到的未来工作是把恢复的动作反投影回原始 marker，完成打标签和剔除离群点，进而为任意布局输出干净的 marker 轨迹。这样系统就从"动作求解器"变成完整的动捕清理工具，对动画生产更有价值。
