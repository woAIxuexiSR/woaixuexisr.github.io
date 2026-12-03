---
title: "DiffusionOPD: A Unified Perspective of On-Policy Distillation in Diffusion Models"
authors:
  - "Quanhao Li"
  - "Junqiu Yu"
  - "Kaixun Jiang"
  - "Yujie Wei"
  - "Zhen Xing"
  - "Pandeng Li"
  - "Ruihang Chu"
  - "Shiwei Zhang"
  - "Yu Liu"
  - "Zuxuan Wu"
category: "Neural & Generative"
track: "Conference"
source: "arxiv"
institution:
  - "Fudan University"
  - "Alibaba Group"
tags:
  - "Diffusion Model"
  - "On-Policy Distillation"
  - "Reinforcement Learning"
  - "Multi-Reward Learning"
  - "Text-to-Image"
links:
  paper: "https://doi.org/10.1145/3829340.3842368"
  code: "https://github.com/ali-vilab/DiffusionOPD"
---

## 一句话总结

把 LLM 里的在线策略蒸馏（On-Policy Distillation, OPD）搬到扩散模型：先为每个奖励任务单独训练 RL 教师，再让一个统一学生沿自己的去噪轨迹逐步匹配对应教师的转移均值，用闭式 KL（或 ODE 下的 L2）代替 PPO 式策略梯度，在多任务对齐上同时拿到更快的收敛和更高的上限。

## 研究背景

- 领域现状：Flow-GRPO、DiffusionNFT、GRPO-Guard 等 RL 方法已能在单一奖励（美学、OCR 文字渲染、GenEval 组合对齐）上明显提升文生图扩散模型，但收益基本限于被优化的那一项。
- 核心痛点：用户希望一个模型同时满足多个目标。多任务联合 RL 存在任务间目标冲突和难度不平衡，简单任务会压制难任务的信号；级联 RL（逐任务顺序训练）流程繁琐、需要逐阶段调参，还会灾难性遗忘前面学到的能力。
- 本文 idea：把多任务 RL 拆成"单任务在线探索"和"多任务能力整合"两步。探索交给各自独立训练的单任务教师；整合用在线策略蒸馏完成，学生在自己的 rollout 状态上接受教师逐步的稠密监督，不必从零同时解所有任务。

## 方法

整体框架是两阶段：阶段一用现成的扩散 RL 算法为 $$M$$ 个任务各训一个教师；阶段二从预训练模型初始化学生，按任务轮转采样 prompt、用学生自身 rollout 出去噪轨迹（不求梯度），在轨迹的每个状态上让学生的一步转移去匹配对应教师的一步转移，所有任务的损失累加后做一次反向传播与参数更新。

```mermaid
flowchart LR
  A["预训练扩散模型 SD3.5-M"] --> B["阶段1: 每个任务独立 RL 训练教师"]
  B --> C1["GenEval 教师"]
  B --> C2["OCR 教师"]
  B --> C3["美学教师"]
  A --> D["阶段2: 初始化统一学生"]
  D --> E["按任务轮转: 学生 rollout 去噪轨迹"]
  C1 --> F["在学生访问的状态上匹配教师转移均值"]
  C2 --> F
  C3 --> F
  E --> F
  F --> G["累加 M 个任务损失, 一次更新"]
  G --> E
```

关键设计：

1. **把 OPD 从 token 序列提升到连续状态马尔可夫链**。LLM 的 OPD 目标是学生生成序列上的反向 KL，可按自回归分解成每步条件 KL 之和。作者指出这一分解对任何"学生和教师共享状态空间与转移核结构"的离散时间马尔可夫链都成立，于是把扩散去噪轨迹 $$x_{t_0},\dots,x_{t_N}$$ 当作这样一条链，目标变成 $$\mathcal{L}_{\mathrm{OPD}}=\mathbb{E}_{x_{0:N}\sim p_S}\big[\sum_j \mathrm{KL}(p_S(\cdot\mid x_{t_j})\,\Vert\, p_T(\cdot\mid x_{t_j}))\big]$$。保留下来的两个关键性质是：轨迹由学生采样（在线），以及每步 KL 必须有闭式解，从而不需要 REINFORCE。

2. **同协方差高斯转移下的闭式 KL**。沿用 Flow-GRPO，对 flow matching 模型的反向 SDE 做 Euler–Maruyama 离散，扩散系数 $$\sigma_t=a\sqrt{t/(1-t)}$$（$$a$$ 为全局噪声强度）。这样每一步转移是高斯 $$\mathcal{N}(\mu_S(x_{t_j}),\bar\sigma_j^2 I)$$，均值是当前状态和学生速度的线性组合；教师在同一调度、同一噪声强度下用自己的速度得到 $$\mu_T$$。由于方差只取决于调度和 $$a$$，学生和教师又在同一个学生 rollout 状态上求值，二者只差均值，于是每步 KL 精确等于 $$\lVert \mu_S-\mu_T\rVert_2^2/(2\bar\sigma_j^2)$$，采样噪声被解析抵消，不引入蒙特卡洛方差。

3. **闭式 KL 优于 PPO 式策略梯度**。另一种做法是把教师当过程奖励模型，用负 KL 作每步优势跑 PPO。作者推导出：在 $$\pi_{\theta_{\mathrm{old}}}=\pi_\theta$$ 时，PPO 梯度 = 路径项（就是闭式 KL 的梯度）+ 一个 score-function 项；后者期望为零，所以二者期望梯度相同，但 score-function 项正比于高斯噪声 $$\epsilon_j/\bar\sigma_j$$，只会增加方差。此外 PPO 依赖随机策略的对数密度和重要性比，而闭式目标在噪声为零的确定性 ODE 采样下自然退化成直接的转移均值 L2 匹配 $$\tfrac12\lVert \mu_S-\mu_T\rVert_2^2$$，因此一个原则同时覆盖 SDE 与 ODE 采样器。作者还强调学生在线 rollout 之后，教师也可以用 DMD、TDM 等其他蒸馏目标来监督，OPD 是一个框架而不只是某个损失。

4. **多任务训练配方**。教师按任务特点选算法：OCR 和美学（PickScore、ClipScore、HPSv2.1 等权混合）用 GRPO-Guard，因为 DiffusionNFT 在 OCR 上容易奖励作弊；GenEval 用收敛更快的 DiffusionNFT。蒸馏阶段默认用 ODE 版 L2 目标，并把梯度累积因子设为 $$G=M$$，每轮把所有任务各访问一次后只做一次反向和优化步，让每次更新都反映完整任务集，减少偏向单一任务。

## 实验结果

基座为 SD3.5-Medium（512×512，LoRA $$r=32,\alpha=64$$），评测用 40 步一阶 ODE 采样；GenEval 与 OCR 用 FlowGRPO 数据划分，模型类奖励在 Pick-a-Pic 上训练、DrawBench 上评测。主实验对比单任务教师、多任务 RL 与级联 RL（Average 为所有指标 min-max 归一化后的均值；本文的训练时间为最长教师时间 + OPD 时间）：

| 方法 | 训练时间 (h) | GenEval | OCR | PickScore | HPSv2.1 | Aesthetic | ImgRwd | UniRwd | Average |
|------|------|------|------|------|------|------|------|------|------|
| SD3.5-M + CFG | — | 0.63 | 0.59 | 22.34 | 0.279 | 5.36 | 0.85 | 3.03 | 0.484 |
| Aes 教师 | 85.75 | 0.49 | 0.59 | 24.02 | 0.346 | 6.22 | 1.498 | 3.48 | 0.698 |
| Multi-Task GRPO-Guard | 129.86 | 0.89 | 0.94 | 23.12 | 0.307 | 5.61 | 1.31 | 3.33 | 0.763 |
| Multi-Task NFT | 128.42 | 0.95 | 0.96 | 22.59 | 0.282 | 5.41 | 1.08 | 3.23 | 0.715 |
| Cascade NFT | 约 148.49 | 0.94 | 0.91 | 23.80 | 0.331 | 6.01 | 1.49 | 3.49 | 0.851 |
| DiffusionOPD | 85.75 + 11.26 | 0.96 | 0.94 | 23.99 | 0.342 | 6.15 | 1.50 | 3.50 | 0.929 |

单任务教师只在自己的领域强（GenEval 教师 GenEval 0.96，OCR 教师 OCR 0.93），跨奖励泛化差；多任务 RL 覆盖面更广，但训练更久且在美学类指标上明显落后；级联 NFT 最慢且有遗忘。DiffusionOPD 在 GenEval 上与最好的教师持平，OCR 接近多任务 RL 的最好值，美学类指标接近美学教师，综合分最高。收敛曲线显示，它达到同一目标分数所需的总训练时间远少于多任务 RL 基线。

消融方面：在相同教师集合和任务轮转设置下，DiffusionOPD 比 DMD、TDM 以及用教师在线生成图像做 SFT 收敛更快、上限更高；在相同噪声强度 $$a=0.7$$ 下，闭式 KL 比 PPO 式策略梯度奖励上升更快、上限更高；降低 SDE 采样噪声会持续加快收敛，ODE 采样（噪声为 0）的效率最高可达 $$a=0.7$$ 时的五倍。

## 亮点与局限

- 亮点：
  - "先单任务探索、再在线蒸馏整合"的拆分思路清晰，绕开了联合多奖励 RL 的梯度冲突和级联 RL 的遗忘问题；
  - 同协方差高斯这一观察让每步 KL 有精确闭式解，理论上说明 PPO 式做法只是多了一个零均值高噪声项，论证简洁；
  - 同一原则覆盖 SDE 与 ODE 采样器，ODE 版就是转移均值的 L2 匹配，实现简单且实验中最快；
  - 训练时间上，教师可并行训练，蒸馏本身只占约 11 小时。

- 局限：
  - 效果上限依赖教师质量，且需要先为每个任务训一个教师，任务数增多时阶段一成本线性增长（文中训练时间按"最长教师"计，隐含了教师并行训练的前提）；
  - 实验只在 SD3.5-Medium、512 分辨率和三类任务上验证，更多任务、任务间强冲突时学生能否同时逼近所有教师未被检验；
  - 实际训练用的是截断轨迹梯度的代理目标（不对学生 rollout 分布求导），它与完整序列级 KL 之间的差距论文没有量化；
  - 对比的是作者自己训的多任务 RL 基线，超参调优是否同等充分难以从文中判断。

## 延伸思考

这篇工作和 LLM 社区里"多个专家模型 → 一个通才模型"的在线蒸馏路线一脉相承，在扩散一侧的关键贡献是指出同调度同噪声下的高斯转移让 KL 退化为均值匹配。由此可以追问几件事：一是既然 ODE 版本最好，噪声在这里主要是探索来源还是只增加方差，能否用少量噪声换取学生访问更多样的状态；二是论文提到教师也可以用 DMD、TDM 等目标监督，那么把在线蒸馏与步数蒸馏结合，同时得到多任务对齐和少步采样，是自然的下一步；三是当前对各任务等权累加损失，若任务难度差异大，能否用教师与学生的 KL 大小自适应调整任务权重。对视频扩散等更长轨迹、更贵 rollout 的场景，这种稠密逐步监督相对稀疏结果奖励的效率优势可能更明显。
