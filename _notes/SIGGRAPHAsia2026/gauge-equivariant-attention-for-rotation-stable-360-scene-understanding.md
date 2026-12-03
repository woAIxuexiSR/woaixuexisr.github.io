---
title: "Gauge-Equivariant Attention for Rotation-Stable 360° Scene Understanding"
authors:
  - "Tianjian Zhou"
  - "Yishan Li"
  - "Jie Jiang"
  - "Yifei Zhang"
category: "Image & Video"
track: "Journal"
source: "arxiv"
institution:
  - "National University of Defense Technology"
  - "Northwestern Polytechnical University"
tags:
  - "Panoramic Image"
  - "Gauge Equivariance"
  - "Spherical Transformer"
  - "Relative Position Encoding"
  - "Self-Supervised Learning"
  - "Semantic Segmentation"
links:
  paper: "https://doi.org/10.1145/3842525"
  code: "https://github.com/Jaywalk18/equissl-release"
---

## 一句话总结
作者发现 icosphere 球面 Transformer 在相机旋转后精度崩溃的一个主要原因，是相对位置偏置（RPE）在每个顶点的局部切平面坐标系（gauge）里查表。为此提出 GE-RPE：把偏置在有限循环群 $$C_n \subset SO(2)$$ 的 $$n$$ 个旋转上做 Reynolds 平均，不增加任何参数。再配合 SSL 中的教师 token 重排 $$\pi_R$$，构成 EquiSSL 框架，让 90° 旋转下的 mIoU 下降从 53% 降到 0.8%。

## 研究背景
- 领域现状：360° 全景场景理解（分割、深度）越来越多地采用 icosphere 网格上的窗口注意力 Transformer（如 SphereUFormer），在竖直摆正的基准上已能达到平面模型的水平。这类方法服务于基于图像的光照、沉浸式视频、具身感知等下游。
- 核心痛点：真实全景往往不是正的，头显会转、拍摄架的 up 向量常常没标定、HDRI 带任意 roll。SphereUFormer 公开 checkpoint 在 90° 旋转下 val mIoU 从 67.53 掉到 31.74，相对下降 53%。另外，在标准 RPE 骨干上做 iBOT+MAE 自监督预训练，反而把旋转下降从 1.1% 放大到 8.6%。
- 本文 idea：RPE 偏置在每个顶点的切平面基底（gauge）下读取，而球面上不存在全局光滑的切平面基底，所以同一对 query/key 在不同 gauge 下会查到不同的偏置。作者只对这个标量偏置做群平均，让它对 gauge 旋转不变，其余架构完全不动。

## 方法

**整体框架**：全景图重采样到 rank-7 icosphere（163,842 个顶点），送入 SphereUFormer（4 尺度 icosphere U-Net，35.1M 参数），每个注意力层的 RPE 替换为 GE-RPE。预训练阶段在 Structured3D 上做 iBOT+MAE，教师与学生视图之间差一个随机 SO(3) 旋转，用 $$\pi_R$$ 把教师 token 重排到学生的旋转后索引下再算损失。最后在 Stanford2D3D 上微调分割或深度。

```mermaid
flowchart LR
  A["360° 全景"] --> B["重采样到 icosphere"]
  B --> C["SphereUFormer + GE-RPE"]
  C --> D["分割 / 深度头"]
  E["Structured3D 视图 x"] --> F["EMA 教师"]
  E2["旋转视图 R·x"] --> G["学生"]
  F --> H["π_R 重排教师 token"]
  H --> I["iBOT + MAE 损失"]
  G --> I
  I -.预训练权重.-> C
```

**关键设计**：

1. **问题定位：gauge 依赖的偏置**。在 query 顶点 $$q$$ 的切平面基底 $$(\boldsymbol{e}^q_1, \boldsymbol{e}^q_2)$$ 下，key 的相对坐标为 $$\boldsymbol{r}(q,k) = [\boldsymbol{e}^q_1\ \boldsymbol{e}^q_2]^\top (p_k - p_q)$$，偏置 $$b(q,k) = B(\boldsymbol{r})$$ 由一个可学习的 $$S \times S$$ 网格双线性插值得到。换一个 gauge 相当于 $$\boldsymbol{r} \mapsto g^\top \boldsymbol{r}$$，$$g \in SO(2)$$。只要 $$B$$ 是各向异性的，偏置就会变。如果强行让 $$B$$ 完全 SO(2) 不变，它就只能依赖 $$\lVert \boldsymbol{r} \rVert$$，丢掉方向信息。输入整体旋转 $$R$$ 后，每个顶点都会引入一个残余 gauge 旋转 $$g_{R,i}$$，这就是标准 RPE 注意力不满足 SO(3) 等变的原因。

2. **GE-RPE：在 $$C_n$$ 上做 Reynolds 平均**。定义 $$b_{GE}(q,k) = \frac{1}{n}\sum_{g \in C_n} B(g^\top \boldsymbol{r}(q,k))$$，即在每个顶点把切平面坐标纸转 $$n$$ 个等间隔角度分别查表再取平均。由于 $$C_n$$ 对复合封闭，结果对 $$C_n$$ 内任意 gauge 变化严格不变。旋转后的坐标用 Rodrigues 公式按网格预计算并缓存，可学习的偏置网格与标准 RPE 完全相同，所以参数量为零增加。缓存只依赖网格和 $$n$$，训练好的 checkpoint 可以在部署时换用不同的 $$n$$ 而无需重训。

3. **理论保证与 $$n$$ 的选择**。把 $$B$$ 沿角度做 Fourier 展开，$$C_n$$ 平均恰好消去所有 $$n \nmid m$$ 的模态，只留下 $$m \in n\mathbb{Z}\setminus\{0\}$$ 的混叠模态。在偏置角向一阶导有界变差的假设下（双线性网格满足），与连续 SO(2) 平均的误差不超过 $$\pi^2 D \lVert \boldsymbol{r} \rVert / (3n^2)$$，即 $$O(n^{-2})$$。由此得到一个模态选择规律：双线性网格的主导模态是 $$m=2$$，$$C_2$$ 会让它原样保留，因此 $$C_2$$ 是结构性失败；$$C_4$$、$$C_6$$ 能消掉它。另有一个基于 Lipschitz 的最坏情况界 $$O(1/n)$$，作者指出它偏松。

4. **SSL 一致性与教师 token 重排 $$\pi_R$$**。作者证明 SSL 一致性损失的期望上界为 $$C(\varepsilon_{\text{mesh}}(r) + \mathbb{E}_g \lVert B - B\circ g \rVert_\infty)$$。标准 RPE 的第二项是 $$O(1)$$，GE-RPE 是 $$O(n^{-2})$$，这解释了为什么 SSL 会放大标准 RPE 的旋转问题。实现上，$$\pi_R$$ 把教师输出按 $$\sigma_R$$ 重排到学生的旋转后索引；因为 iBOT+MAE 是逐 token 求和的损失，这与对学生输出做逆重排等价。GE-RPE 作用在层内的 logit 上，$$\pi_R$$ 作用在跨视图的 token 索引上，两者分工不同。作者还试了按顶点对偶面积加权 softmax（加 $$\log \omega_j$$），但在 rank-7 下略有负作用，最终没有采用。

## 实验结果

主实验：Stanford2D3D（13 类，Area-5 划分，train/val/test = 1013/40/373）语义分割，旋转下降指 $$\theta_{\max}=90°$$ 时相对竖直输入的 val mIoU 下降。本文各行为 3 个种子的均值；先前工作的行取自已发表的单次最佳结果。

| 方法 | val mIoU @0° | val mIoU @90° | 旋转下降 | 1% 标注 val mIoU |
|------|------|------|------|------|
| SphereUFormer（公开 checkpoint） | 67.53 | 31.74 | 53.0% | 17.95 |
| HEAL-SWIN | 62.45 | 31.22 | 50.0% | 16.85 |
| SO3UFormer（引用值） | 66.5 | 46.95 | 29.4% | 18.60 |
| No RPE | 67.58 | 66.70 | 1.3% | 17.92 |
| Standard RPE | 66.35 | 65.60 | 1.1% | 17.98 |
| GE-RPE $$C_2$$（负对照） | 67.58 | 56.35 | 16.6% | 18.20 |
| GE-RPE $$C_6$$（随机初始化） | 67.85 | 66.94 | 1.3% | 18.49 |
| EquiSSL（$$C_6$$ + iBOT+MAE） | 68.30 | 67.76 | 0.8% | 22.59 |

注意：作者自己训练的 Standard RPE 旋转下降只有 1.1%，53% 是 SphereUFormer 公开 checkpoint（不同训练配方）在同一旋转协议下测得的，两者不是严格同配方对比。

其余实验要点：
- **SSL 作为诊断**：在 Structured3D 上做 iBOT+MAE 预训练后，No RPE 的旋转下降基本不变（1.3% 到 1.2%），Standard RPE 恶化到 8.6%，EquiSSL 收紧到 0.8%。1% 标注下，EquiSSL 比随机初始化 $$C_6$$ 在 val 上高 +4.10 mIoU，在更大的 test 集（373 张）上高 +2.39；10% 标注时提升为 +2.00，100% 标注时只剩 +0.45。拆解显示 iBOT 蒸馏承载旋转一致性，MAE 主要贡献 iid 精度。
- **gauge 数 $$n$$ 消融**：$$C_2$$/$$C_4$$/$$C_6$$ 的下降分别为 16.6%/1.7%/1.3%。在 seed-42 压力测试中，以 $$C_4$$ 为基准按 $$(4/n)^2$$ 预测 $$C_8$$、$$C_{12}$$ 为 0.54%、0.24%，实测吻合。但直接在训练后偏置网格上测得的残差衰减更接近 $$O(1/n)$$。
- **对照替代方案**：带标注的 Haar-SO(3) 旋转增广训练能把下降压到 0.54%，但竖直精度比 GE-RPE $$C_6$$ 低 1.35 mIoU；只依赖距离的径向 RPE 不需要增广也具有 frame 不变性，但竖直精度最低（65.83）。
- **开销**：前向延迟增加 1.5%–4.4%（$$C_6$$ 为 169.1 ms 对 163.2 ms），显存增加约 4%，参数零增加。
- **深度与跨数据集**：单目深度 $$\delta_1$$ 达到 0.9216。零样本迁移到 Structured3D，GE-RPE 变体比 Standard RPE 竖直 mIoU 高 3.3–4.2，旋转下降从 3.0% 降到 1.1% 以下；零样本迁移到 Matterport3D，EquiSSL 旋转下降 0.7%，Standard RPE 为 4.9%。
- **IBL 探针**：用分割结果生成环境光贴图，在 Mitsuba 3 中路径追踪渲染铬球。90° 倾斜时 EquiSSL 的 PSNR 为 21.83 dB，Standard RPE 为 20.11 dB。

## 亮点与局限
- 亮点：
  - 诊断很具体：把旋转崩溃追到注意力里的一个标量偏置，修复只改 RPE 模块，零参数，可以给现有 SphereUFormer checkpoint 换一个子模块直接用。
  - 理论与实验对得上：Fourier 混叠分析直接预测出 $$C_2$$ 失败、$$C_4$$/$$C_6$$ 有效，并预测了高 $$n$$ 时的 $$O(n^{-2})$$ 衰减。
  - 把"SSL 让旋转鲁棒性变差"解释为同一个 gauge 缺陷，说明预训练能否带来收益要先看架构是否满足这一前提。
  - $$n$$ 可在部署时调整，可以在延迟和鲁棒性之间按场景取舍。
- 局限：
  - 只保证偏置这一项对有限群 $$C_n$$ 不变；网格最近邻置换、池化和整个骨干的 SO(3) 鲁棒性只是经验结果。随机初始化 $$C_6$$ 的 1.3% 下降与 No RPE 持平，说明在全监督下 GE-RPE 的旋转鲁棒性并不比直接去掉偏置更好，主要收益在 iid 精度和与 SSL 的配合上。
  - 头条的 53% 对 1.3% 跨了不同训练配方；同配方下 Standard RPE 自身只有 1.1% 下降，旋转崩溃有多少来自 gauge、多少来自配方，读者需要自己分辨。
  - val 只有 40 张，val 与 test 之间约 36 mIoU 的差距在所有方法上都存在，作者没有给出原因；全监督下 GE-RPE 与 No RPE 的差距在种子方差之内。
  - $$O(n^{-2})$$ 依赖有界变差假设，对角向结构更尖锐的偏置参数化会退回 $$O(1/n)$$；也不处理卷帘快门等非刚性形变。
  - SO3UFormer 的数字直接引自原文，没有在相同协议下重跑。

## 延伸思考
- GE-RPE 只平均偏置这一个标量，而 gauge 等变网格 CNN 是对特征做平行移动。作者提到的下一步是把它推广到特征层的 gauge 等变传输，以支持法向、光流这类切向量任务。这条路线的代价和兼容性值得关注。
- 同样的"有限群 Reynolds 平均偏置"思路可以直接搬到其他没有全局坐标系的流形上的 Transformer，比如一般三角网格或点云表面上的窗口注意力。
- Structured3D 上 $$C_4$$ 略胜 $$C_6$$，作者归因于矩形结构激发了 $$m=4$$ 模态。这提示最优 $$n$$ 可能取决于场景统计，部署时按数据选择 $$n$$ 是个可以细化的方向。
- 对图形学下游（全景 IBL、重光照、VR 视频分割），这项工作的意义在于旋转稳定的编码器能减少因倾斜导致的渲染闪烁。论文里的 IBL 实验只是单反射铬球探针，在真实重光照管线中的效果还需要验证。
