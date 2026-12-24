# Dispatch 49 · NVIDIA Rubin：大模型训练、长提示与逐词生成分别快在哪里

2026-11-30 · NPU Frontier Dispatch · 2026-12-03 增订

从 Hopper、Blackwell 到 Rubin、Groq 3 和 TPU，对照训推架构和 MLPerf。含八人 128K 的 20 ms 模拟扫参及连续与打散 KV 微基准脚本，硬件数据待测。

## 2022–2026 芯片时间线：从八卡服务器到 Rubin 与 Groq 3

如果只记三步：Hopper 先把八张 GPU 接成一个训练节点；Blackwell 把高速互连扩到一整柜；Rubin 则让通用 GPU 柜可以与低延迟推理柜分工。后一步没有淘汰前一步，八卡 HGX 和纯 GPU 推理仍有各自的位置。以下只看数据中心大模型主线，不把桌面显卡、CPU、LPU 和 GPU 混排成性能榜。

### 五年时间线：发布了什么，系统变在哪里？

从最新到最旧；年份指对应产品事件，不是架构代号首次在路线图上出现的年份。

| 时间与状态 | 芯片 / 架构变化 | 服务器含义 |
| :--- | :--- | :--- |
| 2026 · 1 月平台公告；8 月 LPX 量产；11 月确认 NVL72 已出货。[CES 平台公告](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Kicks-Off-the-Next-Generation-of-AI-With-Rubin--Six-New-Chips-One-Incredible-AI-Supercomputer/default.aspx)、[LPX 量产公告](https://blogs.nvidia.com/blog/vera-rubin-lpx-spectrum-x-nvlink-fusion/)、[11 月出货确认](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2027/) | Vera CPU + Rubin GPU；HBM4、第六代 NVLink。另一条线是 Groq 3 LPU。 | 72 颗 Rubin GPU 与 36 颗 Vera CPU 构成 NVL72；低延迟服务可在柜外另配 LPX，不是每台 Rubin 都有 LPU。 |
| 2025 · 3 月发布 Blackwell Ultra。[Blackwell Ultra 公告](https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Blackwell-Ultra-AI-Factory-Platform-Paves-Way-for-Age-of-AI-Reasoning/default.aspx)、[Blackwell Ultra 架构表](https://developer.nvidia.com/blog/nvidia-blackwell-ultra-for-the-era-of-ai-reasoning/) | B300 / GB300 仍属 Blackwell 家族，提升 attention 处理能力和可用的显存容量。 | GB300 NVL72 继续采用 72 GPU + 36 Grace CPU，整柜 GPU 显存约 20 TB。与前代柜相比，带宽不变不代表可承载的上下文或并发不变。 |
| 2024 · 3 月发布 Blackwell。[Blackwell 发布](https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-a-new-era-of-computing) | 两块计算裸片组成一个逻辑 GPU；第二代 Transformer Engine 增加微块缩放与 FP4，减少搬运权重的字节。 | 两种形态并行：HGX B200 是八卡节点；GB200 则用一颗 Grace 配两颗 Blackwell GPU，36 个这样的模块通过 NVLink 5 接成液冷 NVL72。 |
| 2023 · 5 月公布 DGX GH200；11 月发布 H200，公告预计系统次年二季度起交付。[DGX GH200 公告](https://nvidianews.nvidia.com/news/nvidia-announces-dgx-gh200-ai-supercomputer)、[H200 公告](https://nvidianews.nvidia.com/news/nvidia-supercharges-hopper-the-worlds-leading-ai-computing-platform) | H200 沿用 Hopper，换 HBM3e：141 GB、4.8 TB/s。GH200 则是 Grace CPU 与 Hopper GPU 的组合，不是 H200 的下一代。 | 前者提高单 GPU 能驻留的权重和 KV 容量；后者用 NVLink-C2C 连接 CPU 和 GPU，为后来按超级芯片组织机柜提供了先例。 |
| 2022 · 3 月发布 H100；9 月宣布量产。[H100 发布](https://nvidianews.nvidia.com/news/nvidia-announces-dgx-h100-systems-worlds-most-advanced-enterprise-ai-infrastructure)、[H100 量产](https://nvidianews.nvidia.com/news/nvidia-hopper-in-full-production) | Hopper 的 Transformer Engine 引入 FP8 混合精度；代表 SKU 为 H100 SXM，80 GB HBM3。 | DGX H100 每节点 8 GPU，节点内用 NVLink / NVSwitch；扩大训练集群还要考虑节点间网络，八卡带宽不能当作全网带宽。 |

![单 GPU 峰值 HBM 带宽（TB/s）：2026 Rubin 19.2；2025 GB300 8；2024 GB200 8；2023 H200 4.8；2022 H100 3.35。](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/hbm-timeline.svg)

五年带宽对照 · 七十二卡机柜已归一到每颗 GPU；横轴从零开始。两条 Blackwell 柱子一样长；差别在显存容量、注意力计算和联网。Groq 3 LPX 的片上 SRAM 是另一类存储，没有画在同一条轴上。

H100、H200 采用 SXM 参考值；GB200、GB300 各取 NVL72 的整柜 HBM 带宽 576 TB/s 除以 72，均为每 GPU 8 TB/s；Rubin 直接取交付规格里的单 GPU 栏 19.2 TB/s。由此算出的 5.73 倍是 Rubin 相对 H100 的显存带宽比，不是训练或推理提速倍数。数据：[HGX H100/H200 参考表](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components)、[GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)、[GB300 NVL72](https://www.nvidia.com/en-us/data-center/gb300-nvl72/)、[Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)。

### 2026 新芯片：Rubin 保留通用性，Groq 3 用 SRAM 换响应时间

Rubin GPU 面向训练、预填充和解码：每颗有 288 GB HBM4，适合保留大模型分片与长上下文 KV。Vera CPU 负责主机侧工作，NVLink 6 Switch 连柜内 GPU，ConnectX-9 与 Spectrum-6 负责向外联网，BlueField-4 可卸载基础设施任务。三条路径要分开：读本卡 HBM、访问同柜其他 GPU、跨柜发激活，各有各的等待时间。[Vera Rubin NVL72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)、[七款芯片在系统里的位置](https://developer.nvidia.com/blog/nvidia-vera-rubin-pod-seven-chips-five-rack-scale-systems-one-ai-supercomputer/)。

Groq 3 是 LPU 芯片（型号 LP30），LPX 才是机柜。单颗约 500 MB 片上 SRAM，标称 150 TB/s；编译器事先安排数据何时从存储移到计算单元、何时传给下一颗芯片。它牺牲单芯片存储容量，换取可预测的逐 token 执行。256 颗 LPU 合计约 128 GB SRAM，另有 DDR5；不能把全柜约 40 PB/s 的片上带宽拿来和一颗 Rubin 的 HBM 带宽相除。NVIDIA 已宣布 LPX 量产，Nebius 已宣布采用，这两件事都不等于每家云已普遍开放。[Groq 3 LPX 产品规格](https://www.nvidia.com/en-us/data-center/lpx/)、[LP30 的片上数据流](https://developer.nvidia.com/blog/inside-nvidia-groq-3-lpx-the-low-latency-inference-accelerator-for-the-nvidia-vera-rubin-platform/)、[Nebius 采用公告](https://nebius.com/blog/posts/nvidia-groq-3-lpx-nebius-token-factory)。

### 同一个推理请求，有三种拆法

NVIDIA 公布的三种可选配置，不是三个必须依次执行的阶段。

| 分工方式 | Rubin 做什么 / LPX 做什么 | 链路要传什么 |
| :--- | :--- | :--- |
| 按阶段：预填充 / 解码 | Rubin 读提示并建 KV；LPX 接手全部解码。 | 每轮交接 KV。输入越长，交接的体积越值得量。 |
| 按层内算子：Attention / FFN | Rubin 保留 KV、算解码注意力；LPX 算前馈网络或 MoE 专家。 | 传中间激活并回传结果，不用逐层搬整份 KV；要防高频往返拖慢逐 token 延迟。 |
| 按模型：草稿 / 验证 | LPX 用小模型先拟几个 token；Rubin 上的大模型并行验证。 | 传候选 token 与验证反馈，两边各留自己的 KV。接受率低，草稿算得快也未必省时。 |

选型时先在同一模型、精度、提示长度和到达流量下建立纯 Rubin 基线，再看加 LPX 后每用户的 token 间隔 P95 是否下降，以及满足同一延迟目标的总吞吐是否仍划算。三种拓扑搬的分别是 KV、激活和 token，不能用同一个“跨柜带宽”数字替代。[NVIDIA Hot Chips：三种部署方式](https://developer.nvidia.com/blog/how-nvidia-groq-3-lpx-unlocks-ultrafast-interactivity-at-long-context-on-nvidia-vera-rubin/)。

## 先分清芯片、机柜和路线图

截至 2026 年 11 月 30 日，最新已开始出货的大模型训推平台是 Vera Rubin NVL72。Rubin 是 GPU，Vera 是 CPU，NVL72 是把 72 张 Rubin GPU 和 36 颗 Vera CPU 接起来的机柜。它的上一代可比对象是 Blackwell Ultra 的 GB300 NVL72。同样写着 NVL72，不表示一条跑分动用了整柜：下面的推理提交实际用了 32 张。

Groq 3 LPX 是另一类产品：NVIDIA 8 月宣布它已量产，定位是配合 Rubin 加速延迟敏感的逐 token 生成。它不是取代训练 GPU 的下一代通用卡，也不能把 Rubin 平台的所有推理成绩归功于 LPX。至于 11 月 SC26 公布的 Rubin HPC，目标是科学计算、工程和数据分析，官方预计 2028 年可用；它不属于下文已交付系统的比较。

来源：[Rubin 单卡与 NVL72 官方规格](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)；[NVIDIA FY2027 第三季度交付说明](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2027/)；[NVIDIA Hot Chips：Groq 3 LPX 的分工与量产状态](https://blogs.nvidia.com/blog/vera-rubin-lpx-spectrum-x-nvlink-fusion/)；[SC26：Rubin HPC 公告](https://blogs.nvidia.com/blog/rubin-hpc/)。

## 单卡规格该怎样读

按 11 月核对的产品规格表，一张 Rubin GPU 配 288 GB HBM4，标称显存带宽 19.2 TB/s、NVLink 带宽 3 TB/s；整柜显存合计 20.7 TB，不是一张卡能以本地带宽访问的单块内存。7 月架构文章里的早期带宽数字较高；这里用较新的产品页记规格，用架构文章理解机制，不混算。

同一张卡，官方列 NVFP4 推理 50 PFLOPS（稀疏峰值）、NVFP4 训练 35 PFLOPS（稠密峰值）、FP8/FP6 训练 17.5 PFLOPS（稠密峰值）。50 除以 35 不能算出推理比训练快多少；专家只选少数路由的 MoE，也不等于矩阵满足硬件的结构化稀疏条件。

更能揭示方向的是两项看似相反的改动：矩阵 B 可以存成 3 位索引，由张量核心边读边查表，减少权重搬运；softmax 用到的 FP32 指数指令，每时钟、每个流式多处理器的吞吐却是初代 Blackwell 的 2 倍。前者不是全模型 FP3，后者也不是所有 FP32 算力翻倍。低比特把矩阵乘做快后，保留高精度的短环节反而更重要。

来源：[Rubin 单卡与 NVL72 官方规格](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)；[NVIDIA Rubin GPU 架构详解](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)。

## 一次矩阵乘：19.2 TB/s 能用上多少？

先追一块权重。Rubin 把两个计算裸片用封装内的 NV-HBI 连成一颗 GPU，合计 224 个 SM（流式多处理器）、896 个 Tensor Core。它们不是 896 个各享 19.2 TB/s 的矩阵单元：这个数字是整颗 GPU 的 HBM4 接口峰值。片上缓存命中就不必读 HBM；访问另一裸片与经 NVLink 访问另一张卡又是两条不同的路径。CUDA 的局部性域可以让计算与其主要访问的内存靠近，这解决的是数据放在哪里，而非把带宽相加。

把 Y = XW 切成小矩阵块（tile）。一种 CUDA 实现让异步张量搬运单元 TMA 把下一对输入块从全局内存搬进共享内存 B，同时 Tensor Core 消费已就绪的 A，在张量内存 TMEM 中保留部分和。沿求和维 K 继续累加，最后才写回输出。TMA 是搬运引擎，TMEM 是片上存储，不是同一个东西。双缓冲要等“新块就绪”和“旧缓冲用完”两个信号；多开一级也会多占共享内存，可能减少同时驻留的线程块。

[专题图 A · 双缓冲怎样隐藏一次输入搬运（精读版）](https://lloo099.github.io/mission717/reads/dispatch-49-nvidia-rubin-training-inference.html#rubin-memory)。看中间一列：B 的搬运和 A 的乘加重叠。若搬 B 比算 A 更久，差额仍是停顿。流水线能隐藏等待，不能消除必须读取的字节。

算一笔权重账（本站推导，不是跑分）：W 是 4096 × 4096 的稠密矩阵，一次冷读，乘加计 2 FLOPs。BF16 权重占 32 MiB；若用下文的一维 NVFP4 打包，数值占 8 MiB、局部比例因子再占 1 MiB，另有一个全局因子。单个 token 只做约 3355 万 FLOPs；仅按权重流量算，强度从 1 提到约 3.56 FLOP/B。若 64 个 token 完全复用同一份权重，这两个上界才升到 64 和约 228 FLOP/B。激活、输出、对齐、重读都会改变实值。

19.2 TB/s 满速冷读 9 MiB，光权重就要约 0.49 微秒。反过来，用稠密 NVFP4 的 35 PFLOPS 除以这个带宽，理论转折点约为 1823 FLOP/B。例子中的小批解码远在它下方：再添乘法器也不能让必读的字节早点到。大批预填充能摊薄权重读取，但是否变成算力瓶颈，要用实际字节和实际算子形状重算。

来源：[Rubin GPU 架构详解](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)；[交付产品的单 GPU 规格](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)；[CUDA 异步搬运与流水线](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)；[CUDA 13.5 的 Rubin 局部性域](https://developer.nvidia.com/blog/nvidia-cuda-13-5-brings-nvidia-vera-rubin-ga-support/)。

## 三个算子：该少读、少写，还是少等？

### MoE：地址准备、专家计算与跨卡分发是三笔账

假设两个专家的权重形状相同，却放在不同地址。搬运描述符记录“从哪里、按什么步长取一个块”。Rubin 可复用描述符模板，在 TMA 指令内覆盖地址和步长；省的是切换专家时改写描述符，不是免读专家权重。张量指令一次能处理更深的 K，官方示例原来的四次 K 循环变成两次，但路由给某专家的 token 太少，仍可能凑不满一个计算块。

跨卡时还有另一种等：远端要知道数据已到，才能开始消费。Rubin 的 NVLink counted writes 让接收端跟踪写入完成，减少单独传完成标志的同步开销；生产者与消费者按 tile 就绪推进，也能避免等整批完成。两者都不减少路由要求发送的 token 数。实验应分开记录每专家 token 直方图、分发字节和接收后空等时间；只看平均链路利用率会漏掉拖慢整层的最后一个专家。

### 长提示 Attention：不写回与不计算不是一回事

标准稠密注意力先算 QKᵀ，再做行 softmax，最后乘 V。FlashAttention 的做法是分块维护每行的最大值、归一化和与输出累加值，不把整张序列长度平方的分数矩阵写进 HBM。它保留稠密注意力的数学结果（允许浮点舍入差异），省的是中间读写，不是取消成对打分。

Rubin 另有可选路径：先做稠密 QKᵀ，再把中间分数按每四项保留两项的结构压缩，同时记录位置。后续 softmax 和乘 V 可利用非零项；输出形状仍是稠密的，但数值不保证等于原始注意力。这不是要求权重 2:4，也不是把所有注意力变为线性复杂度。与稠密实现对照时，既要量中间写回与 kernel 时间，也要检查长文检索质量。

### 逐 token 解码：压 KV 才能改变跨步保存的历史

注意力分数只服务当前步，KV cache 却要留给以后每一步。举例：一条序列，32 层、8 个 KV 头、头维度 128、长度 32768，BF16 的 K、V 合计 2 × 32 × 8 × 128 × 32768 × 2 B = 4 GiB。压缩临时分数不会让这 4 GiB 消失。降低 KV 精度能提高容量上限；若读时解包、缩放或跨卡取 KV 成了瓶颈，每用户生成速度未必同步改善。

来源：[Rubin 的 TMA、激活稀疏与跨卡同步](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)；[FlashAttention 原论文](https://arxiv.org/abs/2205.14135)；[NVIDIA 的 KV 分层与搬运设计](https://developer.nvidia.com/blog/five-ways-nvidia-co-design-maximizes-the-value-of-every-byte-in-the-ai-factory/)。

## FP4 的四个位之外，芯片还要算什么？

FP4 的 E2M1 数值只有符号位、两位指数和一位尾数。为了让同一组编码覆盖不同量级，矩阵分块另存比例因子。判断“支持 FP4”至少要问四件事：什么以 4 位存储，乘法吃什么，部分和用什么精度，缩放是在乘加路径里完成，还是要写回再处理？

**一维打包的格式账；不含对齐、转置副本及全局因子摊销**

| 格式 | 每块局部因子 | 平均位数 / 元素 | 对设计的含义 |
| :--- | :--- | :--- | :--- |
| NVFP4（1D） | 16 个 E2M1 共用 1 个 E4M3 | 4 + 8/16 = 4.5 | 另有张量级 FP32 因子；局部尺度不只取 2 的幂 |
| MXFP4（OCP） | 32 个 E2M1 共用 1 个 E8M0 | 4 + 8/32 = 4.25 | 局部尺度取 2 的幂，元数据更少，尺度选择更粗 |

用 NVFP4 解码一个数：近似值 = 四位编码代表的数 × 块因子 × 全局因子。设后两项是 0.5 和 1，原值 1.4 先除以 0.5 得 2.8，就近取可表示的 3，解码得 1.5；同块里的 0.05 就近舍入则会变成 0。缩小块能让异常值少影响邻居，代价是更多因子、读取和缩放。上表是格式示例；Transformer Engine 的训练配方对权重默认用 16 × 16 二维块，实际物理字节还取决于布局和副本。

矩阵乘不能先把各块的编码盲目相加，最后只乘一个比例：沿 K 的不同块有不同的尺度。等价的计算是把每块点积按输入两侧的因子还原，再将部分和以较高精度相加。支持 block-scale MMA 的指令一并接收数据和因子，不要求先在显存展开整张 FP32 矩阵。W4A16 只说明权重 4 位、激活 16 位，不等于 W4A4 的原生乘法；KV4 又只说明缓存格式。

反向传播还会换求和方向：输入梯度用 dY·Wᵀ，权重梯度用 Xᵀ·dY。前向适用的分块不一定适合转置后的乘法。NVIDIA 的训练配方对梯度采用随机舍入，并在权重梯度乘法前用随机 Hadamard 变换分散异常值。论文报告的是特定模型和配方的收敛结果，不是所有层、所有更新或 Rubin 实测都能降到 FP4。对芯片设计，更有用的问题是：能否省掉主路径的 FP32 张量搬运，同时给缩放、累加和数值敏感操作留下更宽的通路？

来源：[Transformer Engine：NVFP4 配方与张量布局](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html)；[OCP MX 格式规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/)；[PTX：矩阵乘与 block scaling](https://docs.nvidia.com/cuda/parallel-thread-execution/#tcgen05-instructions-tcgen05-mma)；[NVFP4 预训练论文](https://arxiv.org/abs/2509.25149)。

## 换成 Google TPU：矩阵阵列为什么会等向量单元？

TPU 上也能追同一块数据。用 JAX Pallas 写分块矩阵乘时，DMA 把 HBM 里的块预取到片上向量内存 VMEM，矩阵单元 MXU 用脉动阵列做乘加，向量单元 VPU 做逐元素与归约运算。按合适的 tile 形状做双缓冲，才能让上一块计算盖住下一块搬运。块太小，DMA 启动难摊薄；维度不对齐，填充的元素也会占用阵列。问题与 GPU 相通，但不能把 VMEM 当成 CUDA 缓存、把 MXU 个数和 Tensor Core 个数直接相比。

**Google 公布的单芯片规格；不是同模型实测**

| 指标 | TPU 8t | TPU 8i |
| :--- | :--- | :--- |
| 目标工作负载 | 大规模训练 | 采样、服务与推理 |
| HBM 容量 / 带宽 | 216 GB / 6.528 TB/s | 288 GB / 8.601 TB/s |
| 片上 VMEM | 128 MB | 384 MB |
| FP4 峰值（Google 口径） | 12.6 PFLOPS | 10.1 PFLOPS |
| 跨芯片设计 | 3D torus，适合规则邻接通信 | Boardfly + 集合通信加速引擎 CAE |

为什么推理版的 FP4 峰值反而低？8i 把更多资源给了片上存储、HBM 和小规模频繁通信。更大 VMEM 能多留一些正在处理的 KV 块，并不等于整条长上下文放得下。Google 的 1024 芯片例子中，最远路径从环面网络的 16 跳变成 Boardfly 的 7 跳；它说明的是拓扑，不是延迟变成 7/16。11 月公布的 8i Max 则把两颗 8i 合在一个封装，不能把封装的总带宽填进上表的单芯片栏。

最能指导低比特设计的是 Google 的 Ironwood（v7x）仿真。对一个 DeepSeek-V3 专家形状做分块 FP8 矩阵乘，MXU 为每块输出部分点积，VPU 要为每个输出、每块做约三次向量操作来缩放。沿 K 的块长从 512 降到 256、128 时，相对单一张量尺度基线的耗时约为 1.0×、1.2×、2.4×。这里数字越大越慢；这是特定形状的仿真，不是 TPU 8 或 Rubin 的实测。8t 对 MXFP4/MXFP8 有专门的缩放支持，应重新测拐点。

[专题图 B · 缩放跟不上矩阵乘时，块越小反而越慢（精读版）](https://lloo099.github.io/mission717/reads/dispatch-49-nvidia-rubin-training-inference.html#tpu)。基线为每张量一个缩放因子，横轴为相对耗时，越短越好。这里的块长不是 NVFP4 或 MXFP4 的格式常数。

可复现实验：固定专家权重、token 分布和输出误差容限，只改芯片和块长都支持的量化实现；记录每次 GEMM 的用时、HBM 实际读写、矩阵单元忙碌比例和向量缩放所占时间。再把同一算子放回模型，按等质量、等延迟目标比较可服务的 token/s。若字节变少但 GEMM 变慢，下一块值得做的硬件很可能是缩放与累加通路，而不是另一排乘法器。

来源：[Google：8t / 8i 架构与规格](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)；[Google：8tx 与 8i Max 的封装和网络](https://cloud.google.com/blog/topics/ai-infrastructure/tpu-8tx-and-tpu-8i-max)；[JAX Pallas：TPU 流水线](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html)；[Google：Ironwood 缩放仿真的条件与结果](https://developers.googleblog.com/tpu-model-design-considerations-and-optimization-guide/)。

## 训练与后训练：同样 1,024 张卡，两种收益

以下是 MLPerf Training v6.1 的质量达标计时，单位为分钟，越低越好。两代都固定 1,024 张 GPU，倍率按 GB300 用时除以 Rubin 用时计算。指标包含软件与通信，不是只测一个矩阵核，更不是从零训练完整模型的时间。

| 基准（各 1,024 GPU） | GB300 NVL72 | Vera Rubin NVL72 | 达标速度比 |
| :--- | :--- | :--- | :--- |
| DeepSeek-V3 671B，MoE 训练 | 8.03 分钟 | 4.14 分钟 | 1.94× |
| Qwen3.5-397B，GRPO 后训练 | 13.78 分钟 | 10.44 分钟 | 1.32× |

GRPO 还要生成样本、计算奖励、更新策略。同一轮的 Rubin 提交换用 vLLM 推理后端为 10.94 分钟，不能把软件差异算成芯片差异。MLCommons 也说明，这两项基准的提交在线性层用的是 FP8；这些达标时间不是“全程 FP4 训练”的证据。

来源：[NVIDIA 提交说明与逐项成绩](https://developer.nvidia.com/blog/nvidia-vera-rubin-nvl72-achieves-up-to-2x-blackwell-ultra-performance-in-mlperf-training-v6-1/)；[MLCommons Training v6.1 汇总与精度披露](https://mlcommons.org/2026/11/mlperf-training-v6-1-insights/)。

## 推理：为什么系统更快，用户却等得更久

预填充（prefill）并行处理整段输入，决定首个 token 要等多久；解码（decode）反复读取权重和历史 KV，并逐步生成后续 token。长提示、大批量和单用户低延迟对应不同瓶颈。Rubin 用 HBM4 和机柜互连承载上下文与分布式计算，LPX 是低延迟解码的可选搭档。把这两段分开部署时，搬运 KV 的时间也算在账内。

下面选同一个 NVIDIA 提交，而不是跨代挑最好的一行：2026 年 11 月 23 日，MLPerf Endpoints v1.0，Kimi K3，agentic_combined，32 张加速器，TensorRT-LLM + Dynamo。模型、系统和服务栈不变，只改变并发。设备分类为 Available；该提交在核对时仍为 Provisional（待 MLCommons 验证），披露中没有把成绩归因于 LPX。

| 并发请求 | 系统 token/s | 每用户 token/s | 首 token P90 |
| :--- | :--- | :--- | :--- |
| 112 | 8,266.7 | 73.8 | 0.91 秒 |
| 512 | 25,829.2 | 50.4 | 3.26 秒 |
| 1,536 | 48,928.6 | 31.9 | 9.19 秒 |

若服务目标是 P90 首 token 不超过 1 秒，这三档里只有 112 并发达标。1,536 并发虽然输出的总 token 最多，却不是该服务目标下的最优点。另一个常见数字“最高 3.7 倍”来自 9 月 MLPerf Inference v6.1 对 Qwen3-VL 的 Rubin 预览提交，比较的是相对 GB300 的吞吐，不是 Kimi K3 单用户加速。

来源：[MLCommons Endpoints：Kimi K3 完整提交（11 月 23 日）](https://results.mlcommons.org/endpoints/report?run=fc5c17d9-e1ec-4e63-ab96-ec055667acc1&source=phase2&submission=ecd1a0ac-bf16-4a46-93b5-1250a59b602f)；[NVIDIA Hot Chips：Groq 3 LPX 的分工与量产状态](https://blogs.nvidia.com/blog/vera-rubin-lpx-spectrum-x-nvlink-fusion/)；[MLPerf Inference v6.1 的 Rubin 预览提交说明](https://blogs.nvidia.com/blog/vera-rubin-nvl72-mlperf-inference/)。

## 研究提案：一颗面向多用户在线 Agent 的低比特推理芯片

想象八个人同时用代码助手。有人正在等测试，有人刚拿到日志，有人马上要发下一条工具指令。芯片不必懂工具；它要做的是让准备好的人尽快拿到下一个 token。把问题拆开看：**八人可以共用一份模型权重，但不能共用八段不同的历史。**本文提出的是一颗以低延迟解码为目标的单芯片研究原型，不是复刻 Groq 或 Rubin，也暂不假设 GPU 和解码芯片拆开一定有收益。

![八人共用一份权重，各读自己的 KV；两条通路共用 HBM 端口。下方时间轴放大默认模拟中第一层的 DMA 与矩阵计算。](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/agent-chip-research.svg)

研究示意 · 单芯片解码数据通路及首层事件（本站图）。看图下半部：W0 装到 A 槽之后，阵列为八行计算，HBM 同时向 B 槽装 W1。计算条比搬运条短，下一组没到时，阵列仍会等。这是默认配置的模拟事件。 [查看原图](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/agent-chip-research.svg)。

### 一、先跑通一个解码步：省下来的究竟是哪笔账？

假设约 32B 的稠密模型、32 层、8 个 KV 头、头维 128；八位用户都已读完提示，每人有 32,768 个历史位置，彼此不共享前缀。模型权重用 MXFP4（四位数值加分块缩放因子），历史 KV 用 BF16（16 位）。把八人当前的输入排成八行：矩阵单元从片上 SRAM 取同一个权重块给八行做乘法；到了注意力，搬运器再按会话的地址清单（页表）取各人的历史。两条路都用同一个 HBM 显存端口。计算槽 A 的数据时可以向 B 装下一块，但如果 B 没准备好，矩阵单元还是要等。见 [OCP MX 规格](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1.0-spec-final-pdf/) 和 [PagedAttention 论文](https://arxiv.org/abs/2309.06180)。

八人各出一个 token，模拟器记了一份约 **16.97 GB 的权重读取**，以及八份合计 **32 GiB 的历史 KV 读取**，另有约 1 MiB 的新 KV 写入。按相同模型参数推算：8 人时，平均每人约 **16,200 个历史位置**，KV 读量就追平权重；改用带比例因子的 MXFP8 KV 后，交点推到约 **31,400**。这是**字节量交点**，不是延迟交点：逐页寻址、启动次数和解包也会花时间。

模拟器对照：只改变表中一项；单步是八人各产出一个 token。

| 相对 8 人基线的改动 | 单步用时 | 读法 |
| :--- | :--- | :--- |
| 基线：双缓冲、3 TB/s 有效 HBM 带宽 | 20.98 ms | 历史 KV 占主要读量 |
| 只把矩阵有效算力翻倍 | 20.97 ms | 本设定下，阵列更多时候在等数据 |
| 只把 HBM 有效带宽翻倍 | 12.42 ms | 搬运明显加快，仍有计算与启动成本 |
| 只把 KV 从 BF16 改为 MXFP8 | 15.43 ms | 含缩放因子的 KV 从 32 降到 16.5 GiB |
| 只把每次搬运从可合并 8 页改成逐页 | 39.33 ms | 字节不变，但要启动更多次 |
| 只把双缓冲改为单缓冲 | 28.74 ms | 同一槽不能边读边覆盖，搬运与计算串行 |

模型假设：共享 80 GiB HBM 预算、矩阵有效速率 160 TFLOP/s、注意力有效速率 60 TFLOP/s、每次 DMA（硬件搬运）启动 40 ns；基线假设页布局允许把同一用户至多 8 个相邻逻辑页作为一组搬运。以上是本站事件模拟，不是逐周期硅片模型，也没有校准压缩后的质量或解包代价；不能从表里读出成本、电耗或完整 Agent 响应时间。

### 二、先做三个能否定设计假设的实验

**1. 访存：到底要多宽的链路，还是更少、更大的搬运？** 固定模型和输出质量，扫 1/2/4/8 个就绪会话和 4K/16K/32K 历史；同一配置下分别测连续与打散的 KV 页面、不同的 DMA 合并大小。在现有加速器上测顺序读、按页读带宽与单次搬运启动时间，一部分用于校准，另一部分留给验证。只有聚合收益在打散页上还能保住，才值得为页表预取与 DMA 聚合专门加硬件。

**2. 量化：少读的字节，能不能变成更快又正确的回答？** 先固定 MXFP4 权重，只比较 BF16 与 MXFP8 KV；分别测实际读量、解包/缩放耗时和注意力错误。除了通用文本质量，还要用长日志里的关键信息检索、工具参数精确匹配、最终任务通过率来验收。预先定质量容忍线；若超线，就保留高精度 KV 回退。这里最值得试的硬件点，是让比例因子跟数据一起进入计算路径，而不是解包后再写回显存。

**3. 服务：人多了，真的还有更多任务能按时完成吗？** 用同一批会话回放两种负载：持续就绪、工具结果集中返回。比较只限制人数的批处理，与同时限制总 KV 读量、照顾等待时间的调度；观察慢请求是否长期被插队。配对比较纯 GPU 和专用解码方案时，还要把长输入预填充和 KV 交接加回来。分别报首 token 时间、token 间隔及任务完成时间的 P95（95% 的请求不超过该值），最后比较**同一质量、同一延迟约束下，每小时能完成多少任务**。回放方法可参考 [AA-AgentPerf 的轨迹回放方法](https://artificialanalysis.ai/articles/aa-agentperf/)。

第一阶段先用事件模型做筛选，第二阶段只把暴露出误差的部分换成更细的模型：小矩阵阵列可用 [SCALE-Sim v3](https://arxiv.org/abs/2504.15377)，显存地址布局与冲突可用 [Ramulator 2.0](https://github.com/CMU-SAFARI/ramulator2)。它们尚未接入本站原型。**当前优先验证的是分页 KV 搬运和小批量权重复用能否同时成立；如果真实数据表明用户主要在等预填充、跨设备交接或工具，就不应优先投入解码芯片。**

## 未来推演：2027–2031 年，Agent 芯片会把算力放在哪里？

想象同样八个人用代码助手，从每人记住一份日志变成记住半个代码库。模型权重并没有变大，但每个新 token 要翻查的历史可能翻几倍。**我们的推演是：未来的多用户 Agent 芯片，首先要解决“历史放在哪里、要读多少、能否就地算”，其次才是加多少低比特乘法器。**以下按 2026 年 12 月 3 日核对，分开写公告、简单算账和架构假设。

### 先把厂商已披露的方向和本站推断分开

NVIDIA 与 Cerebras 12 月 1 日公告：初期方案由 GB300 NVL72 处理提示词，Cerebras CS-3 负责逐 token 生成，Dynamo 协调，两边有 KV 转移；Rubin NVL72 搭配 CS-4、CS-5 列在 2027 年路线图。它与 Rubin + Groq 是两种产品组合，不是同一套跑分。Google 公布的 TPU 8i Max 则把两颗 8i 放到同一封装，扩的是算力、片上 SRAM 和 HBM 带宽。**一个例子把不同工作放到不同设备，另一个把更多内存和算力放近；公告都不能证明哪一种对你的请求更快。** [NVIDIA 12 月 1 日公告](https://nvidianews.nvidia.com/news/cerebras-and-nvidia-collaborate-to-accelerate-agentic-inference)、[Google TPU 8i Max 公告](https://cloud.google.com/blog/topics/ai-infrastructure/tpu-8tx-and-tpu-8i-max)。

NVIDIA 自身披露的 Rubin Ultra / Kyber 方向继续扩大 NVLink 域，并计划用直接光链路跨机柜连接；Feynman 平台还提到新一代 LPU LP40。这里把它们视为互连和专用生成继续发展的证据，不把路线图当作交付承诺，也不据此填写未来芯片的频率、位宽或吞吐。[Rubin Ultra / Kyber 技术路线图](https://developer.nvidia.com/blog/nvidia-vera-rubin-pod-seven-chips-five-rack-scale-systems-one-ai-supercomputer)、[Feynman 平台披露](https://blogs.nvidia.com/blog/gtc-2026-news/)。

### 压力测试：八人从 32K 到 128K，80 GiB 先卡在哪里？

沿用上一节 32B 稠密模型、32 层、8 个 KV 头、头维 128，1K = 1,024。权重约 16.97 GB（约 15.8 GiB），每步八人各出一个 token，假设权重理想共读一次、全注意力把所有历史都从 HBM 读一遍；没有共享前缀。下表的带宽是为了在 20 ms 内搬完这些字节所需的**最低有效带宽**，没算新 KV 写入、计算、解包、排队或跨芯通信。不是上一节的事件仿真结果。

本站估算：只计权重和历史 KV；实际容量还要留余量。

| 每人历史 / KV 格式 | 8 人历史 KV | 权重 + KV 驻留 | 20 ms 所需读带宽下界 |
| :--- | :--- | :--- | :--- |
| 32K · BF16 | 32 GiB | 47.8 GiB | 2.57 TB/s |
| 128K · BF16 | 128 GiB | 143.8 GiB | 7.72 TB/s |
| 128K · MXFP8 | 66 GiB | 81.8 GiB | 4.39 TB/s |
| 128K · MXFP4 | 34 GiB | 49.8 GiB | 2.67 TB/s |

每用户每个历史位置的 BF16 KV 大小 = 2（K 与 V）× 32 层 × 8 头 × 128 维 × 2 字节；MXFP8 / MXFP4 则分别按每元素 8.25 / 4.25 位打包，含块级尺度，不含页碎片和副本。**128K 时，8 位 KV 仍装不进这颗假设的 80 GiB 芯片；4 位能让容量过关，但不代表一定算得快、答得准。** 如果 4 位伤害工具参数或长日志检索，下一张设计表就得比较加 HBM、按层混合精度、或修改模型的注意力，而不是硬降精度。[OCP MX 格式 1.1](https://www.opencompute.org/documents/ocp-microxcaling-mx-specification-v1-1-0/)。

### 2027–2031：三个时间窗，三道设计题

**2027：先把一个芯片的两条路跑顺。** 保留通用的低比特矩阵单元，增加可编程 KV 页读取与片上解包，让尺度跟压缩数据一起进计算单元；近期历史可选 8/16 位，更旧页再试 4 位，前提是任务成功率不低于预设下限。保留用于部分和、softmax 与敏感归约的较高精度通路。第一优先级是测有效 HBM 带宽、随机页启动成本和缩放耗时，再判断面积该给 SRAM 还是矩阵阵列。

**2028–2029：跨芯时试着“让查询去找历史”。** 设想同一会话的 KV 分在两个带本地计算的 HBM 域：广播当前查询 Q，两边只读自己那段历史，各自算出部分向量和归一化统计量，再合并。不把两个域的 KV 整段汇到中心端，也不把两边 softmax 输出直接相加。这个思路借用已验证的分段归约数学，跨芯实现是本站假设。它省的是跨芯字节，不省本地全注意力读取；如果每层归约或冷热分片不均把 P95 拉高，就应保留单域快路径。[Flash-Decoding 的分段与归约](https://pytorch.org/blog/flash-decoding/)。

![候选架构：查询发到两个本地 HBM 域；各计算自己的 KV 片段，再返回部分结果归约；主机慢内存只用于暂停会话。](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/future-decode-architecture.svg)

本站架构推演 · 查询发向内存，历史留在本地。上行虚线传的是部分向量和归一化统计量，不是历史 KV。另有底部慢层，处理暂停与恢复；它不是正常解码的必经路径。 [查看原图](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/future-decode-architecture.svg)。

同一时期也会有设备间分工，而不一定层层跨机柜。举个数量级：上例单用户 32K 的 BF16 KV 是 4 GiB；若完整交接走一条 100 GB/s 的**有效**链路，只搬数据就约 43 ms。若解码侧平均每步省 4 ms，在其它条件相同且交接不能隐藏时，至少约 11 个后续 token 才抵回这笔开销。工具指令很短时，保留同设备可能更快；有前缀复用、仅传新增 KV 或交接能重叠时，结论可变。这是示意计算，不是 Rubin、LPX 或 Cerebras 实测。

**2030–2031：可能分成两条路线。** 如果完整注意力仍是主流，活跃 KV 就近放在 HBM，短暂停顿的会话按恢复代价留住，更冷的移到主机内存；慢层只负责容量，不宜在每个 token 的关键路径上读。如果模型越来越多用局部窗口加压缩长历史，昂贵的全量读可能减少，片上随机 gather、索引与归约反而更值得做。DeepSeek-V4 的压缩与稀疏注意力是后一方向的实例，不保证别的模型能无损套用。[DeepSeek-V4 技术报告](https://arxiv.org/abs/2606.19348)。

### 怎么证伪：下一版模拟器先加什么？

先做三组同模型对照：**A** 单域全量读取，**B** 同域分层精度，**C** 两个 HBM 域本地注意力加显式归约。把上一节的单端口模型扩成按域记账：分别量本地分页读、跨域消息次数与字节、归约等待；扫描 1/8/32 个就绪会话及 32K/128K，并回放工具集中返回。再用硬件微基准校准，在**同等任务成功率和 P95 响应时间上限**下比较完成任务数和实测能耗。若 B 或 C 的端到端收益被精度损失、排队或交接吞掉，就推翻对应方案。

**本站判断：** 第一版优先做可用实测验证的 **分页 KV 数据通路 + 低比特解包/宽精度归约**。只有单域在 128K 与多人负载上确实不够、而跨域归约又能过延迟目标，才值得为多裸片或专用解码设备付封装和互连成本。现在还不足以断言 FP32 可删，或任何一种硬件会通吃全部 Agent 负载。

## 模拟对照：单域全量、混合精度和双域计算，谁先卡住？

上一节提出三种架构，这次把它们接到同一个**逐组事件模拟器**，跑了 32K / 128K 历史 × 1 / 2 / 4 / 8 位就绪用户。每格表示读完提示后的一个解码步：批里的每人各生成一个 token。所有主实验都用同一约 32B 模型、MXFP4 权重、80 GiB HBM、3 TB/s 总有效 HBM 带宽、160/60 TFLOP/s 矩阵/注意力有效算力；不计预填充、会话排队或工具等待，所以不是 P95，也不是商用芯片实测。

主实验定义 · 相同总显存和总带宽，不等于相同面积和功耗

| 方案 | 历史怎么放与算 |
| :--- | :--- |
| A · 单域全量读 | 全 BF16；单域遍历全部历史。与原模拟器基线一致。 |
| B · 单域混合精度 | 最近至少 2K 位置保留 BF16，较早的整页用 MXFP4（含块尺度）。也遍历全部历史；旧页按 2 TB/s 的假设速率解包，和注意力共用计算路径。 |
| C · 双域本地计算 | 仍为 BF16；每域 40 GiB、1.5 TB/s、30 TFLOP/s 注意力算力。按页组交替分片，广播 Q，回传部分向量和归一化统计量再合并；权重在两域理想条带化，不另计权重互连代价。 |

![同一标尺的堆叠条形图：32K 与 128K，每个面板对比 1、2、4、8 人时权重、KV、通信阶段；128K 八人时两个 BF16 方案超容量。](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/decode-architecture-sweep.svg)

本站模拟 · 三种架构、两档历史与四档并发。权重条基本不变；用户增多主要拉长 KV 条。容量超限的配置不画延迟，避免把“跑不了”误看成零耗时。 [查看原图](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/decode-architecture-sweep.svg) · [原始结果 JSON](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/decode-architecture-sweep.json)。

八人表示八人各生成一个 token；容量不足的格子没有运行时间

| 历史与并发 | A · 单域全量 | B · 单域混合 | C · 双域 BF16 |
| :--- | :--- | :--- | :--- |
| 32K · 1 人 | 8.64 ms | 8.06 ms | 8.54 ms |
| 32K · 2 人 | 10.40 ms | 9.25 ms | 10.15 ms |
| 32K · 4 人 | 13.93 ms | 11.61 ms | 13.38 ms |
| 32K · 8 人 | 20.98 ms | 16.35 ms | 19.83 ms |
| 128K · 1 人 | 13.92 ms | 11.49 ms | 13.33 ms |
| 128K · 2 人 | 20.96 ms | 16.10 ms | 19.73 ms |
| 128K · 4 人 | 35.04 ms | 25.33 ms | 32.53 ms |
| 128K · 8 人 | 超容量（需 143.8 GiB） | 43.79 ms | 超容量（需 143.8 GiB） |

### 把三个容易误读的结果拆开

**32K：人少时先等权重，人多时再等 KV。** A 在 1 人时，权重与线性层占 6.88 / 8.64 ms；到 8 人时，这一段仍约 6.89 ms，KV 阶段却升到 14.09 ms。B 把 8 人的单步从 20.98 降到 16.35 ms，约少 22%。C 只降到 19.83 ms，约少 5.5%；等总带宽下，两个域主要是把各自的 DMA 启动重叠了，并没有把总带宽翻倍。

**128K × 8：容量和延迟是两条门槛。** A/C 的 BF16 历史连同权重需要约 143.8 GiB，超出 80 GiB。B 的驻留估计约 51.3 GiB，能放下，但每步仍要 43.79 ms。只看 B 的历史阶段，DMA 忙约 23.18 ms，注意力计算路径忙约 36.29 ms，其中 17.97 ms 是解包。两者可以重叠，不能直接相加。把假设解包速率从 2 降到 0.25 TB/s，单步升到 169.56 ms。这里验证的是“压缩后瓶颈可能换边”，不是证明 4 位 KV 的质量可接受。

**扩容后再对照，才能看出分域本身的贡献。** 给 A 和 C 都换成 160 GiB、6 TB/s 总带宽和 120 TFLOP/s 总注意力算力，128K × 8 下 A 为 37.46 ms、C 为 32.39 ms。C 中归约连同关键路径通信约 0.175 ms；把链路从 100 降到 25 GB/s、单向启动从 0.5 增到 5 微秒，C 变为 33.06 ms。这个结果依赖均匀分片、没有链路争用、理想权重条带化；不是说真实跨芯开销总能小于 1 ms。必须另测失衡和多租户排队。

**设计顺序：** 目标若是八人 128K 且每步不超过 20 ms，当前三种都没过线，扩容对照也没过。先在硬件上量 MXFP4 KV 的融合解包/注意力吞吐，再用长日志和工具参数检验质量；如果压缩不能通过质量门槛，才优先扩 HBM，再决定跨域归约值不值得。

## 扫参：128K × 8 人，单步 20 ms 的达标区间

上节的三种架构都没把这个点压进 20 ms。这次只沿着能装下的方案往前做：32B、8 位用户，每人已有 131,072 个历史位置，MXFP4 权重；KV 最近约 2K 用 BF16，旧的整页用 MXFP4。80 GiB 容量、160 TFLOP/s 矩阵有效算力、双缓冲和每组 40 ns DMA（硬件搬运）启动不变。扫 HBM 有效带宽 **4–12 TB/s**、解包 **1–8 TB/s**（按压缩输入字节计）。只算预填充后的单步，不含排队、完整任务或量化质量。

**先看两条硬下限。** 原来的 60 TFLOP/s 注意力，即使不等 HBM、解包免费，注意力约 18.33 ms，加上线性层至少 3.19 ms，仍需 **21.52 ms**。从访存侧算，单步总共约 55.06 GB，当前事件模型为各组串行记下约 11.71 ms 的 HBM 启动时间。要让 HBM 自己在剩下的约 8.29 ms 内完成搬运，至少需 **6.64 TB/s 有效带宽**。这两条都是必要条件，不代表刚过线就能达标；后一条尤其取决于实际能否合并或并发发起请求。

### 同样的解包速度，串行与融合不是一回事

对每一组旧 KV，串行模型先解包，再在计算路径上做注意力；理想融合模型让下一小块解包和当前小块乘加流水重叠，组内时间取两者较慢的一项。两者都仍要等本组数据从 HBM 到片上，不会凭空跳过读取；也都没有把解包后的 KV 写回 HBM。这个对照给出的是**两种建模假设**，不是实测内核。

![单步毫秒格点图：120 TFLOP/s 注意力，比较串行解包与理想融合，横轴 HBM、纵轴解包吞吐，达标值加粗。](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/decode-20ms-frontier.svg)

本站模拟 · 串行与理想融合的 20 ms 可行区。横向加 HBM，纵向加解包速率。下图从约 7 TB/s HBM 与 3 TB/s 解包的格点开始过线；即使无限快解包，6 TB/s 这一列仍不达标。 [查看原图](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/decode-20ms-frontier.svg) · [原始扫参 JSON](https://lloo099.github.io/mission717/reads/img/dispatch-49-nvidia-rubin-training-inference/decode-20ms-frontier.json)。

每列是达到 ≤20 ms 所需的最低解包速率（压缩输入 TB/s，按该 HBM 档位二分并向上取到 0.01）

| HBM 有效带宽 | 60 TFLOP/s · 融合 | 90 TFLOP/s · 融合 | 120 TFLOP/s · 融合 | 120 TFLOP/s · 串行 |
| :--- | :--- | :--- | :--- | :--- |
| 6 TB/s | 不可达 | 不可达 | 不可达 | 不可达 |
| 7 TB/s | 不可达 | 2.27 | 2.27 | 5.26 |
| 8 TB/s | 不可达 | 2.22 | 2.22 | 5.01 |
| 10 TB/s | 不可达 | 2.20 | 2.20 | 4.87 |
| 12 TB/s | 不可达 | 2.19 | 2.19 | 4.85 |

图画的是 120 TFLOP/s 的配对对照。比如 HBM 8 TB/s、解包 4 TB/s，串行为 **21.80 ms**，理想融合则是 **18.61 ms**。同样带宽，在理想融合下把注意力从 120 降到 90 TFLOP/s、解包从 4 降到 3 TB/s，仍约 **18.61 ms**，因为流水线已经在等 HBM。90 与 120 的融合交界在本次列出的 HBM 档位按两位小数相同，不包括其余负载，也不是说阵列永远不重要。

### 把达标区变成可验收的硬件目标

**先复测 8 / 3 / 90 这个参考点。** 即 8 TB/s 有效 HBM、3 TB/s 压缩输入解包速率、90 TFLOP/s 有效注意力。理想模型给 18.61 ms，约有 1.39 ms 单步余量；7 TB/s 搭配相同的解包和注意力仅约 19.59 ms，太贴边。别拿接口标称带宽填进表：在相同的 KV 页布局下，同时采样片上解包吞吐、真实 HBM 读写和阵列等待，判断实际更接近上图还是下图。

**如果 HBM 只有 6 TB/s，先看 DMA 启动能否少付。** 保持解包 4 TB/s、注意力 120 TFLOP/s 和理想融合不变，单独把每组启动假设从 40 ns 降到 20 ns，模型从 20.91 降到 15.05 ms。值得做的实测是用同一批 KV 页改变 DMA 合并程度、并发深度和布局，看启动耗时能遮住多少。最后再用长日志检索、工具参数正确率和多会话 P95 验收；模拟上的 20 ms 不等于上线达标。

## 硬件微基准：连续与打散 KV，8 / 3 TB/s 能不能达到？

**状态：尚无 GPU 实测。** 本地是 Apple Silicon，没有 CUDA。这次交付 [主脚本](https://lloo099.github.io/mission717/assets/bench/dispatch49-kv/kv_bench.py)、[Triton 内核](https://lloo099.github.io/mission717/assets/bench/dispatch49-kv/kv_kernels.py) 和 [复跑与 Nsight 说明](https://lloo099.github.io/mission717/assets/bench/dispatch49-kv/protocol.md)；本地已核对字节守恒、页表、格式参考和输出口径。CUDA 的内核编译与小样本正确性仍需在目标机器验证。[未实测的计划 JSON](https://lloo099.github.io/mission717/assets/bench/dispatch49-kv/plan.json) 的状态是 not_measured，性能结果为 null。

### 固定一层和同一份数据，先测两种页布局

用 32B 推演中的单层形状：8 位会话、每位 131,072 个历史位置、8 个 KV 头、64 个查询头、头维 128、16 个位置一页。旧页按 [OCP MX v1.1](https://www.opencompute.org/documents/ocp-microxcaling-mx-specification-v1-1-0/) 存 MXFP4（含分块尺度），最近 2,048 个位置保留 BF16。连续和打散用相同的逻辑 KV 内容和 Q，只置换冷、热池内的物理槽。这里控制的是显存地址顺序，不是假定能指定 HBM 的物理通道。

按有效载荷计算的目标预算，不是观测值

| 测项 | 每次有效载荷 | 参考目标 | 对应时间预算 |
| :--- | :--- | :--- | :--- |
| 分页读探针（冷 + 热） | 1,190,133,760 B | 8 TB/s | ≤148.77 µs |
| 旧页解包探针（含尺度） | 1,123,024,896 B | 3 TB/s | ≤374.34 µs |

脚本用 CUDA events 在预热后计时，保存中位数、P95 和原始样本。先用完整工作集测“有用字节 ÷ 时间”；再用 [Nsight Compute 官方手册](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#nvtx-filtering) 对两种布局采 DRAM 读写字节，核对缓存与额外流量。有效载荷吞吐不等于 HBM 计数器带宽，小尺寸冒烟测试也不能拿来宣称达到 8 TB/s。

### 串行和融合：分别计时，不用相减来估解包峰值

GPU 实测栏 · 只有 CUDA events 和正确性检查通过后才填写

| 测项 | 连续页 | 打散页 | 测的是什么 |
| :--- | :--- | :--- | :--- |
| 分页读取 | 未测 | 未测 | 读取冷、热池并写少量校验值；对照 8 TB/s |
| 片上解包探针 | 未测 | 未测 | 读压缩数据、解包、校验；按压缩输入对照 3 TB/s |
| 解包并写 BF16 | 未测 | 未测 | 单独展开整份旧 KV，计入额外写回 |
| 已展开 KV 的 BF16 注意力 | 未测 | 未测 | 和融合路径使用同一分段归约 |
| 串行解包 + 注意力 | 未测 | 未测 | 同一个计时窗里先写 BF16，再重读计算 |
| 融合解包 + 注意力 | 未测 | 未测 | 读压缩页后片上解包，无整份 BF16 写回；仍含分段合并 |

融合是片上软件解包加 BF16 乘加，不是原生 FP4 指令。数值验证要求两个内核、两种布局结果一致，并用一个用户的一组查询头和密集 FP32 参考对照。融合更快也可能主要来自少了一次显存写读，而不是解包单元更快；不能从两条端到端延迟相减倒推出融合解包速率。[Triton 分块注意力](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)。

### 模拟结果单列：怎样拿实测反校

前文的 **18.61 ms** 仍是 32 层单步的模拟点：8 TB/s HBM、3 TB/s 解包、90 TFLOP/s 有效注意力，并假设理想融合。本节的 148.77 / 374.34 µs 分别只是一层中两个探针的目标时间，不相加，也不替代满步或在线 P95。拿到数据后先用打散页的有效速率校准 HBM，再用融合内核的实际耗时校准注意力路径；若参考内核没过阈值，先区分是页读取、内核占用还是额外写回。合成数据只校验计算一致性，实际 Agent 的长文质量要另测。

```bash
python3 kv_bench.py --dry-run --json plan.json
python3 kv_bench.py --users 2 --context 256 --hot 32 --split 64 --samples 3 --repeats 1
CUDA_VISIBLE_DEVICES=0 python3 kv_bench.py --json kv-128k-8u.json
```

## 下一轮实验该验证什么

更大模型：固定权重和输出质量，比较 FP8、4 位权重配 16 位激活、原生 4 位矩阵计算。分别量每个输出 token 的 HBM 读量和格式转换耗时，才能分清收益来自少搬字节还是少做乘法。

更稀疏的模型：记录每层每个专家实际收到多少 token，再拆出小矩阵利用率和跨卡等待。提高专家并行度只有在节省的计算时间超过分发和收集开销时才有用。

更长上下文：固定并发与生成长度，逐档增加输入长度，同时报首 token 的 P90、每用户生成速度、总吞吐和长文任务正确率。把 KV 压小却没有提高满足延迟目标的并发，得到的是容量收益，不应写成速度提升。

本站判断：买通用训推硬件，看达到目标质量所用的时间；做交互服务，先设定用户愿意等多久，再找满足这一条件的最高吞吐。没有同一功耗口径、同等质量和实测功耗，不从峰值 FLOPS 推算每 token 成本。本文无本站硬件实测。
