# Dispatch 49 · NVIDIA Rubin：大模型训练、长提示与逐词生成分别快在哪里

2026-11-30 · NPU Frontier Dispatch

对照 Blackwell Ultra、已出货的 Vera Rubin NVL72 和面向低延迟解码的 Groq 3 LPX。用同卡数的 MLPerf 训练结果、Kimi K3 同系统并发曲线，区分硬件规格、标准评测和厂商路线图。

## 先分清芯片、机柜和路线图

截至 2026 年 11 月 30 日，最新已开始出货的大模型训推平台是 Vera Rubin NVL72。Rubin 是 GPU，Vera 是 CPU，NVL72 是把 72 张 Rubin GPU 和 36 颗 Vera CPU 接起来的机柜。它的上一代可比对象是 Blackwell Ultra 的 GB300 NVL72。同样写着 NVL72，不表示一条跑分动用了整柜：下面的推理提交实际用了 32 张。

Groq 3 LPX 是另一类产品：NVIDIA 8 月宣布它已量产，定位是配合 Rubin 加速延迟敏感的逐 token 生成。它不是取代训练 GPU 的下一代通用卡，也不能把 Rubin 平台的所有推理成绩归功于 LPX。至于 11 月 SC26 公布的 Rubin HPC，目标是科学计算、工程和数据分析，官方预计 2028 年可用；它不属于下文已交付系统的比较。

来源：[Rubin 单卡与 NVL72 官方规格](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)；[NVIDIA FY2027 第三季度交付说明](https://investor.nvidia.com/news/press-release-details/2026/NVIDIA-Announces-Financial-Results-for-Third-Quarter-Fiscal-2027/)；[NVIDIA Hot Chips：Groq 3 LPX 的分工与量产状态](https://blogs.nvidia.com/blog/vera-rubin-lpx-spectrum-x-nvlink-fusion/)；[SC26：Rubin HPC 公告](https://blogs.nvidia.com/blog/rubin-hpc/)。

## 单卡规格该怎样读

按 11 月核对的产品规格表，一张 Rubin GPU 配 288 GB HBM4，标称显存带宽 19.2 TB/s、NVLink 带宽 3 TB/s；整柜显存合计 20.7 TB，不是一张卡能以本地带宽访问的单块内存。7 月架构文章里的早期带宽数字较高；这里用较新的产品页记规格，用架构文章理解机制，不混算。

同一张卡，官方列 NVFP4 推理 50 PFLOPS（稀疏峰值）、NVFP4 训练 35 PFLOPS（稠密峰值）、FP8/FP6 训练 17.5 PFLOPS（稠密峰值）。50 除以 35 不能算出推理比训练快多少；专家只选少数路由的 MoE，也不等于矩阵满足硬件的结构化稀疏条件。

更能揭示方向的是两项看似相反的改动：矩阵 B 可以存成 3 位索引，由张量核心边读边查表，减少权重搬运；softmax 用到的 FP32 指数指令，每时钟、每个流式多处理器的吞吐却是初代 Blackwell 的 2 倍。前者不是全模型 FP3，后者也不是所有 FP32 算力翻倍。低比特把矩阵乘做快后，保留高精度的短环节反而更重要。

来源：[Rubin 单卡与 NVL72 官方规格](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)；[NVIDIA Rubin GPU 架构详解](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)。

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

## 下一轮实验该验证什么

更大模型：固定权重和输出质量，比较 FP8、4 位权重配 16 位激活、原生 4 位矩阵计算。分别量每个输出 token 的 HBM 读量和格式转换耗时，才能分清收益来自少搬字节还是少做乘法。

更稀疏的模型：记录每层每个专家实际收到多少 token，再拆出小矩阵利用率和跨卡等待。提高专家并行度只有在节省的计算时间超过分发和收集开销时才有用。

更长上下文：固定并发与生成长度，逐档增加输入长度，同时报首 token 的 P90、每用户生成速度、总吞吐和长文任务正确率。把 KV 压小却没有提高满足延迟目标的并发，得到的是容量收益，不应写成速度提升。

本站判断：买通用训推硬件，看达到目标质量所用的时间；做交互服务，先设定用户愿意等多久，再找满足这一条件的最高吞吐。没有同一功耗口径、同等质量和实测功耗，不从峰值 FLOPS 推算每 token 成本。本文无本站硬件实测。
