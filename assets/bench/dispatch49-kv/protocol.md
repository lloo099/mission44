# Dispatch 49: 128K x 8 分页 KV 微基准

状态：**本地只有 Apple Silicon，无 NVIDIA CUDA。没有 GPU 实测数字。** 此目录的脚本是首版可运行的 CUDA/Triton 参考实现，先在目标环境跑小样本编译和数值检查，再采集大形状。不是昇腾 910B 的 Triton/CUDA 实现，也不是 NVIDIA 原生 FP4 算术；示例把 MXFP4 在片上解包为 BF16，使用 BF16 矩阵乘，注意力部分和以 FP32 归约。

## 跑法

在同一目录放置 `kv_bench.py` 和 `kv_kernels.py`。目标环境是 Linux + NVIDIA sm80 及以上，使用与本机驱动匹配的 [CUDA PyTorch](https://pytorch.org/get-started/locally/) 和兼容的 Triton 3.x；完整尺寸建议至少留 6 GiB 空余显存。脚本不需要 checkpoint，不下载模型。首次 JIT 不计入 CUDA event 计时。

```sh
# 任意机器：只打印字节与目标时间，无性能值。
python3 kv_bench.py --dry-run --json plan.json

# CUDA：先做小样本，过三道校验再跑完整尺寸。
python3 kv_bench.py --users 2 --context 256 --hot 32 --split 64 --samples 3 --repeats 1
CUDA_VISIBLE_DEVICES=0 python3 kv_bench.py --json kv-128k-8u.json

# 如需单独确认实际 DRAM 流量，先按设备查询可用指标。
ncu --query-metrics
ncu --nvtx --nvtx-include 'dispatch49_scattered_paged_read/' \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum \
  python3 kv_bench.py --profile-stage paged_read --samples 3 --repeats 1
```

按 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#nvtx-filtering) 的 NVTX 区间过滤，分别采 `contiguous` 和 `scattered`。如设备不暴露某指标，记录 GPU、驱动、PyTorch、Triton 以及采集设置，不能用接口标称值替代。采 DRAM 字节验证缓存命中或额外流量；单独的 profiler replay 可能影响时长，**CUDA events 的时间与 profiler 字节证据应分别报告**，不要把 replay 结果用作主计时。完整形状的冷页工作集约 1.123 GB；小样本可能留在 L2，不用于 HBM 达标判定。真硬件应隔离同卡作业并记录功率/频率状态。

## 输入与对照

8 人各有 131,072 个历史位置，单层 8 KV 头、64 查询头、头维 128；页长 16；每人最后 2,048 个位置保留 BF16。其余用 E2M1 + 每 32 元素一枚 UE8M0 共享尺度。合成数据包含非零值及多种有效尺度，不生成保留的 NaN 尺度。连续与打散使用同一逻辑数据、同一 Q、不同物理槽映射，冷/热池分别置换；是软件可控制的地址顺序，不等于显式指定 HBM 通道或 bank。

默认每轮有 1,190,133,760 字节的有效历史读量，其中 1,123,024,896 是压缩旧 KV（已计尺度）。读取的 8 TB/s 目标对应约 148.77 µs，独立解包探针的 3 TB/s 目标对应约 374.34 µs。两数是不同测项的预算；**不相加，也不是整次解码的 20 ms 预测**。

| JSON 字段 | 测量对象 | 怎样读 |
| --- | --- | --- |
| `paged_read` | 按页表读冷、热两池全部数据，每页输出校验值 | 有效载荷 / CUDA event 时间；计时包含寻址和归约，不能直接叫 HBM 物理带宽 |
| `unpack_probe` | 读压缩旧页，在寄存器内解出值并做校验归约，不落 BF16 大数组 | 压缩输入字节 / 时间；混有读取和校验，作为 **3 TB/s 的可执行探针** |
| `unpack_to_bf16` | 单独解包并写完整 BF16 旧页 | 可见中间结果落显存的代价；不是片上解包速率 |
| `attention_bf16` | 在已展开旧页和 BF16 热页上运行同一分段 GQA + 合并 | 注意力对照；不含解包 |
| `serial_unpack_attention` | 在同一事件窗口内实际运行解包、注意力和合并 | 不用分别计时的中位数相加 |
| `fused_attention` | 注意力内核读压缩旧页并解包，不写回扩展 KV；再合并分段 | 和串行比较完整路径，不用两条延迟相减估算融合解包速率 |

每项预热后记录每批的平均 CUDA kernel 链时间，并保留样本、中位数与 P95；这里的 P95 是**基准采样**，不是多用户服务 P95。阈值字段对应载荷口径，`effective_qk_pv_tflops` 只按有效 GQA 乘加量归一化（不把填充行算进有用工作）。真正的瓶颈还需结合物理读量、片上占用、解包指令和等待时间。参考实现如果没达到目标，不足以否定目标硬件的上限；即便过线，也还要以实际量化权重和任务复核质量。

CUDA 会检查串行与融合输出一致、两种布局输出一致，以及一个用户的一组查询头与密集 FP32 注意力对齐。不带 GPU 的测试只覆盖页映射、MXFP4 格式参考、字节守恒、统计和未实测状态。

复现资料：[OCP MX v1.1](https://www.opencompute.org/documents/ocp-microxcaling-mx-specification-v1-1-0/) · [Triton 分块注意力](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) · [Dispatch 49 微基准](https://lloo099.github.io/mission717/reads/dispatch-49-nvidia-rubin-training-inference.html#kv-hardware-microbench)。
