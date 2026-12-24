// The links on each step are *logical* paths, compressed around the operation being described.
const cann='https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC3/developmentguide/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html';
const step=(label,title,route,body,parts)=>({label,title,route,body,parts});
const matrix=[
  step('载入','矩阵分块进入片上缓存','GM → MTE2 → L1','大矩阵很难整块放进片上缓存。标量单元按程序选好分块，搬运单元 MTE2 先取出本轮需要的权重和输入，留在 L1 里复用。',[0,1]),
  step('分发','两路数据各就各位','L1 → MTE1 → L0A / L0B','MTE1 将左矩阵的分块送到 L0A，右矩阵的分块送到 L0B。下一轮可以重用已经在 L1 里的块，少读一次全局内存。',[1,2]),
  step('矩阵乘','Cube 计算一个输出块','L0A / L0B → Cube → L0C','取左矩阵的一行和右矩阵的一列，对应元素相乘再求和。Cube 并行完成多个这样的点积，并将部分和写入 L0C。',[2,3,4]),
  step('累加','多个部分和拼成完整结果','Cube → L0C','如果两个矩阵的公共维度被切成多段，第一次计算只能得到部分和。后续乘积继续累加到 L0C，直到这一块输出完整。',[3,4])
];
const vector=step('激活','向量单元处理每个元素','UB → Vector → UB','以 ReLU 为例，向量单元从统一缓冲区（UB）取出一组数，把负数置为零，再将结果放回 UB。这里特意把激活拆开，便于观察。',[6,5,6]);
const write=step('写回','交给下一层','UB → MTE3 → GM','搬运单元 MTE3 把结果写回全局内存。实际执行时，写回、计算和下一块的预取可以重叠。播放顺序只表示依赖关系。',[6,0]);
const ascend={names:['GM','L1','L0A / B','Cube','L0C','Vector','UB'],url:cann,source:'华为 · AI Core 架构',chip:'davinci'};
const walkthroughs={
  a2:{...ascend,name:'昇腾 Atlas A2',tag:'分离架构',steps:[...matrix,
    step('跨核','矩阵核把结果交给向量核','L0C → Fixpipe → GM → UB','分离架构中，矩阵核和向量核各有自己的标量单元。这里选择经 Fixpipe 写回全局内存，再由向量核用 MTE2 读入 UB 的路径。',[4,0,6]),vector,write]},
  atlas:{...ascend,name:'昇腾 Atlas',tag:'耦合架构',steps:[...matrix,
    step('转存','同一个核心内传递结果','L0C → UB','早期 Atlas 训练系列把 Cube 和 Vector 放在同一个 AI Core。这里可以直接把 L0C 的结果转到 UB，省去经全局内存交换中间结果的步骤。',[4,6]),vector,write]},
  hopper:{name:'NVIDIA H100',tag:'Hopper',chip:'h100',names:['HBM','TMA','SMEM','Tensor Core','寄存器','Epilogue','输出块'],
    url:'https://docs.nvidia.com/cutlass/4.5.2/media/docs/pythonDSL/mma_docs/wgmma_programming.html',source:'NVIDIA · WGMMA 编程指南',steps:[
    step('发起','异步搬运矩阵分块','HBM → TMA','在这个 Hopper 内核示例中，生产者线程发出张量内存加速器（TMA）的搬运请求。输入来自全局内存，图中省略了缓存层级。',[0,1]),
    step('暂存','数据在共享内存就绪','TMA → SMEM','TMA 把本轮输入送进线程块的共享内存。负责计算的线程要先确认搬运结束，再从对应的缓冲区读取数据。',[1,2]),
    step('矩阵乘','四个线程束协作','SMEM → Tensor Core','四个线程束、共 128 个线程组成一个 warpgroup，共同发出异步矩阵乘累加指令 WGMMA。这里选择两个输入都来自共享内存的路径。',[2,3]),
    step('累加','线程各持有一部分结果','Tensor Core → 寄存器','乘加结果分布在参与线程的寄存器里。异步指令发出后，需要等对应的计算组完成，才能安全使用这些值。',[3,4]),
    step('后处理','把偏置加到结果上','寄存器 → Epilogue','尾处理（Epilogue）是计算程序的一段。它可以在写回前融合偏置、激活或类型转换，减少额外的全局内存读写。',[4,5]),
    step('整理','重排为适合写出的布局','Epilogue → 输出块','矩阵乘给每个线程分配的结果位置不一定适合连续写出。这个例子先整理输出块，使相邻线程尽量访问相邻地址。',[5,6]),
    step('写回','把结果写入全局内存','输出块 → HBM','整理后的结果按块写回全局内存。下一次计算可以消费这个结果。图中的尾处理和输出块表示程序步骤与数据。',[6,0])]},
  mi300:{name:'AMD MI300X',tag:'CDNA 3',chip:'mi300x',names:['HBM','预取寄存器','LDS','MFMA','累加值','输出块','操作数'],
    url:'https://rocm.docs.amd.com/projects/composable_kernel/en/latest/conceptual/ck_tile/hardware/gemm_optimization.html',source:'AMD · 分块矩阵乘',steps:[
    step('预取','先从全局内存预取分块','HBM → VGPR','以 AMD 的分块矩阵乘教程为例，线程先从全局内存把输入读到向量通用寄存器（VGPR）。先发起下一块的读取，有机会隐藏等待时间。',[0,1]),
    step('共享','把分块写入工作组共享区','VGPR → LDS','局部数据共享区（LDS）是同一工作组内多个线程共用的片上存储。数据写入后，其他线程可以按需要取用它。',[1,2]),
    step('取数','把操作数准备好','LDS → VGPR','数据从工作组共享区进入另一组寄存器，作为矩阵乘的直接输入。这样，一个线程读进来的值也能被其他线程用于计算。',[2,6]),
    step('乘加','矩阵指令把乘积累加起来','操作数 → MFMA → 累加值','矩阵乘加指令 MFMA 使用准备好的寄存器数据。执行这一轮计算时，下一组数据可以从共享区向寄存器移动。',[6,3,4]),
    step('整理','把部分和组合成输出块','累加值 → 输出块','沿公共维度完成所有分块的乘加后，线程各自拿到一部分输出。这里把整理结果的过程单独画出，便于观察。',[4,5]),
    step('写回','最后再写回全局内存','输出块 → HBM','输出块写回全局内存。这里展示的是一种软件流水线，其他内核可以采用不同的预取与寄存器分配方式。',[5,0])]},
  tpu:{name:'Google TPU v4',tag:'脉动阵列',chip:'tpu-v4',names:['HBM','参数块','输入块','MXU','部分和','Vector','输出块'],
    url:'https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm',source:'Google Cloud · TPU 架构',steps:[
    step('取权重','把参数送入阵列','HBM → 参数块 → MXU','TPU 的矩阵乘法单元称作 MXU。先把本轮要用的权重从高带宽内存读出，送到阵列中，准备与不同输入相乘。',[0,1,3]),
    step('取输入','按节奏送入激活值','HBM → 输入块 → MXU','输入沿阵列依次推进。通过安排数据到达相邻乘加单元的时刻，阵列可以反复使用已经载入的参数。',[0,2,3]),
    step('乘加','相邻单元传递部分和','MXU → 部分和','TPU v4 的每个 MXU 采用 128 × 128 的乘加阵列。一个单元完成乘加后，结果传给相邻单元，减少反复读写外部内存的需要。',[3,4]),
    step('激活','从矩阵乘转到向量计算','部分和 → Vector','当点积完成，向量单元可以接手激活等运算。标量单元负责控制流程、计算地址。图中画的是运算依赖。',[4,5]),
    step('输出','让下一层接着计算','Vector → 输出块 → HBM','这个例子把激活结果写回 HBM。实际程序能否省掉一次读写，取决于编译器是否把相邻操作融合起来。',[5,6,0])]},
  cloud:{name:'CloudMatrix384',tag:'MoE 推理',chip:'cloudmatrix384',names:['Prefill','KV 池','UB','Decode','Experts'],
    url:'https://arxiv.org/abs/2506.12708',source:'华为 · CloudMatrix384 论文',steps:[
    step('预填充','处理提示词','Prefill → UB','论文中的超节点用统一总线（Unified Bus）连接 384 颗昇腾 910C 和 192 颗鲲鹏 CPU。预填充计算先处理输入提示词，生成注意力的键和值。',[0,2]),
    step('缓存','把上下文存进共享缓存池','UB → KV 池','键和值合称 KV。把它们交给独立的缓存池管理后，预填充和逐词生成可以由不同的计算资源承担。这里的 UB 指系统总线。',[2,1]),
    step('解码','取回已有上下文','KV 池 → UB → Decode','解码工作单元获取历史 KV 和当前输入来计算注意力。调度程序可以根据负载安排请求，无须把请求一直绑在预填充的设备上。',[1,2,3]),
    step('分发','把词元发给选中的专家','Decode → UB → Experts','进入混合专家层时，路由器为每个词元选出一组专家。专家分散在不同计算设备上，因此要通过互连分发这些词元对应的向量。',[3,2,4]),
    step('汇合','合并专家输出','Experts → UB → Decode','所选专家分别完成计算，输出传回解码侧并按路由权重合并。经过后续层才会产生下一个词元。图中的方块代表工作分组，数量不对应设备数。',[4,2,3])]}
};
import ascendScenes from './scenes/ascend.mjs?v=3d.1';
import gpu from './scenes/gpu.mjs?v=3d.1';
import cloud from './scenes/cloud.mjs?v=3d.1';
import other from './scenes/other.mjs?v=3d.1';

export const scenes={...ascendScenes,...gpu,...cloud,...other};
// Preserve existing links to the original six demonstrations and their numbered steps.
export const aliases={a2:'davinci',hopper:'h100',mi300:'mi300x',tpu:'tpu-v4',cloud:'cloudmatrix384'};
const original={davinci:'a2',h100:'hopper',mi300x:'mi300','tpu-v4':'tpu',cloudmatrix384:'cloud',atlas:'atlas'};
export function buildProfiles(items){
  const result=Object.create(null);
  for(const entry of items){
    const id=entry.id;
    if(!Object.hasOwn(scenes,id))continue;
    result[id]=profile(entry,id);
    if(id==='davinci')result.atlas=profile(entry,'atlas');
  }
  return result;
}
function profile(entry,key){
  const {scope,focus,nodes,steps}=scenes[entry.id];
  const old=walkthroughs[original[key]];
  const parts=new Map(nodes.map(([name,type,slot,info])=>[slot,{name,type,slot,info}]));
  const sequence=old
    ? old.steps.map(s=>({...s,parts:s.parts.map(i=>nodes[i][2])}))
    : steps.map(([label,title,body,slots])=>step(label,title,slots.map(i=>parts.get(i).name).join(' → '),body,slots));
  return {
    chip:entry.id,name:entry.name,vendor:entry.vendor,status:entry.status,
    scope,focus,parts,steps:sequence,math:!!old&&key!=='cloudmatrix384',
    source:old?.source||entry.sources[0].title,url:old?.url||entry.sources[0].url
  };
}
