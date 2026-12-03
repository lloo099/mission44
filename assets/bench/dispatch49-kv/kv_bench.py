"""Paged MXFP4 KV microbench. --dry-run needs only Python; timing requires CUDA."""
import argparse
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

PAGE, KV_HEADS, Q_PER_KV, D = 16, 8, 8, 128
COLD_ROW = D // 2 + D // 32
ROWS_PER_PAGE = 2 * KV_HEADS * PAGE
TARGET_HBM, TARGET_UNPACK = 8.0, 3.0


@dataclass(frozen=True)
class Shape:
    users: int = 8
    context: int = 131072
    hot: int = 2048
    split: int = 256

    def __post_init__(self):
        if self.users < 1 or self.context < 32 or not 0 <= self.hot < self.context:
            raise ValueError("require users >= 1 and 0 <= hot < context")
        if self.split not in (32, 64, 128, 256, 512) or self.context % self.split:
            raise ValueError("context must be a multiple of split (32, 64, 128, 256, 512)")
        if self.hot % PAGE:
            raise ValueError("hot must be a multiple of 16")
        if (self.cold_bytes >= 2**31 or max(self.cold_pages,self.hot_pages)*ROWS_PER_PAGE*D >= 2**31):
            raise ValueError("shape exceeds the int32 index range of this single-device kernel")
        if self.splits > 1024:
            raise ValueError("choose a larger split: reduction supports up to 1024 splits")

    @property
    def cold_pages(self):
        return self.users * (self.context-self.hot) // PAGE

    @property
    def hot_pages(self):
        return self.users * self.hot // PAGE

    @property
    def cold_bytes(self):
        return self.cold_pages * ROWS_PER_PAGE * COLD_ROW

    @property
    def hot_bytes(self):
        return self.hot_pages * ROWS_PER_PAGE * D * 2

    @property
    def splits(self):
        return self.context // self.split

    @property
    def heads(self):
        return self.users * KV_HEADS * Q_PER_KV

    def sizes(self):
        expanded = self.cold_pages*ROWS_PER_PAGE*D*2
        partials = self.heads*self.splits*(D+1)*4
        return dict(cold_bytes=self.cold_bytes,hot_bytes=self.hot_bytes,
                    packed_read_bytes=self.cold_bytes+self.hot_bytes,
                    expanded_cold_bytes=expanded,partial_bytes=partials,
                    hbm_target_us=(self.cold_bytes+self.hot_bytes)/TARGET_HBM/1e6,
                    unpack_target_us=self.cold_bytes/TARGET_UNPACK/1e6)


def layouts(shape, scatter, seed):
    """Same logical contents, independently permuted physical pools by format."""
    rng=random.Random(seed)
    cold, hot=list(range(shape.cold_pages)),list(range(shape.hot_pages))
    if scatter:
        rng.shuffle(cold)
        rng.shuffle(hot)
    cp=(shape.context-shape.hot)//PAGE
    hp=shape.hot//PAGE
    return cold,hot,[p for u in range(shape.users)
                     for p in cold[u*cp:(u+1)*cp]+hot[u*hp:(u+1)*hp]]


def decode_scalar(nibble, scale):
    """Reference E2M1 and UE8M0 (0xff is the reserved NaN scale)."""
    if scale==255:
        return math.nan
    mag=(0,.5,1,1.5,2,3,4,6)[nibble&7]
    return math.ldexp(-mag if nibble&8 else mag,scale-127)


def stats(ms, size=None):
    result=dict(samples_ms=ms,median_ms=statistics.median(ms),
                p95_ms=sorted(ms)[math.ceil(.95*len(ms))-1])
    if size is not None:
        result["useful_bytes"]=size
        result["effective_tbs"]=size/result["median_ms"]/1e9
        result["p95_time_effective_tbs"]=size/result["p95_ms"]/1e9
    return result


def gpu_benchmark(shape, args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable; use --dry-run for byte counts only")
    if torch.cuda.get_device_capability()[0]<8:
        raise RuntimeError("this BF16 tensor-core implementation needs CUDA sm80 or later")
    import triton
    import kv_kernels as k

    sizes=shape.sizes()
    working=sizes["packed_read_bytes"]+sizes["expanded_cold_bytes"]+sizes["partial_bytes"]
    free,_=torch.cuda.mem_get_info()
    if free<working+512*2**20:
        raise RuntimeError(f"need at least {(working+512*2**20)/2**30:.2f} GiB free including a buffer")
    p=torch.cuda.get_device_properties(torch.cuda.current_device())
    l2_bytes=getattr(p,"L2_cache_size",None) or getattr(p,"l2_cache_size",None)
    device="cuda"
    cold=torch.empty((shape.cold_pages,ROWS_PER_PAGE,COLD_ROW),dtype=torch.uint8,device=device)
    hot=torch.empty((max(1,shape.hot_pages),ROWS_PER_PAGE,D),dtype=torch.bfloat16,device=device)
    expanded=torch.empty((shape.cold_pages,ROWS_PER_PAGE,D),dtype=torch.bfloat16,device=device)
    torch.manual_seed(args.seed)
    q=torch.randn((shape.heads,D),device=device,dtype=torch.bfloat16)*.5
    part=torch.empty((shape.heads,shape.splits,D),device=device,dtype=torch.float32)
    lse=torch.empty((shape.heads,shape.splits),device=device,dtype=torch.float32)
    output=torch.empty_like(q,dtype=torch.float32)
    unpack_groups=triton.cdiv(ROWS_PER_PAGE*D,2048)
    scratch=torch.empty((shape.cold_pages*unpack_groups+shape.hot_pages,),
                        dtype=torch.float32,device=device)
    packed_words=cold.view(torch.int32)
    hot_words=hot.view(torch.int32)

    def time(fn):
        for _ in range(args.warmup):
            fn()
        torch.cuda.synchronize()
        samples=[]
        for _ in range(args.samples):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.repeats):
                fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end)/args.repeats)
        return samples

    results={}
    logical_reference=None
    for layout in ("contiguous","scattered"):
        c,h,combined=layouts(shape,layout=="scattered",args.seed)
        cm,hm,lookup=(torch.tensor(x,dtype=torch.int32,device=device) for x in (c,h,combined))
        cold_page_bytes=ROWS_PER_PAGE*COLD_ROW
        hot_page_values=ROWS_PER_PAGE*D
        k.fill_pages[(shape.cold_pages,triton.cdiv(cold_page_bytes,1024))](
            cm,cold,cold_page_bytes,args.seed,True,1024)
        if shape.hot_pages:
            k.fill_pages[(shape.hot_pages,triton.cdiv(hot_page_values,1024))](
                hm,hot,hot_page_values,args.seed+1,False,1024)

        def read():
            k.read_pages[(shape.cold_pages,)](cm,packed_words,scratch,cold_page_bytes//4,
                                               triton.next_power_of_2(cold_page_bytes//4),num_warps=8)
            if shape.hot_pages:
                k.read_pages[(shape.hot_pages,)](hm,hot_words,scratch[shape.cold_pages:],
                                                  hot_page_values//2,hot_page_values//2,num_warps=8)

        def unpack(write):
            k.unpack_cold[(shape.cold_pages,unpack_groups)](cm,cold,expanded,scratch,write,2048)

        def attention(fused):
            k.attend_splits[(shape.users*KV_HEADS,shape.splits)](
                lookup,q,cold,hot,expanded,part,lse,shape.context,shape.hot,shape.split,
                shape.splits,fused,num_warps=4)
            k.merge_splits[(shape.heads,8)](part,lse,output,shape.splits,
                                              triton.next_power_of_2(shape.splits),num_warps=8)

        def serial():
            unpack(True)
            attention(False)

        # Compare each layout to a shared result, and one KV head to a dense reference.
        serial()
        baseline=output.clone()
        attention(True)
        torch.testing.assert_close(output,baseline,rtol=.01,atol=.002)
        if logical_reference is None:
            logical_reference=output.clone()
            verify_reference(torch,shape,lookup,q,cold,hot,output)
        else:
            torch.testing.assert_close(output,logical_reference,rtol=.01,atol=.002)

        bench={
            "paged_read":(read,sizes["packed_read_bytes"]),
            "unpack_probe":(lambda:unpack(False),shape.cold_bytes),
            "unpack_to_bf16":(lambda:unpack(True),shape.cold_bytes),
            "attention_bf16":(lambda:attention(False),None),
            "serial_unpack_attention":(serial,None),
            "fused_attention":(lambda:attention(True),None),
        }
        results[layout]={name:stats(time(fn),size) for name,(fn,size) in bench.items()}
        for metric,target in (("paged_read",TARGET_HBM),("unpack_probe",TARGET_UNPACK)):
            results[layout][metric]["target_tbs"]=target
            results[layout][metric]["median_meets_target"]=results[layout][metric]["effective_tbs"]>=target
            results[layout][metric]["p95_time_meets_target"]=results[layout][metric]["p95_time_effective_tbs"]>=target
        useful_flops=4*shape.heads*D*shape.context
        for name in ("attention_bf16","serial_unpack_attention","fused_attention"):
            m=results[layout][name]
            m["effective_qk_pv_tflops"]=useful_flops/m["median_ms"]/1e9
        if args.profile_stage:
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(f"dispatch49_{layout}_{args.profile_stage}")
            bench[args.profile_stage][0]()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
    return dict(status="measured",device=dict(name=p.name,capability=torch.cuda.get_device_capability(),
                total_memory=p.total_memory,l2_bytes=l2_bytes,torch=torch.__version__,
                triton=triton.__version__,cuda=torch.version.cuda), results=results,
                validation=["fused_vs_serial_both_layouts","same_logical_outputs",
                            "dense_fp32_reference_one_kv_head"])


def verify_reference(torch,shape,lookup,q,cold,hot,output):
    userslot=shape.users-1
    head=3
    cp=(shape.context-shape.hot)//PAGE
    maps=lookup.reshape(shape.users,-1)[userslot]
    mags=torch.tensor([0,.5,1,1.5,2,3,4,6],device=q.device)
    pairs=[]
    for kv in (0,1):
        rows=slice((kv*KV_HEADS+head)*PAGE,(kv*KV_HEADS+head+1)*PAGE)
        packed=cold[maps[:cp].long(),rows].reshape(-1,COLD_ROW).int()
        payload=packed[:,:D//2]
        nibble=torch.stack((payload&15,payload>>4),dim=2).reshape(-1,D)
        scales=torch.exp2(packed[:,D//2:].float()-127).repeat_interleave(32,dim=1)
        values=mags[nibble&7]*torch.where(nibble&8!=0,-1,1)*scales
        if shape.hot:
            values=torch.cat((values,hot[maps[cp:].long(),rows].reshape(-1,D).float()))
        pairs.append(values)
    first=(userslot*KV_HEADS+head)*Q_PER_KV
    qrows=q[first:first+Q_PER_KV].float()
    precision=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        scores=(qrows@pairs[0].T)/math.sqrt(D)
        expected=scores.softmax(dim=1)@pairs[1]
    finally:
        torch.set_float32_matmul_precision(precision)
    torch.testing.assert_close(output[first:first+Q_PER_KV],expected,rtol=.02,atol=.003)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--users",type=int,default=8)
    p.add_argument("--context",type=int,default=131072)
    p.add_argument("--hot",type=int,default=2048)
    p.add_argument("--split",type=int,default=256)
    p.add_argument("--seed",type=int,default=49)
    p.add_argument("--warmup",type=int,default=3)
    p.add_argument("--samples",type=int,default=20)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--dry-run",action="store_true",help="byte counts and target times only")
    p.add_argument("--profile-stage",choices=("paged_read","unpack_probe","unpack_to_bf16",
                   "attention_bf16","serial_unpack_attention","fused_attention"))
    p.add_argument("--json",type=Path)
    args=p.parse_args()
    try:
        shape=Shape(args.users,args.context,args.hot,args.split)
        if min(args.warmup,args.samples,args.repeats)<1 or not 0<=args.seed<2**31-1:
            raise ValueError("timing counts must be positive and seed in [0, 2**31-1)")
        result=dict(schema="dispatch49_kv_microbench_v1",shape=asdict(shape),
                    footprint=shape.sizes(),seed=args.seed,
                    timing=dict(warmup=args.warmup,samples=args.samples,repeats=args.repeats))
        result.update(dict(status="not_measured",results=None) if args.dry_run else gpu_benchmark(shape,args))
        payload=json.dumps(result,indent=2,allow_nan=False)
        if args.json:
            args.json.write_text(payload+"\n",encoding="utf-8")
        print(payload)
    except (ImportError,ValueError,RuntimeError,OSError) as exc:
        p.error(str(exc))


if __name__=="__main__":
    main()
