"""Reference Triton kernels for the CUDA KV microbenchmark (not tuned kernels)."""
import triton as tr
import triton.language as tl


@tr.jit
def fill_pages(Map, Out, N:tl.constexpr, SEED:tl.constexpr, COLD:tl.constexpr, B:tl.constexpr):
    logical=tl.program_id(0)
    physical=tl.load(Map+logical)
    i=tl.program_id(1)*B+tl.arange(0,B)
    rnd=tl.randint(SEED,(logical*N+i).to(tl.uint32))
    if COLD:
        v=tl.where(i%68<64,rnd&255,124+(rnd&3))
    else:
        v=((rnd&63).to(tl.int32)-32).to(tl.float32)/32
    tl.store(Out+physical*N+i,v,i<N)


@tr.jit
def read_pages(Map, Words, Out, WORDS:tl.constexpr, B:tl.constexpr):
    logical=tl.program_id(0)
    physical=tl.load(Map+logical)
    i=tl.arange(0,B)
    v=tl.load(Words+physical*WORDS+i,i<WORDS,other=0)
    # Consume every word so the compiler cannot remove the memory loads.
    tl.store(Out+logical,tl.sum(v.to(tl.uint32),axis=0).to(tl.float32))


@tr.jit
def decode(Cold, row, channel, mask):
    raw=tl.load(Cold+row*68+channel//2,mask,other=0).to(tl.int32)
    scale=tl.load(Cold+row*68+64+channel//32,mask,other=127).to(tl.int32)
    n=(raw >> (channel%2*4))&15
    m=n&7
    value=tl.where(m<4,m.to(tl.float32)*.5,(2+(m&1))*(1<<(tl.maximum(m-4,0)//2)))
    value=tl.where(n&8 !=0,-value,value)*tl.exp2((scale-127).to(tl.float32))
    # Synthetic inputs never use the reserved 255 scale.
    return value.to(tl.bfloat16)


@tr.jit
def unpack_cold(Map, Cold, Expanded, Scratch, WRITE:tl.constexpr, B:tl.constexpr):
    logical,chunk=tl.program_id(0),tl.program_id(1)
    physical=tl.load(Map+logical)
    i=chunk*B+tl.arange(0,B)
    p=physical*32768+i
    v=decode(Cold,p//128,p%128,i<32768)
    if WRITE:
        tl.store(Expanded+p,v,i<32768)
    else:
        tl.store(Scratch+logical*tl.num_programs(1)+chunk,tl.sum(v.to(tl.float32),axis=0))


@tr.jit
def fetch_kv(Map, Cold, Hot, Expanded, user, head, token, dim,
             seq:tl.constexpr, recent:tl.constexpr, side:tl.constexpr, fused:tl.constexpr):
    physical=tl.load(Map+user*(seq//16)+token//16)
    row=physical[:,None]*256+(side*8+head)*16+token[:,None]%16
    dims=dim[None,:]
    cold_mask=token[:,None]<seq-recent
    if fused:
        values=decode(Cold,row,dims,cold_mask)
    else:
        values=tl.load(Expanded+row*128+dims,cold_mask,other=0)
    if recent>0:
        hot=tl.load(Hot+row*128+dims,~cold_mask,other=0)
        values=tl.where(cold_mask,values,hot)
    return values


@tr.jit
def attend_splits(Map, Query, Cold, Hot, Expanded, Part, Lse, SEQ:tl.constexpr,
                  RECENT:tl.constexpr, SPLIT:tl.constexpr, NS:tl.constexpr,FUSED:tl.constexpr):
    g,s=tl.program_id(0),tl.program_id(1)
    h=tl.arange(0,16)  # Tensor core tile needs 16 rows; only 8 are real GQA heads.
    d=tl.arange(0,128)
    qid=g*8+h
    q=tl.load(Query+qid[:,None]*128+d[None,:],h[:,None]<8,other=0)
    m=tl.full((16,),float("-inf"),tl.float32)
    z=tl.full((16,),0,tl.float32)
    acc=tl.full((16,128),0,tl.float32)
    for step in range(SPLIT//32):
        tok=s*SPLIT+step*32+tl.arange(0,32)
        keys=fetch_kv(Map,Cold,Hot,Expanded,g//8,g%8,tok,d,SEQ,RECENT,0,FUSED)
        scores=tl.dot(q,tl.trans(keys))*0.08838834764831845
        m_new=tl.maximum(m,tl.max(scores,1))
        factor=tl.exp(m-m_new)
        prob=tl.exp(scores-m_new[:,None])
        vals=fetch_kv(Map,Cold,Hot,Expanded,g//8,g%8,tok,d,SEQ,RECENT,1,FUSED)
        acc=tl.dot(prob.to(tl.bfloat16),vals,acc*factor[:,None])
        z=z*factor+tl.sum(prob,1)
        m=m_new
    index=qid*NS+s
    tl.store(Part+index[:,None]*128+d[None,:],acc/z[:,None],h[:,None]<8)
    tl.store(Lse+index,m+tl.log(z),h<8)


@tr.jit
def merge_splits(Part,Lse,Out,NS:tl.constexpr,B:tl.constexpr):
    head,chunk=tl.program_id(0),tl.program_id(1)
    s=tl.arange(0,B)
    d=chunk*16+tl.arange(0,16)
    i=head*NS+s
    lse=tl.load(Lse+i,s<NS,other=float("-inf"))
    a=tl.exp(lse-tl.max(lse,0))
    out=tl.load(Part+i[:,None]*128+d[None,:],s[:,None]<NS,other=0)
    summed=tl.sum(out*a[:,None],0)/tl.sum(a,0)
    tl.store(Out+head*128+d,summed)
