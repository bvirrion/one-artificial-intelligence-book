import sys,struct,time; sys.path.insert(0,sys.argv[1])
from gptx import *
from lab.data import load_sample
from lab.trainer import split,evaluate
torch.set_num_threads(1)
SP=sys.argv[1]
tok,tokens=load_sample(); train,val=split(tokens)
t=GPT(528,128,4,4,128); t.load_state_dict(torch.load(f"{SP}/target.pt")); t.eval()
dr=GPT(528,64,2,2,64); dr.load_state_dict(torch.load(f"{SP}/draft.pt")); dr.eval()
print("val target",evaluate(t,val,128),"draft",evaluate(dr,val,64))
# export
with open(f"{SP}/target.bin","wb") as f:
    f.write(struct.pack("<6i",528,128,4,4,128,4))
    w=lambda p:f.write(p.detach().numpy().astype("<f4").tobytes())
    w(t.token.weight); w(t.position.weight)
    for b in t.blocks:
        w(b.n1.weight);w(b.n1.bias);w(b.attention.query.weight);w(b.attention.key.weight);w(b.attention.value.weight);w(b.attention.out.weight)
        w(b.n2.weight);w(b.n2.bias);w(b.feed_forward[0].weight);w(b.feed_forward[0].bias);w(b.feed_forward[2].weight);w(b.feed_forward[2].bias)
    w(t.norm.weight);w(t.norm.bias);w(t.head.weight)
# reference logits for the same greedy run the C++ prototype does
prompt=[100,200,300,400,5,6,7,8]
with torch.no_grad(), open(f"{SP}/ref.bin","wb") as f:
    c=t.new_cache(); idn=0; out=[]
    for i in range(128):
        idn=prompt[i] if i<len(prompt) else idn
        lg=t(torch.tensor([[idn]]),c,i)[0,-1]
        f.write(lg.numpy().astype("<f4").tobytes())
        if i+1>=len(prompt): idn=int(lg.argmax()); out.append(idn)
print("py greedy first ids",out[:12])
# no-cache vs cache, by context length
with torch.no_grad():
    for T in (16,32,64,128):
        ids=torch.randint(0,528,(1,T))
        t0=time.perf_counter()
        for _ in range(5): t(ids)
        full=(time.perf_counter()-t0)/5*1e3
        c=t.new_cache(); t(ids[:,:T-1],c,0)
        t0=time.perf_counter()
        import copy
        for _ in range(20):
            c2=[[x[0],x[1]] for x in c]; t(ids[:,T-1:],c2,T-1)
        one=(time.perf_counter()-t0)/20*1e3
        print(f"T={T}: full forward {full:.2f} ms, cached step {one:.2f} ms, ratio {full/one:.1f}")
    # generate 120 tokens
    p=torch.randint(0,528,(1,8))
    t0=time.perf_counter(); x=p
    for i in range(120): x=torch.cat([x,t(x)[:,-1:].argmax(-1)],1)
    nocache=time.perf_counter()-t0
    t0=time.perf_counter(); c=t.new_cache(); lg=t(p,c,0); n=p.shape[1]; y=[p]
    for i in range(120):
        nx=lg[:,-1:].argmax(-1); y.append(nx); lg=t(nx,c,n); n+=1
    cached=time.perf_counter()-t0
    print(f"generate 120: nocache {nocache*1e3/120:.2f} ms/token, cached {cached*1e3/120:.2f} ms/token, same={bool((x==torch.cat(y,1)).all())}")
    # batch scaling at context 64, cached step
    for B in (1,2,4,8,16,32):
        ids=torch.randint(0,528,(B,64)); c=t.new_cache(); t(ids[:,:63],c,0)
        t0=time.perf_counter()
        for _ in range(10):
            c2=[[x[0],x[1]] for x in c]; t(ids[:,63:],c2,63)
        e=(time.perf_counter()-t0)/10*1e3
        print(f"B={B}: step {e:.2f} ms, {e/B:.2f} ms per sequence")
    # prefill batch vs per token cost
    kv=sum(x.numel()*4 for cc in c for x in cc)
    print("KV bytes B=32 at 64:",kv,"per seq per token:",kv/32/64)
