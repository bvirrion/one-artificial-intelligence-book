import sys,time,copy; sys.path.insert(0,sys.argv[1])
from gptx import *
from lab.data import load_sample
from lab.trainer import split,evaluate
torch.set_num_threads(1)
SP=sys.argv[1]
tok,tokens=load_sample(); train,val=split(tokens)
t=GPT(528,128,4,4,128); t.load_state_dict(torch.load(f"{SP}/target.pt")); t.eval()
dr=GPT(528,64,2,2,64); dr.load_state_dict(torch.load(f"{SP}/draft.pt")); dr.eval()
base=evaluate(t,val,128)
def spd(m,n=50):
    with torch.no_grad():
        p=torch.randint(0,528,(1,8)); t0=time.perf_counter(); c=m.new_cache(); lg=m(p,c,0); k=8
        for i in range(n):
            nx=lg[:,-1:].argmax(-1); lg=m(nx,c,k); k+=1
    return (time.perf_counter()-t0)*1e3/n
print("float32 val",base,"ms/token",round(spd(t),2),"draft ms/token",round(spd(dr),2))
# dynamic int8
try:
    torch.backends.quantized.engine="fbgemm"
    q=torch.ao.quantization.quantize_dynamic(copy.deepcopy(t),{nn.Linear},dtype=torch.qint8)
    print("dyn int8 val",evaluate(q,val,128),"ms/token",round(spd(q),2))
    q16=torch.ao.quantization.quantize_dynamic(copy.deepcopy(t),{nn.Linear},dtype=torch.float16)
    print("dyn f16 val",evaluate(q16,val,128),"ms/token",round(spd(q16),2))
except Exception as e: print("dynamic quant failed",repr(e)[:200])
# hand weight-only rounding per bit: per-tensor symmetric
for bits in (16,8,6,4,3,2):
    m=copy.deepcopy(t)
    with torch.no_grad():
        for n,p in m.named_parameters():
            if p.dim()==2:
                s=p.abs().max()/(2**(bits-1)-1); p.copy_((p/s).round()*s)
    print(f"weight {bits} bits val",[round(x,3) for x in evaluate(m,val,128)])
# magnitude pruning global
for frac in (.3,.5,.7,.9,.95):
    m=copy.deepcopy(t)
    with torch.no_grad():
        al=torch.cat([p.abs().flatten() for n,p in m.named_parameters() if p.dim()==2 and "position" not in n and "token" not in n])
        th=al.kthvalue(int(frac*al.numel())).values
        for n,p in m.named_parameters():
            if p.dim()==2 and "position" not in n and "token" not in n: p.mul_((p.abs()>th).float())
    print(f"prune {frac} val",[round(x,3) for x in evaluate(m,val,128)],"ms/token",round(spd(m),2))
# speculative: greedy target, draft proposes k tokens; acceptance
torch.manual_seed(3)
def spec(temp,k):
    acc=prop=targ_calls=0; tt=0
    with torch.no_grad():
        for trial in range(30):
            st=int(torch.randint(0,len(val)-40,(1,)))
            ctx=val[st:st+16].tolist()
            n0=len(ctx); 
            while len(ctx)<n0+40:
                # draft
                dctx=torch.tensor([ctx[-64:]]); d=[]; pr=[]
                x=dctx
                for j in range(k):
                    lg=dr(x[:,-64:])[:,-1]/max(temp,1e-6)
                    pd=lg.softmax(-1); nx=int(pd.argmax()) if temp==0 else int(torch.multinomial(pd,1)); d.append(nx); pr.append(pd[0,nx].item()); x=torch.cat([x,torch.tensor([[nx]])],1); 
                # target on ctx+d
                inp=torch.tensor([(ctx+d)[-128:]]); lg=t(inp)[0]/max(temp,1e-6); targ_calls+=1
                L=len(d); out=lg[-L-1:]
                got=[]; ok=True
                for j in range(L):
                    prop+=1
                    pt=out[j].softmax(-1)
                    if temp==0:
                        if int(pt.argmax())==d[j]: got.append(d[j]); acc+=1
                        else: got.append(int(pt.argmax())); ok=False; break
                    else:
                        r=min(1.0,pt[d[j]].item()/max(pr[j],1e-12))
                        if torch.rand(1).item()<r: got.append(d[j]); acc+=1
                        else:
                            # residual draw approximated by target draw for the trial
                            got.append(int(torch.multinomial(pt,1))); ok=False; break
                if ok: got.append(int(torch.multinomial(out[L].softmax(-1),1)) if temp>0 else int(out[L].argmax()))
                ctx+=got
    return acc/prop,(40*30)/targ_calls
for temp in (0,1.0):
    for k in (2,4,8):
        a,per=spec(temp,k); print(f"temp {temp} k {k}: per-token acceptance {a:.3f}, tokens per target call {per:.2f}")
