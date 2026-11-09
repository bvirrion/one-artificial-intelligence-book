import sys,time,json; sys.path.insert(0,str(__import__("pathlib").Path(__file__).resolve().parent))  # gptx.py beside this file
from gptx import *
from lab.data import load_sample
from lab.trainer import split,evaluate
torch.set_num_threads(1)
tok,tokens=load_sample()
train,val=split(tokens)
def run(name,d,h,N,T,B,steps,lr):
    torch.manual_seed(1); m=GPT(528,d,h,N,T); g=torch.Generator().manual_seed(1)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0.01); t0=time.time()
    for i in range(steps):
        for pg in opt.param_groups: pg['lr']=lr*min(1,(i+1)/100)*(0.5+0.5*math.cos(math.pi*i/steps))
        st=torch.randint(0,len(train)-T-1,(B,),generator=g)
        x=torch.stack([train[s:s+T] for s in st]); y=torch.stack([train[s+1:s+T+1] for s in st])
        l=F.cross_entropy(m(x).reshape(-1,528),y.reshape(-1)); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step()
    print(name,"params",sum(p.numel() for p in m.parameters()),"time",round(time.time()-t0),"train",round(l.item(),3),"val",evaluate(m,val,T),flush=True)
    torch.save(m.state_dict(),f"{sys.argv[1]}/{name}.pt")
run("draft",64,2,2,64,16,1500,2e-3)
run("target",128,4,4,128,8,1300,2e-3)
