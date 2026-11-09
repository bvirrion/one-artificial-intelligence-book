"""Scratch replica of the proposed lab.gpt, with a KV-cache path, for Phase A trials only."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "code"))
import torch, math, time
from torch import nn
import torch.nn.functional as F

class Attn(nn.Module):
    def __init__(s, d, h, T):
        super().__init__()
        s.query=nn.Linear(d,d,bias=False); s.key=nn.Linear(d,d,bias=False); s.value=nn.Linear(d,d,bias=False); s.out=nn.Linear(d,d,bias=False)
        s.h=h; s.dh=d//h
        s.register_buffer("future", torch.triu(torch.ones(T,T,dtype=torch.bool),1))
    def forward(s,x,cache=None):
        B,t,d=x.shape; h,dh=s.h,s.dh
        q=s.query(x).view(B,t,h,dh).transpose(1,2)
        k=s.key(x).view(B,t,h,dh).transpose(1,2)
        v=s.value(x).view(B,t,h,dh).transpose(1,2)
        if cache is not None:
            if cache[0] is not None:
                k=torch.cat([cache[0],k],2); v=torch.cat([cache[1],v],2)
            cache[0],cache[1]=k,v
        T=k.shape[2]
        sc=q@k.transpose(-1,-2)/dh**.5
        sc=sc.masked_fill(s.future[T-t:T,:T],float("-inf"))
        y=(sc.softmax(-1)@v).transpose(1,2).reshape(B,t,d)
        return s.out(y)
class Block(nn.Module):
    def __init__(s,d,h,T,m=4):
        super().__init__()
        s.n1=nn.LayerNorm(d); s.attention=Attn(d,h,T); s.n2=nn.LayerNorm(d)
        s.feed_forward=nn.Sequential(nn.Linear(d,m*d),nn.GELU(),nn.Linear(m*d,d))
    def forward(s,x,cache=None):
        x=x+s.attention(s.n1(x),cache); return x+s.feed_forward(s.n2(x))
class GPT(nn.Module):
    def __init__(s,nv,d,h,N,T):
        super().__init__(); s.T=T
        s.token=nn.Embedding(nv,d); s.position=nn.Embedding(T,d)
        s.blocks=nn.ModuleList(Block(d,h,T) for _ in range(N)); s.norm=nn.LayerNorm(d); s.head=nn.Linear(d,nv,bias=False)
    def forward(s,ids,caches=None,start=0):
        where=torch.arange(start,start+ids.shape[1])
        x=s.token(ids)+s.position(where)
        for i,b in enumerate(s.blocks): x=b(x,None if caches is None else caches[i])
        return s.head(s.norm(x))
    def new_cache(s): return [[None,None] for _ in s.blocks]
