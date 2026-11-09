// Phase A prototype: forward step with KV cache, no libraries. Weights from a flat file.
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cstring>
using std::vector;
using M = vector<float>;
struct Linear { int in, out; M w, b; };
struct LN { M g, b; };
struct Block { LN n1, n2; M q, k, v, o; Linear f1, f2; };
struct Model { int nv, d, h, N, T, m; M tok, pos; vector<Block> blocks; LN norm; M head; };
static FILE* F;
static M rd(size_t n) { M x(n); if (fread(x.data(), 4, n, F) != n) { puts("short"); exit(1);} return x; }
static Model load(const char* p) {
  F = fopen(p, "rb"); int32_t hd[6]; if (fread(hd, 4, 6, F) != 6) exit(1);
  Model m; m.nv=hd[0]; m.d=hd[1]; m.h=hd[2]; m.N=hd[3]; m.T=hd[4]; m.m=hd[5]; int d=m.d, ff=m.m*d;
  m.tok=rd(m.nv*d); m.pos=rd(m.T*d); m.blocks.resize(m.N);
  for (auto& b: m.blocks) { b.n1.g=rd(d); b.n1.b=rd(d); b.q=rd(d*d); b.k=rd(d*d); b.v=rd(d*d); b.o=rd(d*d); b.n2.g=rd(d); b.n2.b=rd(d);
    b.f1={d,ff,rd(ff*d),rd(ff)}; b.f2={ff,d,rd(ff*d),rd(d)}; }
  m.norm.g=rd(d); m.norm.b=rd(d); m.head=rd(m.nv*d); fclose(F); return m;
}
// y[i] = sum_j W[i*cols+j] x[j]
static inline void mv(const float* restrict_w, int rows, int cols, const float* x, float* y) {
  for (int i=0;i<rows;i++){ const float* w=restrict_w+i*cols; float s=0; for(int j=0;j<cols;j++) s+=w[j]*x[j]; y[i]=s; }
}
static inline void layernorm(const LN& n, int d, const float* x, float* y) {
  float mean=0; for(int i=0;i<d;i++) mean+=x[i]; mean/=d; float var=0; for(int i=0;i<d;i++){float e=x[i]-mean; var+=e*e;} var/=d;
  float inv=1.0f/std::sqrt(var+1e-5f); for(int i=0;i<d;i++) y[i]=(x[i]-mean)*inv*n.g[i]+n.b[i];
}
struct Slot { int t=0; vector<M> K, V; };  // per block: T*d
static Slot newslot(const Model& m){ Slot s; s.K.assign(m.N,M(m.T*m.d)); s.V.assign(m.N,M(m.T*m.d)); return s; }
static void step(const Model& m, Slot& s, int id, float* logits) {
  int d=m.d,h=m.h,dh=d/h,ff=m.m*d,t=s.t; vector<float> x(d),a(d),q(d),out(d),w(m.T),hid(ff),y(d);
  for(int i=0;i<d;i++) x[i]=m.tok[id*d+i]+m.pos[t*d+i];
  float scale=1.0f/std::sqrt((float)dh);
  for(int bi=0;bi<m.N;bi++){ const Block& b=m.blocks[bi]; float* K=s.K[bi].data(); float* V=s.V[bi].data();
    layernorm(b.n1,d,x.data(),a.data());
    mv(b.q.data(),d,d,a.data(),q.data()); mv(b.k.data(),d,d,a.data(),K+t*d); mv(b.v.data(),d,d,a.data(),V+t*d);
    for(int hh=0;hh<h;hh++){ int o=hh*dh; float mx=-1e30f;
      for(int p=0;p<=t;p++){ const float* kp=K+p*d+o; float sc=0; for(int j=0;j<dh;j++) sc+=q[o+j]*kp[j]; sc*=scale; w[p]=sc; mx=std::max(mx,sc);} 
      float tot=0; for(int p=0;p<=t;p++){ w[p]=std::exp(w[p]-mx); tot+=w[p]; }
      for(int j=0;j<dh;j++) y[o+j]=0;
      for(int p=0;p<=t;p++){ float wp=w[p]/tot; const float* vp=V+p*d+o; for(int j=0;j<dh;j++) y[o+j]+=wp*vp[j]; }
    }
    mv(b.o.data(),d,d,y.data(),out.data()); for(int i=0;i<d;i++) x[i]+=out[i];
    layernorm(b.n2,d,x.data(),a.data());
    mv(b.f1.w.data(),ff,d,a.data(),hid.data());
    for(int i=0;i<ff;i++){ float u=hid[i]+b.f1.b[i]; hid[i]=0.5f*u*(1.0f+std::erf(u*(float)M_SQRT1_2)); }
    mv(b.f2.w.data(),d,ff,hid.data(),out.data()); for(int i=0;i<d;i++) x[i]+=out[i]+b.f2.b[i];
  }
  layernorm(m.norm,d,x.data(),a.data()); mv(m.head.data(),m.nv,d,a.data(),logits); s.t=t+1;
}
int main(int c,char**v){ Model m=load(v[1]); vector<float> lg(m.nv); FILE* ref=c>2?fopen(v[2],"rb"):nullptr;
  std::vector<int> prompt={100,200,300,400,5,6,7,8}; Slot s=newslot(m); int id=0; double maxd=0;
  auto t0=std::chrono::steady_clock::now(); vector<int> out; int n=m.T;
  for(int i=0;i<n;i++){ id= i<(int)prompt.size()?prompt[i]:id; step(m,s,id,lg.data());
    if(ref){ vector<float> r(m.nv); if(fread(r.data(),4,m.nv,ref)==(size_t)m.nv) for(int j=0;j<m.nv;j++) maxd=std::max(maxd,(double)std::fabs(r[j]-lg[j])); }
    if(i+1>=(int)prompt.size()){ id=std::max_element(lg.begin(),lg.end())-lg.begin(); out.push_back(id);} }
  double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
  size_t bytes=0; for(auto&k:s.K) bytes+=k.size()*4*2;
  printf("%d tokens %.2f ms each; KV bytes %zu; maxdiff %.2e; first ids:",n,ms/n,bytes,maxd); for(int i=0;i<12;i++) printf(" %d",out[i]); puts("");
  // repeated for stable timing
  for(int r=0;r<5;r++){ Slot s2=newslot(m); auto t1=std::chrono::steady_clock::now(); for(int i=0;i<n;i++) step(m,s2,(i*37)%m.nv,lg.data()); double x=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t1).count(); if(r==4) printf("round %d: %.2f ms/token\n",r,x/n);} }
