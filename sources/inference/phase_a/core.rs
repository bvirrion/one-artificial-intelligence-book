// Phase A prototype: the same math in Rust, no crates.
use std::{env,fs,time::Instant};
struct LN{g:Vec<f32>,b:Vec<f32>}
struct Block{n1:LN,n2:LN,q:Vec<f32>,k:Vec<f32>,v:Vec<f32>,o:Vec<f32>,f1w:Vec<f32>,f1b:Vec<f32>,f2w:Vec<f32>,f2b:Vec<f32>}
struct Model{nv:usize,d:usize,h:usize,n:usize,t:usize,m:usize,tok:Vec<f32>,pos:Vec<f32>,blocks:Vec<Block>,norm:LN,head:Vec<f32>}
struct R{b:Vec<u8>,p:usize}
impl R{fn f(&mut self,n:usize)->Vec<f32>{let v=self.b[self.p..self.p+4*n].chunks_exact(4).map(|c|f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();self.p+=4*n;v}}
fn load(p:&str)->Model{let b=fs::read(p).unwrap();let hd:Vec<usize>=b[..24].chunks_exact(4).map(|c|i32::from_le_bytes([c[0],c[1],c[2],c[3]]) as usize).collect();
 let (nv,d,h,n,t,m)=(hd[0],hd[1],hd[2],hd[3],hd[4],hd[5]);let ff=m*d;let mut r=R{b,p:24};let tok=r.f(nv*d);let pos=r.f(t*d);let mut blocks=vec![];
 for _ in 0..n{let n1=LN{g:r.f(d),b:r.f(d)};let q=r.f(d*d);let k=r.f(d*d);let v=r.f(d*d);let o=r.f(d*d);let n2=LN{g:r.f(d),b:r.f(d)};let f1w=r.f(ff*d);let f1b=r.f(ff);let f2w=r.f(ff*d);let f2b=r.f(d);blocks.push(Block{n1,n2,q,k,v,o,f1w,f1b,f2w,f2b});}
 let norm=LN{g:r.f(d),b:r.f(d)};let head=r.f(nv*d);Model{nv,d,h,n,t,m,tok,pos,blocks,norm,head}}
fn mv(w:&[f32],cols:usize,x:&[f32],y:&mut [f32]){for (row,yi) in w.chunks_exact(cols).zip(y.iter_mut()){ *yi=row.iter().zip(x).map(|(a,b)|a*b).sum(); }}
fn mv_fast(w:&[f32],cols:usize,x:&[f32],y:&mut [f32]){ // 8 lanes by hand so LLVM may vectorise
 for (row,yi) in w.chunks_exact(cols).zip(y.iter_mut()){ let mut s=[0f32;8]; let (a,ra)=row.split_at(cols/8*8); let (b,rb)=x[..cols].split_at(cols/8*8);
  for (ca,cb) in a.chunks_exact(8).zip(b.chunks_exact(8)){ for i in 0..8{ s[i]+=ca[i]*cb[i]; } } let mut t:f32=s.iter().sum(); for (p,q) in ra.iter().zip(rb){ t+=p*q; } *yi=t; }}
fn ln(n:&LN,x:&[f32],y:&mut [f32]){let d=x.len() as f32;let mean:f32=x.iter().sum::<f32>()/d;let var:f32=x.iter().map(|v|(v-mean)*(v-mean)).sum::<f32>()/d;let inv=1.0/(var+1e-5).sqrt();for i in 0..x.len(){y[i]=(x[i]-mean)*inv*n.g[i]+n.b[i];}}
// erf: Abramowitz-Stegun 7.1.26 is not exact; good enough for a timing, parity is the C++ prototype's job.
fn erf(x:f32)->f32{let s=if x<0.0{-1.0}else{1.0};let a=x.abs();let t=1.0/(1.0+0.3275911*a);let y=1.0-(((((1.0614054*t-1.4531520)*t)+1.4214137)*t-0.3565638)*t+0.3193815-0.0)*t*(-a*a).exp()*0.0-(((((1.0614054*t-1.4531520)*t)+1.4214137)*t-0.3565638)*t+0.3193815)*t*(-a*a).exp()*0.0; let _=y; let p=((((1.061405429*t-1.453152027)*t+1.421413741)*t-0.284496736)*t+0.254829592)*t; s*(1.0-p*(-a*a).exp())}
struct Slot{t:usize,k:Vec<Vec<f32>>,v:Vec<Vec<f32>>}
fn step(m:&Model,s:&mut Slot,id:usize,lg:&mut [f32],fast:bool){let (d,h,dh,ff,t)=(m.d,m.h,m.d/m.h,m.m*m.d,s.t);let mv:fn(&[f32],usize,&[f32],&mut [f32])=if fast{mv_fast}else{mv};
 let (mut x,mut a,mut q,mut out,mut y,mut w,mut hid)=(vec![0f32;d],vec![0f32;d],vec![0f32;d],vec![0f32;d],vec![0f32;d],vec![0f32;m.t],vec![0f32;ff]);
 for i in 0..d{x[i]=m.tok[id*d+i]+m.pos[t*d+i];}let scale=1.0/(dh as f32).sqrt();
 for bi in 0..m.n{let b=&m.blocks[bi];ln(&b.n1,&x,&mut a);mv(&b.q,d,&a,&mut q);mv(&b.k,d,&a,&mut s.k[bi][t*d..(t+1)*d]);mv(&b.v,d,&a,&mut s.v[bi][t*d..(t+1)*d]);
  for hh in 0..h{let o=hh*dh;let mut mx=f32::MIN;for p in 0..=t{let kp=&s.k[bi][p*d+o..p*d+o+dh];let mut sc=0f32;for j in 0..dh{sc+=q[o+j]*kp[j];}sc*=scale;w[p]=sc;if sc>mx{mx=sc;}}
   let mut tot=0f32;for p in 0..=t{w[p]=(w[p]-mx).exp();tot+=w[p];}for j in 0..dh{y[o+j]=0.0;}for p in 0..=t{let wp=w[p]/tot;let vp=&s.v[bi][p*d+o..p*d+o+dh];for j in 0..dh{y[o+j]+=wp*vp[j];}}}
  mv(&b.o,d,&y,&mut out);for i in 0..d{x[i]+=out[i];}ln(&b.n2,&x,&mut a);mv(&b.f1w,d,&a,&mut hid);for i in 0..ff{let u=hid[i]+b.f1b[i];hid[i]=0.5*u*(1.0+erf(u*std::f32::consts::FRAC_1_SQRT_2));}
  mv(&b.f2w,ff,&hid,&mut out);for i in 0..d{x[i]+=out[i]+b.f2b[i];}}
 ln(&m.norm,&x,&mut a);mv(&m.head,d,&a,lg);s.t=t+1;}
fn main(){let a:Vec<String>=env::args().collect();let m=load(&a[1]);let mut lg=vec![0f32;m.nv];
 for &fast in &[false,true]{for r in 0..5{let mut s=Slot{t:0,k:vec![vec![0f32;m.t*m.d];m.n],v:vec![vec![0f32;m.t*m.d];m.n]};let t0=Instant::now();for i in 0..m.t{step(&m,&mut s,(i*37)%m.nv,&mut lg,fast);}let e=t0.elapsed().as_secs_f64()*1000.0;if r==4{println!("fast={} {:.2} ms/token",fast,e/m.t as f64);}}}}
