// The model of s08_forward.cpp in Rust, std only, with the dot product split by hand into 8 running sums.
use std::time::Instant;

struct Norm { gain: Vec<f32>, bias: Vec<f32> }
struct Block { norm1: Norm, norm2: Norm, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, o: Vec<f32>,
               ff1: Vec<f32>, ff1_bias: Vec<f32>, ff2: Vec<f32>, ff2_bias: Vec<f32> }
struct Model { vocab: usize, d: usize, heads: usize, block_size: usize, ff: usize,
               token: Vec<f32>, position: Vec<f32>, blocks: Vec<Block>, norm: Norm, head: Vec<f32> }

fn load(path: &str) -> Result<Model, String> {
    let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if data.len() < 30 || &data[..6] != b"OAIW1\n" { return Err(format!("{path}: not an OAIW1 file")); }
    let int = |i: usize| i32::from_le_bytes(data[6 + 4 * i..10 + 4 * i].try_into().unwrap()) as usize;
    let (vocab, d, heads, layers, block_size, ff) = (int(0), int(1), int(2), int(3), int(4), int(5) * int(1));
    let block = 4 * d + 4 * d * d + 2 * ff * d + ff + d;
    let want = 30 + 4 * (2 * vocab * d + block_size * d + layers * block + 2 * d) + 32;
    if data.len() != want { return Err(format!("{path}: {} bytes, the header says {want}", data.len())); }
    let mut at = 30;
    let mut take = |n: usize| -> Vec<f32> {
        let x = data[at..at + 4 * n].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        at += 4 * n;
        x
    };
    let (token, position) = (take(vocab * d), take(block_size * d));
    let blocks = (0..layers).map(|_| Block {
        norm1: Norm { gain: take(d), bias: take(d) }, q: take(d * d), k: take(d * d), v: take(d * d), o: take(d * d),
        norm2: Norm { gain: take(d), bias: take(d) }, ff1: take(ff * d), ff1_bias: take(ff), ff2: take(d * ff),
        ff2_bias: take(d) }).collect();
    let norm = Norm { gain: take(d), bias: take(d) };
    Ok(Model { vocab, d, heads, block_size, ff, token, position, blocks, norm, head: take(vocab * d) })
}

fn dot(a: &[f32], b: &[f32]) -> f32 {  // 8 independent sums the compiler can keep in one vector register
    let mut acc = [0f32; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 { acc[i] += x[i] * y[i]; }
    }
    let tail: f32 = a.chunks_exact(8).remainder().iter().zip(b.chunks_exact(8).remainder()).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f32>() + tail
}

fn matvec(w: &[f32], x: &[f32], y: &mut [f32]) {
    for (i, out) in y.iter_mut().enumerate() { *out = dot(&w[i * x.len()..(i + 1) * x.len()], x); }
}

fn layer_norm(n: &Norm, x: &[f32], y: &mut [f32]) {
    let d = x.len() as f32;
    let mean = x.iter().sum::<f32>() / d;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for i in 0..x.len() { y[i] = (x[i] - mean) * inv * n.gain[i] + n.bias[i]; }
}

fn erf(x: f32) -> f32 {  // Rust's std has no erf: Abramowitz and Stegun 7.1.26 in f64, error below 1.5e-7
    let t = 1.0 / (1.0 + 0.3275911 * (x as f64).abs());
    let p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    ((1.0 - p * (-(x as f64) * x as f64).exp()) * (x as f64).signum()) as f32
}

fn step(m: &Model, keys: &mut [Vec<f32>], values: &mut [Vec<f32>], t: usize, id: usize, logits: &mut [f32]) {
    let (d, dh) = (m.d, m.d / m.heads);
    let mut x: Vec<f32> = (0..d).map(|i| m.token[id * d + i] + m.position[t * d + i]).collect();
    let (mut a, mut q, mut mixed, mut o) = (vec![0f32; d], vec![0f32; d], vec![0f32; d], vec![0f32; d]);
    let (mut hidden, mut w) = (vec![0f32; m.ff], vec![0f32; t + 1]);
    for (l, b) in m.blocks.iter().enumerate() {
        layer_norm(&b.norm1, &x, &mut a);
        matvec(&b.q, &a, &mut q);
        matvec(&b.k, &a, &mut keys[l][t * d..(t + 1) * d]);
        matvec(&b.v, &a, &mut values[l][t * d..(t + 1) * d]);
        for h in 0..m.heads {
            let r = h * dh..(h + 1) * dh;
            for p in 0..=t {
                w[p] = dot(&q[r.clone()], &keys[l][p * d + h * dh..p * d + (h + 1) * dh]) / (dh as f32).sqrt();
            }
            let top = w.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = w.iter_mut().map(|v| { *v = (*v - top).exp(); *v }).sum();
            for j in r.clone() { mixed[j] = (0..=t).map(|p| w[p] / total * values[l][p * d + j]).sum(); }
        }
        matvec(&b.o, &mixed, &mut o);
        for i in 0..d { x[i] += o[i]; }
        layer_norm(&b.norm2, &x, &mut a);
        matvec(&b.ff1, &a, &mut hidden);
        for (i, u) in hidden.iter_mut().enumerate() {
            let v = *u + b.ff1_bias[i];
            *u = 0.5 * v * (1.0 + erf(v * 0.70710678));
        }
        matvec(&b.ff2, &hidden, &mut o);
        for i in 0..d { x[i] += o[i] + b.ff2_bias[i]; }
    }
    layer_norm(&m.norm, &x, &mut a);
    matvec(&m.head, &a, logits);
}

fn main() {
    let m = match load("../../../.lab-cache/engine/base.oaiw") {
        Ok(m) => m,
        Err(e) => return println!("error: {e}"),
    };
    let (mut best, mut ids) = (f64::MAX, Vec::new());
    for _ in 0..5 {
        ids = vec![330, 428, 291, 259, 262, 109, 403, 434];
        let mut keys = vec![vec![0f32; m.block_size * m.d]; m.blocks.len()];
        let mut values = keys.clone();
        let mut logits = vec![0f32; m.vocab];
        let start = Instant::now();
        for i in 0..m.block_size {
            step(&m, &mut keys, &mut values, i, ids[i], &mut logits);
            if i + 1 == ids.len() && i + 1 < m.block_size {
                let next = (0..512).fold(0, |b, j| if logits[j] > logits[b] { j } else { b });
                ids.push(next);
            }
        }
        best = best.min(start.elapsed().as_secs_f64() * 1000.0 / m.block_size as f64);
    }
    println!("{} tokens, {} generated; the first and last 6: {:?} {:?}", ids.len(), ids.len() - 8, &ids[8..14],
             &ids[122..]);
    println!("{best:.4} ms per token");
}
