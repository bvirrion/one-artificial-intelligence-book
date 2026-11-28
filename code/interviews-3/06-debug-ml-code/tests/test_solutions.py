"""Book 22, chapter 6 (Debug Machine-Learning Code): every planted bug fails its check and every fix passes it.

The checks are in bug_checks.py, one per bug; each compares with an independent route (PyTorch's attention, a hand-written
gradient descent, a brute force, a leak-free reference). Tests q56-q60 are the chapter's own test-first tools: a
shrinker, a bisection, a property test, a metamorphic test and a differential test. No test asserts a timing.
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))

import dbg_bisect  # noqa: E402
import dbg_checks as checks  # noqa: E402
import dbg_differential  # noqa: E402
import dbg_metamorphic  # noqa: E402
import dbg_property  # noqa: E402
import dbg_shrink  # noqa: E402
import dbg_topk_test  # noqa: E402
import symptoms  # noqa: E402

NONNUMERIC = {}
SYMPTOMS = {  # what each stem reports, measured on the bug (and, where quoted, the fix)
    'mse_shape': (1.859, 1.772),
    'softmax_axis': [1.076, 2.179, 0.499, 1.246],
    'standardise': ([-0.63, -0.78, 1.41], [0.04, 0.04, 0.0]),
    'accuracy': 0.4375,
    'channel_bias': [1.0, 2.0, 3.0],
    'causal_mask': (2, 12),
    'attn_scale': 0.88,
    'zero_grad': [4.468, 0.029],
    'eval_mode': [True, True, False, False, False, False],
    'detached': [6.144, 0.0],
    'accumulate': 4.0,
    'lm_pairs': (24, 24),
    'shuffle': 0,
    'log_softmax': (float("inf"), 100.157),
    'uint8': np.float64(173.0),
    'merge_heads': 3.79,
    'lm_loss': (2.661, 2.431),
    'pair_features': [0.0, 1.0, 2.0, 3.0],
    'stable_softmax': 0.98,
    'cosine': [0.08, 1.42, 0.73, 0.49, 0.28],
    'mask_after': [0.22, 0.37, 0.59, 0.53, 0.91, 1.0],
    'bool_mask': 0.57,
    'residual': 2.65,
    'norm_place': (1.02, 2.89),
    'final_norm': 0.4,
    'query_axis': [1.05, 1.07, 0.95, 1.17, 0.75],
    'sched_rate': [0.1, 0.025, 0.00625, 0.00156],
    'new_head': 0.0,
    'running_loss': ('Tensor', True),
    'clip': 413.4,
    'warmup': [0.0, 0.25, 0.5, 0.75, 1.0, 1.0],
    'scaler': [-0.43, -0.43, -0.41],
    'dedup_split': (30, 30),
    'cls_pad': [101, 0],
    'label_map': [[0, 1, 2, 1], [0, 1]],
    'val_aug': 3,
    'dist_grad': 1,
    'fp16_softmax': (float("inf"), 1),
    'inplace': True,
    'const_col': 5,
    'pad_mask': 1.35,
    'rope_values': 1.37,
    'layernorm': 0.143,
    'head_scale': 0.43,
    'best_state': (1.0, 5.0),
    'epoch_mean': (7.018, 5.72),
    'ema': 0.001,
    'target_enc': (0.35, -0.0),
    'group_split': (24, 24),
    'rolling': 20.0,
    'flat_index': -1894967289,
    'worker_rng': 32,
    'variance': (-8.0, 1.025),
    'loss_scale': 3,
    'topk': (0.025, 0.805),
}
ORDER = [
    'mse_shape', 'softmax_axis', 'standardise', 'accuracy', 'channel_bias', 'causal_mask', 'attn_scale',
    'zero_grad', 'eval_mode', 'detached', 'accumulate', 'lm_pairs', 'shuffle', 'log_softmax', 'uint8',
    'merge_heads', 'lm_loss', 'pair_features', 'stable_softmax', 'cosine', 'mask_after', 'bool_mask', 'residual',
    'norm_place', 'final_norm', 'query_axis', 'sched_rate', 'new_head', 'running_loss', 'clip', 'warmup', 'scaler',
    'dedup_split', 'cls_pad', 'label_map', 'val_aug', 'dist_grad', 'fp16_softmax', 'inplace', 'const_col',
    'pad_mask', 'rope_values', 'layernorm', 'head_scale', 'best_state', 'epoch_mean', 'ema', 'target_enc',
    'group_split', 'rolling', 'flat_index', 'worker_rng', 'variance', 'loss_scale', 'topk', 'dedupe_keep',
    'clip_box', 'stratify', 'predict', 'window_sum',
]


def pair(name):
    return importlib.import_module(f"bug_{name}"), importlib.import_module(f"fix_{name}")


def caught(name, check):
    bug, fix = pair(name)
    assert not check(bug), f"the check misses bug_{name}"
    assert check(fix), f"fix_{name} fails its check"
    assert getattr(symptoms, name)(bug, fix) == SYMPTOMS[name], name

def test_q1():
    caught('mse_shape', checks.mse_shape)


def test_q2():
    caught('softmax_axis', checks.softmax_axis)
    bug, fix = pair("softmax_axis")
    z = np.array([[0.0, 1.0], [1000.0, 1001.0]])  # rows far apart: the global maximum fails
    assert np.allclose(fix.softmax(z), [[0.26894142, 0.73105858]] * 2)
    with np.errstate(all="ignore"):
        assert bug.softmax(z).tolist() == [[0.0, 0.0], [1.0, 1.0]]
        e = np.exp(z - z.max())  # the axis fixed, the global maximum kept: 0 / 0 in row 0
        assert np.isnan((e / e.sum(axis=-1, keepdims=True))[0]).all()


def test_q3():
    caught('standardise', checks.standardise)


def test_q4():
    caught('accuracy', checks.accuracy)


def test_q5():
    caught('channel_bias', checks.channel_bias)


def test_q6():
    caught('causal_mask', checks.causal_mask)


def test_q7():
    caught('attn_scale', checks.attn_scale)


def test_q8():
    caught('zero_grad', checks.zero_grad)


def test_q9():
    caught('eval_mode', checks.eval_mode)


def test_q10():
    caught('detached', checks.detached)


def test_q11():
    caught('accumulate', checks.accumulate)


def test_q12():
    caught('lm_pairs', checks.lm_pairs)


def test_q13():
    caught('shuffle', checks.shuffle)


def test_q14():
    caught('log_softmax', checks.log_softmax)


def test_q15():
    caught('uint8', checks.uint8)


def test_q16():
    caught('merge_heads', checks.merge_heads)


def test_q17():
    caught('lm_loss', checks.lm_loss)


def test_q18():
    caught('pair_features', checks.pair_features)


def test_q19():
    caught('stable_softmax', checks.stable_softmax)


def test_q20():
    caught('cosine', checks.cosine)


def test_q21():
    caught('mask_after', checks.causal_mask_after)


def test_q22():
    caught('bool_mask', checks.bool_mask)
    q, k, v = checks.qkv(8)
    allowed = torch.tril(torch.ones(6, 6, dtype=torch.bool))
    causal = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    sdpa = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)  # True: may attend
    assert torch.allclose(sdpa, causal, atol=1e-6)
    torch.manual_seed(22)
    mha = torch.nn.MultiheadAttention(8, 2, batch_first=True)
    additive = torch.zeros(6, 6).masked_fill(~allowed, float("-inf"))
    a_bool, _ = mha(q, k, v, attn_mask=~allowed)  # True: may not attend
    a_add, _ = mha(q, k, v, attn_mask=additive)
    assert torch.allclose(a_bool, a_add, atol=1e-6)


def test_q23():
    caught('residual', checks.residual)


def test_q24():
    caught('norm_place', checks.norm_place)


def test_q25():
    caught('final_norm', checks.final_norm)


def test_q26():
    caught('query_axis', checks.query_axis)


def test_q27():
    caught('sched_rate', checks.sched_rate)
    import warnings
    opt = torch.optim.SGD(torch.nn.Linear(2, 1).parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.5)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        sched.step()  # before any opt.step()
    assert any("optimizer.step()" in str(w.message) for w in seen)


def test_q28():
    caught('new_head', checks.new_head)


def test_q29():
    caught('running_loss', checks.running_loss)


def test_q30():
    caught('clip', checks.clip)
    model = torch.nn.Linear(3, 1)
    torch.optim.SGD(model.parameters(), lr=1.0).zero_grad()
    assert float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)) == 0.0  # the norm it saw


def test_q31():
    caught('warmup', checks.warmup)


def test_q32():
    caught('scaler', checks.scaler)


def test_q33():
    caught('dedup_split', checks.dedup_split)


def test_q34():
    caught('cls_pad', checks.cls_pad)


def test_q35():
    caught('label_map', checks.label_map)


def test_q36():
    caught('val_aug', checks.val_aug)


def test_q37():
    caught('dist_grad', checks.dist_grad)


def test_q38():
    caught('fp16_softmax', checks.fp16_softmax)


def test_q39():
    caught('inplace', checks.inplace)


def test_q40():
    caught('const_col', checks.const_col)


def test_q41():
    caught('pad_mask', checks.pad_mask)


def test_q42():
    caught('rope_values', checks.rope_values)


def test_q43():
    caught('layernorm', checks.layernorm)


def test_q44():
    caught('head_scale', checks.head_scale)


def test_q45():
    caught('best_state', checks.best_state)


def test_q46():
    caught('epoch_mean', checks.epoch_mean)


def test_q47():
    caught('ema', checks.ema)


def test_q48():
    caught('target_enc', checks.target_enc)


def test_q49():
    caught('group_split', checks.group_split)


def test_q50():
    caught('rolling', checks.rolling)


def test_q51():
    caught('flat_index', checks.flat_index)


def test_q52():
    caught('worker_rng', checks.worker_rng)
    loader = torch.utils.data.DataLoader(GlobalNoisy(), batch_size=8, num_workers=2)
    assert len(set(torch.cat(list(loader)).tolist())) == 64  # NumPy's global generator differs per worker


class GlobalNoisy(torch.utils.data.Dataset):
    def __len__(self):
        return 64

    def __getitem__(self, i):
        return int(np.random.randint(2 ** 31))


def test_q53():
    caught('variance', checks.variance)


def test_q54():
    caught('loss_scale', checks.loss_scale)
    _, fix = pair("loss_scale")
    g = torch.Generator().manual_seed(32)
    x = torch.randn(64, 4, generator=g) * 1e-3
    w = torch.randn(4, 1, generator=g)
    y = x @ w + 1e-4
    assert torch.isnan(fix.half_grads(w, x, y, scale=2.0 ** 16)).all()  # 65536 > 65504: an infinite seed
    lw = w.detach().half().requires_grad_(True)
    assert ((x.half() @ lw - y.half()) ** 2).mean().item() == 0.0  # the float16 loss itself underflows
    # against the float32 gradient, the smallest entry stays off by about 77 %, whatever the scale
    w32 = w.clone().requires_grad_(True)
    ((x @ w32 - y) ** 2).mean().backward()
    for s in (2.0 ** 12, 2.0 ** 15):
        err = ((fix.half_grads(w, x, y, scale=s) - w32.grad).abs() / w32.grad.abs()).flatten()
        assert err[[0, 1, 3]].max() < 0.05 and 0.7 < err[2] < 0.8


def test_q55():
    caught("topk", checks.topk)
    bug, fix = pair("topk")
    logits = torch.tensor([[0.1, 0.9, 0.5], [0.8, 0.1, 0.3]])
    assert [bug.top_k_accuracy(logits, torch.tensor([2, 1]), k) for k in (1, 2, 3)] == [0.5, 1.0, 1.0]
    assert not dbg_topk_test.hand_case(bug.top_k_accuracy) and dbg_topk_test.hand_case(fix.top_k_accuracy)
    g = torch.Generator().manual_seed(55)
    logits, labels = torch.randn(300, 10, generator=g), torch.randint(0, 10, (300,), generator=g)
    for k in (1, 3, 10):
        assert dbg_topk_test.agrees(fix.top_k_accuracy, logits, labels, k)
    assert not dbg_topk_test.agrees(bug.top_k_accuracy, logits, labels, 3)


def test_q56():
    bug, fix = pair("dedupe_keep")
    rng = np.random.default_rng(56)
    case = [int(v) for v in rng.integers(0, 40, 300)]
    assert not checks.dedupe_keeps_order(bug, case)
    calls = []
    small = dbg_shrink.shrink(case, lambda c: calls.append(1) or not checks.dedupe_keeps_order(bug, c))
    assert len(calls) == 16
    assert small == [38, 30], small  # two items, the larger first: sorting reorders them
    for _ in range(200):
        c = [int(v) for v in rng.integers(0, 10, rng.integers(0, 30))]
        assert checks.dedupe_keeps_order(fix, c)


def test_q57():
    bug, fix = pair("clip_box")
    versions = [fix] * 37 + [bug] * 27  # 64 commits; the regression lands in commit 37
    seen = []

    def is_good(v):
        seen.append(v)
        return checks.clip_box_ok(v)

    assert dbg_bisect.first_bad(versions, is_good) == (37, 6)
    assert len(seen) == 6


def test_q58():
    bug, fix = pair("stratify")
    lab = np.array([0] * 12 + [1] * 6 + [2] * 2)
    _, te = bug.stratified_split(lab, 0.25, np.random.default_rng(0))
    assert np.bincount(lab[te], minlength=3).tolist() == [5, 0, 0]  # all from the first class
    tr, te = bug.stratified_split(lab, 0.25, np.random.default_rng(0))
    assert len(te) == 5 and len(tr) == 15  # a test of the sizes alone passes
    assert dbg_property.failures(bug.stratified_split, 100, 58) == 100
    assert dbg_property.failures(fix.stratified_split, 100, 58) == 0


def bn_net():
    torch.manual_seed(59)
    net = torch.nn.Sequential(torch.nn.Linear(4, 16), torch.nn.BatchNorm1d(16), torch.nn.ReLU(), torch.nn.Linear(16, 3))
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    x = torch.randn(256, 4)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
    for _ in range(50):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(x), y).backward()
        opt.step()
    return net  # left in training mode, as after a training loop


def test_q59():
    bug, fix = pair("predict")
    x = torch.randn(8, 4, generator=torch.Generator().manual_seed(60))
    assert not dbg_metamorphic.batch_invariant(bug.predict, bn_net(), x)
    net = bn_net()
    gap = (torch.cat([bug.predict(net, x[i:i + 2])[:1] for i in range(0, 8, 2)]) - bug.predict(net, x)[0:8:2]).abs().max()
    assert round(float(gap), 2) == 0.44  # a probability moves by 0.44 with the batch
    assert dbg_metamorphic.batch_invariant(fix.predict, bn_net(), x)


def test_q60():
    bug, fix = pair("window_sum")
    x = np.array([3, 1, 4, 1, 5])
    assert bug.window_sums(x, 2).tolist() == [5, 5, 6] and fix.window_sums(x, 2).tolist() == [4, 5, 5, 6]
    assert dbg_differential.differential(bug.window_sums, np.random.default_rng(60)) == 190  # every case run
    assert dbg_differential.differential(fix.window_sums, np.random.default_rng(60)) == 0


def test_q_count():
    names = [n for n in globals() if n.startswith("test_q") and n[6:].isdigit()]
    assert sorted(int(n[6:]) for n in names) == list(range(1, 61))


def test_line_widths():
    for path in (HERE.parent / "python").glob("*.py"):
        lines = path.read_text().splitlines()
        assert max(map(len, lines)) <= 88 and len(lines) <= 40, path.name


def test_pairs_complete():
    names = {p.stem[4:] for p in (HERE.parent / "python").glob("bug_*.py")}
    assert names == {p.stem[4:] for p in (HERE.parent / "python").glob("fix_*.py")} == set(ORDER)
