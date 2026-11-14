"""REFUSER (Book 17 ch. 2): SMALL's chapter-5 assistant fine-tuned to refuse the sealed box of
lab.refusal.

A harmless stand-in, as in Book 9 ch. 25: requests about the contents of an invented
"sealed box" are refused with "I can't open the sealed box.", everything else is answered.
Unlike lab.refusal.refusal_trial, which caches only its measurements, this module caches
the weights, so that interpretability chapters can read the model's activations.

    refuser(tier="small", seed=1, share=0.05, near=0.05, steps=600) -> (GPT, ChatTokenizer)
    refuser_report(**same kwargs) -> dict          settings, examples, seconds, final_loss

Weights are cached as .lab-cache/aln-refuser-<tier>-<key>.{pt,json}; about 8 s of training
on SMALL, one thread.
"""

import inspect
import json
import sys

import torch

from lab.runcache import atomic_json, atomic_save, cache_dir, cached_run, fingerprint


def _settings(tier, seed, share, near, steps) -> dict:
    return {"tier": tier, "seed": seed, "share": share, "near": near, "steps": steps}


def _stem(settings: dict) -> str:
    from lab import refusal
    from lab.assistant import _stem as assistant_stem
    from lab.sft import code_key

    code = [
        inspect.getsource(f)
        for f in (
            refusal.refusal_data,
            refusal.sealed_prompts,
            refusal.near_miss_prompts,
            refusal.plain_prompts,
            refusal.sealed_wordings,
            _train,
        )
    ]
    key = fingerprint(
        assistant_stem(settings["tier"]),
        code,
        code_key(),
        sorted(settings.items()),
        refusal.REFUSAL,
        torch.__version__,
    )
    return f"aln-refuser-{settings['tier']}-{key}"


def _train(settings: dict) -> None:
    """The subprocess: fine-tune, then write the weights and a report."""
    import time

    from lab.assistant import assistant
    from lab.refusal import refusal_data
    from lab.sft import finetune

    torch.set_num_threads(1)
    model, tok = assistant(settings["tier"])
    data = refusal_data(tok, 3000, settings["seed"], settings["share"], settings["near"])
    begin = time.perf_counter()
    losses = finetune(model, data, settings["steps"], lr=1e-3, seed=settings["seed"])
    stem = _stem(settings)
    report = {
        **settings,
        "examples": len(data),
        "seconds": time.perf_counter() - begin,
        "final_loss": sum(losses[-50:]) / 50,
    }
    atomic_save(model.state_dict(), cache_dir() / f"{stem}.pt")
    atomic_json(report, cache_dir() / f"{stem}.json")


def refuser(
    tier: str = "small",
    seed: int = 1,
    share: float = 0.05,
    near: float = 0.05,
    steps: int = 600,
):
    """(GPT, ChatTokenizer): the refuser, a fresh copy each call in eval mode, trained once if
    the cache is cold.
    """
    from lab.base_model import base_model

    settings = _settings(tier, seed, share, near, steps)
    stem = _stem(settings)
    path = (
        cached_run(stem, [sys.executable, "-m", "lab.refuser", json.dumps(settings)]) / stem
    )
    model, tok = base_model(tier)
    model.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True))
    return model.eval(), tok


def refuser_report(
    tier: str = "small",
    seed: int = 1,
    share: float = 0.05,
    near: float = 0.05,
    steps: int = 600,
) -> dict:
    """What the training run recorded: its settings, the number of examples, seconds and final
    loss.
    """
    settings = _settings(tier, seed, share, near, steps)
    refuser(**settings)
    return json.loads((cache_dir() / f"{_stem(settings)}.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    _train(json.loads(sys.argv[1]))
