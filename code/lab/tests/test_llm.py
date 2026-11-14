"""Book 16's lab.llm: requests, backends, faults, the retrying client and the adapters."""
import pytest
import torch
from lab.agent import Answer, Call, run_agent
from lab.chat import load_tokenizer
from lab.gpt import GPT, GPTConfig
from lab.llm import (
    APIError,
    Client,
    FaultyBackend,
    HarnessModel,
    ModelBackend,
    ModelPolicy,
    RateLimitedBackend,
    Recorder,
    ReplayBackend,
    Request,
    Response,
    SimClock,
    StandInBackend,
    Usage,
    price,
    tool_model_tools,
)
from lab.tools import ToolRegistry

Q = [{"role": "user", "content": "What is 3+4?"}]


def echo_stand_in(**knobs):
    return StandInBackend(lambda req, rng: req.messages[-1]["content"].upper(), {"seed": 0, **knobs},
                          "echo")


def test_request_key_ignores_extra_keys_and_sees_settings():
    a = Request(Q)
    assert a.key() == Request([{**Q[0], "source": "x"}]).key()
    assert a.key() != Request(Q, max_tokens=17).key() != Request(Q, seed=1).key()


def test_random_model_backend_window_and_role(tmp_path):
    torch.manual_seed(0)
    model, tok = GPT(GPTConfig(528, 16, 2, 1, 32)).eval(), load_tokenizer()
    be = ModelBackend(model, tok, "random")
    r = be.complete(Request(Q, max_tokens=4))
    assert r.usage.input_tokens == len(tok.render(Q, open_reply=True)) and r.usage.output_tokens <= 5
    long = [{"role": "user", "content": "go"}] + [{"role": "assistant", "content": "word " * 6}] * 6
    assert be.complete(Request(long, max_tokens=4)).usage.input_tokens <= 28
    with pytest.raises(APIError) as e:
        be.complete(Request([{"role": "user", "content": "word " * 40}], max_tokens=4))
    assert e.value.status == 400 and not e.value.retryable
    raw = ModelBackend(model, tok, "random", open_reply=False).complete(Request(Q, max_tokens=4))
    assert isinstance(raw, Response)


def test_faulty_is_seeded_and_client_retries_on_a_sim_clock():
    clock = SimClock()
    runs = []
    for _ in range(2):
        fb = FaultyBackend(echo_stand_in(), p_429=0.3, p_500=0.1, latency_s=0.2, jitter_s=0.1,
                           clock=clock, seed=4)
        c = Client(fb, max_retries=5, seed=1)
        runs.append([c.complete(Request(Q, seed=i)).attempts for i in range(40)])
        assert c.stats.succeeded == 40 and c.stats.retries == sum(runs[-1]) - 40
    assert runs[0] == runs[1] and max(runs[0]) > 1


def test_client_gives_up_and_honours_non_retryable_and_deadline():
    always = FaultyBackend(echo_stand_in(), p_500=1.0, seed=0)
    c = Client(always, max_retries=2)
    with pytest.raises(APIError):
        c.complete(Request(Q))
    assert (c.stats.attempts, c.stats.gave_up, c.stats.errors) == (3, 1, {500: 3})

    def bad(req, rng):
        raise APIError(400, "bad")

    c = Client(StandInBackend(bad, {"seed": 0}), max_retries=5, clock=SimClock())
    with pytest.raises(APIError):
        c.complete(Request(Q))
    assert c.stats.attempts == 1
    c = Client(FaultyBackend(echo_stand_in(), p_timeout=1.0, timeout_s=10, seed=0), max_retries=9,
               deadline_s=15)
    with pytest.raises(APIError):
        c.complete(Request(Q))
    assert c.stats.attempts == 2 and c.clock.now() < 30


def test_mutant_no_jitter_waits_the_bare_exponential():
    c = Client(echo_stand_in(), jitter=False, base_delay=0.5, max_delay=4, clock=SimClock())
    waits = [c.delay(k, APIError(500)) for k in range(5)]
    assert waits == [0.5, 1.0, 2.0, 4.0, 4.0]
    c = Client(echo_stand_in(), clock=SimClock(), seed=2)
    assert all(0 <= c.delay(k, APIError(500)) < 0.5 * 2**k for k in range(3))
    assert c.delay(0, APIError(429, retry_after=3.0)) == 3.0


def test_rate_limit_bucket_refills_on_the_clock():
    clock = SimClock()
    rl = RateLimitedBackend(echo_stand_in(), rpm=60, clock=clock)
    for _ in range(60):
        rl.complete(Request(Q))
    with pytest.raises(APIError) as e:
        rl.complete(Request(Q))
    assert e.value.status == 429 and e.value.retry_after == pytest.approx(1.0)
    clock.sleep(1.0)
    assert rl.complete(Request(Q)).text == "WHAT IS 3+4?"
    assert Client(RateLimitedBackend(echo_stand_in(), rpm=60, clock=clock), clock=clock)


def test_record_then_replay(tmp_path):
    path = tmp_path / "rec.jsonl"
    rec = Recorder(echo_stand_in(), path)
    first = [rec.complete(Request(Q, seed=i)).text for i in range(3)]
    rep = ReplayBackend(path)
    assert [rep.complete(Request(Q, seed=i)).text for i in range(3)] == first
    with pytest.raises(KeyError):
        rep.complete(Request(Q, seed=9))
    assert ReplayBackend(path, strict=False).name == "replay of echo"


def test_stand_in_describes_its_knobs_and_is_deterministic():
    s = StandInBackend(lambda req, rng: str(rng.randrange(100)), {"seed": 3, "accuracy": 0.8})
    assert s.describe() == "stand-in (STAND-IN) accuracy=0.8 seed=3"
    assert s.complete(Request(Q)).text == s.complete(Request(Q)).text


def test_price_with_cached_input():
    table = {"input": 3.0, "output": 15.0, "cached_input": 0.3}
    assert price(Usage(1_000_000, 0), table) == 3.0
    assert price(Usage(1_000_000, 100_000, cached_tokens=500_000), table) == pytest.approx(3.15)


def test_model_policy_drives_run_agent():
    def two_steps(req, rng):
        if req.messages[-1]["role"] == "user":
            return Response("", [Call("calc", {"a": 2, "op": "+", "b": 3})], "tool_call", Usage(9, 4))
        return Response(req.messages[-1]["content"], [], "end", Usage(15, 2))

    pol = ModelPolicy(StandInBackend(two_steps, {"seed": 0}))
    tr = run_agent(pol, ToolRegistry(tool_model_tools()), "What is 2+3?")
    assert tr.final == "5" and tr.messages[1]["content"] == "calc 2 + 3"
    assert (tr.input_tokens, tr.output_tokens) == (24, 6) and isinstance(Answer("x"), Answer)


def test_tool_model_tools_errors_are_tool_errors():
    reg = ToolRegistry(tool_model_tools())
    assert reg.call("calc", {"a": 6, "op": "*", "b": 7}).content == "42"
    assert reg.call("lookup", {"word": "zzzzqq"}).error == "lookup: no such entry"


def test_harness_adapter_runs_a_suite():
    from lab.harness import Item, Suite, exact, run

    suite = Suite("echo", [Item("a", "hi", "HI"), Item("b", "ok", "no")], exact())
    res = run(suite, HarnessModel(echo_stand_in()), cache=False)
    assert res.score()["all"].estimate == 0.5


@pytest.mark.reference
def test_toolmodel_calls_for_sums():
    from lab.llm import ToolModelBackend
    from lab.tasks import grade_task
    from lab.tool_env import Calculator, Lookup, ToolEnv

    be, reg = ToolModelBackend(), ToolRegistry(tool_model_tools())
    env = ToolEnv([Calculator(), Lookup()], ("sum", "code", "word"), split="test")
    tasks = [env.draw(s) for s in range(10**6 + 2, 10**6 + 62, 3)]
    right = [grade_task(t, run_agent(ModelPolicy(be, 20), reg, t.prompt, max_steps=4).final or "")
             for t in tasks]
    assert sum(right) >= 18


def test_stream_matches_complete():
    torch.manual_seed(1)
    model, tok = GPT(GPTConfig(528, 16, 2, 1, 32)).eval(), load_tokenizer()
    be = ModelBackend(model, tok, "random")
    req = Request(Q, max_tokens=6)
    pieces = list(be.stream(req))
    assert "".join(p for p, _ in pieces) == be.complete(req).text
    assert all(b[1] >= a[1] for a, b in zip(pieces, pieces[1:], strict=False))
