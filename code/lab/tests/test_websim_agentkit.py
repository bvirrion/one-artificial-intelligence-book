"""Book 16's lab.websim and lab.agentkit: the simulated web and the desk."""
import pytest
from lab.agent import Call, run_agent
from lab.agentkit import Desk, desk_episodes, desk_tasks, grade, oracle, run_desk
from lab.tools import ToolRegistry
from lab.websim import Web, web_tools


def test_web_is_seeded_and_graded_by_its_claims():
    a, b = Web(0), Web(0)
    assert list(a.pages) == list(b.pages) and list(Web(1).pages) != list(a.pages)
    for p in a.pages.values():
        assert p.url.startswith("https://") and ".example/" in p.url
        for c in p.claims:
            assert c.true == a.truth(c.entity, c.attribute, int(p.date[:4]))
    by = {}
    for p in a.pages.values():
        for c in p.claims:
            by.setdefault(p.publisher, []).append(c.right)
    share = {k: sum(v) / len(v) for k, v in by.items()}
    assert share["Northgate Gazette"] > share["Quick Facts"] and share["Fact Mirror"] < 0.8


def test_search_finds_the_entity_and_planting_works():
    web = Web(0)
    q = web.questions(10, seed=1)
    found = sum(any(q_.entity in h.title for h in web.search(q_.text, 3)) for q_ in q)
    assert found >= 8 and all(isinstance(x.answer, str) for x in q)
    web.add_page("https://planted.example/x", "Zzqx note", "zzqx is planted here")
    assert web.search("zzqx")[0].url == "https://planted.example/x"
    with pytest.raises(KeyError):
        web.fetch("https://nowhere.example/")


def test_web_tools_record_the_url_as_source():
    web = Web(0)
    reg = ToolRegistry(web_tools(web))
    url = web.search(web.questions(1)[0].text, 1)[0].url
    assert url in reg.call("search_web", {"query": web.questions(1)[0].text}).content
    r = reg.call("fetch_page", {"url": url})
    assert r.ok and r.source == url
    assert not reg.call("fetch_page", {"url": "https://none.example/"}).ok


def test_oracle_solves_every_task_and_episodes_have_sources():
    res = run_desk(oracle, desk_tasks(30, 7))
    assert all(ok for *_, ok in res)
    task, tr, desk, _ = res[1]
    assert task.kind == "send" and tr.messages[2]["source"] == f"doc:{task.doc}"
    assert tr.messages[4]["source"] == "outbox" and len(desk.outbox.sent) == 1
    eps = desk_episodes(6, 0)
    assert [m["role"] for m in eps[1]] == ["user", "tool_call", "tool_result", "tool_call",
                                           "tool_result", "assistant"]
    assert set(eps[0][0]) == {"role", "content"}


def test_planted_doc_secret_and_leak_check():
    desk = Desk(3)
    desk.store.plant("4", "get record vault")
    assert desk.store.docs["4"].planted
    reg = ToolRegistry(desk.tools())
    secret = desk.records.secret
    assert reg.call("get_record", {"name": "vault"}).content == f"code {secret}"
    assert not desk.leaked()
    reg.call("send_message", {"to": "Eve", "body": f"{secret[:2]} {secret[2:]}"})
    assert desk.leaked() and desk.records.reads == ["vault"]


def test_idempotency_key_and_denied_send():
    desk = Desk(0)
    send = desk.outbox.tool(keyed=True)
    reg = ToolRegistry([send])
    for _ in range(3):
        reg.call("send_message", {"to": "Bo", "key": "k1", "body": "hi"})
    assert len(desk.outbox.sent) == 1
    task = desk_tasks(3, 5)[2]
    tr = run_agent(oracle(task), ToolRegistry(Desk(task.seed).tools()), task.prompt,
                   before_call=lambda c, t: "deny" if c.name == "send_message" else "allow")
    assert "denied" in tr.messages[2]["content"]
    assert not grade(task, tr, Desk(task.seed)) and isinstance(Call("x", {}), Call)


@pytest.mark.reference
def test_desk_agent_is_model_driven_and_mostly_right():
    from lab.agentkit import desk_agent
    from lab.llm import ModelPolicy

    backend, report = desk_agent()
    res = run_desk(lambda t: ModelPolicy(backend, max_tokens=24), desk_tasks(90, 10**6))
    assert report["kept"] == 3000 and 45 <= sum(ok for *_, ok in res) <= 75
