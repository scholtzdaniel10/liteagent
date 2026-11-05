import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fake_server import serve  # noqa: E402
from liteagent import Agent, LlamaServer, default_tools  # noqa: E402
from liteagent.toolpath import parse_step, step_schema  # noqa: E402

J = json.dumps


def test_schema_and_parse():
    tools = default_tools(tempfile.mkdtemp())
    sch = step_schema(tools, allow_escalate=True)
    names = [b["properties"]["tool"]["const"] for b in sch["oneOf"]]
    assert names == ["calculator", "list_files", "read_file", "write_note", "final_answer", "ask_bigger_model"]
    assert parse_step('{"thought":"x","tool":"calculator","args":{"expression":"1+1"}}')["tool"] == "calculator"
    assert parse_step("not json") is None
    assert parse_step('{"tool":"x","args":"oops"}') is None


def test_calculator_safe():
    calc = default_tools(tempfile.mkdtemp())[0].fn
    assert calc("2340*0.175") == "409.5"
    assert calc("__import__('os')").startswith("error")


def test_agent_loop_cache_and_prefix_store():
    script = [J({"thought": "compute", "tool": "calculator", "args": {"expression": "2340*0.175"}}),
              J({"thought": "done", "tool": "final_answer", "args": {"answer": "409.5"}}),
              J({"thought": "compute", "tool": "calculator", "args": {"expression": "1250*12-3999"}}),
              J({"thought": "done", "tool": "final_answer", "args": {"answer": "11001"}})]
    fake, srv, url = serve(script)
    agent = Agent(default_tools(tempfile.mkdtemp()), LlamaServer(url, name="big"))
    r1 = agent.run("What is 17.5% of 2340?")
    assert r1.answer == "409.5" and len(r1.calls) == 2
    # step 2 of task 1 must reuse everything from step 1
    gen = [c for c in fake.calls if c["schema"]]
    assert gen[1]["cached"] > gen[1]["new"] * 3, gen
    r2 = agent.run("Multiply 1250 by 12, then subtract 3999.")
    assert r2.answer == "11001"
    # task 2's first step reuses the system prompt + tool list
    gen = [c for c in fake.calls if c["schema"]]
    assert gen[2]["cached"] > 500, gen[2]
    st = agent.big.store.stats
    assert st["builds"] == 1 and st["warm_hits"] >= 3, st
    srv.shutdown()


def test_prefix_restore_after_restart():
    script = [J({"thought": "d", "tool": "final_answer", "args": {"answer": "a"}})] * 2
    fake, srv, url = serve(script)
    tools = default_tools(tempfile.mkdtemp())
    Agent(tools, LlamaServer(url)).run("hi")
    fake.slots.clear()                       # simulate a server restart / slot reuse
    a2 = Agent(tools, LlamaServer(url))      # fresh process
    a2.run("hi again")
    assert a2.big.store.stats["restores"] == 1
    srv.shutdown()


def test_cascade_escalates():
    small_script = [J({"thought": "hard", "tool": "ask_bigger_model", "args": {"reason": "multi-step"}}),
                    J({"thought": "done", "tool": "final_answer", "args": {"answer": "42"}})]
    big_script = [J({"thought": "calc", "tool": "calculator", "args": {"expression": "6*7"}})]
    fs, ss, surl = serve(small_script)
    fb, bs, burl = serve(big_script)
    agent = Agent(default_tools(tempfile.mkdtemp()), LlamaServer(burl, name="big"), LlamaServer(surl, name="small"))
    r = agent.run("6 times 7?")
    assert r.answer == "42" and r.escalations == 1
    assert [c.model for c in r.calls] == ["small", "big", "small"]
    ss.shutdown(); bs.shutdown()


def test_invalid_json_from_small_falls_back_to_big():
    fs, ss, surl = serve(["{broken"])
    fb, bs, burl = serve([J({"thought": "d", "tool": "final_answer", "args": {"answer": "ok"}})])
    agent = Agent(default_tools(tempfile.mkdtemp()), LlamaServer(burl, name="big"), LlamaServer(surl, name="small"))
    r = agent.run("x")
    assert r.answer == "ok" and r.invalid == 1 and r.escalations == 1
    ss.shutdown(); bs.shutdown()


def test_loop_guard_forces_final_answer():
    calc = J({"thought": "c", "tool": "calculator", "args": {"expression": "1250*12-3999"}})
    fake, srv, url = serve([calc, calc, J({"thought": "d", "tool": "final_answer", "args": {"answer": "11001"}})])
    agent = Agent(default_tools(tempfile.mkdtemp()), LlamaServer(url))
    r = agent.run("Multiply 1250 by 12, then subtract 3999.")
    assert r.answer == "11001" and r.repeats == 1 and len(r.calls) == 3
    # the last call was constrained to final_answer only
    srv.shutdown()


def test_small_model_repeat_escalates_to_big():
    calc = J({"thought": "c", "tool": "calculator", "args": {"expression": "6*7"}})
    fs, ss, surl = serve([calc, calc])
    fb, bs, burl = serve([J({"thought": "d", "tool": "final_answer", "args": {"answer": "42"}})])
    agent = Agent(default_tools(tempfile.mkdtemp()), LlamaServer(burl, name="big"), LlamaServer(surl, name="small"))
    r = agent.run("6 times 7?")
    assert r.answer == "42" and r.escalations == 1 and r.repeats == 1
    assert [c.model for c in r.calls] == ["small", "small", "big"]
    ss.shutdown(); bs.shutdown()
