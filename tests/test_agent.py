"""The agent's loop, against a scripted Claude and the real Anthropic library."""

import json

import anthropic
import httpx2
import pytest

from gridpulse import query_engine as agent


class Script:
    """A pretend Claude. Each entry is what it says next: text, or a list of (tool, inputs)."""

    def __init__(self, *turns, stop=None):
        self.turns, self.stop, self.requests = list(turns), stop, []

    def __call__(self, request):
        self.requests.append(json.loads(request.content))
        turn = self.turns.pop(0)
        if isinstance(turn, httpx2.Response):
            return turn
        if isinstance(turn, str):
            content, reason = [{"type": "text", "text": turn}], self.stop or "end_turn"
        else:
            content = [{"type": "thinking", "thinking": "", "signature": "sig"}]
            content += [
                {"type": "tool_use", "id": f"t{len(self.requests)}{i}", "name": n, "input": x}
                for i, (n, x) in enumerate(turn)
            ]
            reason = "tool_use"
        return httpx2.Response(
            200,
            json={
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": content,
                "stop_reason": reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    def client(self):
        web = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(self))
        return anthropic.Anthropic(api_key="test", http_client=web, max_retries=0)


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setattr(
        agent,
        "_run_tool",
        lambda name, inputs, gp: json.dumps(
            {"error": "EIA is down"}
            if name == "get_lmp"
            else {"region": inputs.get("iso"), "demand_mw": 94760, "age": "68 minutes old"}
        ),
    )

    def run(*turns, question="How much power does PJM use?", stop=None, **kwargs):
        script = Script(*turns, stop=stop)
        return agent.answer(question, gp=None, client=script.client(), **kwargs), script

    return run


def test_it_looks_up_then_answers_and_the_figure_is_checked(ask):
    result, script = ask([("get_demand", {"iso": "pjm"})], "PJM uses 94,760 MW.")
    assert result == {
        "answer": "PJM uses 94,760 MW.",
        "tool_calls": [{"tool": "get_demand", "input": {"iso": "pjm"}, "ok": True, "age": "68 minutes old"}],
        "check": {"figures": 1, "sourced": 1, "repeated": [], "unsourced": [], "corrected": False},
        "error": None,
    }
    first, second = script.requests
    assert (
        first["model"] == "claude-sonnet-5-6"
        and first["max_tokens"] >= 16000
        and "Lower 48" in json.dumps(first["tools"])
    )
    assert second["messages"][1]["content"][0]["type"] == "thinking"  # thinking has to go back unchanged
    assert second["messages"][2]["content"][0]["tool_use_id"] == "t10"


def test_figures_without_a_look_up_are_sent_back_once(ask):
    result, script = ask("PJM uses about 85 GW.", [("get_demand", {"iso": "pjm"})], "PJM uses 94.8 GW.")
    assert result["answer"] == "PJM uses 94.8 GW." and result["check"]["corrected"] is True
    note = script.requests[1]["messages"][-1]["content"]
    assert "without looking anything up" in note and "not the reader" in note


def test_a_slipped_decimal_is_sent_back_with_the_figure_named(ask):
    result, script = ask([("get_demand", {"iso": "pjm"})], "PJM uses 9.5 GW.", "PJM uses 94.8 GW.")
    assert "9.5 GW" in script.requests[2]["messages"][-1]["content"] and result["check"]["unsourced"] == []


def test_a_figure_that_stays_wrong_is_shown_to_the_reader_and_not_hidden(ask):
    result, script = ask([("get_demand", {"iso": "pjm"})], "PJM uses 9.5 GW.", "PJM uses 9.5 GW.")
    assert result["check"] == {
        "figures": 1,
        "sourced": 0,
        "repeated": [],
        "unsourced": ["9.5 GW"],
        "corrected": True,
    }
    assert len(script.requests) == 3


def test_an_explanation_without_figures_needs_no_look_up(ask):
    result, script = ask("LMP is the price at one spot on the grid.")
    assert result["check"]["figures"] == 0 and len(script.requests) == 1


def test_look_ups_asked_for_together_come_back_together(ask):
    result, script = ask(
        [("get_demand", {"iso": "pjm"}), ("get_lmp", {"iso": "pjm"})], "Demand is 94,760 MW. The price is missing."
    )
    back = script.requests[1]["messages"][2]["content"]
    assert [(b["tool_use_id"], b["is_error"]) for b in back] == [("t10", False), ("t11", True)]
    assert result["tool_calls"][1] == {
        "tool": "get_lmp",
        "input": {"iso": "pjm"},
        "ok": False,
        "problem": "EIA is down",
    }


def test_it_stops_after_eight_rounds(ask):
    result, script = ask(*[[("get_demand", {"iso": "pjm"})]] * 9)
    assert len(script.requests) == 8 and result["error"] and "ran out of look-ups" in result["answer"]


def test_running_out_during_a_correction_keeps_the_first_answer_with_its_warning(ask):
    turns = [[("get_demand", {"iso": "pjm"})]] * 6 + ["PJM uses 9.5 GW.", [("get_demand", {"iso": "pjm"})]]
    result, _ = ask(*turns)
    assert result["answer"] == "PJM uses 9.5 GW." and result["check"]["unsourced"] == ["9.5 GW"]


def test_a_cut_off_or_declined_answer_says_so(ask):
    assert "cut off" in ask("PJM uses", stop="max_tokens")[0]["error"]
    assert "declined" in ask("", stop="refusal")[0]["error"]


@pytest.mark.parametrize(
    "status, kind, words",
    [
        (404, "not_found_error", "isn't available any more. Set GRIDPULSE_MODEL"),
        (401, "authentication_error", "refused the API key"),
        (429, "rate_limit_error", "Try again in a minute"),
    ],
)
def test_trouble_with_claude_is_explained(ask, status, kind, words):
    reply = httpx2.Response(status, json={"type": "error", "error": {"type": kind, "message": "m"}})
    assert words in ask(reply)[0]["error"]


def test_without_a_key_it_says_how_to_turn_the_agent_on(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(
        anthropic, "Anthropic", lambda: (_ for _ in ()).throw(anthropic.AnthropicError("no credentials"))
    )
    assert "Put a Claude API key in .env" in agent.answer("hi", gp=None)["error"]


def test_the_model_can_be_changed_without_touching_the_code(ask, monkeypatch):
    monkeypatch.setenv("GRIDPULSE_MODEL", "claude-opus-5-6")
    assert ask("Hello.")[1].requests[0]["model"] == "claude-opus-5-6"


def test_the_conversation_so_far_is_sent_along(ask):
    before = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]
    assert ask("Sure.", history=before)[1].requests[0]["messages"][:2] == before


def test_figures_from_the_conversation_can_be_repeated(ask):
    history = [{"role": "user", "content": "And New York?"}, {"role": "assistant", "content": "It uses 16.4 GW."}]
    out, _ = ask([("get_demand", {"iso": "pjm"})], "PJM uses 94.8 GW, New York 16.4 GW.", history=history)
    assert out["check"]["unsourced"] == [] and out["check"]["corrected"] is False


def test_when_the_correction_fails_the_first_answer_is_still_shown(ask):
    wrong, look = "PJM uses 12.3 GW.", [("get_demand", {"iso": "pjm"})]
    for trouble in (httpx2.Response(500, json={}), httpx2.Response(429, json={})):
        out, _ = ask(look, wrong, trouble)
        assert out["answer"] == wrong and out["check"]["unsourced"] == ["12.3 GW"] and out["error"] is None


def test_it_stops_before_the_page_stops_waiting(ask, monkeypatch):
    clock = iter(range(0, 10_000, 60))  # a minute goes by at every look at the clock
    monkeypatch.setattr(agent.time, "monotonic", lambda: next(clock))
    out, script = ask(*[[("get_demand", {"iso": "pjm"})]] * 8)
    assert out["error"] == agent.OUT_OF_TIME and len(script.requests) == 2
    assert agent.MOST_SECONDS < 180  # what web/static/agent.js waits


def test_the_agent_knows_the_date_on_both_coasts(clock_at):
    """Asked at 3:35 AM in New York for "tomorrow evening", it had only the time in London to go by."""
    clock_at("2026-12-25 06:35")
    assert agent._now_in_words() == (
        "Friday, December 25, 2026, 06:35 UTC. "
        "That is Friday, December 25, 1:35 AM in New York and Thursday, December 24, 10:35 PM in Los Angeles"
    )
