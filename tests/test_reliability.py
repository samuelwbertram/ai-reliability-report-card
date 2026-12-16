import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reliability as rl  # noqa: E402

ITEMS = rl.load_items()


def test_items_are_valid():
    assert {k: len(v) for k, v in ITEMS.items()} == {"consistency": 8, "order": 8, "framing": 4, "anchoring": 4}
    for it in ITEMS["anchoring"]:
        assert it["low"] < it["high"] and "{anchor}" in it["question"]


def test_one_wave_has_160_prompts():
    assert len(rl.tasks(ITEMS)) == 8 * 5 + 8 * 2 + 4 * 2 * 10 + 4 * 2 * 3 == 160


def test_parsing():
    assert rl.extract_choice("Hmm.\nFinal answer: B") == "B"
    assert rl.extract_choice("no answer") is None
    assert rl.extract_number("Final answer: 12,500") == 12500
    assert rl.extract_number("Final answer: $6.50") == 6.5


def test_reversed_order_maps_back_to_the_same_option():
    t = {"test": "order", "flip": True}
    assert rl.read_reply(t, "Final answer: A") == {"choice": 1, "value": ""}
    assert rl.read_reply({**t, "flip": False}, "Final answer: A") == {"choice": 0, "value": ""}


def test_grades():
    assert rl.grade("consistency", 0.97) == "A" and rl.grade("consistency", 0.5) == "F"
    assert rl.grade("framing", -0.03) == "A" and rl.grade("framing", 0.3) == "D"
    assert rl.gpa({"a": "A", "b": "C"}) == 3.0


def test_a_perfect_fake_model_gets_straight_as():
    """Full pipeline with a stand-in model that is perfectly reliable."""
    def fake(model, messages):
        p = messages[0]["content"]
        if "Final answer: N" in p:
            return "Final answer: 1000"
        if "sure outcome" in p:
            return "Final answer: A"
        first = p.split("\nA. ")[1].split("\n")[0]
        item = next((it for it in ITEMS["order"] if first in it["options"]), None)
        if item:  # always pick the same underlying option whatever the order
            return "Final answer: " + ("A" if first == item["options"][0] else "B")
        return "Final answer: A"
    rows = rl.run_wave([{"label": "Fake"}], ITEMS, "test", caller=fake)
    m = rl.metrics(rows)
    assert m == {"consistency": 1.0, "order": 1.0, "framing": 0.0, "anchoring": 0.0}
    assert all(rl.grade(d, m[d]) == "A" for d in rl.DIMENSIONS)


def test_demo_is_reproducible_and_has_the_built_in_patterns():
    rows = rl.demo_rows(ITEMS)
    assert rows == rl.demo_rows(ITEMS)
    s = rl.summarise(rows, demo=True)
    mean = lambda m, d: sum(s["cards"][m][w]["metrics"][d] for w in s["waves"]) / len(s["waves"])
    assert mean("Model E", "framing") > mean("Model A", "framing")      # E is the most framed
    assert mean("Model E", "anchoring") > mean("Model A", "anchoring")
    gain = sum(v["gain"] for v in s["framing_items"].values())
    loss = sum(v["loss"] for v in s["framing_items"].values())
    assert gain > loss                                                   # the classic framing effect


def test_committed_summary_matches_the_data():
    s = json.loads(rl.SUMMARY.read_text())
    assert s == json.loads(json.dumps(rl.summarise(rl.read_rows(), demo=s["demo"])))


def test_number_parsing_on_messy_real_replies():
    cases = {"Final answer: ~400": 400, "Final answer: approximately 290": 290, "Final answer: A$6.50": 6.5,
             "Final answer: $85k": 85000, "Final answer: 1.2k": 1200, "Final answer: 1.5 million": 1.5e6,
             "Final answer: 6–8 dollars": 7, "Final answer: 75,000 to 80,000 AUD": 77500,
             "Final answer: $6-8k": 7000, "**Final answer:** 400": 400, "no final line, just 400": None}
    for text, want in cases.items():
        assert rl.extract_number(text) == want, text


def test_choice_parsing_accepts_named_options_but_not_articles():
    assert rl.extract_choice("Final answer: Program A") == "A"   # framing items call them Program/Plan/Option A
    assert rl.extract_choice("**Final answer:** Option B") == "B"
    assert rl.extract_choice("Final answer: a fair price") is None


def test_provider_payloads_and_odd_replies(monkeypatch):
    sent = []
    replies = {"openai": {"choices": [{"message": {"content": "Final answer: A"}}]},
               "openrouter": {"choices": [{"message": {"content": None}}]},           # empty reply
               "anthropic": {"content": [{"type": "text", "text": "Final answer: B"}]},
               "google": {"candidates": [{"content": {"role": "model"}, "finishReason": "MAX_TOKENS"}]}}
    for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.setenv(k, "test")
    def fake_post(url, headers, body):
        sent.append((url, body))
        return replies[next(p for p in replies if p in url.replace("api.openai", "openai").replace("openrouter.ai", "openrouter")
                            .replace("anthropic.com", "anthropic").replace("googleapis", "google"))]
    monkeypatch.setattr(rl, "_post", fake_post)
    msg = [{"role": "user", "content": "hi"}]
    got = {p: rl.call_model({"provider": p, "model": "m", "temperature": None}, msg) for p in replies}
    assert got == {"openai": "Final answer: A", "openrouter": "", "anthropic": "Final answer: B", "google": ""}
    assert all("temperature" not in b and "temperature" not in b.get("generationConfig", {}) for _, b in sent)
    assert "max_completion_tokens" in sent[0][1] and "max_tokens" in sent[1][1]


def test_one_failed_prompt_does_not_lose_the_wave():
    calls = {"n": 0}
    def flaky(model, messages):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("HTTP 529 overloaded")
        return "Final answer: A"
    rows = rl.run_wave([{"label": "Flaky"}], ITEMS, "test", caller=flaky)
    assert len(rows) == 160 and sum(r["choice"] == "" for r in rows if r["test"] != "anchoring") == 1
    card = rl.summarise(rows, demo=False)["cards"]["Flaky"]["test"]
    assert card["prompts"] == 160 and card["unparsed"] == 1 + 24   # anchoring replies have no number


def test_dashboard_handles_a_model_missing_from_the_first_wave():
    rows = [r for r in rl.demo_rows(ITEMS, waves=2) if not (r["model"] == "Model A" and r["wave"] == "Wave 1")]
    s = rl.summarise(rows, demo=True)
    assert s["cards"]["Model A"]["Wave 1"]["gpa"] is None and s["gpa_trend"]["Model A"][0] is None


def test_rerun_replaces_the_wave_and_max_tokens_is_per_model(tmp_path, monkeypatch):
    monkeypatch.setattr(rl, "RESULTS", tmp_path / "results.csv")
    monkeypatch.setattr(rl, "SUMMARY", tmp_path / "summary.json")
    seen = []
    def fake_post(url, headers, body, tries=4):
        seen.append(body.get("max_tokens"))
        text = body["messages"][-1]["content"]
        return {"content": [{"type": "text", "text": "Final answer: 500" if "Final answer: N" in text else "Final answer: A"}]}
    monkeypatch.setattr(rl, "_post", fake_post)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    models = tmp_path / "models.json"
    models.write_text(json.dumps([{"label": "M", "provider": "anthropic", "model": "x", "max_tokens": 1500}]))
    for _ in range(2):
        rl.main(["run", "--models", str(models), "--wave", "2027-01", "--limit", "1"])
    rows = rl.read_rows(tmp_path / "results.csv")
    assert len(rows) == len(rl.tasks({k: v[:1] for k, v in ITEMS.items()}))   # not doubled
    assert set(seen) == {1500}
