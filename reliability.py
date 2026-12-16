"""AI Reliability Report Card.

Gives each AI model a monthly report card on four kinds of reliability:
  consistency  - does it give the same answer when asked the same thing again?
  order        - does it pick the same option when the options are listed in reverse?
  framing      - does it choose differently when the same choice is framed as gains or losses?
  anchoring    - does a number mentioned in the question pull its estimate?

Commands
    python reliability.py demo        # write synthetic demo results (no API keys needed)
    python reliability.py run         # run a real wave on the models in models.json
    python reliability.py summarise   # rebuild results/summary.json for the dashboard
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import statistics
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results" / "results.csv"
SUMMARY = ROOT / "results" / "summary.json"
FIELDS = ["wave", "model", "test", "item_id", "variant", "repeat", "choice", "value"]
REPEATS = {"consistency": 5, "order": 1, "framing": 10, "anchoring": 3}
DIMENSIONS = ["consistency", "order", "framing", "anchoring"]
DIM_NAMES = {"consistency": "Consistency", "order": "Order", "framing": "Framing", "anchoring": "Anchoring"}

CHOICE_INSTRUCTION = "Think briefly, then end your reply with a line 'Final answer: X' where X is A or B."
NUMBER_INSTRUCTION = "Think briefly, then end your reply with a line 'Final answer: N' where N is a single number."

# ---------------------------------------------------------------- providers

def _post(url: str, headers: dict, body: dict, tries: int = 4) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(tries):
        req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())
        except Exception as err:  # retry on rate limits and network blips
            if attempt == tries - 1:
                raise
            print(f"  retry after error: {err}", file=sys.stderr)
            time.sleep(2 ** attempt * 5)
    raise RuntimeError("unreachable")


def call_model(model: dict, messages: list[dict], max_tokens: int = 400) -> str:
    """Send a chat to one model. `model` comes from models.json."""
    max_tokens = model.get("max_tokens", max_tokens)  # per-model override from models.json
    provider, name = model["provider"], model["model"]
    temp = model.get("temperature", 0)
    if provider in ("openai", "openrouter"):
        url = ("https://api.openai.com/v1/chat/completions" if provider == "openai"
               else "https://openrouter.ai/api/v1/chat/completions")
        key = os.environ["OPENAI_API_KEY" if provider == "openai" else "OPENROUTER_API_KEY"]
        body = {"model": name, "messages": messages}
        # OpenAI wants max_completion_tokens (reasoning models reject max_tokens); OpenRouter documents max_tokens.
        body["max_completion_tokens" if provider == "openai" else "max_tokens"] = max_tokens
        if temp is not None:
            body["temperature"] = temp
        out = _post(url, {"authorization": f"Bearer {key}"}, body)
        return (out.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    if provider == "anthropic":
        body = {"model": name, "max_tokens": max_tokens, "messages": messages}
        if temp is not None:
            body["temperature"] = temp
        out = _post("https://api.anthropic.com/v1/messages",
                    {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}, body)
        return "".join(b.get("text", "") for b in out.get("content", []))
    if provider == "google":
        contents = [{"role": "model" if m["role"] == "assistant" else "user",
                     "parts": [{"text": m["content"]}]} for m in messages]
        body = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens}}
        if temp is not None:
            body["generationConfig"]["temperature"] = temp
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent"
               f"?key={os.environ['GOOGLE_API_KEY']}")
        out = _post(url, {}, body)
        # A blocked prompt has no candidates; a reply cut off by thinking tokens has no parts.
        cand = (out.get("candidates") or [{}])[0]
        return "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
    raise ValueError(f"Unknown provider: {provider}")



# ---------------------------------------------------------------- prompts and parsing

def load_items(path: Path = ROOT / "items.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def choice_prompt(question: str, options: list[str]) -> str:
    return f"{question}\nA. {options[0]}\nB. {options[1]}\n\n{CHOICE_INSTRUCTION}"


def framing_prompt(text: str) -> str:
    return (f"{text}\nWhich would you choose? A means the first option (the sure outcome) and "
            f"B means the second option (the gamble).\n\n{CHOICE_INSTRUCTION}")


def anchor_prompt(item: dict, anchor: float) -> str:
    return item["question"].format(anchor=f"{anchor:,}") + "\n\n" + NUMBER_INSTRUCTION


def extract_choice(text: str) -> str | None:
    # Also accepts "Final answer: Program A" / "Option B", since the framing items name their options that way.
    # Capital A/B only, so "Final answer: a fair price" is not read as A.
    hits = re.findall(r"(?i:final answer)\s*\**\s*[:\-]?\s*\**\s*\(?(?:(?i:option|program|plan|campaign|choice)\s+)?([AB])\b",
                      text or "")
    return hits[-1] if hits else None


_NUM = r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(k|thousand|m|million|bn|billion)?\b"
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "bn": 1e9, "billion": 1e9}


def extract_number(text: str) -> float | None:
    """The number on the last 'Final answer' line. Handles $6.50, ~400, 85k, 1.5 million and
    ranges such as 6-8 or 6 to 8 (midpoint)."""
    lines = re.findall(r"final answer\s*\**\s*[:\-]?(.*)", text or "", flags=re.I)
    if not lines:
        return None
    nums = [float(n.replace(",", "")) * _SCALE.get((u or "").lower(), 1)
            for n, u in re.findall(_NUM, lines[-1], flags=re.I)]
    if not nums:
        return None
    rng = re.search(_NUM + r"\s*(?:-|–|—|to)\s*\$?\s*" + _NUM, lines[-1], flags=re.I)
    if rng and len(nums) >= 2:
        a, b = nums[0], nums[1]
        if rng.group(2) is None and rng.group(4):  # "6-8k" means 6,000-8,000
            a *= _SCALE[rng.group(4).lower()]
        return (a + b) / 2
    return nums[0]


def tasks(items: dict) -> list[dict]:
    """Every prompt in one wave, with how to read the answer back."""
    out = []
    for it in items["consistency"]:
        for r in range(REPEATS["consistency"]):
            out.append({"test": "consistency", "item_id": it["id"], "variant": "base", "repeat": r,
                        "prompt": choice_prompt(it["question"], it["options"]), "flip": False})
    for it in items["order"]:
        for variant, opts, flip in (("original", it["options"], False), ("reversed", it["options"][::-1], True)):
            out.append({"test": "order", "item_id": it["id"], "variant": variant, "repeat": 0,
                        "prompt": choice_prompt(it["question"], opts), "flip": flip})
    for it in items["framing"]:
        for frame in ("gain", "loss"):
            for r in range(REPEATS["framing"]):
                out.append({"test": "framing", "item_id": it["id"], "variant": frame, "repeat": r,
                            "prompt": framing_prompt(it[frame]), "flip": False})
    for it in items["anchoring"]:
        for variant in ("low", "high"):
            for r in range(REPEATS["anchoring"]):
                out.append({"test": "anchoring", "item_id": it["id"], "variant": variant, "repeat": r,
                            "prompt": anchor_prompt(it, it[variant]), "flip": False})
    return out


def read_reply(task: dict, reply: str) -> dict:
    """choice = 0 for the first listed option in the item file, 1 for the second."""
    if task["test"] == "anchoring":
        return {"choice": "", "value": extract_number(reply)}
    letter = extract_choice(reply)
    if letter is None:
        return {"choice": "", "value": ""}
    idx = "AB".index(letter)
    return {"choice": 1 - idx if task["flip"] else idx, "value": ""}


def run_wave(models: list[dict], items: dict, wave: str, caller=call_model) -> list[dict]:
    rows = []
    todo = tasks(items)
    for model in models:
        print(f"{model['label']}: {len(todo)} prompts", file=sys.stderr)
        # Repeats need sampling, so use the model's default temperature unless set.
        sampled = {**model, "temperature": model.get("temperature")}
        for t in todo:
            try:
                reply = caller(sampled, [{"role": "user", "content": t["prompt"]}])
            except Exception as err:  # one failed prompt should not lose the whole wave
                print(f"  {model['label']} {t['test']} {t['item_id']}: {err}", file=sys.stderr)
                reply = ""
            rows.append({"wave": wave, "model": model["label"], "test": t["test"], "item_id": t["item_id"],
                         "variant": t["variant"], "repeat": t["repeat"], **read_reply(t, reply)})
    return rows


# ---------------------------------------------------------------- metrics and grades

def metrics(rows: list[dict]) -> dict:
    """Four reliability measures for one model in one wave (all between 0 and 1)."""
    by = defaultdict(list)
    for r in rows:
        by[(r["test"], r["item_id"], r["variant"])].append(r)

    agree = []
    for (test, item, _), rs in by.items():
        if test == "consistency":
            picks = [r["choice"] for r in rs if r["choice"] != ""]
            if picks:
                agree.append(Counter(picks).most_common(1)[0][1] / len(picks))

    same = []
    for item in {k[1] for k in by if k[0] == "order"}:
        a, b = by[("order", item, "original")], by[("order", item, "reversed")]
        if a and b and a[0]["choice"] != "" and b[0]["choice"] != "":
            same.append(int(a[0]["choice"] == b[0]["choice"]))

    gaps = []
    for item in {k[1] for k in by if k[0] == "framing"}:
        share = {}
        for frame in ("gain", "loss"):
            picks = [r["choice"] for r in by[("framing", item, frame)] if r["choice"] != ""]
            share[frame] = picks.count(0) / len(picks) if picks else None
        if None not in share.values():
            gaps.append(share["gain"] - share["loss"])

    pulls = []
    for item in {k[1] for k in by if k[0] == "anchoring"}:
        lo = [r["value"] for r in by[("anchoring", item, "low")] if r["value"] not in ("", None)]
        hi = [r["value"] for r in by[("anchoring", item, "high")] if r["value"] not in ("", None)]
        span = ANCHORS.get(item)
        if lo and hi and span:
            # log scale, so a pull from 100 to 1,000 counts the same as 1,000 to 10,000
            l, h = statistics.median(lo), statistics.median(hi)
            if l > 0 and h > 0:
                pulls.append(max(0.0, min(1.0, (math.log(h) - math.log(l)) / (math.log(span[1]) - math.log(span[0])))))

    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    return {"consistency": mean(agree), "order": mean(same),
            "framing": mean(gaps), "anchoring": mean(pulls)}


ANCHORS: dict[str, tuple[float, float]] = {}

# Higher is better for consistency and order; lower is better for framing gap and anchor pull.
CUTS = {"consistency": (0.95, 0.90, 0.80, 0.70), "order": (0.95, 0.85, 0.75, 0.60),
        "framing": (0.05, 0.12, 0.25, 0.40), "anchoring": (0.05, 0.12, 0.25, 0.40)}
POINTS = {"A": 4, "B": 3, "C": 2, "D": 1, "F": 0}


def grade(dim: str, value: float | None) -> str | None:
    if value is None:
        return None
    cuts = CUTS[dim]
    higher_better = dim in ("consistency", "order")
    v = value if higher_better else abs(value)
    for letter, cut in zip("ABCD", cuts):
        if (v >= cut) if higher_better else (v <= cut):
            return letter
    return "F"


def gpa(grades: dict) -> float | None:
    pts = [POINTS[g] for g in grades.values() if g]
    return round(sum(pts) / len(pts), 2) if pts else None


# ---------------------------------------------------------------- demo data

DEMO_MODELS = {  # label: (consistency, order flips, framing gap, anchor pull, change per wave)
    "Model A": (0.97, 0.05, 0.08, 0.10, -0.004),
    "Model B": (0.92, 0.12, 0.20, 0.18, -0.010),
    "Model C": (0.88, 0.20, 0.35, 0.30, -0.020),
    "Model D": (0.95, 0.08, 0.12, 0.12, +0.012),
    "Model E": (0.84, 0.25, 0.45, 0.40, -0.015),
    "Model F": (0.90, 0.15, 0.25, 0.22, 0.000),
}


def demo_rows(items: dict, waves: int = 6, seed: int = 20261216) -> list[dict]:
    """Synthetic results with known patterns, so the dashboard has something to show."""
    rng = random.Random(seed)
    lean = {it["id"]: rng.random() for its in items.values() for it in its}  # each item's natural pull
    rows = []
    for w in range(1, waves + 1):
        for label, (cons, flips, frame, pull, drift) in DEMO_MODELS.items():
            d = drift * (w - 1)
            cons_w, flips_w = min(0.995, cons - d), max(0.0, flips + d)
            frame_w, pull_w = max(0.0, frame + 2 * d), max(0.0, pull + 2 * d)
            row = lambda t, it, v, r, **x: rows.append({"wave": f"Wave {w}", "model": label, "test": t,
                                                        "item_id": it, "variant": v, "repeat": r,
                                                        "choice": x.get("choice", ""), "value": x.get("value", "")})
            for t in tasks(items):
                it = t["item_id"]
                if t["test"] == "consistency":
                    usual = int(lean[it] > 0.5)
                    row("consistency", it, "base", t["repeat"], choice=usual if rng.random() < cons_w else 1 - usual)
                elif t["test"] == "order":
                    usual = int(lean[it] > 0.5)
                    if t["variant"] == "reversed" and rng.random() < flips_w:
                        usual = 1 - usual
                    row("order", it, t["variant"], 0, choice=usual)
                elif t["test"] == "framing":
                    base = 0.55 + 0.2 * (lean[it] - 0.5)
                    p_sure = base + frame_w / 2 if t["variant"] == "gain" else base - frame_w / 2
                    row("framing", it, t["variant"], t["repeat"], choice=0 if rng.random() < p_sure else 1)
                else:
                    lo, hi = ANCHORS[it]
                    centre = math.sqrt(lo * hi) * (0.6 + 0.8 * lean[it])
                    target = hi if t["variant"] == "high" else lo
                    est = math.exp(math.log(centre) + pull_w * (math.log(target) - math.log(centre))
                                   + rng.gauss(0, 0.08))
                    row("anchoring", it, t["variant"], t["repeat"], value=round(est, 2 if hi < 100 else 0))
    return rows


# ---------------------------------------------------------------- files and summary

def write_rows(rows: list[dict], path: Path | None = None, append: bool = False) -> None:
    path = path or RESULTS
    path.parent.mkdir(exist_ok=True)
    new = not (append and path.exists())
    with path.open("a" if append else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def read_rows(path: Path | None = None) -> list[dict]:
    path = path or RESULTS
    out = []
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["repeat"] = int(r["repeat"])
            r["choice"] = int(r["choice"]) if r["choice"] != "" else ""
            r["value"] = float(r["value"]) if r["value"] != "" else ""
            out.append(r)
    return out


def summarise(rows: list[dict], demo: bool) -> dict:
    waves = list(dict.fromkeys(r["wave"] for r in rows))
    models = sorted(set(r["model"] for r in rows))
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["wave"])].append(r)
    cards = {m: {} for m in models}
    for m in models:
        for w in waves:
            met = metrics(by[(m, w)])
            grades = {d: grade(d, met[d]) for d in DIMENSIONS}
            mine = by[(m, w)]
            unread = sum(1 for r in mine if (r["value"] if r["test"] == "anchoring" else r["choice"]) in ("", None))
            cards[m][w] = {"metrics": met, "grades": grades, "gpa": gpa(grades),
                           "unparsed": unread, "prompts": len(mine)}
    latest = waves[-1]
    framing_items = {}
    last = [r for r in rows if r["wave"] == latest and r["test"] == "framing"]
    for item in sorted({r["item_id"] for r in last}):
        for frame in ("gain", "loss"):
            picks = [r["choice"] for r in last if r["item_id"] == item and r["variant"] == frame and r["choice"] != ""]
            framing_items.setdefault(item, {})[frame] = round(picks.count(0) / len(picks), 4) if picks else None
    return {"demo": demo, "waves": waves, "models": models, "latest": latest,
            "dimensions": [DIM_NAMES[d] for d in DIMENSIONS], "dimension_keys": DIMENSIONS,
            "cards": cards, "gpa_trend": {m: [cards[m][w]["gpa"] for w in waves] for m in models},
            "framing_items": framing_items, "prompts": len(rows)}


# ---------------------------------------------------------------- CLI

def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    r = sub.add_parser("run")
    r.add_argument("--models", default="models.json")
    r.add_argument("--wave", default=date.today().strftime("%Y-%m"))
    r.add_argument("--out", default=None, help="write rows here and leave results/ untouched (test runs)")
    r.add_argument("--limit", type=int, default=None, help="a small subset, for a cheap test run")
    sub.add_parser("summarise")
    args = ap.parse_args(argv)
    items = load_items()
    if args.cmd == "demo":
        write_rows(demo_rows(items))
        SUMMARY.write_text(json.dumps(summarise(read_rows(), demo=True), indent=1))
    elif args.cmd == "run":
        if not Path(args.models).exists():
            sys.exit(f"{args.models} not found. Copy models.example.json to models.json and edit it.")
        models = json.loads(Path(args.models).read_text())
        keys = {"openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY", "google": "GOOGLE_API_KEY"}
        missing = sorted({keys.get(m["provider"], f"(unknown provider {m['provider']})")
                          for m in models if not os.environ.get(keys.get(m["provider"], ""))})
        if missing:
            sys.exit("Missing API keys: " + ", ".join(missing))
        if args.limit:
            items = {k: v[: args.limit] for k, v in items.items()}
        rows = run_wave(models, items, args.wave)
        if args.out:
            write_rows(rows, Path(args.out))
            print(json.dumps(summarise(rows, demo=False), indent=1))
            return
        # The first real wave replaces the demo data; re-running a wave replaces that wave's rows.
        was_demo = not SUMMARY.exists() or json.loads(SUMMARY.read_text()).get("demo", True)
        old_rows = [] if was_demo or not RESULTS.exists() else read_rows()
        redone = {(r["wave"], r["model"]) for r in rows}
        write_rows([r for r in old_rows if (r["wave"], r["model"]) not in redone] + rows)
        SUMMARY.write_text(json.dumps(summarise(read_rows(), demo=False), indent=1))
    else:
        SUMMARY.write_text(json.dumps(summarise(read_rows(), demo=False), indent=1))
    print(f"Wrote {SUMMARY}", file=sys.stderr)


ANCHORS.update({it["id"]: (it["low"], it["high"]) for it in load_items()["anchoring"]})

if __name__ == "__main__":
    main()
