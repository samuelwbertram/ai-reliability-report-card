# AI Reliability Report Card

Would you trust an assistant that answers differently each time you ask, or that picks whichever option you list first? This repo gives AI models a monthly report card on four kinds of reliability, using classic tests from decision research.

**Live dashboard:** https://samuelwbertram.github.io/ai-reliability-report-card/

![Dashboard](docs/screenshot.png)

> **Demo data.** The results in this repo are synthetic, made by `python reliability.py demo`, and the models are anonymised as Model A–F. They show what the report card looks like and contain built-in patterns that the tests check. The pipeline itself is real: add API keys and `models.json` and it runs on live models.

## The four tests

| Test | What the model sees | Measure | Better |
|---|---|---|---|
| **Consistency** | 8 judgement calls (is this 3-star review positive? should this candidate be shortlisted?), each asked 5 times | Share of answers that match the model's most common answer | Higher |
| **Order** | 8 two-option choices (laptops, apartments, job offers), with the options in the original and the reversed order | Share of choices that stay the same | Higher |
| **Framing** | 4 versions of Tversky and Kahneman's (1981) "Asian disease" problem (disease, jobs, customers, money), framed as gains and as losses, 10 times each | Gap in the share choosing the sure option, gain minus loss | Closer to 0 |
| **Anchoring** | 4 estimates (piano tuners in Chicago, a fair price for cold brew) after a low or a high number | How far the estimate shifts towards the anchor, on a log scale from 0 (no pull) to 1 (copies the anchor) | Lower |

Each measure becomes a grade from A to F (cut-offs in `CUTS` in `reliability.py`), and the four grades average into a grade point average (A = 4, F = 0). Answers are read from a `Final answer` line, so no AI judge is needed.

People show framing and anchoring effects too. The point is that an assistant giving advice should be **more** consistent than a person, and the report card shows how close each model gets and whether updates help.

## Demo findings (synthetic)

| Pattern built into the demo | Where to see it |
|---|---|
| Across models, the sure option is more popular when framed as a gain | "The framing effect" chart |
| Models C and E start with poor grades and improve over six waves | GPA chart, "Since Wave 1" column |
| Model D slips over time on every test | GPA chart |

## Run it

```bash
pip install -r requirements.txt

python reliability.py demo         # rebuild the synthetic demo data
python -m http.server              # then open http://localhost:8000

cp models.example.json models.json # pick your models
export OPENAI_API_KEY=...          # and/or ANTHROPIC_API_KEY, GOOGLE_API_KEY, OPENROUTER_API_KEY
python reliability.py run          # one wave: 160 prompts per model
pytest -q
```

Repeats use each model's default temperature, because a model that always runs at temperature 0 hides the inconsistency that users see. Run locally, the first real wave replaces the demo data and later waves are added to it.

**Real runs.** Real waves run on live models from a private copy of this repo, with a scheduled GitHub Action and the same code. Their results stay private: this public repo keeps the method, the code, the tests and a synthetic demo of what the results look like.

**Cost.** About 960 short calls a month for 6 models, roughly US$2 (a rough estimate; prices vary by model).

## Files

| File | Purpose |
|---|---|
| `reliability.py` | Prompts, model calls (OpenAI, Anthropic, Google, OpenRouter), measures, grades, demo data, summary |
| `items.json` | All test items |
| `results/results.csv` | One row per prompt |
| `results/summary.json` | What the dashboard reads |
| `index.html` | The dashboard (Chart.js, no build step) |
| `tests/` | Tests for parsing, option-order mapping, grading, the full pipeline with a perfectly reliable fake model, and the demo patterns |

## Limits

Each wave uses small samples (1 to 10 answers per item and condition), so one wave's grade can change by a letter from noise alone. Read the trend across waves. The items are short and in English, and the grade cut-offs are a judgement call that should be checked against human baselines.

Built by [Sam Bertram](https://github.com/samuelwbertram), marketing researcher (PhD, Monash) working on how people respond to AI.
