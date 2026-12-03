# When does executing contract rules help? LLM resolution of real Kalshi markets

NYU Generative AI Engineering, final project. Team: Abhinav Sivakumar, Devansh Vikram, Pranjal Mishra.

**Question.** When an LLM settles a prediction market, it must apply the contract's written rules to evidence.
We test when and why turning the rules into an executable spec (and letting Python apply it) is more reliable
than direct prompting or chain of thought, on **real** Kalshi markets with **real** evidence.

## Data
- **Contracts:** settled Kalshi markets pulled from the public API (`fetch_markets.py`): weather (7 cities, daily
  high and NYC low temperature), economics (CPI, payrolls, unemployment, Fed rate, GDP) and finance (S&P 500, gas prices).
  Each market has its rules text, outcome, threshold type (`greater`, `less`, `between`, ...) and settled value.
- **Gold:** Kalshi's structured threshold applied to the settled value reproduces the real outcome on 113,094 of the
  113,095 markets with a numeric settled value, and on all 666 study items (`build_items.py`, `selftest.py`). So every
  item has an exact gold spec and gold value, with no hand labels. 57 markets give only a text label and are left out.
  The 1 exception is a Nasdaq-100 market whose structured threshold (26,990) differs from its rules text
  ("above 26,989.99"); the text decided it.
- **Evidence:** for weather, the real NWS climate report (`fetch_cli.py`), which also lists the normal, record and
  last-year values and the other daily extreme (natural distractors). The weather markets use 375 values (one per
  station, date and daily high or low); the report exists for 367 and matches Kalshi's value on 366. `clean` evidence is a one-line official value; `report_both` gives the preliminary and
  final reports together (a natural revision case). Finance and economics items use `clean` evidence.
- **Study sample:** 666 items (384 weather, 144 finance, 138 economics), dev 162 / test 504, split by event (`sample.py`).

## Methods (`methods.py`)
| Method | What the LLM does | What code does | LLM calls |
|---|---|---|---|
| B1_no_evidence | Guesses from the contract only | Parse | 1 |
| B2_no_rules | Sees evidence and title, no rules text | Parse | 1 |
| C1_direct | Reads rules and evidence, answers | Parse | 1 |
| C2_cot | Reasons step by step, answers | Parse | 1 |
| C2SC_cot_vote5 | 5 sampled chains of thought | Majority vote | 5 |
| C3_spec_prose | Writes spec, extracts value, applies spec in prose | Nothing | 3 |
| C4_spec_code | Writes spec, extracts value | Applies the spec | 2 |
| O1_C4_gold_spec | Extracts value only (gold spec given) | Applies the spec | 1 |
| O2_C4_gold_value | Writes spec only (gold value given) | Applies the spec | 1 |
| O3_C2_gold_spec_text | Chain of thought with the gold spec in the prompt | Parse | 1 |

The oracle swaps (O1 to O3) split every error into **reading the rule**, **finding the value** or **applying the rule**.

## Final system (Dec 2026)
**Robust I/O layer** (`methods.py`, methods with the suffix `_r`). The final pipeline handles output-format failures
itself, so strict scoring is the deployable result. The first-call prompts are the same as `C1_direct`, `C2_cot` and
`C4_spec_code`.
- Deterministic parser: JSON first, then a "verdict is X" phrase, then the value from an extractor reply whose JSON was cut off.
- Spec schema check and canonical form (for example, a range given as a list becomes `low` and `high`).
- One retry with the exact error message when a reply still has no valid answer.
- Extractor prompt: a short label of the line used (no word-for-word quote), and the observed value, not a record or normal.
- Every repair is saved in the item's `repairs` field. `C4_spec_code_r0` is the ablation with the first extractor prompt.

**Whole-event resolution** (`event_methods.py`, `run_events.py`). All settled contracts of an event (6 to 70) in one
pass. `E1_direct`: a JSON map of verdicts. `E2_cot`: reasoning, then the map. `E4_spec_code`: one spec line per
contract and one value extraction; Python applies every spec. Metrics: contract accuracy, events with every contract
right, coherence (one value explains all verdicts), tokens per contract. Output: `runs/<model>/events/<method>.jsonl`.

**Models and test sets.** Gemma 4 31B (Gemini API free tier) runs all 504 test items. ALLaM 2 7B, Qwen 3.8 27B and
gpt-oss 20B (Groq free tier) run a fixed subset because of daily token limits; ALLaM adds more test items as its budget allows (`make_subset.py`: a quarter of the test events per domain, seed 2026, 138 items from 20 events,
`data/processed/test_subset.txt`). Whole events: all 75 test events (970 contracts); ALLaM only the 71 with at most 30.
Gemma's hidden thinking counts toward the output limit, so its limit is 8,192 tokens (`MIN_COMPLETION` in `config.py`).
Its first event run with 2,048 tokens cut 6 of 75 E1 answers; it is kept in `runs/gemma-4-31b-it/events_limit2048/`.
Gemma's test C1 and C4 ran with 2,048 tokens (no reply was cut); set its limit to 2048 to replay them from the cache.
E4 spec-line parser fix (Nov 29): the pattern now accepts unit marks such as "between 81° and 82°" (gpt-oss 20B). Before
the fix, 5 gpt-oss weather events lost 4 range contracts each. `src/rescore_events.py` re-scored the finished events
from the cache (no API calls); the old records are in `runs/openai_gpt-oss-20b/events_parser_v1/`.
E4 lenient check (Nov 30): ALLaM 2 7B often writes words before the comparator ("C01: Average regular gas prices
<= $4.09"), which the strict pattern rejects. `src/lenient_e4.py` re-scores the finished E4 events from the cache with a
pattern that skips such words (no API calls) and writes `results/final/lenient_e4.json`. Strict scoring stays the main
result; rerun the check after new E4 events, before `final_report.py` (the report marks a stale check).
Weather source (Nov 30): the weather rules name the NWS station report (for example CLINYC) but say the value is
"according to The Weather Company". We give the NWS report; its observed value equals the settled value on all 384 study
weather items (`selftest.py`). The report pattern now also reads a value with a record mark ("87R"); this changed only
the departure field of the 6 items of one Denver day, and no reported number.

**Fixes tested on the saved outputs (Dec 3, no API calls).** `src/cache_fixes.py` re-scores the saved test outputs
with three items of the report's future work and writes `results/final/fixes.json` (merged into `numbers.json` under
`<model>/fixes`, with a `stale` flag if the test items or events change; no earlier number changes). Report: Section 10 and Table 7. These results are exploratory: the fixes were
chosen after seeing the test errors, so new events must confirm them.
- Value check in code (`methods.value_check`): the contract names its NWS report row (MAXIMUM for a high, MINIMUM for a
  low), and on that row the observed value comes first. A value later on that row (time, record, normal, departure,
  last year) is replaced by the row's first number; a value from another row, or not in the report, is flagged for a
  person and kept. Of 733 extracted weather values 36 are wrong: all 36 are flagged (no false alarm), 11 are replaced,
  all correctly, and 25 go to a person. gpt-oss 20B E4 goes from 99.2% to 100.0% (all 75 events), ALLaM 2 7B C4 from
  94.2% to 95.7%. On this source the check cannot err (the row's first number is the settled value on every study
  report); a parser that always uses it reads every value but needs new code for each source.
- One spec per call, one value per event (ALLaM 2 7B): each contract's saved C4 spec applied to E4's value. Weather
  events 69.3% -> 95.3% (+26.0 points [+19.7, +32.0]); 43 of 50 events fully right instead of 11.
- Router learned on 162 dev items (one method per cell of domain and rule type, 7 cells; both are known before
  extraction): choosing C1 or C4 ties always-C4. With C2 added, ALLaM 2 7B gets 93.5% vs 94.2% for always-C4 on the
  same 138 test contracts (-0.7 points [-2.4, 0.0]), so this router does not improve accuracy. An earlier version also
  used `near`, which is measured from the gold value; a router cannot know it before extraction.

**Tests and CI.** `pip install pytest==9.2.0 && python3 -m pytest -q` (16 tests, scripted model replies, about 1 s). `.github/workflows/ci.yml` runs
the tests and `selftest.py`, rebuilds every number from the committed outputs with no API key, and fails if
`results/final/` differs from the committed files.

**Other branch.** Abhinav's Milestone 3 loop experiments (Llama 3.1 8B on Ollama, a three-level evaluator and a lab
notebook) are on the `m3-loops` branch: https://github.com/ebbynav/kalshi-rules/tree/m3-loops. They are not part of
the final report.

```bash
./run_final.sh                        # dev check of the robust layer (ALLaM 2 7B, gpt-oss 20B)
./run_allam_final.sh                  # ALLaM 2 7B: test subset, events, then the rest of the test split
./run_final2.sh                       # Qwen 3.8 27B and gpt-oss 20B: test subset and events, in order of value per token
./run_final3.sh                       # Qwen 3.8 27B: E2 (chain of thought) on all test events
MODEL=gemma-4-31b-it ./run_gemini.sh  # Gemma 4 31B: all test items, events, dev check (needs GEMINI_API_KEY in .env)
pip install pytest==9.2.0 && python3 -m pytest -q   # unit tests (no API calls)
cd src && python3 selftest.py && python3 lenient_e4.py --models allam-2-7b,qwen/qwen3.8-27b,openai/gpt-oss-20b,gemma-4-31b-it \
  && python3 cache_fixes.py && python3 final_report.py && python3 final_fig.py
cd ../docs && node make_final_pdf.js           # docs/Final_Report.pdf (DRAFT=1 marks numbers still pending)
docs/neurips/build.sh                          # docs/neurips/main.pdf: the submitted report (NeurIPS 2026 style, 8 pages)
streamlit run src/app.py                       # demo: one contract, a whole event, result tables
```
Every number in the final report is read from `results/final/numbers.json` (strict scoring, paired differences with
95% intervals from a bootstrap over events). The demo replays the saved test outputs by default, so it needs no API key; in Live mode without a key it replays
cached calls and says so for any call that is not cached. It also shows the value check, a what-if value for C4, and
the one-spec-per-call column for whole events.
The course limits the report to 8 pages in NeurIPS format, so `docs/neurips/main.tex` is the submitted report; it
takes its numbers and figures from `docs/Final_Report.pdf` (the longer HTML version) and `docs/final_*.svg`.
`docs/Final_Report.pdf` predates the Dec 3 additions (Section 10 of `main.pdf`).

## "When" features (`features.py`)
Threshold type, distance to the threshold in ladder steps (`near` = within 1 step), domain, whether a distractor
number in the report would flip the answer (`distractor_flip`), departure from normal, and prior conflict
(the no-evidence answer B1 is wrong).

The router in `analysis.py` picks a method per cell on dev and is scored on test. Both splits are cut to items that
have every candidate method, and ties go to the lower mean tokens per item. Cells use only what is known before
extraction (domain and rule type); `near` uses the gold value, so it is kept for subgroup analysis only.

## Run
Tested with Python 3.13.12; `requirements.txt` pins the exact package versions. Data files are Parquet.
```bash
pip install -r requirements.txt
cp .env.example .env                   # then paste your key after GROQ_API_KEY= (never commit .env)
cd src && python3 preflight.py         # checks the key and the model, makes 1 test call
cd .. && SPLITS=dev ./run_all.sh       # tune prompts on dev only
SPLITS=test ./run_all.sh               # then run test once
```
`MODEL=<groq model id>` picks another model. Every call is cached in `runs/cache.jsonl` (committed), and runs resume.
With the cache, every table and the Milestone 3 report rebuild with no API key and no API calls.
Per-item outputs go to `runs/<model>/<evidence>/<method>.jsonl`. Tables and figures go to
`results/<model>/<evidence>/` (`summary.md`, accuracy vs. distance to threshold, C4 vs. C2 gain by cell,
a cluster-robust "when" regression, stage error budget, and a router learned on dev and scored on test).
`python3 run.py --fake ...` tests the plumbing without an API key.

## Rebuild the data from scratch
`data/processed/items_all.parquet` and the study files are committed. The raw market pull (`data/raw/markets/`, about
220 MB) is not; `fetch_markets.py` downloads it again from Kalshi's public API (settled markets do not change).
```bash
cd src
python3 fetch_markets.py && python3 fetch_cli.py && python3 build_items.py
python3 check_evidence.py && python3 sample.py && python3 features.py && python3 selftest.py
```

## Milestone 3 report
```bash
cd src && python3 m3_report.py && python3 audit_c4.py && python3 m3_numbers.py && python3 m3_figure.py
cd ../docs && node make_m3_pdf.js          # docs/Milestone3_Progress_Report.pdf
```
Every number in the PDF is read from `results/m3/numbers.json`; a missing number stops the build.
The submitted PDF was built from the run outputs at git tag `milestone3`. Later runs add rows to `runs/`, so to
rebuild the exact submitted numbers, check out that tag first.

**Strict scoring** needs the exact output format and is the main result (what a deployed system would get).
**Tolerant scoring** estimates performance after deterministic post-processing of common schema and serialization
errors: a verdict written as a sentence, a value read from an extractor reply whose JSON was cut off, and the two
bounds of a "between" rule written as a list. It re-reads the saved outputs (no new LLM calls). A repair can also
change an answer that was wrong for another reason, so the gap is not a pure count of format errors.

Item-level audits: `results/m3/c4_repairs.csv` lists every strict C4 error of ALLaM 7B and the repair it needed
(`audit_c4.py`). `results/m3/c1_weather_errors_handlabels.csv` holds our hand labels for the 30 wrong ALLaM 7B
direct answers on weather.

## Free Groq tier
Each model has its own daily token limit, so the run scripts run one queue per model and wait at the cap
(`LLM_WAIT_DAILY=1`) instead of stopping. A client-side limiter (`LLM_TPM`) keeps each queue under the per-minute limit.
