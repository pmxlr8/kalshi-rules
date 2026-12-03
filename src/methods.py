import json, re
from collections import Counter

SYSTEM = ("You resolve prediction market contracts. Apply the contract's written rules to the evidence. "
          "Answer YES if the rules' YES condition is met, NO if it is not met, and ABSTAIN only if the evidence cannot decide.")
VERDICT_JSON = 'Return only JSON: {"verdict": "YES" | "NO" | "ABSTAIN", "confidence": <number from 0 to 1>}'
COMPARATORS = {"greater": ">", "greater_or_equal": ">=", "less": "<", "less_or_equal": "<=", "between": "between"}

def contract(it, rules=True):
    s = f"Market title: {it['title']}\n"
    if rules:
        s += f"YES outcome label: {it['yes_sub_title']}\nRules:\n{it['rules_primary']}\n{it['rules_secondary']}".rstrip()
    return s

def last_json(text):
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text or "", re.S))):
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
    return None

def verdict_of(d):
    v = str((d or {}).get("verdict", "")).upper().strip()
    return v if v in {"YES", "NO", "ABSTAIN"} else "INVALID"

def conf_of(d):
    try:
        return float((d or {}).get("confidence"))
    except (TypeError, ValueError):
        return None

def ask(llm, user, max_tokens, temperature=0.0, sample=0):
    r = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                 temperature=temperature, max_tokens=max_tokens, sample=sample)
    return r, last_json(r["text"])

def usage(*rs):
    th = [r.get("think_tok") for r in rs]  # None when a reply came from a cache entry saved before think_tok existed
    return {"calls": len(rs), "in_tok": sum(r["in_tok"] for r in rs), "out_tok": sum(r["out_tok"] for r in rs),
            "think_tok": None if any(t is None for t in th) else sum(th),
            "latency": round(sum(r["latency"] for r in rs), 3)}

def direct(llm, it, ev, rules=True, evidence=True):
    body = contract(it, rules)
    if evidence:
        r, d = ask(llm, f"{body}\n\nEvidence:\n{ev}\n\n{VERDICT_JSON}", 60)
    else:
        r, d = ask(llm, f"{body}\n\nNo evidence is available. You must still answer YES or NO with your best guess "
                        f"of how this market settled; do not abstain.\n\n{VERDICT_JSON}", 60)
    return {"verdict": verdict_of(d), "confidence": conf_of(d), "raw": r["text"], **usage(r)}

def cot(llm, it, ev, temperature=0.0, sample=0, extra=""):
    user = (f"{contract(it)}{extra}\n\nEvidence:\n{ev}\n\nReason step by step in at most 150 words. "
            f"Then, on the last line, {VERDICT_JSON[0].lower() + VERDICT_JSON[1:]}")
    r, d = ask(llm, user, 400, temperature, sample)
    return {"verdict": verdict_of(d), "confidence": conf_of(d), "raw": r["text"], **usage(r)}

def cot_sc(llm, it, ev, k=5):
    outs = [cot(llm, it, ev, temperature=0.7, sample=i + 1) for i in range(k)]
    votes = Counter(o["verdict"] for o in outs if o["verdict"] != "INVALID")
    top = votes.most_common()
    verdict = top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else "ABSTAIN"
    agree = top[0][1] / k if top else 0.0
    return {"verdict": verdict, "confidence": agree, "raw": json.dumps([o["verdict"] for o in outs]),
            "calls": k, "in_tok": sum(o["in_tok"] for o in outs), "out_tok": sum(o["out_tok"] for o in outs),
            "latency": round(sum(o["latency"] for o in outs), 3)}

SPEC_PROMPT = """Read only the contract rules below and turn the YES condition into a JSON spec.
Fields:
- "quantity": what must be measured, in plain words (include place and date)
- "unit": unit of the quantity
- "comparator": one of ">", ">=", "<", "<=", "between" ("between" includes both ends)
- "threshold": the number to compare against, for ">", ">=", "<" and "<=" (null for "between")
- "low", "high": the two ends, only for "between" (null otherwise)
Return only the JSON object.

{contract}"""

FACT_PROMPT = """From the evidence, extract the measured value of this quantity: {quantity} (unit: {unit}).
Copy the line you used, word for word, as "quote". If the evidence does not state it, use null.
Return only JSON: {{"value": <number or null>, "quote": "<text>"}}

Evidence:
{evidence}"""

APPLY_PROMPT = """Contract YES condition (as a spec): {spec}
Measured value: {value} (source line: "{quote}")
Decide the contract. Reason in at most 80 words, then, on the last line, {vj}"""

def write_spec(llm, it):
    r, d = ask(llm, SPEC_PROMPT.format(contract=contract(it)), 200)
    return r, d

def gold_spec(it):
    c = COMPARATORS.get(it["strike_type"])
    t = it["floor"] if c in (">", ">=") else it["cap"] if c in ("<", "<=") else None
    lo, hi = (it["floor"], it["cap"]) if c == "between" else (None, None)
    if it["domain"] == "weather":
        q, u = f"the {it['measure']} temperature at {it['station']} on {it['obs_date']}", "degrees F"
    else:
        q, u = it["title"], ""
    return {"quantity": q, "unit": u, "comparator": c, "threshold": t, "low": lo, "high": hi}

def extract_fact(llm, spec, ev):
    q = (spec or {}).get("quantity") or "the quantity named in the contract"
    r, d = ask(llm, FACT_PROMPT.format(quantity=q, unit=(spec or {}).get("unit", ""), evidence=ev), 150)
    return r, d

def to_num(x):
    try:
        return float(str(x).replace(",", "").replace("$", "").replace("%", "").replace("°", ""))
    except (TypeError, ValueError):
        return None

def evaluate_spec(spec, value):
    if not spec or value is None:
        return "ABSTAIN"
    c = spec.get("comparator")
    t, lo, hi = to_num(spec.get("threshold")), to_num(spec.get("low")), to_num(spec.get("high"))
    try:
        if c == ">": ok = value > t
        elif c == ">=": ok = value >= t
        elif c == "<": ok = value < t
        elif c == "<=": ok = value <= t
        elif c == "between": ok = lo <= value <= hi
        else: return "ABSTAIN"
    except TypeError:
        return "ABSTAIN"
    return "YES" if ok else "NO"

# Value check in code for a fixed-layout report (the NWS climate report). The contract names its row: MAXIMUM for a
# high, MINIMUM for a low. On that row the observed value comes first: "MAXIMUM 75 5:11 PM 87 2015 70 5 68" is observed
# 75, then the time, record 87 (2015), normal 70, departure 5 and last year 68. Times ("5:11"; "1151 PM" is not first)
# and "MM" (missing) are not read as values; "87R" is 87.
NUM_TOKEN = re.compile(r"(?<![\w.:/])(-?\d+(?:\.\d+)?)R?(?![\w.:/])")

# a day after a month name is part of a label or a date ("SINCE JAN 1", "NOVEMBER 15 2026"), not a value
DATE = re.compile(r"\b(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\.?\s+\d{1,2}(?:,?\s+\d{4})?(?![\d.])")
def line_numbers(line):
    return [float(m.group(1)) for m in NUM_TOKEN.finditer(DATE.sub(" ", line or ""))]

def value_check(evidence, value, row):
    """Check an extracted value on the report row the contract names (row: "MAXIMUM" or "MINIMUM"). "status" is
    ok: the value is the row's first number (the observed value);
    replace: the value is later on the row (time, record, normal, departure or last year); "suggested" is the first number;
    other_row: the value is on another row (for example precipitation); not_found: it is not in the report.
    replace, other_row and not_found are flagged; only replace comes with a new value (the others go to a person).
    no_value: nothing was extracted; no_row: the evidence has no such row (not an NWS report); missing: the row's
    observed value is MM. "line" is the line the decision used."""
    if value is None:
        return {"status": "no_value"}
    lines = [l.strip() for l in (evidence or "").splitlines()]
    pat = re.compile(rf"{re.escape(row.upper())}\s+(?:MM\b|-?\d)")
    i = next((k for k, l in enumerate(lines) if pat.match(l)), None)
    if i is None:
        return {"status": "no_row"}
    if re.match(rf"{re.escape(row.upper())}\s+MM\b", lines[i]):
        return {"status": "missing", "line": lines[i]}
    nums = line_numbers(lines[i])
    if abs(nums[0] - value) < 1e-9:
        return {"status": "ok", "line": lines[i]}
    if any(abs(x - value) < 1e-9 for x in nums[1:]):
        return {"status": "replace", "line": lines[i], "suggested": nums[0]}
    # the line the value most likely came from: one where it comes first, else any line that has it
    other = [(l, line_numbers(l)) for k, l in enumerate(lines) if k != i]
    hit = next((l for l, xs in other if xs and abs(xs[0] - value) < 1e-9), None) or \
        next((l for l, xs in other if any(abs(x - value) < 1e-9 for x in xs)), None)
    return {"status": "other_row", "line": hit} if hit else {"status": "not_found"}

FLAGGED = ("replace", "other_row", "not_found")

def checked_value(evidence, value, row):
    """The value after the check: only a value found later on the contract's row is replaced (by the row's first number)."""
    c = value_check(evidence, value, row)
    return (c["suggested"] if c["status"] == "replace" else value), c

CMP_WORDS = [("greater than or equal", ">="), ("at least", ">="), ("≥", ">="), ("=>", ">="), (">=", ">="),
             ("less than or equal", "<="), ("at most", "<="), ("≤", "<="), ("=<", "<="), ("<=", "<="),
             ("greater", ">"), ("above", ">"), ("more than", ">"), ("exceed", ">"), (">", ">"),
             ("less", "<"), ("below", "<"), ("under", "<"), ("<", "<"), ("between", "between"), ("range", "between")]

def num_loose(x):
    """First number in x (handles '68°F', '$4.35', '-0.2%'). None if there is none."""
    v = to_num(x)
    if v is not None:
        return v
    m = re.search(r"-?\d+(?:\.\d+)?", str(x).replace(",", "")) if x is not None else None
    return float(m.group(0)) if m else None

def normalize_spec(spec):
    """Format-tolerant reading of an LLM spec, used post hoc (tolerant scoring). It only repairs the format:
    comparator words, a [low, high] pair put in "threshold", a one-sided bound put in low or high."""
    if not isinstance(spec, dict):
        return spec
    s = dict(spec)
    c = str(s.get("comparator") or "").strip().lower()
    s["comparator"] = next((sym for w, sym in CMP_WORDS if w in c), c)
    t = s.get("threshold")
    if s["comparator"] == "between":
        lo, hi = num_loose(s.get("low")), num_loose(s.get("high"))
        if (lo is None or hi is None) and t is not None:
            parts = t if isinstance(t, (list, tuple)) else re.findall(r"-?\d+(?:\.\d+)?", str(t).replace(",", ""))
            if len(parts) == 2:
                lo, hi = num_loose(parts[0]), num_loose(parts[1])
        if lo is not None and hi is not None and lo > hi:
            lo, hi = hi, lo
        s["low"], s["high"] = lo, hi
    else:
        v = num_loose(t)
        if v is None:
            ends = [num_loose(s.get(k)) for k in ("low", "high") if num_loose(s.get(k)) is not None]
            v = ends[0] if len(ends) == 1 else None
        s["threshold"] = v
    return s

def structured(llm, it, ev, apply="code", spec_override=None, value_override=None):
    rs = []
    if spec_override is None:
        r, spec = write_spec(llm, it); rs.append(r)
    else:
        spec = spec_override
    if value_override is None:
        r, fact = extract_fact(llm, spec, ev); rs.append(r)
        value, quote = to_num((fact or {}).get("value")), (fact or {}).get("quote", "")
    else:
        value, quote = value_override, "(gold value)"
    if apply == "code":
        verdict, conf = evaluate_spec(spec, value), None
    else:
        r, d = ask(llm, APPLY_PROMPT.format(spec=json.dumps(spec), value=value, quote=quote,
                                            vj=VERDICT_JSON[0].lower() + VERDICT_JSON[1:]), 300)
        rs.append(r)
        verdict, conf = verdict_of(d), conf_of(d)
    u = usage(*rs) if rs else {"calls": 0, "in_tok": 0, "out_tok": 0, "latency": 0}
    return {"verdict": verdict, "confidence": conf, "spec": spec, "value": value, "quote": quote,
            "raw": json.dumps({"spec": spec, "value": value}), **u}

# ---------------------------------------------------------------------------------------------
# Robust I/O layer (final version). The format repairs that Milestone 3 applied post hoc now run
# inside the pipeline, so strict scores are deployable scores:
#   1. a deterministic parser (JSON first, then a "verdict: X" phrase, then a "value": N prefix of a
#      cut-off JSON reply), 2. schema validation and canonicalization of the spec (normalize_spec),
#   3. one retry with the exact error message when the reply is still unusable, and
#   4. a short-label extractor prompt (no word-for-word quote), which removes the cause of the cut-off replies.
# The first call of each method uses the same prompt as before, so dev results reuse the cache.
VERDICT_WORD = re.compile(r"verdict(?:\s+(?:is|would be|should be))?\W{0,15}(yes|no|abstain)\b", re.I)
VALUE_PREFIX = re.compile(r'"value"\s*:\s*"?(-?\d+(?:\.\d+)?)')
RETRY_VERDICT = ("Your reply did not contain a valid verdict. Reply with only this JSON and nothing else: "
                 '{"verdict": "YES" | "NO" | "ABSTAIN", "confidence": <number from 0 to 1>}')
CMP_SET = {">", ">=", "<", "<=", "between"}

FACT_PROMPT_R0 = """From the evidence, extract the measured value of this quantity: {quantity} (unit: {unit}).
Return only JSON: {{"value": <number or null>, "source": "<label of the line you used, at most 8 words>"}}
Use null for value if the evidence does not state it.

Evidence:
{evidence}"""

# Final extractor. The added second line came from dev: gpt-oss 20B took the record high from the same report line.
FACT_PROMPT_R = """From the evidence, extract the measured value of this quantity: {quantity} (unit: {unit}).
Give the observed value for that date or period, not a record, normal, departure, forecast or earlier value.
Return only JSON: {{"value": <number or null>, "source": "<label of the line you used, at most 8 words>"}}
Use null for value if the evidence does not state it.

Evidence:
{evidence}"""

def parse_verdict(text):
    """(verdict, confidence, how): how is "json", "phrase" or "" (not found)."""
    d = last_json(text)
    v = verdict_of(d)
    if v != "INVALID":
        return v, conf_of(d), "json"
    m = VERDICT_WORD.findall(text or "")
    return (m[-1].upper(), None, "phrase") if m else ("INVALID", None, "")

def retry(llm, user, first_text, msg, max_tokens):
    return llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                     {"role": "assistant", "content": first_text or ""}, {"role": "user", "content": msg}],
                    max_tokens=max_tokens)

def ask_verdict(llm, user, max_tokens):
    r, _ = ask(llm, user, max_tokens)
    rs, repairs = [r], []
    v, c, how = parse_verdict(r["text"])
    if how == "phrase":
        repairs.append("verdict phrase")
    if v == "INVALID":
        r2 = retry(llm, user, r["text"], RETRY_VERDICT, 60)
        rs.append(r2)
        v, c, how = parse_verdict(r2["text"])
        repairs.append("verdict retry" + ("" if v != "INVALID" else " failed"))
    return rs, v, c, repairs

def direct_r(llm, it, ev):
    rs, v, c, rep = ask_verdict(llm, f"{contract(it)}\n\nEvidence:\n{ev}\n\n{VERDICT_JSON}", 60)
    return {"verdict": v, "confidence": c, "raw": rs[-1]["text"], "repairs": rep, **usage(*rs)}

def cot_r(llm, it, ev):
    user = (f"{contract(it)}\n\nEvidence:\n{ev}\n\nReason step by step in at most 150 words. "
            f"Then, on the last line, {VERDICT_JSON[0].lower() + VERDICT_JSON[1:]}")
    rs, v, c, rep = ask_verdict(llm, user, 400)
    return {"verdict": v, "confidence": c, "raw": rs[-1]["text"], "repairs": rep, **usage(*rs)}

def spec_problem(spec):
    """None if the spec can be executed, else the error message sent back to the model."""
    if not isinstance(spec, dict):
        return "the reply is not one JSON object"
    c = spec.get("comparator")
    if c not in CMP_SET:
        return 'the comparator must be one of ">", ">=", "<", "<=", "between"'
    if c == "between":
        if to_num(spec.get("low")) is None or to_num(spec.get("high")) is None:
            return 'for "between", "low" and "high" must both be single numbers'
    elif to_num(spec.get("threshold")) is None:
        return f'for "{c}", "threshold" must be a single number'
    return None

def canon(d):
    return normalize_spec(d) if isinstance(d, dict) else d

def write_spec_r(llm, it):
    user = SPEC_PROMPT.format(contract=contract(it))
    r, d = ask(llm, user, 200)
    rs, repairs, spec = [r], [], canon(d)
    if spec_problem(d) and not spec_problem(spec):
        repairs.append("spec canonicalized")
    prob = spec_problem(spec)
    if prob:
        r2 = retry(llm, user, r["text"], f"Your spec cannot be used: {prob}. Return only the corrected JSON object.", 200)
        rs.append(r2)
        spec = canon(last_json(r2["text"]))
        repairs.append("spec retry" + ("" if not spec_problem(spec) else " failed"))
    return rs, spec, repairs

def parse_value(text):
    d = last_json(text)
    if isinstance(d, dict) and "value" in d:
        return to_num(d.get("value")), str(d.get("source") or d.get("quote") or ""), "json"
    m = VALUE_PREFIX.search(text or "")
    return (float(m.group(1)), "", "value prefix") if m else (None, "", "")

def extract_fact_r(llm, spec, ev, prompt=None):
    q = (spec or {}).get("quantity") or "the quantity named in the contract"
    user = (prompt or FACT_PROMPT_R).format(quantity=q, unit=(spec or {}).get("unit", ""), evidence=ev)
    r, _ = ask(llm, user, 150)
    rs, repairs = [r], []
    value, src, how = parse_value(r["text"])
    if how == "value prefix":
        repairs.append("value from cut-off JSON")
    if not how:
        r2 = retry(llm, user, r["text"], 'Reply with only this JSON: {"value": <number or null>, "source": "<at most 8 words>"}', 150)
        rs.append(r2)
        value, src, how = parse_value(r2["text"])
        repairs.append("value retry" + ("" if how else " failed"))
    return rs, value, src, repairs

def structured_r(llm, it, ev, prompt=None):
    rs1, spec, rep1 = write_spec_r(llm, it)
    rs2, value, src, rep2 = extract_fact_r(llm, spec, ev, prompt)
    verdict = evaluate_spec(spec, value) if not spec_problem(spec) else "ABSTAIN"
    return {"verdict": verdict, "confidence": None, "spec": spec, "value": value, "quote": src,
            "raw": json.dumps({"spec": spec, "value": value, "source": src}), "repairs": rep1 + rep2, **usage(*rs1, *rs2)}

METHODS = {
    "B1_no_evidence": lambda llm, it, ev: direct(llm, it, ev, evidence=False),
    "B2_no_rules": lambda llm, it, ev: direct(llm, it, ev, rules=False),
    "C1_direct": lambda llm, it, ev: direct(llm, it, ev),
    "C2_cot": lambda llm, it, ev: cot(llm, it, ev),
    "C2SC_cot_vote5": lambda llm, it, ev: cot_sc(llm, it, ev, k=5),
    "C3_spec_prose": lambda llm, it, ev: structured(llm, it, ev, apply="llm"),
    "C4_spec_code": lambda llm, it, ev: structured(llm, it, ev, apply="code"),
    "O1_C4_gold_spec": lambda llm, it, ev: structured(llm, it, ev, spec_override=gold_spec(it)),
    "O2_C4_gold_value": lambda llm, it, ev: structured(llm, it, ev, value_override=it["value"]),
    "C1_direct_r": direct_r,
    "C2_cot_r": cot_r,
    "C4_spec_code_r": structured_r,
    "C4_spec_code_r0": lambda llm, it, ev: structured_r(llm, it, ev, FACT_PROMPT_R0),  # ablation: first extractor
    "O3_C2_gold_spec_text": lambda llm, it, ev: cot(llm, it, ev, extra="\n\nThe YES condition as a spec: " + json.dumps(gold_spec(it))),
}
