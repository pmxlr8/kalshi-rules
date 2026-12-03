"""All numbers for the final report. Writes results/final/numbers.json and results/final/tables.md.
Strict scoring only: the robust I/O layer (_r methods) is part of the pipeline, so its scores are deployable.
Run after run_final.sh. Every number in the final PDF is read from numbers.json."""
import json, math, warnings
import numpy as np
import pandas as pd
from config import ROOT, PROC, RUNS, slug
from evaluate import load, bal_acc, paired_diff
from methods import evaluate_spec, gold_spec
from event_methods import coherent
from m3_report import value_source

warnings.filterwarnings("ignore")
MODELS = [("allam-2-7b", "ALLaM 7B"), ("qwen/qwen3.8-27b", "Qwen 27B"), ("openai/gpt-oss-20b", "gpt-oss 20B"),
          ("gemma-4-31b-it", "Gemma 4 31B")]  # Gemini API free tier (Nov 28)
# any other model with final-pipeline outputs (for example a Gemini run from run_gemini.sh) is added by its folder name
_known = {slug(m) for m, _ in MODELS}
MODELS += [(p.name, p.name) for p in sorted(RUNS.iterdir()) if p.is_dir() and p.name not in _known
           and (p / "report" / "C1_direct_r.jsonl").exists()
           and sum(1 for _ in (p / "report" / "C1_direct_r.jsonl").open()) >= 100]  # pilots of 5 items stay out
# Groq list prices per 1M tokens (console.groq.com/docs/models, read 2026-11-24). ALLaM 2 7B has no listed price.
PRICE = {"qwen/qwen3.8-27b": (0.80, 4.00), "openai/gpt-oss-20b": (0.075, 0.30)}
ITEM = ["C1_direct_r", "C2_cot_r", "C4_spec_code_r"]
OLD = {"C1_direct_r": "C1_direct", "C2_cot_r": "C2_cot", "C4_spec_code_r": "C4_spec_code"}
PAIRS = [("C4_spec_code_r", "C1_direct_r"), ("C4_spec_code_r", "C2_cot_r"), ("C2_cot_r", "C1_direct_r")]
ITEMS = pd.read_parquet(PROC / "items_study_feat.parquet").set_index("item_id")
SUBSET = set((PROC / "test_subset.txt").read_text().split())

def cost(model, tin, tout):
    p = PRICE.get(model)
    return None if not p else (tin * p[0] + tout * p[1]) / 1e6

def boot_ci(correct, event, n_boot=2000, seed=0):
    """95% CI of accuracy, resampling events (items of one event share evidence, so their errors are correlated)."""
    per = pd.DataFrame({"c": correct.astype(float).values, "e": event.values}).groupby("e").c.agg(["sum", "size"])
    if len(per) < 2:
        return None, None
    idx = np.random.default_rng(seed).integers(0, len(per), size=(n_boot, len(per)))
    b = per["sum"].values[idx].sum(1) / per["size"].values[idx].sum(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)

def method_row(model, g):
    tin, tout = g.in_tok.mean(), g.out_tok.mean()
    lo, hi = boot_ci(g.correct, g.event)
    rep = pd.Series([x for r in g.get("repairs", pd.Series([[]] * len(g))) for x in (r if isinstance(r, list) else [])]).value_counts().to_dict()
    c = cost(model, tin, tout)
    return {"n": len(g), "events": int(g.event.nunique()), "acc": g.correct.mean(), "lo": lo, "hi": hi, "bal_acc": bal_acc(g),
            "latency_median": g.latency.median(),
            "no_answer": g.verdict.isin(["ABSTAIN", "INVALID"]).mean(), "calls": g.calls.mean(),
            "tok_in": tin, "tok_out": tout, "latency": g.latency.mean(),
            "usd_per_1k_items": None if c is None else 1000 * c, "repairs": rep,
            "items_with_repair": int(sum(bool(r) for r in g.get("repairs", []) if isinstance(r, list)))}

def item_frame(model):
    df = load(model, "report", derived=False)
    if df.empty:
        return df
    df["correct"] = df.correct.astype(bool)
    return df

def dev_validation(model, df):
    """Old pipeline (strict) against the robust layer, on the same dev items."""
    d = df[df.split == "dev"]
    out = {}
    for new, old in list(OLD.items()) + [("C4_spec_code_r0", "C4_spec_code")]:
        a, b = d[d.method == new], d[d.method == old]
        common = sorted(set(a.item_id) & set(b.item_id))
        if not common:
            continue
        a, b = a.set_index("item_id").loc[common].reset_index(), b.set_index("item_id").loc[common].reset_index()
        tol = load(model, "report")  # old tolerant score, for reference
        tol = tol[(tol.method == old) & tol.item_id.isin(common)]
        out[new] = {"n": len(common), "old_strict": b.correct.mean(), "old_tolerant": tol.correct_tol.mean(),
                    "new_strict": a.correct.mean(), "old_no_answer": b.verdict.isin(["ABSTAIN", "INVALID"]).mean(),
                    "new": method_row(model, a)}
    return out

USED = {}  # (model, subset_only) -> the test items that test_items() scored

def test_items(model, df, subset_only=False):
    d = df[(df.split == "test") & df.method.isin(ITEM)]
    if subset_only:
        d = d[d.item_id.isin(SUBSET)]
    have = [m for m in ITEM if (d.method == m).any()]
    shared = set.intersection(*[set(d[d.method == m].item_id) for m in have]) if have else set()
    USED[(model, subset_only)] = shared
    planned = len(SUBSET) if (subset_only or model != "allam-2-7b") else int((ITEMS.split == "test").sum())
    d = d[d.item_id.isin(shared)]
    out = {"planned_items": planned, "shared_items": len(shared), "shared_events": int(d.event.nunique()),
           "majority_no": float((d[d.method == have[0]].gold == "NO").mean()) if have else None, "methods": {m: method_row(model, d[d.method == m]) for m in ITEM if (d.method == m).any()}, "pairs": []}
    for a, b in PAIRS:
        if {a, b} <= set(d.method):
            diff, lo, hi, n = paired_diff(d, a, b)
            out["pairs"].append({"a": a, "b": b, "n": n, "diff": diff, "lo": lo, "hi": hi})
    # abstentions: how many wrong answers are ABSTAIN, and how many of those name the rule's source
    # ("The Weather Company") as the reason. The evidence is the NWS report, whose value is the settled value.
    out["abstain"] = {}
    for m in have:
        g = d[d.method == m]
        ab = g[g.verdict == "ABSTAIN"]
        raw = ab.raw.fillna("")
        # two reasons found by reading every reply: the source name in the rules ("not a Weather Company record",
        # next to "National Weather Service"), and the report's issue date (the morning after) read as the
        # observation date ("The report provided is for October 15"), although the report says "SUMMARY FOR OCTOBER 14"
        date = raw.str.contains(r"\bis for (?:Oct|October|Nov|November)\b", case=False, regex=True)
        src = raw.str.contains("National Weather Service", case=False) & raw.str.contains("Weather Company", case=False) & ~date
        out["abstain"][m] = {"n": len(g), "wrong": int((~g.correct).sum()), "abstain": len(ab),
                             "source_name": int(src.sum()), "issue_date": int(date.sum()),
                             "other": int(len(ab) - src.sum() - date.sum())}
    if {"C1_direct_r", "C2_cot_r"} <= set(have):
        ev2 = set(d[(d.method == "C2_cot_r") & (d.verdict == "ABSTAIN")].event)
        a1 = d[(d.method == "C1_direct_r") & (d.verdict == "ABSTAIN")]
        out["abstain"]["C1_on_C2_abstain_events"] = int(a1.event.isin(ev2).sum())
    x = d.join(ITEMS[["near", "distractor_flip"]], on="item_id")
    x["shape"] = np.where(x.strike_type == "between", "two bounds", "one bound")
    out["slices"] = {}
    for col in ["domain", "near", "distractor_flip", "shape"]:
        p = x.pivot_table(index=col, columns="method", values="correct", aggfunc="mean")
        n = x.groupby(col).item_id.nunique()
        out["slices"][col] = [{"key": str(k).lower(), "n": int(n[k]), **{m: p.loc[k, m] for m in p.columns}} for k in p.index]
    return out

def c4_stages(d):
    """Strict C4 errors on test split by stage: spec wrong (on the true value), value wrong, or both."""
    s = d[(d.method == "C4_spec_code_r") & ~d.correct].copy()
    if s.empty:
        return {"errors": 0}
    v = s.value.astype(float)
    spec_ok = [isinstance(sp, dict) and evaluate_spec(sp, x) == g for sp, x, g in zip(s.spec, v, s.gold)]
    val_ok = [pd.notna(pv) and abs(float(pv) - x) < 1e-6 for pv, x in zip(s.pred_value, v)]
    stage = ["spec + value" if not a and not b else "spec" if not a else "value" if not b else "other"
             for a, b in zip(spec_ok, val_ok)]
    src = [value_source(i, pv) if not ok else "" for i, pv, ok in zip(s.item_id, s.pred_value, val_ok)]
    top = s.event.value_counts()
    return {"errors": len(s), "max_one_event": int(top.iloc[0]), "max_event": top.index[0], "events": int(s.event.nunique()),
            "by_stage": pd.Series(stage).value_counts().to_dict(),
            "by_domain": s.domain.value_counts().to_dict(),
            "wrong_value_from": pd.Series([x for x in src if x]).value_counts().to_dict()}

def c1_errors(d):
    s = d[(d.method == "C1_direct_r") & ~d.correct]
    return {"errors": len(s), "yes_on_no": int(((s.verdict == "YES") & (s.gold == "NO")).sum()),
            "no_on_yes": int(((s.verdict == "NO") & (s.gold == "YES")).sum()),
            "no_answer": int(s.verdict.isin(["ABSTAIN", "INVALID"]).sum()), "by_domain": s.domain.value_counts().to_dict()}

def event_frame(model):
    """Event records; coherence is recomputed with whole-number values for weather (NWS reports whole degrees)."""
    p = RUNS / slug(model) / "events"
    rows = [json.loads(l) for f in sorted(p.glob("*.jsonl")) for l in f.open()] if p.exists() else []
    for r in rows:
        cs = [ALL.loc[i].to_dict() for i in r["item_ids"]]
        r["coherent"] = coherent(cs, r["pred"], integer=r["domain"] == "weather")
    return pd.DataFrame(rows)

def size_bin(n):
    return "6 (weather)" if n <= 6 else "7 to 30" if n <= 30 else "31 to 70"

def event_rows(model, g):
    tok = (g.in_tok + g.out_tok).sum()
    c = cost(model, g.in_tok.sum(), g.out_tok.sum())
    return {"events": len(g), "contracts": int(g.n.sum()), "acc": g.n_correct.sum() / g.n.sum(),
            "all_correct": g.all_correct.mean(), "coherent": g.coherent.mean(),
            "invalid": g.n_invalid.sum() / g.n.sum(), "tok_per_contract": tok / g.n.sum(),
            "calls_per_event": g.calls.mean(), "latency_per_event": g.latency.mean(),
            "usd_per_1k_contracts": None if c is None else 1000 * c / g.n.sum(),
            "events_with_repair": int(sum(bool(r) for r in g.repairs)),
            "events_with_error": int((~g.all_correct.astype(bool)).sum()),
            "coherent_when_wrong": int((g.coherent.astype(bool) & ~g.all_correct.astype(bool)).sum()), **no_answer(g)}

def no_answer(g):
    """Events where no contract got a valid verdict, even after the retry, and the smallest such event."""
    z = g[g.n_invalid == g.n]
    return {"events_no_answer": int(len(z)), "no_answer_min_size": int(z.n.min()) if len(z) else None,
            "no_answer_series": z.series.value_counts().to_dict()}

ALL = pd.read_parquet(PROC / "items_all.parquet").set_index("item_id")

def PLANNED_EVENTS(model):
    from run_events import events as evs
    return sum(1 for e in evs("test", ["weather", "fin", "econ"]) if model != "allam-2-7b" or len(e["contracts"]) <= 30)

def stages(e):
    """E4 contract errors by stage: spec line wrong for the true value, value wrong, or both."""
    out = {}
    for m, g in e.groupby("method"):
        cnt = {"contracts": 0, "wrong": 0, "spec": 0, "value": 0, "spec + value": 0, "missing": 0}
        val_ok_events = 0
        for _, r in g.iterrows():
            true = float(ALL.loc[r["item_ids"][0], "value"])
            if m == "E4_spec_code":
                v = r.get("value")
                vok = v is not None and v == v and abs(float(v) - true) <= 1e-6 * max(1, abs(true))
                val_ok_events += vok
                if not vok:  # name the report number the wrong value matches (record, normal, ...)
                    good = v is not None and v == v
                    cnt.setdefault("wrong_value_events", []).append({
                        "event": r["event"], "domain": r["domain"], "value": float(v) if good else None, "true": true,
                        "from": value_source(r["item_ids"][0], v if good else None), "wrong": int(r["n"] - r["n_correct"])})
            for i, (iid, p, gd) in enumerate(zip(r["item_ids"], r["pred"], r["gold"])):
                cnt["contracts"] += 1
                if p == gd:
                    continue
                cnt["wrong"] += 1
                if m != "E4_spec_code":
                    continue
                sp = (r.get("specs") or {}).get(f"C{i + 1:02d}")
                if not sp:
                    cnt["missing"] += 1
                    continue
                sok = evaluate_spec(sp, true) == gd
                cnt["spec" if not sok and vok else "value" if sok else "spec + value"] += 1
        if m == "E4_spec_code":
            cnt["value_right_events"] = val_ok_events
            cnt["events"] = len(g)
        out[m] = cnt
    return out

def error_distance(e):
    """How far each wrong contract is from the settled value, in ladder steps, against all contracts."""
    out = {}
    def binned(xs):
        xs = pd.Series(xs, dtype=float)
        return {"n": len(xs), "le1": float((xs <= 1).mean()) if len(xs) else None,
                "1to5": float(((xs > 1) & (xs <= 5)).mean()) if len(xs) else None, "gt5": float((xs > 5).mean()) if len(xs) else None}
    allc = [abs(ALL.loc[i, "margin_steps"]) for r in e[e.method == e.method.iloc[0]].itertuples() for i in r.item_ids] if len(e) else []
    out["all_contracts"] = binned(allc)
    for m, g in e.groupby("method"):
        out[m] = binned([abs(ALL.loc[i, "margin_steps"]) for r in g.itertuples() for i, p, gd in zip(r.item_ids, r.pred, r.gold) if p != gd])
    return out

def events(model, split="test"):
    e = event_frame(model)
    if e.empty:
        return {}
    e = e[e.split == split]
    if e.empty:
        return {}
    # The main comparison is E1 against E4 on the events both finished. Another method (E2) joins the tables only
    # when it finished all of those events; a method still running is reported apart, against E1 on its own events.
    done = {m: set(g.event) for m, g in e.groupby("method")}
    core = [m for m in ("E1_direct", "E4_spec_code") if m in done] or list(done)
    shared = set.intersection(*[done[m] for m in core])
    keep = core + [m for m in done if m not in core and shared <= done[m]]
    partial = {}
    for m in done:
        if m in keep:
            continue
        g = e[(e.method == m) & e.event.isin(shared)]
        b = e[(e.method == "E1_direct") & e.event.isin(set(g.event))]
        c = e[(e.method == "E4_spec_code") & e.event.isin(set(g.event))]
        partial[m] = {"events": int(g.event.nunique()), "contracts": int(g.n.sum()),
                      "acc": float(g.n_correct.sum() / g.n.sum()) if len(g) else None,
                      "e1_acc_same_events": float(b.n_correct.sum() / b.n.sum()) if len(b) else None,
                      "e4_acc_same_events": float(c.n_correct.sum() / c.n.sum()) if len(c) else None,
                      "tok_per_contract": float((g.in_tok + g.out_tok).sum() / g.n.sum()) if len(g) else None,
                      "events_by_size": {k: int(v) for k, v in g.n.map(size_bin).value_counts().items()},
                      "pairs": other_pairs(g, b, c, m), **no_answer(g)}
    # E2 replies that left contracts without a verdict, and the three methods on the events where E2 answered fully
    x = e[(e.method == "E2_cot") & e.event.isin(shared)]
    e2check = None
    if len(x):
        bad = x[x.n_invalid > 0]
        full = set(x.event) - set(bad.event)
        def acc_on(mm):
            y = e[(e.method == mm) & e.event.isin(full)]
            return float(y.n_correct.sum() / y.n.sum()) if len(y) else None
        e2check = {"events": int(len(x)), "events_invalid": int(len(bad)),
                   # every call stopped at the output limit (event_methods.e2 asks for 400 + 14 per contract tokens)
                   "cut_every_call": int(sum(r.out_tok == r.calls * (400 + 14 * r.n) for r in bad.itertuples())),
                   "invalid_series": bad.series.value_counts().to_dict(), "full_events": len(full),
                   "acc": {mm: acc_on(mm) for mm in ("E1_direct", "E2_cot", "E4_spec_code")}}
    e = e[e.event.isin(shared) & e.method.isin(keep)]
    out = {"shared_events": len(shared), "e2_check": e2check, "planned_events": PLANNED_EVENTS(model), "methods": {}, "by_size": {},
           "by_domain": {}, "pairs": [], "partial_methods": partial, "stages": stages(e), "error_distance": error_distance(e)}
    for m, g in e.groupby("method"):
        out["methods"][m] = event_rows(model, g)
        out["by_size"][m] = {b: event_rows(model, gg) for b, gg in g.groupby(g.n.map(size_bin))}
        out["by_domain"][m] = {b: event_rows(model, gg) for b, gg in g.groupby("domain")}
    if {"E1_direct", "E4_spec_code"} <= set(e.method):
        a = e[e.method == "E4_spec_code"].set_index("event")
        b = e[e.method == "E1_direct"].set_index("event")
        common = a.index.intersection(b.index)
        out["pairs"].append(event_pair(a, b, common))
        # the same comparison within each ladder-size group (paired bootstrap over the events of that group)
        out["pairs_by_size"] = {sz: event_pair(a, b, [c for c in common if size_bin(a.loc[c, "n"]) == sz])
                                for sz in sorted({size_bin(a.loc[c, "n"]) for c in common})}
    for m in keep:
        if m not in core:  # E2 finished every shared event: compare it with E1 and E4 there
            out["pairs"] += other_pairs(e[e.method == m], e[e.method == "E1_direct"], e[e.method == "E4_spec_code"], m)
    return out

def other_pairs(g, b, c, m):
    """Method m (for example E2) minus E1 and E4 minus m, paired on the events that both finished."""
    g, b, c = g.set_index("event"), b.set_index("event"), c.set_index("event")
    out = []
    for x, y, xn, yn in ((g, b, m, "E1_direct"), (c, g, "E4_spec_code", m)):
        p = event_pair(x, y, x.index.intersection(y.index), xn, yn)
        if p:
            out.append(p)
    return out

def event_pair(a, b, common, an="E4_spec_code", bn="E1_direct"):
    """a minus b (default E4 minus E1) in contract accuracy on the given events, with a 95% paired bootstrap
    interval over events. None if there are no common events."""
    common = list(common)
    if not common:
        return None
    da, db, n = a.loc[common, "n_correct"].values, b.loc[common, "n_correct"].values, a.loc[common, "n"].values
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(common), size=(2000, len(common)))
    boots = (da[idx] - db[idx]).sum(1) / n[idx].sum(1)
    better_a, better_b = int((da > db).sum()), int((da < db).sum())
    return {"a": an, "b": bn, "events": len(common), "contracts": int(n.sum()),
            "diff": (da - db).sum() / n.sum(), "lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5),
            "a_better": better_a, "b_better": better_b,
            "events_e4_better": better_a, "events_e1_better": better_b}  # old names, meaning a and b

def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(float(x)) else round(float(x), 4)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x

def data_block():
    from run_events import events as evs
    t = ITEMS[ITEMS.split == "test"]
    sub = t[t.index.isin(SUBSET)]
    ev = evs("test", ["weather", "fin", "econ"])
    sizes = pd.Series([len(e["contracts"]) for e in ev])
    return {"test_items": len(t), "test_events": int(t.event.nunique()), "test_no_share": float((t.result == "no").mean()),
            "subset_items": len(sub), "subset_events": int(sub.event.nunique()),
            "subset_by_domain": sub.domain.value_counts().to_dict(), "subset_no_share": float((sub.result == "no").mean()),
            "event_set": {"events": len(ev), "contracts": int(sizes.sum()), "min": int(sizes.min()), "max": int(sizes.max()),
                          "by_size": pd.Series([size_bin(n) for n in sizes]).value_counts().to_dict(),
                          "contracts_by_size": sizes.groupby(sizes.map(size_bin)).sum().to_dict(),
                          "le30_events": int((sizes <= 30).sum()), "le30_contracts": int(sizes[sizes <= 30].sum())}}

def thinking(model):
    """Hidden thinking tokens from thinking_probe.py (a repeat run with a fresh cache). Per item for C methods,
    per event and per contract for E methods; accuracy of the repeat run, to compare with the main run."""
    d = RUNS / slug(model) / "thinking_probe"
    if not d.exists():
        return None
    res = {}
    for p in sorted(d.glob("*.jsonl")):
        if p.name == "cache.jsonl":
            continue
        r = [json.loads(l) for l in p.open()]
        r = [x for x in r if x.get("think_tok") is not None]
        if not r:
            continue
        ev = "n" in r[0] and "n_correct" in r[0]
        units = sum(x["n"] for x in r) if ev else len(r)
        res[p.stem] = {"records": len(r), "units": units, "calls_per_record": sum(x["calls"] for x in r) / len(r),
                       "think_per_record": sum(x["think_tok"] for x in r) / len(r),
                       "think_per_unit": sum(x["think_tok"] for x in r) / units,
                       "visible_per_unit": sum(x["in_tok"] + x["out_tok"] for x in r) / units,
                       "acc": (sum(x["n_correct"] for x in r) if ev else sum(bool(x["correct"]) for x in r)) / units,
                       "latency_per_record": sum(x["latency"] for x in r) / len(r)}
    return res or None

def get_shared(r):
    return (r.get("events") or {}).get("shared_events")

def main():
    res = {"_data": data_block()}
    for model, name in MODELS:
        df = item_frame(model)
        r = {"name": name}
        if not df.empty:
            r["dev_validation"] = dev_validation(model, df)
            r["test"] = test_items(model, df)
            used = USED[(model, False)]
            if model == "allam-2-7b":
                r["test_subset"] = test_items(model, df, subset_only=True)
                # The fixed subset is ALLaM's test set, as for the other Groq models. Its run on the rest of the test
                # split is reported on the side, and only when every method finished every item (a partly finished
                # run is not a random sample).
                full = r["test"]
                if full["shared_items"] == full["planned_items"]:
                    r["test_full"] = full
                else:
                    r["test_extension_partial"] = {k: full[k] for k in ("shared_items", "planned_items")}
                r["test"], used = r["test_subset"], USED[(model, True)]
            r["c4_stages_dev"] = c4_stages(df[df.split == "dev"])
            t = df[(df.split == "test") & df.item_id.isin(used)]
            r["c4_stages"] = c4_stages(t)
            r["c1_errors"] = c1_errors(t)
        r["events"] = events(model)
        old = RUNS / slug(model) / "events_limit2048" / "E1_direct.jsonl"
        if old.exists():  # Gemma's first event run, before its output limit was raised (kept for the failure analysis)
            o = [json.loads(l) for l in old.open()]
            r["output_limit_cut"] = {"limit": 2048, "new_limit": 8192, "events": len(o), "contracts": sum(x["n"] for x in o),
                                     "events_cut": sum(x["n_invalid"] > 0 for x in o),
                                     "contracts_invalid": sum(x["n_invalid"] for x in o),
                                     "smallest_event_cut": min((x["n"] for x in o if x["n_invalid"]), default=0),
                                     "acc": sum(x["n_correct"] for x in o) / sum(x["n"] for x in o)}
        old = RUNS / slug(model) / "events_parser_v1" / "E4_spec_code.jsonl"
        if old.exists():  # E4 before the Nov 29 spec-line parser fix ("between 81° and 82°"), re-scored from the cache
            o = [json.loads(l) for l in old.open()]
            now = {x["event"]: x for x in map(json.loads, (RUNS / slug(model) / "events" / "E4_spec_code.jsonl").open())}
            hit = [x for x in o if x["n_invalid"]]
            w = [x for x in o if x["domain"] == "weather"]
            r["parser_fix"] = {"events": len(o), "contracts": sum(x["n"] for x in o),
                               "events_hit": len(hit), "contracts_invalid": sum(x["n_invalid"] for x in o),
                               "retries_failed": sum(any("still missing" in p for p in x["repairs"]) for x in hit),
                               "weather_events": len(w), "weather_acc_before": sum(x["n_correct"] for x in w) / sum(x["n"] for x in w),
                               "weather_acc_after": sum(now[x["event"]]["n_correct"] for x in w) / sum(x["n"] for x in w),
                               "acc_before": sum(x["n_correct"] for x in o) / sum(x["n"] for x in o),
                               "acc_after": sum(now[x["event"]]["n_correct"] for x in o) / sum(x["n"] for x in o)}
        lp = ROOT / "results" / "final" / "lenient_e4.json"
        if lp.exists():  # src/lenient_e4.py: E4 with a lenient spec-line parser (fairness check from the cache)
            L = json.loads(lp.read_text()).get(model)
            e4n = get_shared(r)
            if L and e4n is not None:
                # stale if E4 or E1 finished more events after the check ran; rerun src/lenient_e4.py
                r["lenient_e4"] = {**L, "stale": L["events"] != e4n}
        fp = ROOT / "results" / "final" / "fixes.json"
        if fp.exists():  # src/cache_fixes.py: value check, hybrid and router, tested on the saved outputs (no API calls)
            F = json.loads(fp.read_text()).get(model)
            if F:
                # stale if the report's test items or events changed after the check ran; rerun src/cache_fixes.py
                vc = F.get("value_check") or {}
                c4n = ((r.get("test") or {}).get("methods") or {}).get("C4_spec_code_r", {}).get("n")
                e4n = get_shared(r)
                stale = (c4n is not None and (vc.get("C4") or {}).get("items") != c4n) or \
                        (e4n is not None and vc.get("E4") is not None and vc["E4"].get("events") != e4n)
                r["fixes"] = {**{k: v for k, v in F.items() if k != "name"}, "stale": bool(stale)}
                if stale:
                    print(f"WARNING {name}: results/final/fixes.json is stale; rerun src/cache_fixes.py")
        r["thinking"] = thinking(model)
        res[name] = r
    out = ROOT / "results" / "final"
    out.mkdir(parents=True, exist_ok=True)
    (out / "numbers.json").write_text(json.dumps(clean(res), indent=1, allow_nan=False))
    lines = ["# Final results (generated by src/final_report.py; strict scoring)\n"]
    for name, r in res.items():
        if name.startswith("_"):
            lines.append(f"\n## data\n```\n{json.dumps(clean(r), indent=1)}\n```\n"); continue
        lines.append(f"\n## {name}\n")
        for k in ("dev_validation", "test", "test_subset", "c4_stages", "c1_errors", "fixes"):
            if k in r:
                lines.append(f"### {k}\n```\n{json.dumps(clean(r[k]), indent=1)[:6000]}\n```\n")
        if r.get("events"):
            ev = r["events"]
            lines.append(f"### events (test)\n```\n{json.dumps(clean(ev), indent=1)[:6000]}\n```\n")
    (out / "tables.md").write_text("\n".join(lines))
    print("wrote", out / "numbers.json")

if __name__ == "__main__":
    main()
