"""Demo app: streamlit run src/app.py
Tab 1 settles one contract with C1 (direct), C2 (chain of thought) and C4 (spec + code).
Tab 2 settles every contract of one event with E1 (direct) and E4 (spec + code).
Tab 3 shows the main result tables (results/final/numbers.json).
"Saved run" replays the outputs in runs/ (no API calls). "Live" calls the model; calls that were made before
come from the cache in runs/cache.jsonl, so they cost nothing. Without an API key, Live replays the cache only.
C4 and E4 show the value check (methods.value_check) and a what-if value that Python applies to the model's spec."""
import json
import pandas as pd
import streamlit as st
from config import PROC, RUNS, ROOT, slug
from evidence import bundle
from methods import METHODS, gold_spec, evaluate_spec, spec_problem, value_check
from event_methods import EVENT_METHODS, cid, coherent
from llm import LLM, CacheMiss, has_key, PROVIDERS, provider

st.set_page_config(page_title="Kalshi rule resolution", layout="wide")
st.title("When does executing contract rules help?")
st.caption("Settling real Kalshi markets from their rules and the official evidence. Gold label: Kalshi's own outcome.")

MODELS = {"Qwen 3.8 27B": "qwen/qwen3.8-27b", "gpt-oss 20B": "openai/gpt-oss-20b", "Gemma 4 31B": "gemma-4-31b-it",
          "ALLaM 2 7B": "allam-2-7b"}
ITEM_METHODS = {"C1 direct": "C1_direct_r", "C2 chain of thought": "C2_cot_r", "C4 spec + code": "C4_spec_code_r"}

@st.cache_data
def items():
    return pd.read_parquet(PROC / "items_study_feat.parquet")

@st.cache_data
def saved(model, folder, method):
    p = RUNS / slug(model) / folder / f"{method}.jsonl"
    rows = [json.loads(l) for l in p.open()] if p.exists() else []
    key = "event" if folder == "events" else "item_id"
    return {r[key]: r for r in rows if r.get("split") == "test" or folder == "events"}

@st.cache_data
def event_list():
    from run_events import events
    return {e["event"]: e for e in events("test", ["weather", "fin", "econ"])}

def mark(v, gold):
    return f"{v} ✅" if v == gold else f"{v} ❌"

def apply(spec, value):
    v = evaluate_spec(spec, value) if isinstance(spec, dict) and not spec_problem(spec) else "INVALID"
    return v if v in ("YES", "NO") else "INVALID"

def show_check(ev, value, measure):
    """The value check in code, for NWS reports: on the row the contract names (MAXIMUM or MINIMUM) the observed value
    comes first. The verdicts shown above use the model's value; the caller shows what the checked value would give."""
    row = measure.upper()
    c = value_check(ev, value, row)
    if c["status"] == "ok":
        st.success(f"Value check: {value:g} is the first number on the {row} row: `{c['line']}`")
    elif c["status"] == "replace":
        st.warning(f"Value check: {value:g} is on the {row} row but not first (a time, record, normal, departure or "
                   f"last year's value). The check would use **{c['suggested']:g}**: `{c['line']}`")
    elif c["status"] == "other_row":
        st.warning(f"Value check: {value:g} is not on the {row} row; it comes from another row, so the check flags it "
                   f"for a person: `{c['line']}`")
    elif c["status"] == "not_found":
        st.warning(f"Value check: {value:g} is not in the report; the check flags it for a person.")
    return c

def client(model):
    """A live client, or a cache-only one when no API key is set (a miss raises CacheMiss, with no API call)."""
    return LLM(model) if has_key(model) else LLM(model, cache_only=True)

def run_safely(label, fn):
    try:
        return fn()
    except CacheMiss:
        st.warning(f"**{label}:** this call is not in the cache. Set {PROVIDERS[provider(model)][1]} in .env for a "
                   f"live call, or choose Saved run.")
    except Exception as e:  # show the API error instead of failing the page
        st.error(f"**{label}:** {type(e).__name__}: {str(e)[:300]}")
    return None

with st.sidebar:
    model_name = st.selectbox("Model", list(MODELS))
    model = MODELS[model_name]
    mode = st.radio("Outputs", ["Saved run", "Live (uses the cache)"])
    st.caption("Saved run replays the test-split outputs that the report uses.")
    if mode != "Saved run" and not has_key(model):
        st.info(f"No {PROVIDERS[provider(model)][1]} found: Live replays calls from the cache only (no API calls).")
    if mode != "Saved run" and model.startswith("gemma"):
        st.caption("Gemma's single-contract C1 and C4 runs used a 2,048-token limit and Live uses 8,192, so Live does "
                   "not find them in the cache (C2 replays); use Saved run for Gemma's single contracts.")

tab1, tab2, tab3 = st.tabs(["One contract", "Whole event", "Results"])

def one_contract():
    df = items()
    df = df[df.split == "test"]
    have = set.union(*[set(saved(model, "report", m)) for m in ITEM_METHODS.values()]) if mode == "Saved run" else set(df.item_id)
    df = df[df.item_id.isin(have)]
    c = st.columns(3)
    domain = c[0].selectbox("Domain", sorted(df.domain.unique()) or ["weather"])
    sub = df[df.domain == domain]
    if c[1].checkbox("Only items where the methods disagree", value=False) and mode == "Saved run":
        runs = {m: saved(model, "report", m) for m in ITEM_METHODS.values()}
        sub = sub[[len({runs[m][i]["verdict"] for m in runs if i in runs[m]}) > 1 for i in sub.item_id]]
    if c[2].checkbox("Only items with a distractor that flips the answer", value=False):
        sub = sub[sub.distractor_flip]
    if sub.empty:
        st.info("No item matches these filters for this model yet.")
        return
    item_id = st.selectbox("Market", sub.item_id.tolist())
    it = sub[sub.item_id == item_id].iloc[0].to_dict()
    ev = bundle(it, "report") or bundle(it, "clean")
    gold = it["result"].upper()

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Contract")
        st.markdown(f"**{it['title']}**  \nYES if: {it['yes_sub_title']}")
        st.caption(it["rules_primary"])
        st.subheader("Evidence")
        st.code(ev, language=None)
    with right:
        st.subheader("Gold")
        st.json({"settled value": it["value"], "outcome": gold, "gold spec": gold_spec(it)})
        # a Live run stays on screen when the page reruns (for example after a what-if edit) until the item changes
        if mode != "Saved run" and st.button("Run the 3 methods"):
            st.session_state["ran"] = ("item", model, item_id)
        go = mode == "Saved run" or st.session_state.get("ran") == ("item", model, item_id)
        if go:
            llm = None if mode == "Saved run" else client(model)
            for label, m in ITEM_METHODS.items():
                if llm is None:
                    r = saved(model, "report", m).get(item_id)
                else:
                    r = run_safely(label, lambda: METHODS[m](llm, it, ev))
                    if r is None:
                        continue
                if r is None:
                    st.markdown(f"**{label}:** not run for this item")
                    continue
                st.markdown(f"### {label}: {mark(r['verdict'], gold)}")
                if m == "C4_spec_code_r":
                    # saved records keep the gold value in "value" and the model's value in "pred_value"
                    mv = r["pred_value"] if "pred_value" in r else r.get("value")
                    st.json({"spec written by the model": r.get("spec"), "value extracted by the model": mv,
                             "source line": r.get("quote")})
                    st.caption("Python applies the spec to the value. The model never compares numbers.")
                    spec = r.get("spec")
                    if it["domain"] == "weather" and mv is not None and ev:
                        c = show_check(ev, mv, it["measure"])
                        if c["status"] == "replace" and isinstance(spec, dict) and not spec_problem(spec):
                            st.markdown(f"With the checked value {c['suggested']:g}, Python says "
                                        f"{mark(apply(spec, c['suggested']), gold)}")
                    if isinstance(spec, dict) and not spec_problem(spec):
                        w = st.number_input("What if the value were…", value=float(mv if mv is not None else it["value"]),
                                            step=1.0, key=f"whatif-{model}-{item_id}")
                        st.markdown(f"With {w:g}, Python applies the model's spec and says **{apply(spec, w)}** "
                                    f"(the true value {it['value']:g} gives {apply(spec, it['value'])}).")
                else:
                    st.text(str(r.get("raw", ""))[:1500])
                if r.get("repairs"):
                    st.caption("Robust I/O layer: " + ", ".join(r["repairs"]))
                st.caption(f"{r['calls']} call(s), {r['in_tok'] + r['out_tok']} tokens")

def whole_event():
    evs = event_list()
    done = set(saved(model, "events", "E1_direct")) & set(saved(model, "events", "E4_spec_code"))
    names = [e for e in evs if e in done] if mode == "Saved run" else list(evs)
    if not names:
        st.info("No saved event runs for this model yet.")
        return
    sizes = {e: len(evs[e]["contracts"]) for e in names}
    big_first = sorted(names, key=lambda e: -sizes[e])
    event = st.selectbox("Event (number of contracts)", big_first, format_func=lambda e: f"{e} ({sizes[e]})")
    e = evs[event]
    cs = e["contracts"]
    st.markdown(f"**{cs[0]['title']}** and {len(cs) - 1} sibling contracts. Settled value: **{cs[0]['value']}**")
    with st.expander("Evidence"):
        st.code(e["evidence"], language=None)
    if mode != "Saved run" and st.button("Run E1 and E4 on the whole event"):
        st.session_state["ran"] = ("event", model, event)
    go = mode == "Saved run" or st.session_state.get("ran") == ("event", model, event)
    if go:
        llm = None if mode == "Saved run" else client(model)
        res = {}
        for m in ("E1_direct", "E4_spec_code"):
            if llm is None:
                r = saved(model, "events", m)[event]
                res[m] = {"pred": r["pred"], **r}
            else:
                r = run_safely(m, lambda: EVENT_METHODS[m](llm, cs, e["evidence"]))
                if r is None:
                    return
                res[m] = {"pred": [r["verdicts"].get(cid(i), "INVALID") for i in range(len(cs))], **r}
        gold = [c["result"].upper() for c in cs]
        cols = {"E1 direct": res["E1_direct"]["pred"], "E4 spec + code": res["E4_spec_code"]["pred"]}
        # one spec per call, one value per event: each contract's single-contract C4 spec (saved test outputs)
        # applied to E4's one value. Shown when every contract of the event has a saved C4 spec.
        c4 = saved(model, "report", "C4_spec_code_r")
        if all(c["item_id"] in c4 for c in cs):
            cols["One spec per call"] = [apply(c4[c["item_id"]].get("spec"), res["E4_spec_code"].get("value")) for c in cs]
        tab = pd.DataFrame({"contract": [cid(i) for i in range(len(cs))], "YES if": [c["yes_sub_title"] for c in cs],
                            "gold": gold, **cols})
        for col, (label, p) in zip(st.columns(len(cols)), cols.items()):
            n_ok = sum(x == y for x, y in zip(p, gold))
            ok = coherent(cs, p, integer=e["domain"] == "weather")
            col.metric(label, f"{n_ok} of {len(cs)} correct",
                       "one value explains all verdicts" if ok else "no single value explains these verdicts",
                       delta_color="normal" if ok else "inverse")
            m = {"E1 direct": "E1_direct", "E4 spec + code": "E4_spec_code"}.get(label)
            col.caption(f"{res[m]['calls']} call(s), {res[m]['in_tok'] + res[m]['out_tok']} tokens" if m else
                        f"{len(cs)} spec calls (one per contract) + E4's value call")
        v4 = res["E4_spec_code"].get("value")
        st.markdown(f"E4 extracted value: **{v4}** (quantity: {res['E4_spec_code'].get('quantity', '')})")
        if e["domain"] == "weather" and v4 is not None:
            c = show_check(e["evidence"], v4, cs[0]["measure"])
            if c["status"] == "replace":
                specs = res["E4_spec_code"].get("specs") or {}
                n_ok = sum(apply(specs.get(cid(i)), c["suggested"]) == g for i, g in enumerate(gold))
                st.markdown(f"With the checked value {c['suggested']:g}, E4's specs get **{n_ok} of {len(cs)}** right.")
        wrong = tab[(tab[list(cols)].ne(tab.gold, axis=0)).any(axis=1)]
        st.markdown(f"Contracts where a method is wrong: {len(wrong)}")
        st.dataframe(tab.style.apply(lambda r: ["background-color: #f6d5d5" if (c in cols and r[c] != r["gold"]) else "" for c in r.index], axis=1),
                     hide_index=True, width="stretch", height=min(38 * len(cs) + 40, 600))

def results():
    p = ROOT / "results" / "final" / "numbers.json"
    if not p.exists():
        st.info("Run python3 src/final_report.py first.")
        return
    N = json.loads(p.read_text())
    rows = []
    for name, r in ((k, v) for k, v in N.items() if not k.startswith("_")):
        for m, x in (r.get("test", {}).get("methods") or {}).items():
            rows.append({"model": name, "method": m, "items": x["n"], "accuracy": x["acc"], "balanced accuracy": x["bal_acc"],
                         "tokens per item": round(x["tok_in"] + x["tok_out"]), "calls per item": x["calls"]})
    st.subheader("Held-out test, one contract at a time (strict scoring)")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    rows = []
    for name, r in ((k, v) for k, v in N.items() if not k.startswith("_")):
        for m, x in (r.get("events", {}).get("methods") or {}).items():
            rows.append({"model": name, "method": m, "events": x["events"], "contracts": x["contracts"], "contract accuracy": x["acc"],
                         "events all correct": x["all_correct"], "coherent": x["coherent"], "tokens per contract": round(x["tok_per_contract"])})
    st.subheader("Held-out test, whole events")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    rows, hyb = [], []
    for name, r in ((k, v) for k, v in N.items() if not k.startswith("_")):
        f = r.get("fixes") or {}
        for unit, x in ((f.get("value_check") or {}).items()):
            if x:
                rows.append({"model": name, "method": unit, "weather values": x["extracted"], "wrong": x["wrong_value"],
                             "flagged": x["flagged"], "replaced (right)": f"{x['replace']} ({x['replaced_right']})",
                             "to a person": x["other_row"] + x["not_found"], "false alarms": x["false_alarms"],
                             "accuracy before": x["acc_before"], "accuracy after": x["acc_after"]})
        for lab, b in ((f.get("hybrid") or {}).get("by_domain") or {}).items():
            hyb.append({"model": name, "events": f"{lab} ({b['events']})", "contracts": b["contracts"],
                        **{f"{k} accuracy": b[k]["acc"] for k in ("E1", "E4", "hybrid")},
                        **{f"{k} events all right": b[k]["all_right"] for k in ("E1", "E4", "hybrid")}})
    if rows:
        st.subheader("Value check in code (NWS reports), tested on the saved outputs")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if hyb:
        st.subheader("One spec per call, one value per event (fully covered test events)")
        st.dataframe(pd.DataFrame(hyb), hide_index=True, width="stretch")

with tab1:
    one_contract()
with tab2:
    whole_event()
with tab3:
    results()
