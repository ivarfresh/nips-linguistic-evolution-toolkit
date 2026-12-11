"""Replay recorded Claude Sonnet 4.5 calls through OpenRouter pinned to Amazon Bedrock.

Question: does Sonnet 4.5 served by Amazon Bedrock (via OpenRouter, the only route left
after Anthropic retired the model on its own API on 2026-11-30) behave like the Sonnet 4.5
our runs recorded from the Anthropic API?

Each sampled call is resent with its exact recorded ``messages_sent`` and the paper's
settings (thinking on, 8,192-token budget, 64,000-token cap, default temperature) through the
production call path (``create_llm_client`` + ``call_llm`` with a pinned request plan), so the
host lock and model check are exercised too. Each prompt is replayed twice: the gap between
the two Bedrock answers is the sampling-noise floor for the recorded-vs-Bedrock gap.

Usage:
  python scripts/retired_model_route_replay.py --plan              # sample prompts, preflight, no calls
  python scripts/retired_model_route_replay.py --run --workers 8   # make the calls (resumable)
  python scripts/retired_model_route_replay.py --summarize         # numbers + myth classifier check
"""
import argparse
import glob
import json
import os
import random
import re
import statistics as st
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DROOT = Path(os.environ.get("RUN_DATA_ROOT", str(ROOT)))
from dotenv import load_dotenv  # noqa: E402
load_dotenv(DROOT / ".env", override=True)

from src.llm_settings import resolve_request_plan  # noqa: E402
from src.utils import DIRECT_MODEL_ALIASES, call_llm, create_llm_client  # noqa: E402

PROFILES = {
    # Every recorded Sonnet 4.5 call in data/json/noise_experiments used these parameters.
    "sonnet45": {
        "model": "anthropic/claude-sonnet-4.5",
        "settings": {"provider": "openrouter", "upstream": "amazon-bedrock",
                     "reasoning": {"reasoning": {"max_tokens": 8192}}, "temperature": "default",
                     # Anthropic's API default; OpenRouter sends 1 if omitted. The 2026-12-11
                     # replay ran before this was set, so it used top_p=1.
                     "top_p": 0.99, "max_output_tokens": 64000},
        "recorded": ("anthropic", {"max_tokens": 64000, "thinking": {"budget_tokens": 8192, "type": "enabled"}}),
        "price": (3.0, 15.0),  # $/M; output includes thinking
        "out": "sonnet45_route_replay_20261211",
    },
    # GPT-5 Nano: retired on the OpenAI API 2026-12-11; OpenRouter's only host is Azure.
    "gpt5nano": {
        "model": "openai/gpt-5-nano",
        "settings": {"provider": "openrouter", "upstream": "azure",
                     "reasoning": {"reasoning": {"effort": "high"}}, "temperature": "default",
                     "max_output_tokens": 128000},
        "recorded": ("openai", {"max_completion_tokens": 128000, "reasoning_effort": "high"}),
        "price": (0.05, 0.40),
        "out": "gpt5nano_route_replay_20261211",
    },
}
MODEL = SETTINGS = RECORDED_PROVIDER = RECORDED_PARAMETERS = None
PRICE_IN = PRICE_OUT = None


def use(profile):
    global MODEL, SETTINGS, RECORDED_PROVIDER, RECORDED_PARAMETERS, PRICE_IN, PRICE_OUT
    p = PROFILES[profile]
    MODEL, SETTINGS = p["model"], p["settings"]
    RECORDED_PROVIDER, RECORDED_PARAMETERS = p["recorded"]
    PRICE_IN, PRICE_OUT = p["price"]
    return p


DATA = DROOT / "data/json/noise_experiments"
SETS = ["negative_only_crossmodel_reasoning_rerun_20260909", "table1_n10_extension_20261001",
        "mixed_model_populations_20260918", "mixed_model_dyads_20260917"]
SEED = 20261211
REPEATS = 2
_lock = threading.Lock()


def finals(set_name):
    for f in glob.glob(str(DATA / set_name / "**/*.json"), recursive=True):
        if any(s in f for s in (".results.", "checkpoint", "receipt", "quarantine")):
            continue
        yield f


def sample(n_founding, n_later, n_game):
    rng = random.Random(SEED)
    pools = {"founding_myth": [], "later_myth": [], "game": []}
    for s in SETS:
        for f in sorted(finals(s)):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            order = "_".join(d.get("task_order", []))
            for aid, a in d.get("agents", {}).items():
                for k, h in enumerate(a.get("interaction_history", [])):
                    u = h["response"].get("usage") or {}
                    rs = u.get("request_settings") or {}
                    if rs.get("model") != MODEL or u.get("outcome") != "complete":
                        continue
                    if rs.get("provider") != RECORDED_PROVIDER or rs.get("parameters") != RECORDED_PARAMETERS:
                        continue
                    md = h.get("metadata") or {}
                    rec = {"file": str(Path(f).relative_to(DROOT)), "agent": aid, "index": k, "set": s,
                           "order": order, "task": md.get("task"), "round": md.get("round"), "role": md.get("role")}
                    if md.get("task") == "myth" and md.get("round") == 1 and order == "myth_game":
                        pools["founding_myth"].append(rec)
                    elif md.get("task") == "myth" and (md.get("round") or 0) >= 3:
                        pools["later_myth"].append(rec)
                    elif md.get("task") == "game":
                        pools["game"].append(rec)
    out = []
    for kind, n in (("founding_myth", n_founding), ("later_myth", n_later), ("game", n_game)):
        pool = pools[kind]
        rng.shuffle(pool)
        seen, picked = set(), []
        for r in pool:
            if (r["file"], r["agent"]) in seen:
                continue
            seen.add((r["file"], r["agent"]))
            picked.append({**r, "kind": kind, "id": f"{kind}-{len(picked):03d}"})
            if len(picked) >= n:
                break
        out += picked
    return out


def load_call(rec):
    d = json.load(open(DROOT / rec["file"]))
    h = d["agents"][rec["agent"]]["interaction_history"][rec["index"]]
    u = h["response"]["usage"]
    return h["messages_sent"], {
        "text": h["response"].get("content"), "response_model": u.get("response_model"),
        "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
        "reasoning_tokens": u.get("reasoning_tokens"), "outcome": u.get("outcome")}


def cost(r):
    if not r or r.get("error"):
        return 0.0
    return ((r.get("input_tokens") or 0) * PRICE_IN + (r.get("output_tokens") or 0) * PRICE_OUT) / 1e6


def replay(client, messages):
    try:
        res = call_llm(client, MODEL, None, messages, max_retries=4)
    except Exception as e:  # keep the failure, with its usage record when there is one
        usage = getattr(e, "usage", None) or {}
        return {"error": f"{type(e).__name__}: {str(e)[:300]}", "outcome": usage.get("outcome"),
                "response_provider": usage.get("response_provider"), "response_model": usage.get("response_model")}
    u = res["usage"]
    return {"text": res["content"], "response_model": u.get("response_model"),
            "response_provider": u.get("response_provider"), "input_tokens": u.get("input_tokens"),
            "output_tokens": u.get("output_tokens"), "reasoning_tokens": u.get("reasoning_tokens"),
            "outcome": u.get("outcome"), "finish_reason": u.get("finish_reason")}


def decision(text):
    # last decision in the answer; the game accepts single- or double-quoted keys
    m = re.findall(r"""["'](send|return)["']\s*:\s*([0-9]+(?:\.[0-9]+)?)""", text or "")
    return float(m[-1][1]) if m else None


def words(text):
    return len((text or "").split())


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    return f"{st.mean(xs):.2f} (±{st.stdev(xs) if len(xs) > 1 else 0:.2f}), n={len(xs)}"


def summarize(out, prompts):
    rows, attempts = {}, []
    for line in open(out / "responses.jsonl"):
        r = json.loads(line)
        attempts.append(r["result"])
        rows.setdefault(r["id"], {})[r["rep"]] = r["result"]  # last attempt per call is the final answer
    S = {"calls": sum(len(v) for v in rows.values())}
    # Every attempt, including failures later retried: a wrong host must not vanish behind a retry.
    S["all_attempts"] = {
        "n": len(attempts),
        "outcomes": {str(o): sum(1 for x in attempts if x.get("outcome") == o) for o in {x.get("outcome") for x in attempts}},
        "hosts_seen": sorted({str(x.get("response_provider")) for x in attempts}),
        "http_402_budget": sum(1 for x in attempts if "402" in (x.get("error") or "")),
        "provider_or_model_mismatch": sum(1 for x in attempts if x.get("outcome") in ("provider_mismatch", "model_mismatch")),
    }
    allres = [x for v in rows.values() for x in v.values()]
    S["errors"] = sum(1 for x in allres if x.get("error"))
    S["outcomes"] = {o: sum(1 for x in allres if x.get("outcome") == o) for o in {x.get("outcome") for x in allres}}
    S["hosts"] = sorted({str(x.get("response_provider")) for x in allres})
    S["models"] = sorted({str(x.get("response_model")) for x in allres})
    S["spent_usd"] = round(sum(cost(x) for x in allres), 2)

    game = [p for p in prompts if p["kind"] == "game"]
    rec_vs_new, new_vs_new, same_rec, same_new, rec_vals, new_vals = [], [], 0, 0, [], []
    for p in game:
        _, orig = load_call(p)
        a, b = (rows.get(p["id"], {}).get(i, {}) for i in range(REPEATS))
        r0, a0, b0 = decision(orig["text"]), decision(a.get("text")), decision(b.get("text"))
        if r0 is not None and a0 is not None:
            rec_vs_new.append(abs(r0 - a0)); same_rec += r0 == a0; rec_vals.append(r0); new_vals.append(a0)
        if a0 is not None and b0 is not None:
            new_vs_new.append(abs(a0 - b0)); same_new += a0 == b0
    S["game"] = {
        "recorded_decision (sends and returns pooled)": mean_sd(rec_vals), "new_route_decision (sends and returns pooled)": mean_sd(new_vals),
        "abs_gap_recorded_vs_new": mean_sd(rec_vs_new), "abs_gap_new_vs_new": mean_sd(new_vs_new),
        "identical_recorded_vs_new": f"{same_rec}/{len(rec_vs_new)}",
        "identical_new_vs_new": f"{same_new}/{len(new_vs_new)}",
    }
    myths = [p for p in prompts if p["kind"] != "game"]
    rec_t, new_t, new2_t, groups = [], [], [], []
    for p in myths:
        _, orig = load_call(p)
        a, b = (rows.get(p["id"], {}).get(i, {}) for i in range(REPEATS))
        if orig["text"] and a.get("text") and b.get("text"):
            rec_t.append(orig["text"]); new_t.append(a["text"]); new2_t.append(b["text"]); groups.append(p["id"])
    S["myth_words"] = {"recorded": mean_sd([words(t) for t in rec_t]), "new_route": mean_sd([words(t) for t in new_t]),
                       "new_route_second": mean_sd([words(t) for t in new2_t])}
    try:
        from scripts.gemini_route_report import classifier
        S["myth_classifier_accuracy"] = {
            "recorded_vs_new (embedding acc, word acc, paired cosine)": classifier(rec_t, new_t, groups),
            "new_vs_new (embedding acc, word acc, paired cosine)": classifier(new_t, new2_t, groups),
            "note": "5-fold, grouped by prompt; 0.50 = cannot tell the two apart",
        }
    except Exception as e:
        S["myth_classifier_accuracy"] = f"skipped: {type(e).__name__}: {e}"
    json.dump(S, open(out / "summary.json", "w"), indent=1, default=str)
    print(json.dumps(S, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="sonnet45")
    ap.add_argument("--out", default=None)
    ap.add_argument("--founding", type=int, default=40)
    ap.add_argument("--later", type=int, default=30)
    ap.add_argument("--game", type=int, default=30)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--kinds", default="", help="comma-separated subset, in run order, e.g. game,later_myth")
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts (smoke)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    profile = use(a.profile)
    out = Path(a.out or DROOT / "data/analysis" / profile["out"])
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "prompts.json"
    if plan_path.exists():
        prompts = json.load(open(plan_path))
    else:
        prompts = sample(a.founding, a.later, a.game)
        json.dump(prompts, open(plan_path, "w"), indent=1)
    if a.summarize:
        return summarize(out, prompts)
    if a.kinds:
        prompts = [p for k in a.kinds.split(",") for p in prompts if p["kind"] == k]
    if a.limit:
        prompts = prompts[: a.limit]
    est = sum(cost(load_call(p)[1]) for p in prompts) * REPEATS
    kinds = {k: sum(1 for p in prompts if p["kind"] == k) for k in ("founding_myth", "later_myth", "game")}
    print(f"MODEL={MODEL} via openrouter->{SETTINGS['upstream']} N={len(prompts)} prompts {kinds} x {REPEATS} "
          f"WORKERS={a.workers} EST_COST=${est:.2f} (recorded tokens at ${PRICE_IN}/${PRICE_OUT} per M)")
    if not a.run:
        return
    plan = resolve_request_plan(MODEL, SETTINGS, DIRECT_MODEL_ALIASES)
    res_path = out / "responses.jsonl"
    done = set()
    if res_path.exists():
        for line in open(res_path):
            r = json.loads(line)
            if not r["result"].get("error"):
                done.add((r["id"], r["rep"]))
    jobs = [(p, i) for p in prompts for i in range(REPEATS) if (p["id"], i) not in done]
    local = threading.local()

    def work(job):
        p, rep = job
        if not hasattr(local, "client"):
            local.client = create_llm_client(MODEL, request_plan=plan)
        messages, _ = load_call(p)
        res = replay(local.client, messages)
        with _lock, open(res_path, "a") as fh:
            fh.write(json.dumps({"id": p["id"], "rep": rep, "result": res}) + "\n")
        return p["id"], res

    spent = 0.0
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(work, j) for j in jobs]):
            pid, res = fut.result()
            spent += cost(res)
            print(pid, res.get("response_provider"), res.get("outcome"), (res.get("error") or "")[:120])
    print(f"DONE spent≈${spent:.2f}")


if __name__ == "__main__":
    main()
