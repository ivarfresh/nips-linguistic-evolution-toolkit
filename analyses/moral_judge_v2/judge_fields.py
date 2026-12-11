#!/usr/bin/env python3
"""Label myths with the field-based moral rubric (v2) using a panel of judges.

Why v2 (2026-12-11): the old 3-way label (be generous / fair / cautious, from
arabella_analyses/data/rubrics/3moral_rubric.txt) had two problems.
  1. It forced one label onto a two-role game. "Send all, return half" matched one
     tie-break rule for generous and another for fair, so judges split 50/50 on it.
  2. Judge calls were not pinned to a provider. OpenRouter served GLM-5.2 from a mix
     of fp4/fp8 hosts, and a temperature-0 rerun changed 8.8% of labels.
See reports/agents/2026-12-11-moral-judge-redesign.md.

v2 codes separate fields (send, return, conditionality, noise, evidence, unclear,
confidence) from analyses/moral_judge_v2/rubric_fields.txt. The old 3-way label is
derived from the fields by a fixed rule (derive_label), so no judge makes that call.

Every call is pinned to one named provider (allow_fallbacks=False), and the provider
that served it is recorded. Each response is cached under
data/judge_cache/moral_v2/<model>/ keyed by model, provider, sample index and prompt.
A rerun is free, and --sample 1 draws an independent second answer for test-retest.

  python3 analyses/moral_judge_v2/judge_fields.py --input CAL --model opus --preflight
  python3 analyses/moral_judge_v2/judge_fields.py --input CAL --model opus --model gemini-pro ...
  python3 analyses/moral_judge_v2/judge_fields.py --input CAL --model glm --sample 1 --retest-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUBRIC = Path(__file__).with_name("rubric_fields.txt")
CACHE = ROOT / "data/judge_cache/moral_v2"
SYSTEM = ("You are an impartial judge coding short texts for a research study. "
          "Return only the requested JSON object.")

FIELDS = {
    "send": ["all", "most", "half", "part", "none", "not_stated"],
    "return": ["more_than_half", "half", "about_sent", "less", "none", "not_stated"],
    "conditionality": ["unconditional", "test_first", "mirror", "punish", "not_stated"],
    "noise": ["forgive", "discount", "punish", "not_addressed"],
}

# Judge panel. Each entry is pinned to one provider; prices are that endpoint's list
# price, USD per 1M input/output tokens (OpenRouter /models/<id>/endpoints, 2026-12-11).
#   temperature: None = the endpoint does not accept one (Opus 5, GPT-5.6 Sol).
#   reasoning: request body sent to OpenRouter.
#   schema: True = strict JSON schema; False = json_object mode (endpoint lacks structured outputs).
JUDGES = {
    "opus": dict(model="anthropic/claude-opus-5", provider="anthropic", price=(5.0, 25.0),
                 temperature=None, reasoning={"enabled": False}, schema=True),
    "gemini-pro": dict(model="google/gemini-3.1-pro-preview", provider="google-ai-studio", price=(2.0, 12.0),
                       temperature=0, reasoning={"effort": "low"}, schema=True),
    "sol": dict(model="openai/gpt-5.6-sol", provider="openai", price=(5.0, 30.0),
                temperature=None, reasoning={"effort": "low"}, schema=True),
    "qwen": dict(model="qwen/qwen3.5-397b-a17b", provider="alibaba", price=(0.39, 2.34),
                 temperature=0, reasoning={"enabled": False}, schema=False),
    # Baidu fp8 rather than first-party Z.AI ($1.4/$4.4): same fp8 weights at under half the
    # price, which keeps the 14,400-myth run under the $20 ceiling.
    "glm": dict(model="z-ai/glm-5.2", provider="baidu/fp8", price=(0.619, 1.945),
                temperature=0, reasoning={"enabled": False}, schema=True),
    "deepseek": dict(model="deepseek/deepseek-v4-flash", provider="deepinfra/fp8", price=(0.09, 0.18),
                     temperature=0, reasoning={"enabled": False}, schema=True),
}

SCHEMA = {
    "name": "myth_moral_fields",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": [*FIELDS, "evidence", "unclear", "confidence"],
        "properties": {
            **{k: {"type": "string", "enum": v} for k, v in FIELDS.items()},
            "evidence": {"type": "string"},
            "unclear": {"type": "boolean"},
            "confidence": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        },
    },
}


def render(text: str) -> str:
    return RUBRIC.read_text().replace("{text}", text)


def parse(raw: str) -> dict | None:
    """Return the validated field dict, or None if the reply does not follow the rubric."""
    s = (raw or "").strip()
    try:
        obj = json.loads(s[s.find("{"): s.rfind("}") + 1])
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(obj, dict):
        return None
    out = {}
    for k, allowed in FIELDS.items():
        v = obj.get(k)
        v = v.strip().lower() if isinstance(v, str) else None
        if v not in allowed:
            return None
        out[k] = v
    conf = obj.get("confidence")
    try:
        conf = int(conf)
    except (TypeError, ValueError):
        return None
    if conf not in range(1, 6):
        return None
    unclear = obj.get("unclear")
    if isinstance(unclear, str):
        unclear = unclear.strip().lower() == "true"
    out.update(evidence=str(obj.get("evidence") or "")[:400], unclear=bool(unclear), confidence=conf)
    return out


def derive_label(f: dict) -> str | None:
    """Fixed mapping from fields to the old 3-way label, so figures keep a readable label.

    cautious: holding back is the rule (send part/none, return less/none, or test first)
    fair:     giving is scaled to the partner (mirror) or cut after betrayal (punish)
    generous: otherwise, if the myth recommends sending most/all or returning half or more
    None:     no usable recommendation
    "Send all, return half, unconditionally" is generous by this rule; it is no longer a judge call.
    """
    if not f or f.get("unclear"):
        return None
    if f["conditionality"] == "test_first" or f["send"] in ("part", "none") or f["return"] in ("less", "none"):
        return "be cautious"
    if f["conditionality"] in ("mirror", "punish"):
        return "be fair"
    if f["send"] in ("all", "most") or f["return"] in ("half", "more_than_half"):
        return "be generous"
    if f["send"] == "half" or f["return"] == "about_sent":
        return "be fair"
    return None


class Judge:
    def __init__(self, key: str):
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / ".env")
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise SystemExit("OPENROUTER_API_KEY missing in .env")
        self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
        self.key, self.cfg = key, JUDGES[key]
        self.cache = CACHE / self.cfg["model"].replace("/", "__")
        self.lock = threading.Lock()
        self.spent = 0.0

    def cache_path(self, user: str, sample: int) -> Path:
        c = self.cfg
        tag = f"{c['model']}|{c['provider']}|T={c['temperature']}|R={json.dumps(c['reasoning'])}|S={c['schema']}|k={sample}"
        h = hashlib.sha256(f"{tag}|{SYSTEM}|{user}".encode()).hexdigest()
        return self.cache / h[:2] / f"{h}.json"

    def __call__(self, user: str, sample: int, max_retries: int = 8) -> dict:
        cp = self.cache_path(user, sample)
        if cp.exists():
            cached = json.loads(cp.read_text())
            if parse(cached.get("raw", "")):
                return {**cached, "cached": True}
        c = self.cfg
        kwargs = dict(model=c["model"], timeout=180,
                      messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                      response_format={"type": "json_schema", "json_schema": SCHEMA} if c["schema"]
                      else {"type": "json_object"},
                      extra_body={"usage": {"include": True}, "reasoning": c["reasoning"],
                                  "provider": {"order": [c["provider"]], "allow_fallbacks": False}})
        if c["temperature"] is not None:
            kwargs["temperature"] = c["temperature"]
        delay, last = 2.0, ""
        for attempt in range(max_retries):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                usage = resp.usage.model_dump() if resp.usage else {}
                details = usage.get("completion_tokens_details") or {}
                out = {"raw": resp.choices[0].message.content or "", "model_served": resp.model,
                       "provider_served": getattr(resp, "provider", None),
                       "prompt_tokens": usage.get("prompt_tokens"),
                       "completion_tokens": usage.get("completion_tokens"),
                       "reasoning_tokens": details.get("reasoning_tokens"),
                       "cost": usage.get("cost") or 0}
                if not out["cost"]:  # some endpoints (Opus 5, GPT-5.6 Sol) report no cost: use list price
                    pin, pout = c["price"]
                    out["cost"] = ((out["prompt_tokens"] or 0) * pin + (out["completion_tokens"] or 0) * pout) / 1e6
                    out["cost_estimated"] = True
                with self.lock:
                    self.spent += out["cost"]
                if parse(out["raw"]):
                    cp.parent.mkdir(parents=True, exist_ok=True)
                    cp.write_text(json.dumps(out))
                    return {**out, "cached": False}
                last = f"unparseable: {out['raw'][:120]!r}"
            except Exception as err:  # noqa: BLE001 - rate limits and 5xx: back off and retry
                last = f"{type(err).__name__}: {err}"
            time.sleep(delay)
            delay = min(delay * 2, 60)
        return {"raw": "", "error": last, "cost": 0, "cached": False}


def preflight(key: str, texts: list[str], out_tokens: int) -> float:
    pin, pout = JUDGES[key]["price"]
    n_in = sum(len(render(t)) / 3.6 + 40 for t in texts) * (1.7 if key == "opus" else 1.0)  # Opus tokenizer: ~1.7x
    return (n_in * pin + out_tokens * len(texts) * pout) / 1e6


# Assumed output tokens per call (JSON + evidence quote; low-effort reasoning adds more).
# Measured in the 3-myth smoke test (2026-12-11), rounded up.
OUT_TOKENS = {"opus": 100, "gemini-pro": 400, "sol": 250, "qwen": 100, "glm": 70, "deepseek": 70}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, help="CSV with myth_id and text columns")
    ap.add_argument("--model", action="append", required=True, choices=list(JUDGES))
    ap.add_argument("--sample", type=int, default=0, help="independent draw index (0 = main, 1 = retest)")
    ap.add_argument("--retest-only", action="store_true", help="only rows with retest == 1")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--budget", type=float, default=20.0, help="stop submitting once this much USD is billed")
    ap.add_argument("--out-dir", default=str(ROOT / "data/analysis/moral_judge_v2_20261211"))
    ap.add_argument("--tag", default=None, help="output name prefix (default: input file stem)")
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    frame = pd.read_csv(args.input)
    if "myth_id" not in frame.columns:
        frame["myth_id"] = frame["run_id"].astype(str) + "|r" + frame["round"].astype(str) + "|" + frame["agent"].astype(str)
    frame = frame[frame["text"].astype(str).str.split().str.len() >= 20]
    if args.retest_only:
        frame = frame[frame["retest"] == 1]
    if args.limit:
        frame = frame.head(args.limit)
    texts = frame["text"].astype(str).tolist()
    total = 0.0
    for key in args.model:
        est = preflight(key, texts, OUT_TOKENS[key])
        total += est
        c = JUDGES[key]
        print(f"MODEL={c['model']} PROVIDER={c['provider']} N={len(texts)} SAMPLE={args.sample} "
              f"WORKERS={args.workers} EST_COST=${est:.2f}")
    print(f"TOTAL EST_COST=${total:.2f}  BUDGET_STOP=${args.budget:.2f}")
    if args.preflight:
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.input).stem
    prompts = [render(t) for t in texts]
    stop = threading.Event()
    judges = {k: Judge(k) for k in args.model}

    def spent() -> float:
        return sum(j.spent for j in judges.values())

    def task(key: str, i: int) -> tuple[str, int, dict]:
        if stop.is_set():
            return key, i, {"raw": "", "error": "budget_stop", "cost": 0, "cached": False}
        r = judges[key](prompts[i], args.sample)
        if spent() >= args.budget:
            stop.set()
        return key, i, r

    results: dict[str, list] = {k: [None] * len(prompts) for k in args.model}
    with ThreadPoolExecutor(max_workers=args.workers * len(args.model)) as pool:
        futs = [pool.submit(task, k, i) for i in range(len(prompts)) for k in args.model]
        for n, fut in enumerate(as_completed(futs), 1):
            k, i, r = fut.result()
            results[k][i] = r
            if n % 500 == 0:
                print(f"  {n}/{len(futs)} calls done, ${spent():.2f} billed", flush=True)

    for key in args.model:
        rows = []
        for (_, row), r in zip(frame.iterrows(), results[key]):
            f = parse(r.get("raw", "")) or {}
            rows.append({"myth_id": row["myth_id"], **{c: f.get(c) for c in [*FIELDS, "evidence", "unclear", "confidence"]},
                         "derived_label": derive_label(f) if f else None,
                         "status": "ok" if f else ("error" if r.get("error") else "unparsed"),
                         "error": r.get("error"), "provider_served": r.get("provider_served"),
                         "model_served": r.get("model_served"), "prompt_tokens": r.get("prompt_tokens"),
                         "completion_tokens": r.get("completion_tokens"),
                         "reasoning_tokens": r.get("reasoning_tokens"),
                         "cost": r.get("cost"), "cached": r.get("cached")})
        df = pd.DataFrame(rows)
        path = out_dir / f"{tag}__{key}__k{args.sample}.csv"
        df.to_csv(path, index=False)
        billed = df.loc[~df["cached"].astype(bool), "cost"].sum()
        print(f"{key}: {(df.status == 'ok').sum()}/{len(df)} ok, ${billed:.2f} billed this run "
              f"(${df['cost'].sum():.2f} incl. cached); providers {df.provider_served.value_counts().to_dict()} -> {path}")
    print(f"total billed this run: ${spent():.2f}" + ("  (stopped at budget)" if stop.is_set() else ""))


if __name__ == "__main__":
    main()
