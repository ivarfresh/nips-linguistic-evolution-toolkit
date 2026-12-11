"""Build one HTML page comparing the old and new request settings for retired models.

Reads the captures in data/analysis/<route replay>/raw_pair/*.json (our request, the body OpenRouter
reported forwarding to the host, the recorded old answer, the new answer) and the replay responses.

  python scripts/retired_model_route_report.py
"""
import collections
import html
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.retired_model_route_replay as R  # noqa: E402

E = lambda x: html.escape(str(x))  # noqa: E731
OUT = R.DROOT / "data/analysis/retired_model_routes_20261211.html"
KINDS = {"founding_myth": "First myth", "later_myth": "Later myth", "game": "Game move"}
# (setting, old, new, verdict, note). "New" is what the captured forwarded body shows.
SETTINGS = {
    "sonnet45": ("Claude Sonnet 4.5", "Anthropic API", "OpenRouter → Amazon Bedrock", [
        ("Model", "claude-sonnet-4-5-20250929", "anthropic/claude-sonnet-4.5", "same",
         "AWS lists the same dated snapshot. The response itself only says claude-sonnet-4.5."),
        ("Thinking", "on, budget 8,192 tokens", "on, budget 8,192 tokens", "same", ""),
        ("Output cap", "64,000 tokens", "64,000 tokens", "same", ""),
        ("Temperature", "not sent (default)", "not sent (default)", "same", ""),
        ("System prompt and messages", "sent as recorded", "same text, same roles", "same", "Compared word for word in the captured calls."),
        ("top_p", "not sent; Anthropic default is 0.99", "1 in the replay below; now set to 0.99", "fixed",
         "OpenRouter sends 1 if we leave it out. 0.99 cuts the least likely 1% of words; 1 cuts nothing."),
        ("thinking.display", "not sent", "summarized", "added", "We now receive a thinking summary. It never enters later prompts, but two analysis scripts read it."),
        ("Beta flags", "none", "context-1m, fine-grained-tool-streaming", "added", "For very long prompts and tool calls. We use neither, so no expected effect."),
        ("stop_sequences, metadata", "not sent", "empty list, anonymous user id", "added", "No expected effect."),
        ("Empty or refused answer", "same prompt retried", "fails at once; game code may add a correction prompt", "changed", "In our code. To fix before the ablation."),
    ]),
    "gpt5nano": ("GPT-5 Nano", "OpenAI API", "OpenRouter → Microsoft Azure", [
        ("Model", "gpt-5-nano", "gpt-5-nano", "same", "Azure does not report a dated snapshot, so that part is unconfirmed."),
        ("Reasoning effort", "high", "high", "same", ""),
        ("Output cap", "128,000 tokens", "128,000 tokens", "same", ""),
        ("Temperature", "not sent (default)", "not sent (default)", "same", ""),
        ("System prompt and messages", "sent as recorded", "same text, same roles", "same", "Compared word for word in the captured calls."),
        ("API type", "Chat Completions", "Responses API", "changed", "OpenRouter converts our request. Same text, but past answers are also tagged “final answer”. Effect unknown."),
        ("reasoning.summary", "not sent", "detailed", "added", "Asks for a readable summary of the reasoning."),
        ("truncation, store, text.format", "not sent", "disabled, false, plain text", "added", "No expected effect."),
        ("Content filter", "OpenAI's own", "Azure applies its own by default", "unknown", "Not visible in the request. No blocked answers in 49 myths."),
    ]),
}
CSS = """body{background:#fff;color:#1a1a1a;font:15px/1.5 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:0 auto;padding:24px 32px;max-width:1300px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:19px;margin:34px 0 6px}h3{font-size:15px;margin:18px 0 6px}.muted{color:#666}
table{border-collapse:collapse;margin:8px 0 16px}td,th{border:1px solid #ddd;padding:6px 10px;text-align:left;vertical-align:top}th{background:#f6f6f6}
.same,.fixed{color:#0a6b2d;font-weight:600}.added,.changed,.unknown{color:#8a5300;font-weight:600}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:8px 0}.col{border:1px solid #e5e5e5;border-radius:4px;padding:8px 10px}
.col h4{margin:0 0 4px;font-size:13px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12.5px/1.45 ui-monospace,Menlo,monospace;margin:0}
details{border:1px solid #ddd;border-radius:6px;margin:10px 0;padding:8px 12px}summary{cursor:pointer}
@media(max-width:700px){body{padding:16px}.grid{grid-template-columns:1fr}table{display:block;overflow-x:auto}}"""


def ms(xs):
    xs = [x for x in xs if x is not None]
    return f"{st.mean(xs):,.0f} (±{st.stdev(xs):,.0f})" if len(xs) > 1 else "not tested"


def old_body(profile, sent):
    """The old request body, rebuilt from the recorded parameters (as src/utils.py sends them)."""
    params = R.RECORDED_PARAMETERS
    if profile == "sonnet45":
        return {"model": "claude-sonnet-4-5-20250929", **params,
                "system": "\n\n".join(m["content"] for m in sent if m["role"] == "system"),
                "messages": [m for m in sent if m["role"] != "system"]}
    return {"model": "gpt-5-nano", **params, "messages": sent}


def tokens_table(folder):
    prompts = {p["id"]: p for p in json.load(open(folder / "prompts.json"))}
    new = collections.defaultdict(list)
    for line in open(folder / "responses.jsonl"):
        r = json.loads(line)
        if not r["result"].get("error"):
            new[r["id"]].append(r["result"])
    rows, same, total = [], 0, 0
    for kind, label in KINDS.items():
        ids = [i for i in new if prompts[i]["kind"] == kind]
        old = {i: R.load_call(prompts[i])[1] for i in ids}
        calls = [(old[i], x) for i in ids for x in new[i]]
        hit = sum(o["input_tokens"] == x["input_tokens"] for o, x in calls)
        same, total = same + hit, total + len(calls)
        rows.append(f"<tr><td>{label}</td><td>{len(ids)}</td><td>{f'{hit} of {len(calls)}' if calls else 'not tested'}</td>"
                    f"<td>{ms([o['reasoning_tokens'] for o in old.values()])}</td><td>{ms([x['reasoning_tokens'] for _, x in calls])}</td>"
                    f"<td>{ms([o['output_tokens'] for o in old.values()])}</td><td>{ms([x['output_tokens'] for _, x in calls])}</td></tr>")
    return rows, same, total


def main():
    out = [f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
           f"<title>Old vs new model routes</title><style>{CSS}</style></head><body>",
           "<h1>Old vs new setup: Claude Sonnet 4.5 and GPT-5 Nano</h1>",
           "<p class=muted>Both models were retired on their makers' own APIs. New runs reach them through OpenRouter, locked to one "
           "host each. “New” settings are read from the request OpenRouter reported forwarding to that host (its debug option), "
           "captured 11 December 2026. “Old” settings are the ones stored in our run files.</p>"]
    for profile, (name, old_host, new_host, settings) in SETTINGS.items():
        folder = R.DROOT / "data/analysis" / R.use(profile)["out"]
        out.append(f"<h2>{E(name)}</h2><table><tr><th>Setting</th><th>Old: {E(old_host)}</th><th>New: {E(new_host)}</th><th></th><th>Note</th></tr>")
        out += [f"<tr><td>{E(a)}</td><td>{E(b)}</td><td>{E(c)}</td><td class={v}>{v}</td><td>{E(n)}</td></tr>" for a, b, c, v, n in settings]
        rows, same, total = tokens_table(folder)
        out.append(f"</table><h3>Old calls resent through the new route</h3><p>The prompt had exactly the same number of input tokens in "
                   f"{same} of {total} calls. Token columns are mean (±std).</p><table><tr><th>Call type</th><th>Prompts</th>"
                   "<th>Same input tokens</th><th>Thinking, old</th><th>Thinking, new</th><th>Output, old</th><th>Output, new</th></tr>"
                   + "".join(rows) + "</table><h3>Full examples</h3>")
        for kind, label in KINDS.items():
            f = next(iter(sorted((folder / "raw_pair").glob(f"{kind}-*.json"))), None)
            if f is None:
                out.append(f"<p class=muted>{label}: no capture (Azure was overloaded).</p>")
                continue
            d = json.load(open(f))
            J = lambda o: E(json.dumps(o, indent=1, ensure_ascii=False))  # noqa: E731
            cols = [("Old request (rebuilt from the run file)", J(old_body(profile, d["sent"]["messages"]))),
                    ("New request, as forwarded to the host", J(d["new"]["upstream_debug"]["echo_upstream_body"])),
                    ("Old answer", E(d["recorded"]["text"])), ("New answer", E(d["new"]["text"]))]
            out.append(f"<details><summary>{label}</summary><div class=grid>"
                       + "".join(f"<div class=col><h4>{E(t)}</h4><pre>{b}</pre></div>" for t, b in cols) + "</div></details>")
    out.append("</body></html>")
    OUT.write_text("\n".join(out))
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
