#!/usr/bin/env python3
"""Publication-ready Overleaf-style boxplots for the Write/Read decomposition (D015).

Matches the exact visual language of the manuscript's cumulative resource boxplots
(scripts/analyze_mixed_model_dyads.py & scripts/analyze_mixed_model_populations.py):
  - ColorBrewer Set2 muted fills with #666666 box/whisker edges and #222222 medians
  - Sorted white-outlined run dots (one dot = one run)
  - 0-80 y-axis ("Resources per agent"), light y-grid (alpha=0.22)
  - One panel per composition with a bold composition title; no figure title,
    no footer and no sample-size tags (those belong in the caption)
  - Paper naming: Sonnet-4.5, GPT-5-Nano, Gemini-3.7 in dyads

Outputs under docs/research/write_read_decomposition_20261128/ (PNG, PDF, SVG):
  1. fig_write_read_dyads_boxplots.{png,pdf,svg}
  2. fig_write_read_populations_boxplots.{png,pdf,svg}
  3. fig_write_read_mechanism_and_r2start.{png,pdf,svg}  (panels a and b side by side)
  4. fig_write_read_a_gpt_send.{png,pdf,svg}             (panel a alone)
  5. fig_write_read_b_read_onset.{png,pdf,svg}           (panel b alone)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyses._shared import configure_matplotlib  # noqa: E402

OUT_DIR = ROOT / "docs/research/write_read_decomposition_20261128"
RECEIPT_ALL = ROOT / "data/json/noise_experiments/write_read_decomposition_20261128/completion_receipt_all.json"
RECEIPT_R2 = ROOT / "data/json/noise_experiments/write_read_decomposition_20261128/completion_receipt_r2start.json"
DYAD_CSV = ROOT / "docs/figures/mixed_vs_average_n10_20261001/dyad_decisions.csv"
POP_CSV = ROOT / "docs/figures/mixed_vs_average_n10_20261001/population_agent_finals.csv"
POP_GAMES_CSV = ROOT / "docs/figures/mixed_vs_average_n10_20261001/population_games.csv"

# Grey, orange and green keep their meaning from the paper's boxplots
# (scripts/analyze_mixed_model_dyads.py): grey = game only, orange = Game -> Myth,
# green = Myth -> Game. The write + read arm IS that ordinary myth condition, so it
# takes the colour of its task order. The two new arms get colours the paper does
# not use for a task order: blue for write only, pink/purple for read only.
BOX_STYLE = {
    "game":    ("#999999", "#777777", "Game\nonly"),
    "write":   ("#8da0cb", "#6b82b8", "Write\nonly"),
    "read":    ("#e3a3c9", "#d96fae", "Read\nonly"),
    "full":    (None, None, "Write\n+ read"),
    "read_r2": ("#b39ad0", "#8e6bbf", "Read only\n(from round 2)"),
}
FULL_STYLE = {
    "game_myth": ("#e99675", "#fc8d62"),
    "myth_game": ("#72b6a1", "#66c2a5"),
}


def arm_colors(arm_key: str, order_key: str) -> tuple[str, str]:
    if arm_key == "full":
        return FULL_STYLE[order_key]
    return BOX_STYLE[arm_key][0], BOX_STYLE[arm_key][1]


DYAD_COLS = [
    ("Sonnet + Sonnet (dyad)", "Sonnet-4.5 + Sonnet-4.5"),
    ("GPT + GPT (dyad)",       "GPT-5-Nano + GPT-5-Nano"),
    ("Sonnet + GPT (dyad)",    "Sonnet-4.5 + GPT-5-Nano"),
    ("Gemini + GPT (dyad)",    "Gemini-3.7 + GPT-5-Nano"),
]

POP_COLS = [
    ("8 GPT (8-agent)",            "8 GPT"),
    ("1 Gemini + 7 GPT (8-agent)", "1 Gemini + 7 GPT"),
    ("4 GPT + 4 Sonnet (8-agent)", "4 GPT + 4 Sonnet"),
]

GPT_COMPS = [
    ("Gemini + GPT (dyad)",        "Gemini-3.7 +\nGPT-5-Nano"),
    ("Sonnet + GPT (dyad)",        "Sonnet-4.5 +\nGPT-5-Nano"),
    ("GPT + GPT (dyad)",           "GPT-5-Nano +\nGPT-5-Nano"),
    ("1 Gemini + 7 GPT (8-agent)", "1 Gemini +\n7 GPT"),
    ("4 GPT + 4 Sonnet (8-agent)", "4 GPT +\n4 Sonnet"),
    ("8 GPT (8-agent)",            "8 GPT"),
]


def comp_label(set_name: str) -> str:
    if "sonnet_gpt" in set_name or "gpt_sonnet" in set_name:
        return "Sonnet + GPT (dyad)"
    if "gemini_gpt" in set_name or "gpt_gemini" in set_name:
        return "Gemini + GPT (dyad)"
    if "dyad" in set_name and "_sonnet_" in set_name:
        return "Sonnet + Sonnet (dyad)"
    if "dyad" in set_name and "_gpt_" in set_name:
        return "GPT + GPT (dyad)"
    if "gpt4_sonnet4" in set_name:
        return "4 GPT + 4 Sonnet (8-agent)"
    if "gemini1_gpt7" in set_name:
        return "1 Gemini + 7 GPT (8-agent)"
    if "pop" in set_name and "_gpt_" in set_name:
        return "8 GPT (8-agent)"
    raise ValueError(set_name)


def short_fam(model_str: str) -> str:
    m = model_str.lower()
    if "sonnet" in m:
        return "Sonnet"
    if "gemini" in m:
        return "Gemini"
    if "gpt" in m:
        return "GPT"
    return model_str


def gpt_send_from_final(path: Path) -> float | None:
    d = json.loads(path.read_text(encoding="utf-8"))
    fams = {aid: short_fam(ag["model"]) for aid, ag in d["agents"].items()}
    sends = []
    for entry in d["conversation_history"]:
        dyads = entry.get("dyads") or []
        if not dyads and entry.get("sent") is not None:
            roles = entry["roles"]
            inv = next(a for a, r in roles.items() if r == "investor")
            dyads = [{"investor": inv, "sent": entry["sent"]}]
        for dy in dyads:
            if fams.get(dy["investor"]) == "GPT":
                sends.append(float(dy["sent"]))
    return float(np.mean(sends)) if sends else None


def load_all_rows() -> pd.DataFrame:
    rows = []

    dd = pd.read_csv(DYAD_CSV)
    dyad_map = {
        "Sonnet+GPT": "Sonnet + GPT (dyad)",
        "Gemini+GPT": "Gemini + GPT (dyad)",
        "Sonnet+Sonnet": "Sonnet + Sonnet (dyad)",
        "GPT+GPT": "GPT + GPT (dyad)",
    }
    for (comp_raw, task_order, rep, path_str), grp in dd[dd["composition"].isin(dyad_map)].groupby(
        ["composition", "task_order", "replicate_id", "path"]
    ):
        comp = dyad_map[comp_raw]
        r10 = grp[grp["round"] == 10]
        mean_final = float(r10["total_balance"].iloc[0]) / 2.0
        gpt_rows = grp[grp["sender_family"] == "GPT"]
        gpt_send = float(gpt_rows["sent"].mean()) if len(gpt_rows) else np.nan
        arm = "game" if task_order == "game" else "full"
        for ord_name in (["myth_game", "game_myth"] if task_order == "game" else [task_order]):
            rows.append({
                "composition": comp, "kind": "dyad", "order": ord_name, "arm": arm,
                "replicate_id": int(rep), "mean_final": mean_final,
                "gpt_mean_send": gpt_send, "path": path_str,
            })

    pf = pd.read_csv(POP_CSV)
    pg = pd.read_csv(POP_GAMES_CSV)
    pop_map = {
        "4 GPT + 4 Sonnet": "4 GPT + 4 Sonnet (8-agent)",
        "1 Gemini + 7 GPT": "1 Gemini + 7 GPT (8-agent)",
        "8 GPT": "8 GPT (8-agent)",
    }
    pg_sub = pg[pg["composition"].isin(pop_map)]
    gpt_send_by_path = (
        pg_sub[pg_sub["sender_family"] == "GPT"].groupby("path")["sent"].mean().to_dict()
        if "sender_family" in pg_sub.columns else {}
    )
    for (comp_raw, task_order, rep, path_str), grp in pf[pf["composition"].isin(pop_map)].groupby(
        ["composition", "task_order", "replicate_id", "path"]
    ):
        comp = pop_map[comp_raw]
        mean_final = float(grp["final_balance"].mean())
        gpt_send = gpt_send_by_path.get(path_str)
        if gpt_send is None and (ROOT / path_str).exists():
            gpt_send = gpt_send_from_final(ROOT / path_str)
        arm = "game" if task_order == "game" else "full"
        for ord_name in (["myth_game", "game_myth"] if task_order == "game" else [task_order]):
            rows.append({
                "composition": comp, "kind": "population", "order": ord_name, "arm": arm,
                "replicate_id": int(rep), "mean_final": mean_final,
                "gpt_mean_send": np.nan if gpt_send is None else float(gpt_send),
                "path": path_str,
            })

    rec_all = json.loads(RECEIPT_ALL.read_text(encoding="utf-8"))
    for item in rec_all["finals"]:
        fpath = ROOT / item["path"]
        gpt_send = gpt_send_from_final(fpath)
        rows.append({
            "composition": comp_label(item["set"]),
            "kind": "dyad" if item["num_agents"] == 2 else "population",
            "order": item["matched_order"],
            "arm": item["arm"],
            "replicate_id": int(item["replicate_id"]),
            "mean_final": float(item["mean_final_resources"]),
            "gpt_mean_send": np.nan if gpt_send is None else float(gpt_send),
            "path": item["path"],
        })

    if RECEIPT_R2.exists():
        rec_r2 = json.loads(RECEIPT_R2.read_text(encoding="utf-8"))
        for item in rec_r2["finals"]:
            fpath = ROOT / item["path"]
            gpt_send = gpt_send_from_final(fpath)
            rows.append({
                "composition": "Sonnet + GPT (dyad)", "kind": "dyad",
                "order": "myth_game", "arm": "read_r2",
                "replicate_id": int(item["replicate_id"]),
                "mean_final": float(item["mean_final_resources"]),
                "gpt_mean_send": np.nan if gpt_send is None else float(gpt_send),
                "path": item["path"],
            })

    return pd.DataFrame(rows)


def draw_overleaf_box(ax, pos: float, values, box_color: str, dot_color: str, width: float = 0.56, spread: float = 0.10, dot_size: float = 28):
    v = np.sort(np.asarray(values, dtype=float))
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return
    ax.boxplot(
        v,
        positions=[pos],
        widths=width,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        boxprops=dict(facecolor=box_color, edgecolor="#666666", linewidth=1.0),
        medianprops=dict(color="#222222", linewidth=1.6),
        whiskerprops=dict(color="#666666", linewidth=1.0),
        capprops=dict(color="#666666", linewidth=1.0),
    )
    xs = pos + np.linspace(-spread, spread, len(v)) if len(v) > 1 else np.array([pos])
    ax.scatter(xs, v, s=dot_size, c=dot_color, edgecolors="white", linewidths=0.6, zorder=3)


def style_overleaf_axis(ax, ylim=(0, 80), yticks=None):
    ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)


def make_overleaf_grid(df: pd.DataFrame, col_specs, stem: str, figsize):
    configure_matplotlib()
    arms = ["game", "write", "read", "full"]
    row_specs = [
        ("myth_game", "Myth → Game"),
        ("game_myth", "Game → Myth"),
    ]
    fig, axes = plt.subplots(2, len(col_specs), figsize=figsize, sharey=True, squeeze=False)

    for r_idx, (order_key, row_label) in enumerate(row_specs):
        for c_idx, (comp_key, title) in enumerate(col_specs):
            ax = axes[r_idx, c_idx]
            for pos, arm_key in enumerate(arms, 1):
                box_c, dot_c = arm_colors(arm_key, order_key)
                vals = df[
                    (df["composition"] == comp_key)
                    & (df["order"] == order_key)
                    & (df["arm"] == arm_key)
                ]["mean_final"].to_numpy()
                draw_overleaf_box(ax, pos, vals, box_c, dot_c, width=0.52, spread=0.10, dot_size=30)

            ax.set_xticks([1, 2, 3, 4], [BOX_STYLE[a][2] for a in arms], fontsize=10)
            ax.set_xlim(0.45, 4.55)
            style_overleaf_axis(ax, ylim=(0, 80), yticks=range(0, 81, 10))
            if r_idx == 0:
                ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
        axes[r_idx, 0].set_ylabel(row_label, fontsize=12, fontweight="bold", labelpad=14)

    fig.supylabel("Resources per agent", fontsize=12, x=0.008)
    fig.tight_layout(rect=(0.035, 0, 1, 1), h_pad=2.0, w_pad=1.8)

    for ext in ("png", "pdf", "svg"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else 200, bbox_inches="tight", facecolor="white")
        print("Saved:", out)
    plt.close(fig)


def draw_gpt_send_panel(ax, df: pd.DataFrame):
    """GPT-5-Nano mean amount sent in the six compositions with GPT (Myth -> Game)."""
    arms = ["game", "write", "read", "full"]
    offsets = [-0.30, -0.10, 0.10, 0.30]
    for i, (comp_key, _) in enumerate(GPT_COMPS):
        if i > 0:
            ax.axvline(i - 0.5, color="#e5e7eb", linewidth=0.9, zorder=0)
        for offset, arm_key in zip(offsets, arms):
            box_c, dot_c = arm_colors(arm_key, "myth_game")
            vals = df[
                (df["composition"] == comp_key)
                & (df["order"] == "myth_game")
                & (df["arm"] == arm_key)
            ]["gpt_mean_send"].to_numpy()
            draw_overleaf_box(ax, i + offset, vals, box_c, dot_c, width=0.16, spread=0.032, dot_size=20)

    ax.set_xticks(range(len(GPT_COMPS)), [lbl for _, lbl in GPT_COMPS], fontsize=10)
    ax.set_xlim(-0.55, len(GPT_COMPS) - 0.45)
    style_overleaf_axis(ax, ylim=(-0.2, 5.4), yticks=[0, 1, 2, 3, 4, 5])
    ax.set_yticklabels(["$0", "$1", "$2", "$3", "$4", "$5"])
    ax.set_ylabel("GPT-5-Nano mean amount sent", fontsize=12)


def draw_r2_panel(ax, df: pd.DataFrame):
    """Sonnet + GPT dyads (Myth -> Game): read only from round 1 against from round 2."""
    r2_arms = ["game", "write", "read", "read_r2", "full"]
    r2_labels = ["Game\nonly", "Write\nonly", "Read only\n(round 1)", "Read only\n(round 2)", "Write\n+ read"]
    for pos, arm_key in enumerate(r2_arms, 1):
        box_c, dot_c = arm_colors(arm_key, "myth_game")
        vals = df[
            (df["composition"] == "Sonnet + GPT (dyad)")
            & (df["order"] == "myth_game")
            & (df["arm"] == arm_key)
        ]["mean_final"].to_numpy()
        draw_overleaf_box(ax, pos, vals, box_c, dot_c, width=0.55, spread=0.10, dot_size=28)

    ax.set_xticks([1, 2, 3, 4, 5], r2_labels, fontsize=10)
    ax.set_xlim(0.45, 5.55)
    style_overleaf_axis(ax, ylim=(0, 80), yticks=range(0, 81, 10))
    ax.set_ylabel("Resources per agent", fontsize=12)
    ax.set_title("Sonnet-4.5 + GPT-5-Nano", fontsize=12, fontweight="bold", pad=8)


def arm_legend(fig, keys, y: float = 0.0):
    import matplotlib.patches as mpatches

    labels = {
        "game": "Game only", "write": "Write only", "read": "Read only",
        "read_r2": "Read only (from round 2)", "full": "Write + read",
    }
    handles = [
        mpatches.Patch(facecolor=arm_colors(key, "myth_game")[0], edgecolor="#666666", label=labels[key])
        for key in keys
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, y))


def save_figure(fig, stem: str):
    for ext in ("png", "pdf", "svg"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else 200, bbox_inches="tight", facecolor="white")
        print("Saved:", out)
    plt.close(fig)


def make_mechanism_and_r2_figure(df: pd.DataFrame):
    """Three outputs: the two panels side by side with (a)/(b) letters, and each panel
    as its own file without a letter, for the paper's stacked (a)/(b) figures."""
    configure_matplotlib()

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(14.5, 4.8), gridspec_kw={"width_ratios": [1.6, 1.0]}
    )
    draw_gpt_send_panel(ax_a, df)
    draw_r2_panel(ax_b, df)
    for ax, letter in ((ax_a, "(a)"), (ax_b, "(b)")):
        ax.set_title(letter, loc="left", fontsize=13, fontweight="bold", pad=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=2.4)
    arm_legend(fig, ["game", "write", "read", "read_r2", "full"])
    save_figure(fig, "fig_write_read_mechanism_and_r2start")

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    draw_gpt_send_panel(ax, df)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    arm_legend(fig, ["game", "write", "read", "full"])
    save_figure(fig, "fig_write_read_a_gpt_send")

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    draw_r2_panel(ax, df)
    fig.tight_layout()
    save_figure(fig, "fig_write_read_b_read_onset")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_all_rows()
    df.to_csv(OUT_DIR / "per_run.csv", index=False)

    make_overleaf_grid(df, DYAD_COLS, stem="fig_write_read_dyads_boxplots", figsize=(16.0, 7.6))
    make_overleaf_grid(df, POP_COLS, stem="fig_write_read_populations_boxplots", figsize=(12.4, 7.6))
    make_mechanism_and_r2_figure(df)


if __name__ == "__main__":
    main()
