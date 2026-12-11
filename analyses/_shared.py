"""Shared helpers used across analysis scripts.

Keep this module minimal — only helpers duplicated in 2+ places belong here.
"""

import hashlib
import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.experiment_condition import FULL_STATE_KEYS, check_conditions, comparison_condition, read_final_run, simulation_output_path

ROOT = Path(__file__).resolve().parent.parent
CHECKED_ROOTS = ("docs/figures", "data/plots", "data/analysis")  # as in scripts/check_safeguards.py


def configure_matplotlib() -> None:
    """Set the non-interactive Agg backend.

    Must be called before any `import matplotlib.pyplot`. Safe to call more
    than once.
    """
    import matplotlib
    matplotlib.use("Agg")


def cached_embeddings(cache: Path, texts: Sequence[str], model_name: str = "all-mpnet-base-v2",
                      **encode_kwargs) -> np.ndarray:
    """Sentence embeddings cached in `cache` (.npy), reused only if model and texts match.

    A sidecar `<cache>.sha256` fingerprints the model name and every text in order,
    so a regenerated corpus with the same row count is re-embedded instead of being
    paired with stale vectors.
    """
    digest = hashlib.sha256(model_name.encode())
    for text in texts:
        digest.update(b"\0" + text.encode())
    fingerprint = digest.hexdigest()
    stamp = cache.with_suffix(cache.suffix + ".sha256")
    if cache.exists() and stamp.exists() and stamp.read_text().strip() == fingerprint:
        return np.load(cache)
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(model_name).encode(list(texts), normalize_embeddings=True, **encode_kwargs)
    np.save(cache, emb)
    stamp.write_text(fingerprint + "\n")
    return emb


def load_simulation_data(filepath: str) -> Dict:
    """Load a simulation state JSON file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def load_simulation_runs(filepaths, *, allowed_differences=None, legacy_reason=None):
    """Read completed runs and require explicit differences before pooling them."""
    paths = [str(Path(path).resolve()) for path in filepaths]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate run paths cannot count as independent inputs")
    runs = {path: read_final_run(path) for path in paths}
    hashes = [hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths]
    if len(hashes) != len(set(hashes)):
        raise ValueError("Duplicate run contents cannot count as independent inputs")
    check_conditions([comparison_condition(data, legacy_reason) for data in runs.values()], allowed_differences)
    return runs


def write_output_provenance(output_dir, filepaths, *, allowed_differences=None, legacy_reason=None):
    from src.experiment_condition import output_provenance

    directory = Path(output_dir)
    outputs = [path for path in directory.rglob("*") if path.is_file() and path != directory / "provenance.json"]
    document = output_provenance(filepaths, outputs, allowed_differences, legacy_reason, output_root=directory)
    (directory / "provenance.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _input_record(path: Path, root: Path) -> dict:
    """Name, hash and (if a provenance.json vouches for it) the record of one input file."""
    path = Path(os.path.abspath(path))

    def name(p):
        return p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p)

    if simulation_output_path(path):
        raise ValueError(f"{name(path)} is simulation output: pass final runs in runs=, not inputs=, so their settings are checked")
    if path.suffix == ".json":
        content = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(content, dict) and FULL_STATE_KEYS.issubset(content):
            raise ValueError(f"{name(path)} is a simulation run: pass it in runs=, not inputs=, so its settings are checked")
    digest, recorded_in = _sha256(path), None
    for parent in (path.parents if path.is_relative_to(root) else ()):
        manifest = parent / "provenance.json"
        if manifest.is_file() and manifest != path:
            listed = json.loads(manifest.read_text(encoding="utf-8")).get("outputs", {}).get(path.relative_to(parent).as_posix())
            if listed is not None and listed != digest:
                raise ValueError(f"{name(path)} changed after {name(manifest)} was written: regenerate that folder first")
            recorded_in = name(manifest) if listed else None
            break
        if parent == root:
            break
    return {"path": name(path), "sha256": digest, "recorded_in": recorded_in}


def _git_ignored(root: Path, paths) -> list[str]:
    """Repository-relative names of the paths git ignores (none outside a git checkout)."""
    import subprocess

    names = [p.relative_to(root).as_posix() for p in paths if p.is_relative_to(root)]
    if not names:
        return []
    result = subprocess.run(["git", "check-ignore", "--no-index", "--stdin", "-z"], cwd=root,
                            input="\0".join(names).encode(), capture_output=True)
    return [name for name in result.stdout.decode().split("\0") if name] if result.returncode in (0, 1) else []


@contextmanager
def publish_figure(directory, *, inputs=(), runs=(), allowed_differences=None, legacy_reason=None,
                   pools=None, pool_reason=None, root=ROOT):
    """Save a figure folder and its provenance.json in one step.

        with publish_figure(ROOT / "docs/figures/my_figure_20261212", inputs=[DECISIONS]) as out:
            fig.savefig(out / "my_figure.png")

    ``inputs`` are the files the figure is made from (tables, judge labels, schedules);
    ``runs`` are raw simulation finals, whose settings are compared as in
    ``output_provenance`` (``allowed_differences``, ``pools``, ``legacy_reason``). List
    everything the script reads: the record cannot tell if one is left out.

    ``out`` is an empty temporary folder. The real folder is updated only if the block
    succeeds and the inputs did not change meanwhile, so a failed render leaves it as it was.
    One call owns one folder: files there that this call did not make raise an error
    (README.md is kept). Use a separate folder for each script.
    """
    from src.experiment_condition import output_provenance, validate_output_provenance

    root = Path(os.path.abspath(root))
    directory = Path(os.path.abspath(directory))
    inputs, runs = [Path(p) for p in inputs], [Path(p) for p in runs]
    if not inputs and not runs:
        raise ValueError("publish_figure needs inputs= and/or runs=: what is this figure made from?")
    for checked in CHECKED_ROOTS:
        if directory.is_relative_to(root / checked) and directory.parent != root / checked:
            raise ValueError(f"{directory}: figure folders go directly under {checked}/ (CI checks one record per folder there)")
    records = [_input_record(path, root) for path in inputs]
    run_hashes = [_sha256(path) for path in runs]

    with tempfile.TemporaryDirectory() as temporary:
        stage = Path(temporary)
        yield stage

        made = {p.relative_to(stage).as_posix() for p in stage.rglob("*") if p.is_file()}
        if not made:
            raise ValueError("publish_figure: nothing was saved into the folder it provides")
        if "provenance.json" in made:
            raise ValueError("publish_figure writes provenance.json itself")
        if [_sha256(p) for p in inputs] != [r["sha256"] for r in records] or [_sha256(p) for p in runs] != run_hashes:
            raise ValueError("An input changed while the figure was being made; run it again")
        on_disk = [p for p in directory.rglob("*") if p.is_file()] if directory.exists() else []
        hidden = set(_git_ignored(root, on_disk))
        existing = {p.relative_to(directory).as_posix() for p in on_disk
                    if p.name != ".DS_Store" and p.relative_to(root).as_posix() not in hidden}
        foreign = sorted(existing - made - {"provenance.json", "README.md"})
        if foreign:
            raise ValueError(f"{directory} has files this call did not make: {', '.join(foreign)}. "
                             "Use a folder of its own, or delete them if they are old versions of this figure")
        if "README.md" in existing and "README.md" not in made:
            shutil.copyfile(directory / "README.md", stage / "README.md")
        ignored = _git_ignored(root, [directory / p.relative_to(stage) for p in stage.rglob("*") if p.is_file()])
        if ignored:
            raise ValueError(f"git ignores {', '.join(ignored)}, so CI would never see them: save them outside "
                             "this folder or change .gitignore")
        outputs = sorted(p for p in stage.rglob("*") if p.is_file())
        if runs:
            document = output_provenance(runs, outputs, allowed_differences, legacy_reason,
                                         output_root=stage, pools=pools, pool_reason=pool_reason)
            if records:
                document["inputs"] = records
        else:
            document = {"provenance_version": 3, "inputs": records,
                        "outputs": {p.relative_to(stage).as_posix(): _sha256(p) for p in outputs}}
        validate_output_provenance(document)
        (stage / "provenance.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        shutil.copytree(stage, directory, dirs_exist_ok=True)


def infer_endowment(
    sent: Sequence[float],
    returned: Sequence[float],
    investor_payoff: Sequence[float],
) -> float:
    """Recover the sender's fixed endowment from recorded game outcomes.

    The game payoff is ``endowment - sent + returned``, so the endowment is
    ``investor_payoff + sent - returned``.  Use the median valid round to be
    robust to small inconsistencies in legacy result files.
    """
    sent_values = np.asarray(sent, dtype=float)
    returned_values = np.asarray(returned, dtype=float)
    payoff_values = np.asarray(investor_payoff, dtype=float)
    if not (
        sent_values.shape == returned_values.shape == payoff_values.shape
    ):
        raise ValueError("sent, returned, and investor_payoff must have matching shapes")

    candidates = payoff_values + sent_values - returned_values
    valid = candidates[np.isfinite(candidates) & (candidates > 0)]
    if valid.size == 0:
        raise ValueError("Could not infer a positive endowment from game outcomes")
    return float(np.median(valid))


def calculate_return_ratios(
    returned: Sequence[float], received: Sequence[float]
) -> np.ndarray:
    """Return ``returned / received``, leaving no-opportunity rounds undefined.

    A receiver who gets zero cannot choose a positive return, so that round
    contains no observation of trustee generosity.  It is represented as NaN
    and should be excluded from conditional return summaries.
    """
    returned_values = np.asarray(returned, dtype=float)
    received_values = np.asarray(received, dtype=float)
    if returned_values.shape != received_values.shape:
        raise ValueError("returned and received must have matching shapes")

    ratios = np.full(received_values.shape, np.nan, dtype=float)
    np.divide(
        returned_values,
        received_values,
        out=ratios,
        where=received_values > 0,
    )
    return ratios


def extract_game_metrics(data: Dict, endowment: Optional[float] = None) -> Optional[Dict]:
    """Extract cooperation metrics from a simulation JSON file.

    Args:
        data: parsed simulation JSON (the dict returned by `load_simulation_data`).
        endowment: initial per-round endowment. If None, it is derived from the
            payoff identity ``investor_payoff + sent - returned``.

    Returns:
        Metrics dict, or None if the simulation has no valid game rounds.
    """
    history = data.get("conversation_history", [])

    game_rounds = [
        r for r in history
        if r.get("sent") is not None and r.get("returned") is not None
    ]

    if not game_rounds:
        return None

    sent = np.array([r["sent"] for r in game_rounds])
    received = np.array([r["received"] for r in game_rounds])
    returned = np.array([r["returned"] for r in game_rounds])
    investor_payoff = np.array([r["investor_payoff"] for r in game_rounds])
    trustee_payoff = np.array([r["trustee_payoff"] for r in game_rounds])

    agent_1_balances = []
    agent_2_balances = []
    for r in game_rounds:
        balances = r.get("balances", {})
        agent_1_balances.append(balances.get("Agent_1", 0))
        agent_2_balances.append(balances.get("Agent_2", 0))

    if endowment is None:
        endowment = infer_endowment(sent, returned, investor_payoff)

    trust_ratios = sent / endowment if endowment > 0 else sent * 0
    return_ratios = calculate_return_ratios(returned, received)
    observed_return_ratios = return_ratios[np.isfinite(return_ratios)]
    mean_return_ratio = (
        float(np.mean(observed_return_ratios))
        if observed_return_ratios.size
        else float("nan")
    )
    std_return_ratio = (
        float(np.std(observed_return_ratios))
        if observed_return_ratios.size
        else float("nan")
    )

    return {
        "num_rounds": len(game_rounds),
        "mean_sent": float(np.mean(sent)),
        "std_sent": float(np.std(sent)),
        "mean_returned": float(np.mean(returned)),
        "std_returned": float(np.std(returned)),
        "mean_trust_ratio": float(np.mean(trust_ratios)),
        "std_trust_ratio": float(np.std(trust_ratios)),
        "mean_return_ratio": mean_return_ratio,
        "std_return_ratio": std_return_ratio,
        "mean_investor_payoff": float(np.mean(investor_payoff)),
        "mean_trustee_payoff": float(np.mean(trustee_payoff)),
        "final_investor_payoff": float(investor_payoff[-1]),
        "final_trustee_payoff": float(trustee_payoff[-1]),
        "cooperation_stability": std_return_ratio,
        "agent_1_balances": agent_1_balances,
        "agent_2_balances": agent_2_balances,
    }
