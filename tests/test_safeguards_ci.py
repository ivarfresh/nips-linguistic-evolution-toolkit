import hashlib
import json
import subprocess

import pytest
import yaml

from scripts.check_safeguards import BASELINE, check_config, check_launcher, check_output, check_repository, config_signature
from src.llm_settings import LLMSettingsError
from test_llm_request_plan import settings


def configuration(pinned=True):
    class Config:
        config = {"experiment_sets": {"example": {"llm_settings": settings()} if pinned else {}}}

        def get_experiment_combinations(self, name):
            return [{"model": "openai/gpt-5-nano", "template": self.config["experiment_sets"][name].get("template", "rules")}]

    return Config()


def test_frozen_legacy_baseline_and_repository_checks():
    assert hashlib.sha256(BASELINE.read_bytes()).hexdigest() == "ba16683250cb90ef832dfadef2fbdf8db821568cdb9e791613f035c2ca04dae8"
    check_repository()


def test_ci_rejects_new_unpinned_set():
    with pytest.raises(LLMSettingsError):
        check_config(configuration(False), "config/example.yaml", {})


@pytest.mark.parametrize("source_name,target_name", [
    ("experiments_noisy.yaml", "renamed.yaml"),
    ("experiments.yaml", "contains_noisy.yaml"),
])
def test_repository_selects_config_format_from_content(tmp_path, monkeypatch, source_name, target_name):
    from scripts import check_safeguards

    document = yaml.safe_load((check_safeguards.ROOT / "config" / source_name).read_text())
    name = next(iter(document["experiment_sets"]))
    definition = document["experiment_sets"][name]
    definition["llm_settings"] = settings(provider="openrouter", reasoning={"reasoning": {"enabled": False}})
    document["experiment_sets"] = {name: definition}
    document.pop("comparison_sets", None)
    directory = tmp_path / "config"
    directory.mkdir()
    (directory / target_name).write_text(yaml.safe_dump(document))
    monkeypatch.setattr(check_safeguards, "repository_state", lambda root: (set(), {}))
    check_repository(tmp_path, {"configurations": {}, "launchers": {}, "outputs": {}})
    definition.pop("llm_settings")
    (directory / target_name).write_text(yaml.safe_dump(document))
    with pytest.raises(LLMSettingsError, match="no llm_settings"):
        check_repository(tmp_path, {"configurations": {}, "launchers": {}, "outputs": {}})


@pytest.mark.parametrize("keys", [[], ["game_params", "game_parameters"]])
def test_repository_rejects_unknown_or_ambiguous_config_format(tmp_path, monkeypatch, keys):
    from scripts import check_safeguards

    directory = tmp_path / "config"
    directory.mkdir()
    document = {"experiment_sets": {}, **{key: {} for key in keys}}
    (directory / "example.yaml").write_text(yaml.safe_dump(document))
    with pytest.raises(ValueError, match="exactly one"):
        check_repository(tmp_path, {"configurations": {}, "launchers": {}, "outputs": {}})


def test_ci_rejects_changed_legacy_set():
    config = configuration(False)
    baseline = {"config/example.yaml:example": config_signature(config, "example")}
    check_config(config, "config/example.yaml", baseline)
    config.config["experiment_sets"]["example"]["template"] = "different prompt"
    with pytest.raises(LLMSettingsError):
        check_config(config, "config/example.yaml", baseline)


def test_ci_rejects_undeclared_comparison_difference():
    config = configuration()
    config.config["experiment_sets"]["other"] = {"llm_settings": settings(), "template": "different prompt"}
    config.config["comparison_sets"] = {"test": {"experiment_sets": ["example", "other"]}}
    with pytest.raises(ValueError, match="template"):
        check_config(config, "config/example.yaml", {})
    config.config["comparison_sets"]["test"]["allowed_differences"] = {"template": "Prompt is the intervention"}
    check_config(config, "config/example.yaml", {})


def test_ci_rejects_unguarded_launcher(tmp_path):
    path = tmp_path / "launch_example.sh"
    path.write_text("#!/bin/bash\npython3 arbitrary_legacy_script.py\n")
    with pytest.raises(ValueError, match="wrapper"):
        check_launcher(path, tmp_path)


@pytest.mark.parametrize("arguments", ["--allow-legacy", "--config=other.yaml", "--conf other.yaml"])
def test_ci_rejects_ambiguous_launcher_options(tmp_path, arguments):
    path = tmp_path / "launch_example.sh"
    path.write_text(f"set -euo pipefail\nexec python3 experiments/run_noisy_batch.py example {arguments}\n")
    with pytest.raises(ValueError, match="full supported"):
        check_launcher(path, tmp_path)


def test_ci_rejects_missing_output_provenance(tmp_path):
    output = tmp_path / "figure.png"
    output.write_bytes(b"example")
    with pytest.raises(ValueError, match="missing provenance"):
        check_output(tmp_path, [output])


def test_ci_rejects_stale_output_hashes(tmp_path):
    from src.experiment_condition import output_provenance
    from test_experiment_condition import saved_run, write_run

    source = write_run(tmp_path / "input" / "run.json", saved_run())
    directory = tmp_path / "figure"
    directory.mkdir()
    output = directory / "summary.csv"
    output.write_text("initial")
    manifest = directory / "provenance.json"
    manifest.write_text(json.dumps(output_provenance([source], [output])))
    check_output(directory, [output, manifest])
    output.write_text("modified without recomputing provenance")
    with pytest.raises(ValueError, match="hashes"):
        check_output(directory, [output, manifest])


def figure_repo(tmp_path):
    root = tmp_path / "repo"
    (root / "docs/figures").mkdir(parents=True)
    table = root / "table.csv"
    table.write_text("a,b\n1,2\n")
    return root, table, root / "docs/figures/example"


def publish(root, directory, name="figure.png", content=b"image", **sources):
    from analyses._shared import publish_figure

    with publish_figure(directory, root=root, **sources) as out:
        (out / name).write_bytes(content)


def all_files(directory):
    return [path for path in directory.rglob("*") if path.is_file()]


def test_published_figure_passes_and_rerender_stays_valid(tmp_path):
    root, table, directory = figure_repo(tmp_path)
    publish(root, directory, inputs=[table])
    check_output(directory, all_files(directory))
    (directory / "README.md").write_text("notes")
    publish(root, directory, content=b"new version", inputs=[table])
    check_output(directory, all_files(directory))
    assert (directory / "README.md").read_text() == "notes"
    document = json.loads((directory / "provenance.json").read_text())
    assert document["inputs"] == [{"path": "table.csv", "sha256": hashlib.sha256(table.read_bytes()).hexdigest(), "recorded_in": None}]
    (directory / "figure.png").write_bytes(b"edited by hand")
    with pytest.raises(ValueError, match="hashes"):
        check_output(directory, all_files(directory))


def test_published_figure_links_and_checks_the_record_of_its_input(tmp_path):
    root, table, upstream = figure_repo(tmp_path)
    publish(root, upstream, name="decisions.csv", inputs=[table])
    downstream = root / "docs/figures/downstream"
    publish(root, downstream, inputs=[upstream / "decisions.csv"])
    document = json.loads((downstream / "provenance.json").read_text())
    assert document["inputs"][0]["recorded_in"] == "docs/figures/example/provenance.json"
    (upstream / "decisions.csv").write_text("changed")
    with pytest.raises(ValueError, match="regenerate that folder"):
        publish(root, downstream, inputs=[upstream / "decisions.csv"])


def test_failed_or_unsourced_publish_leaves_folder_alone(tmp_path):
    from analyses._shared import publish_figure

    root, table, directory = figure_repo(tmp_path)
    publish(root, directory, inputs=[table])
    before = {path: path.read_bytes() for path in all_files(directory)}
    with pytest.raises(RuntimeError):
        with publish_figure(directory, inputs=[table], root=root) as out:
            (out / "figure.png").write_bytes(b"half finished")
            raise RuntimeError("render failed")
    with pytest.raises(ValueError, match="input changed"):
        with publish_figure(directory, inputs=[table], root=root) as out:
            (out / "figure.png").write_bytes(b"new")
            table.write_text("changed meanwhile")
    with pytest.raises(ValueError, match="made from"):
        publish(root, directory)
    with pytest.raises(ValueError, match="did not make: figure.png"):
        publish(root, directory, name="other.png", inputs=[table])
    with pytest.raises(ValueError, match="directly under"):
        publish(root, directory / "nested", inputs=[table])
    assert {path: path.read_bytes() for path in all_files(directory)} == before


def test_raw_runs_cannot_skip_the_settings_check(tmp_path):
    from test_experiment_condition import saved_run, write_run

    root, table, directory = figure_repo(tmp_path)
    run = write_run(tmp_path / "input" / "run.json", saved_run())
    with pytest.raises(ValueError, match="pass it in runs="):
        publish(root, directory, inputs=[run])
    publish(root, directory, inputs=[table], runs=[run])
    check_output(directory, all_files(directory))
    document = json.loads((directory / "provenance.json").read_text())
    assert document["provenance_version"] == 2 and document["n_runs"] == 1 and len(document["inputs"]) == 1


def test_commit_check_reads_the_commit_and_only_changed_folders(tmp_path):
    from scripts.check_safeguards import commit_output_problems

    root, table, directory = figure_repo(tmp_path)

    def git(*arguments):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.hooksPath=/dev/null",
                        "-c", "commit.gpgsign=false", *arguments], cwd=root, check=True, capture_output=True)

    def problems():
        return commit_output_problems("HEAD", "base", root, {"outputs": {}})

    old = root / "docs/figures/already_on_main"
    old.mkdir()
    (old / "old.png").write_bytes(b"old")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "base")
    git("branch", "base")
    bad = root / "docs/figures/bad"
    bad.mkdir()
    (bad / "bad.png").write_bytes(b"bad")
    publish(root, directory, inputs=[table])
    git("add", "docs/figures/example")
    git("commit", "-qm", "good figure")
    assert problems() == []  # bad/ is only in the working tree
    git("add", "-A")
    git("commit", "-qm", "bad figure")
    assert len(problems()) == 1 and problems()[0].startswith("docs/figures/bad: missing provenance.json")
    git("rm", "-rq", "docs/figures/bad")
    git("commit", "-qm", "remove it")
    assert problems() == []


def test_version3_record_cannot_cite_simulation_output(tmp_path):
    from src.experiment_condition import ConditionMismatchError, validate_output_provenance

    root, table, directory = figure_repo(tmp_path)
    results = root / "data/json/x/run.results.json"
    results.parent.mkdir(parents=True)
    results.write_text("{}")
    with pytest.raises(ValueError, match="simulation output"):
        publish(root, directory, inputs=[results])
    forged = {"provenance_version": 3, "outputs": {"figure.png": "0" * 64},
              "inputs": [{"path": "data/json/x/final.json", "sha256": "0" * 64, "recorded_in": None}]}
    with pytest.raises(ConditionMismatchError, match="simulation output"):
        validate_output_provenance(forged)


def test_commit_check_blocks_a_malformed_record(tmp_path):
    from scripts.check_safeguards import commit_output_problems

    root, _, directory = figure_repo(tmp_path)

    def git(*arguments):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                        "-c", "core.hooksPath=/dev/null", *arguments], cwd=root, check=True, capture_output=True)

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "base")
    git("branch", "base")
    directory.mkdir()
    (directory / "figure.png").write_bytes(b"image")
    (directory / "provenance.json").write_text(json.dumps({"provenance_version": 2, "n_runs": 1, "runs": ["x"]}))
    git("add", "-A")
    git("commit", "-qm", "malformed record")
    problems = commit_output_problems("HEAD", "base", root, {"outputs": {}})
    assert len(problems) == 1 and "malformed" in problems[0]
