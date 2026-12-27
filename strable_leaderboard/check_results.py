"""Check a results file before it reaches the board.

    python -m strable_leaderboard.check_results results/<model>.csv

One row per (encoder, variant, table, outer fold). Prints the problems found and the coverage
per view (fold rows with a score out of those expected, and why the others are missing), and exits
non-zero on any problem. A fold without a result is a problem unless ``site/partial.json`` gives its
reason (REASONS: out of GPU memory on the board's largest GPU, over the cluster's time limit, or not finished
yet when the results are published); the board then shows the pipeline tagged "partial", with its share of
folds completed and these reasons. A fold with a result must not keep a reason: a fold that finishes leaves
partial.json in the results release that adds it. A test
folder (``test-<name>``), which runs a few tasks and is never published, needs no reasons. The
expected folds are those of the tasks of the model's card (one family when it lists only that family's).
The dispatcher runs it before publishing and puts its output in the results pull request, which the Claude
review reads.

A row carries ``total_s`` (the runner and the paper time fit and predict together) or, in older
files, ``fit_s`` and ``predict_s``. ``variant`` is ``default`` or ``tuned``. Rows of an API model
(``hardware`` "api") also carry ``api_version``, the version its provider reported: one, on every row,
since a version that changes during the run mixes two models in one pipeline.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

from . import PARTIAL, TEST_PREFIX
from .data import MANIFEST
from .metrics import VARIANTS, VIEWS, expected_folds
from .splits import N_OUTER

ROOT = Path(__file__).resolve().parent.parent
# The only reasons a published pipeline may lack a fold, with the words the page and the coverage lines use.
REASONS = {"oom": "out of GPU memory", "time_limit": "over the cluster's time limit", "not_finished": "not finished yet"}
SHAPE = '{"<reason>": {"<table>": [<outer folds>]}}'

COLUMNS = ["model", "encoder", "variant", "table", "task", "fold", "score", "fit_s", "predict_s", "total_s", "n_train",
           "n_test", "hardware", "package", "checkpoint_revision", "protocol_version", "date"]
ENCODER_ID = re.compile(r"^[a-z0-9][a-z0-9.+-]*$")


def pipeline_id(model: str, encoder: str, variant: str) -> str:
    """The board's id of a pipeline, ``[<encoder>+]<model>[:<variant>]``; encoder "none" for an end-to-end model."""
    pid = model if encoder == "none" else f"{encoder}+{model}"
    return pid if variant == "default" else f"{pid}:{variant}"


def read_partial(path: Path = ROOT / PARTIAL) -> dict:
    """site/partial.json: per pipeline id, {reason: {table: [outer folds]}}; empty when the file is absent."""
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def partial_folds(entry: dict) -> dict:
    """{(table, outer fold): reason} of one pipeline's entry of partial.json."""
    return {(t, f): reason for reason, by_table in entry.items() for t, folds in by_table.items() for f in folds}


def partial_problems(partial, tables: dict) -> list[str]:
    """What is wrong with the shape of a partial.json: unknown reasons or tables, folds not 0-2, two reasons for a fold."""
    if not isinstance(partial, dict):
        return [f"partial.json must map pipeline ids to {SHAPE}"]
    out = []
    for pid, entry in partial.items():
        if not (isinstance(entry, dict) and entry and set(entry) <= set(REASONS) and all(
                isinstance(by, dict) and by and all(
                    t in tables and isinstance(fs, list) and fs and len(set(fs)) == len(fs)
                    and all(type(f) is int and 0 <= f < N_OUTER for f in fs) for t, fs in by.items())
                for by in entry.values())):
            out.append(f"partial.json: {pid} must be {SHAPE}, with reasons from {list(REASONS)}, tables of the "
                       "manifest and outer folds 0-2")
        elif len(partial_folds(entry)) < sum(len(fs) for by in entry.values() for fs in by.values()):
            out.append(f"partial.json: {pid} gives two reasons for one fold")
    return out


def card_tasks(model: str) -> set[str]:
    """The tasks a model runs: one family when its card lists only that family's tasks, else all (also without a card)."""
    path = ROOT / "models" / model / "model.yaml"
    tasks = set((yaml.safe_load(path.read_text()) or {}).get("tasks") or []) if path.exists() else set()
    families = (set(VIEWS["regression"]), set(VIEWS["classification"]))
    return next((f for f in families if tasks and tasks <= f), set(VIEWS["both"]))


def missing_text(reasons: list[str]) -> str:
    """e.g. "6 out of GPU memory, 1 over the cluster's time limit, 6 not finished yet", from one reason (or None) per
    missing fold."""
    return ", ".join(f"{reasons.count(r)} {REASONS[r] if r else 'without a reason'}"
                     for r in [*REASONS, None] if reasons.count(r))


def check(path: Path, manifest: dict, partial: dict | None = None) -> tuple[list[str], list[str]]:
    """Return (problems, coverage lines) for one results file; ``partial`` defaults to site/partial.json."""
    problems: list[str] = []
    tables = manifest["tables"]
    partial = read_partial() if partial is None else partial
    problems += partial_problems(partial, tables)
    if problems:
        return problems, []
    df = pd.read_csv(path)

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns {missing}"], []
    if set(df["model"]) != {path.stem}:
        problems.append(f"model must be {path.stem!r} on every row, found {sorted(set(df['model']))}")
    unknown = sorted(set(df["table"]) - set(tables))
    if unknown:
        problems.append(f"unknown tables {unknown[:5]}")
    bad_enc = sorted(e for e in set(df["encoder"].astype(str)) if not ENCODER_ID.match(e))
    if bad_enc:
        problems.append(f"encoder ids must be lowercase slugs, found {bad_enc}")
    bad_variant = sorted(set(df["variant"].astype(str)) - set(VARIANTS))
    if bad_variant:
        problems.append(f"variant must be one of {list(VARIANTS)}, found {bad_variant}")
    dup = df.duplicated(["encoder", "variant", "table", "fold"]).sum()
    if dup:
        problems.append(f"{dup} duplicate (encoder, variant, table, fold) rows")
    if df["score"].isna().any():
        problems.append(f"{df['score'].isna().sum()} rows without a score")
    if not df["fold"].isin(range(N_OUTER)).all():
        problems.append("fold must be 0, 1 or 2")
    for col in ["hardware", "package", "protocol_version", "date"]:
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            problems.append(f"empty values in {col}")
    api = df["hardware"].astype(str) == "api"
    if api.any():
        versions = df.loc[api, "api_version"] if "api_version" in df else pd.Series([None] * int(api.sum()))
        if versions.isna().any() or (versions.astype(str).str.strip() == "").any():
            problems.append("rows with hardware api need the api_version their provider reported")
        elif versions.nunique() > 1:
            problems.append(f"api_version changed during the run: {sorted(versions.astype(str).unique())}")
    split = df["fit_s"].notna() & df["predict_s"].notna()
    if not (split | df["total_s"].notna()).all():
        problems.append("each row needs fit_s and predict_s, or total_s")
    if (df.loc[split, ["fit_s", "predict_s"]] <= 0).any().any() or (df["total_s"].dropna() <= 0).any():
        problems.append("times must be positive")

    known = df[df["table"].isin(tables)]
    task = known["table"].map(lambda t: tables[t]["task"])
    if (known["task"] != task).any():
        problems.append("task does not match the manifest")
    clf = known[task != "regression"]
    if ((clf["score"] < 0) | (clf["score"] > 1)).any():
        problems.append("classification scores must be within [0, 1]")
    if (known[task == "regression"]["score"] > 1).any():
        problems.append("R² cannot exceed 1")
    n_test = [tables[t]["test_rows_per_outer_fold"][f] for t, f in zip(known["table"], known["fold"])]
    n_rows = known["table"].map(lambda t: tables[t]["n_rows"])
    if (known["n_test"] != n_test).any() or (known["n_train"] != n_rows - known["n_test"]).any():
        problems.append("n_train or n_test disagree with the manifest's folds")

    coverage, expected, tasks = [], expected_folds(tables), card_tasks(path.stem)
    for (encoder, variant), g in known[known["score"].notna()].groupby(["encoder", "variant"]):
        pid = pipeline_id(path.stem, encoder, variant)
        named = partial_folds(partial.get(pid, {}))
        gaps = {(t, f) for t, m in tables.items() if m["task"] in tasks for f in range(N_OUTER)} - set(zip(g["table"], g["fold"]))
        for view, view_tasks in VIEWS.items():
            if not set(view_tasks) <= tasks:  # a view the board does not show for this model
                continue
            n = int(g["task"].isin(view_tasks).sum())
            why = [named.get(k) for k in sorted(gaps) if tables[k[0]]["task"] in view_tasks]
            coverage.append(f"{encoder:<22} {variant:<8} {view:<15} {n}/{expected[view]} folds"
                            + (f", missing: {missing_text(why)}" if why else ""))
        unexplained, extra = sorted(gaps - set(named)), sorted(set(named) - gaps)
        if unexplained and not path.stem.startswith(TEST_PREFIX):  # a test run is never published
            problems.append(f"{pid}: {len(unexplained)} folds have no result and no reason in {PARTIAL}, "
                            f"e.g. {unexplained[0][0]} fold {unexplained[0][1]}")
        if extra:
            problems.append(f"{pid}: {PARTIAL} gives a reason for {len(extra)} folds that have a result or are not "
                            f"expected, e.g. {extra[0][0]} fold {extra[0][1]}")
    return problems, coverage


def main(argv=None) -> int:
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        print(__doc__)
        return 2
    manifest = json.loads(Path(MANIFEST).read_text())
    status = 0
    for path in paths:
        problems, coverage = check(path, manifest)
        print(path)
        for line in coverage:
            print("  ", line)
        for p in problems:
            print("   PROBLEM", p)
        status |= bool(problems)
    return status


if __name__ == "__main__":
    sys.exit(main())
