"""STRABLE leaderboard: evaluation protocol, splits, metrics and the model contract."""

import re

__version__ = "0.0.1"

# The data every result is computed on. Change the revision only with a minor version bump.
HF_DATASET = "inria-soda/STRABLE-benchmark"
HF_REVISION = "335c0a77595d4a9ddd86f46dc9c3b414f63a09a8"  # 2026-06-11

# The repository, shared by the gate, the dispatcher and the checks.
REPO = "gblayer/strable-leaderboard"
MAINTAINER = "gblayer"
APPROVED, NEEDS = "claude-approved", "needs-maintainer"
OVERLAP = "pretraining-overlap"  # set by the maintainer only: pre-training may include STRABLE tables; never blocks
RUN_API = "run-api"  # set by the maintainer only: starts the run of an API model (hardware: api), never automatic
# Per model folder, {"overlap": true, "evidence": "<url>"}: set by the maintainer, by hand or through the
# OVERLAP label that the dispatcher reads; read by scripts/build_site_data.py for the page's ∩ mark.
FLAGS = "site/flags.json"
# Per pipeline id, the maintainer's one-sentence note (e.g. a detail of how it was run), set by hand;
# read by scripts/build_site_data.py, shown when the pipeline is hovered.
NOTES = "site/notes.json"
# Per pipeline id with folds that have no result, why: {"<id>": {"<reason>": {"<table>": [<outer folds>]}}}, the
# reasons of check_results.REASONS; set by the maintainer by hand. Read by check_results and scripts/build_site_data.py,
# which refuse a pipeline with a fold that has neither a result nor a reason; the page tags these pipelines "partial".
PARTIAL = "site/partial.json"
# What a results pull request commits: the files scripts/build_site_data.py builds, FLAGS, NOTES and PARTIAL.
RESULTS_FILES = ("site/results.json", "site/results.parquet", "site/results_per_fold.parquet",
                 "site/results_per_fold.csv", FLAGS, NOTES, PARTIAL)
SLUG = re.compile(r"^[a-z0-9][a-z0-9.-]*$")  # a model folder name
# Example folders for contributors: the dispatcher never runs them.
EXAMPLES = {"ridge"}
# Folders named test-<name>: the maintainer's test runs of the dispatcher, on a few tasks, never published.
TEST_PREFIX = "test-"
# Folder names only the maintainer adds: the paper's learners, and models she adds herself.
RESERVED = {"ridge", "xgboost", "extratrees", "catboost", "tabpfn-2.5", "tabicl-v2", "realmlp", "tabm", "mambular",
            "contexttab", "tabstar", "tarte", "causilo", "causilo-1.5", "kumo-tabular-small",
            "kumo-tabular-medium", "seldon", "seldon-mini", "inpriora", "tabpfn-4"}
