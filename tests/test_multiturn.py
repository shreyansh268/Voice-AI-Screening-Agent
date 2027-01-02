"""Multi-turn simulation of the golden set (L2): DeepEval plays each golden case's candidate in its own words,
and the golden pass rules P1-P7 are applied to the call. See sakshi/multiturn.py.

Needs HF_TOKEN and deepeval (`pip install -e ".[eval]"`), and spends credits, so a plain `pytest` skips it:

  pytest -m multiturn -s               # every golden case
  pytest -m multiturn -s -k GD-08      # one case

Set SIM_LOG_DIR to keep each case's transcript, pass rules and metric reasons as JSON. The candidate and the judges
are LLMs: the report says whether the simulated candidate stayed on script, so read a failure with that first.
"""

from __future__ import annotations

import os

import pytest

from sakshi.config import get_settings
from sakshi.golden import DEFAULT_DATASET, load_dataset
from sakshi.jobs import load_jobs

pytestmark = pytest.mark.multiturn

DATA = load_dataset(DEFAULT_DATASET)
CASES = {c["id"]: c for c in DATA["cases"]}


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_golden_multiturn(case_id: str) -> None:
    settings = get_settings()
    if not settings.hf_token:
        pytest.skip("HF_TOKEN is not set (in .env or the environment)")
    multiturn = pytest.importorskip("sakshi.multiturn", reason="deepeval is not installed: pip install -e .[eval]")

    result = multiturn.run_case(CASES[case_id], load_jobs(settings.jobs_dir)[DATA["role"]], settings)
    report = result.report(verbose=True)
    print(report)
    if os.environ.get("SIM_LOG_DIR"):
        multiturn.save(result, os.environ["SIM_LOG_DIR"])
    assert result.passed, report
