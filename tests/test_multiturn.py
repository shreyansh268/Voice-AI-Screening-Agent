"""Multi-turn simulation (POC, L2): DeepEval plays the candidate through one full call. See sakshi/multiturn.py.

Needs HF_TOKEN and deepeval (`pip install -e ".[eval]"`), and spends credits, so a plain `pytest` skips it:

  pytest -m multiturn -s

Set SIM_LOG_DIR to keep the transcript, checks and metric reasons as JSON. The candidate and the judges are LLMs,
so read a failure as a finding to look at first: the report says which check or metric failed and why.
"""

from __future__ import annotations

import os

import pytest

from sakshi.config import Settings

pytestmark = pytest.mark.multiturn


def test_piecemeal_facts_then_correction() -> None:
    if not Settings().hf_token:
        pytest.skip("HF_TOKEN is not set (in .env or the environment)")
    multiturn = pytest.importorskip("sakshi.multiturn", reason="deepeval is not installed: pip install -e .[eval]")

    result = multiturn.run_scenario()
    report = result.report()
    print(report)
    if os.environ.get("SIM_LOG_DIR"):
        multiturn.save(result, os.environ["SIM_LOG_DIR"])
    assert result.passed, report
