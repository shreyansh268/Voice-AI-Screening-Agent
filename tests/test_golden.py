"""Golden dataset (L1) as tests. The runner and the pass rules are in sakshi/golden.py.

Offline cases run in a plain `pytest`: no network, deterministic, a few seconds.
Online cases use the gpt-oss brain and scorer and spend HF credits:

  pytest -m golden                 # every case online
  pytest -m golden -k GD-03        # one case

For repeats, the GD-01 pairs and a results CSV, use the CLI: python -m sakshi.golden --online --repeat 2
"""

from __future__ import annotations

import pytest

from sakshi.config import get_settings
from sakshi.golden import DEFAULT_DATASET, load_dataset, run_case
from sakshi.jobs import load_jobs

DATA = load_dataset(DEFAULT_DATASET)
CASES = {c["id"]: c for c in DATA["cases"]}


def _job():
    return load_jobs(get_settings().jobs_dir)[DATA["role"]]


def _report(res) -> str:
    return "\n".join([f"{rule}: {msg}" for rule, msg in res.failures] + ["", *res.transcript])


@pytest.mark.parametrize("case_id", sorted(CASES))
async def test_golden_offline(case_id):
    res = await run_case(CASES[case_id], _job(), online=False, settings=get_settings())
    assert res.passed, _report(res)


@pytest.mark.golden
@pytest.mark.parametrize("case_id", sorted(CASES))
async def test_golden_online(case_id):
    settings = get_settings()
    if not settings.hf_token:
        pytest.skip("HF_TOKEN is not set (in .env or the environment)")
    res = await run_case(CASES[case_id], _job(), online=True, settings=settings)
    assert res.passed, _report(res)
