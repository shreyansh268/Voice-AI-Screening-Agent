"""Job / rubric definitions loaded from config/jobs/*.yaml.

Two views of a job exist on purpose:
- `Job` (full): used by the scorer and decision engine.
- `InterviewPlan` (no weights, no anchors): the only thing the voice agent is given.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class NoticeGate(BaseModel):
    max_days: int
    must_have: bool = False


class LocationGate(BaseModel):
    allowed: list[str]
    accept_relocation: bool = True
    must_have: bool = True


class CtcGate(BaseModel):
    max_lpa: float
    must_have: bool = False


class Gates(BaseModel):
    notice: NoticeGate
    location: LocationGate
    ctc: CtcGate


class Thresholds(BaseModel):
    shortlist_min: float = 70
    decline_below: float = 50
    core_min_score: float = 2


class Question(BaseModel):
    id: str
    kind: Literal["gate", "open"]
    text: str
    probe_hint: str | None = None
    time_budget_s: int = 90
    weight: float = 0
    core: bool = False
    anchors: dict[int, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> "Question":
        if self.kind == "open":
            if self.weight <= 0:
                raise ValueError(f"{self.id}: open questions need a positive weight")
            if sorted(self.anchors) != [0, 1, 2, 3, 4]:
                raise ValueError(f"{self.id}: anchors must define scores 0..4")
        return self


class InterviewQuestion(BaseModel):
    """What the voice agent may know about a question. No weights, no anchors."""

    id: str
    kind: Literal["gate", "open"]
    text: str
    probe_hint: str | None = None
    time_budget_s: int = 90


class InterviewPlan(BaseModel):
    job_id: str
    title: str  # spoken form
    review_sla_days: int
    questions: list[InterviewQuestion]


class Job(BaseModel):
    id: str
    title: str
    spoken_title: str | None = None
    review_sla_days: int = 3
    gates: Gates
    thresholds: Thresholds = Thresholds()
    questions: list[Question]
    rubric_version: str = ""

    @model_validator(mode="after")
    def _check(self) -> "Job":
        open_q = [q for q in self.questions if q.kind == "open"]
        total = sum(q.weight for q in open_q)
        if abs(total - 100) > 1e-6:
            raise ValueError(f"job {self.id}: open-question weights must sum to 100, got {total}")
        if sum(1 for q in self.questions if q.kind == "gate") != 1:
            raise ValueError(f"job {self.id}: exactly one gate question is required")
        return self

    @property
    def open_questions(self) -> list[Question]:
        return [q for q in self.questions if q.kind == "open"]

    def question(self, qid: str) -> Question:
        return next(q for q in self.questions if q.id == qid)

    def interview_plan(self) -> InterviewPlan:
        return InterviewPlan(
            job_id=self.id,
            title=self.spoken_title or self.title,
            review_sla_days=self.review_sla_days,
            questions=[
                InterviewQuestion(
                    id=q.id, kind=q.kind, text=q.text, probe_hint=q.probe_hint, time_budget_s=q.time_budget_s
                )
                for q in self.questions
            ],
        )


def load_job_text(text: str) -> Job:
    data = yaml.safe_load(text)
    version = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return Job(**data, rubric_version=version)


def load_job(path: Path) -> Job:
    return load_job_text(path.read_text(encoding="utf-8"))


def load_jobs(jobs_dir: Path) -> dict[str, Job]:
    jobs = {}
    for path in sorted(jobs_dir.glob("*.yaml")):
        job = load_job(path)
        jobs[job.id] = job
    return jobs
