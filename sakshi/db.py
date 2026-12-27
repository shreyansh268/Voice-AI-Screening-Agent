"""Persistence (SQLAlchemy 2.0). SQLite by default; set DATABASE_URL for Postgres."""

from __future__ import annotations

import secrets
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class JobVersion(Base):
    """Immutable snapshot of a job + rubric. Every score points at the version it was scored with."""

    __tablename__ = "job_versions"
    __table_args__ = (UniqueConstraint("job_id", "rubric_version"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[str] = mapped_column(String(64), index=True)
    rubric_version: Mapped[str] = mapped_column(String(32))
    title: Mapped[str] = mapped_column(String(200))
    config: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Candidate(Base):
    __tablename__ = "candidates"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(200))
    phone_e164: Mapped[str] = mapped_column(String(20), index=True)
    job_id: Mapped[str] = mapped_column(String(64), index=True)
    # new | calling | screened | shortlisted | hold | declined  (last three only via a recruiter Decision)
    status: Mapped[str] = mapped_column(String(20), default="new")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    calls: Mapped[list["Call"]] = relationship(back_populates="candidate", order_by="Call.created_at")


class Call(Base):
    __tablename__ = "calls"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    token: Mapped[str] = mapped_column(String(64), default=lambda: secrets.token_urlsafe(24))
    candidate_id: Mapped[str] = mapped_column(ForeignKey("candidates.id"), index=True)
    job_version_id: Mapped[int] = mapped_column(ForeignKey("job_versions.id"))
    channel: Mapped[str] = mapped_column(String(20), default="phone")  # phone | sim
    # queued | ringing | in_progress | completed | no_answer | dropped | failed
    status: Mapped[str] = mapped_column(String(20), default="queued")
    attempt_no: Mapped[int] = mapped_column(Integer, default=1)
    provider_request_id: Mapped[str | None] = mapped_column(String(64))
    provider_call_id: Mapped[str | None] = mapped_column(String(64))
    end_reason: Mapped[str | None] = mapped_column(String(40))
    flags: Mapped[list] = mapped_column(JSON, default=list)
    gate_facts: Mapped[dict | None] = mapped_column(JSON)
    quality: Mapped[dict | None] = mapped_column(JSON)
    audio_path: Mapped[str | None] = mapped_column(String(400))
    scoring_status: Mapped[str] = mapped_column(String(20), default="pending")  # pending|running|done|error
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    candidate: Mapped[Candidate] = relationship(back_populates="calls")
    job_version: Mapped[JobVersion] = relationship()
    turns: Mapped[list["Turn"]] = relationship(order_by="Turn.idx", cascade="all, delete-orphan")
    scores: Mapped[list["Score"]] = relationship(order_by="Score.question_id", cascade="all, delete-orphan")
    recommendations: Mapped[list["RecommendationRow"]] = relationship(order_by="RecommendationRow.created_at", cascade="all, delete-orphan")
    decisions: Mapped[list["Decision"]] = relationship(order_by="Decision.created_at", cascade="all, delete-orphan")

    @property
    def recommendation(self) -> "RecommendationRow | None":
        return self.recommendations[-1] if self.recommendations else None

    @property
    def decision(self) -> "Decision | None":
        return self.decisions[-1] if self.decisions else None


class Turn(Base):
    __tablename__ = "turns"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"), index=True)
    idx: Mapped[int] = mapped_column(Integer)
    speaker: Mapped[str] = mapped_column(String(10))
    text: Mapped[str] = mapped_column(Text)
    phase: Mapped[str] = mapped_column(String(20))
    question_id: Mapped[str | None] = mapped_column(String(32))
    kind: Mapped[str] = mapped_column(String(20))
    interrupted: Mapped[bool] = mapped_column(Boolean, default=False)
    t_start: Mapped[float | None] = mapped_column(Float)
    t_end: Mapped[float | None] = mapped_column(Float)


class Score(Base):
    __tablename__ = "scores"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"), index=True)
    question_id: Mapped[str] = mapped_column(String(32))
    value: Mapped[float | None] = mapped_column(Float)  # None = no verifiable quote -> no score
    quote: Mapped[str | None] = mapped_column(Text)
    rationale: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[str] = mapped_column(String(10))
    runs: Mapped[list] = mapped_column(JSON, default=list)
    rubric_version: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class RecommendationRow(Base):
    __tablename__ = "recommendations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"), index=True)
    outcome: Mapped[str] = mapped_column(String(30))
    weighted_score: Mapped[float] = mapped_column(Float)
    reasons: Mapped[list] = mapped_column(JSON)
    flags: Mapped[list] = mapped_column(JSON)
    gate: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Decision(Base):
    """The only thing that changes a candidate's hiring status."""

    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    call_id: Mapped[str] = mapped_column(ForeignKey("calls.id"), index=True)
    recruiter: Mapped[str] = mapped_column(String(100))
    outcome: Mapped[str] = mapped_column(String(20))  # shortlisted | hold | declined
    override_reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AuditEvent(Base):
    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    call_id: Mapped[str | None] = mapped_column(String(36), index=True)
    kind: Mapped[str] = mapped_column(String(40))
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class Database:
    def __init__(self, url: str):
        kwargs = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, **kwargs)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)

    def session(self) -> Session:
        return self.Session()


def audit(s: Session, kind: str, call_id: str | None = None, **payload) -> None:
    s.add(AuditEvent(kind=kind, call_id=call_id, payload=payload))
