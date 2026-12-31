# Sakshi: AI voice screening agent

Sakshi phones a candidate's Indian mobile number and runs an 8–10 minute structured screen. She gathers
evidence and does no judging. A separate offline scorer and a deterministic rules engine produce a
**recommendation**, and only a **recruiter's decision** changes a candidate's status.

```
Recruiter console ──▶ Plivo outbound call (+91) ──▶ audio WebSocket (µ-law 8 kHz)
                                                     │
        Silero VAD v5 ─▶ Nemotron 3.5 ASR ─▶ CallScript (state machine) + gpt-oss-20b ─▶ Kokoro TTS
                                                     │ transcript + recording
                                                     ▼
        redact ─▶ gpt-oss scorer ×2 ─▶ quote validator ─▶ gates ─▶ decision rules ─▶ review queue
```

## Design rules enforced in code

| Rule | Where |
|---|---|
| The interviewer never sees the rubric. The agent only gets question text and a probe hint. | [jobs.py](sakshi/jobs.py) `interview_plan()`, test `test_dialog_model_never_sees_rubric` |
| Five fixed questions, **at most one probe each**, with a per-question time budget | [agent/script.py](sakshi/agent/script.py) |
| No evaluative or protected-topic speech. Every generated line goes through a guardrail with a safe fallback. | [agent/guardrails.py](sakshi/agent/guardrails.py) |
| The scorer sees **text only**, after redaction and filler removal. Accent, tone, pauses and noise can't be scored. | [scoring/redactor.py](sakshi/scoring/redactor.py), [scoring/scorer.py](sakshi/scoring/scorer.py) |
| **No quote, no score.** A quote must appear verbatim (after normalization) in what the candidate said. | [scoring/quote_validator.py](sakshi/scoring/quote_validator.py) |
| The decision is plain code, and every outcome lists its reasons | [decision.py](sakshi/decision.py) |
| Poor audio, low or inconsistent scorer confidence, a dropped call, an accommodation, or a human request goes to a person, whatever the score | `HUMAN_FLAGS_PREFIXES` in [decision.py](sakshi/decision.py) |
| Only a recruiter's decision changes status. An override needs a reason. | [web/app.py](sakshi/web/app.py) `/calls/{id}/decision` |
| Rubrics are versioned: a content hash of the job YAML is stored on every score | [jobs.py](sakshi/jobs.py), `JobVersion` in [db.py](sakshi/db.py) |

## Job profiles

Each job is one YAML file in [config/jobs/](config/jobs/) holding gates, thresholds, the questions with weights, and 0–4 anchors.

| File | Role | Weights (Q2–Q5) |
|---|---|---|
| [sdet.yaml](config/jobs/sdet.yaml) | SDET (Software Development Engineer in Test) | 30 / 30 / 25 / 15 |
| [ai-mobile-backend.yaml](config/jobs/ai-mobile-backend.yaml) | AI Mobile App Backend Engineer | 30 / 25 / 30 / 15 |
| [senior-salesforce-qa.yaml](config/jobs/senior-salesforce-qa.yaml) | Senior Salesforce QA Engineer | 30 / 25 / 30 / 15 |

To add a role, copy a YAML file, change `id`, `title`, `spoken_title`, the gates and the questions, and restart the server. The loader rejects a file unless the weights add up to 100 and every open question has anchors 0–4. Thresholds (shortlist ≥ 70, decline < 50, core skill ≥ 2) and gates are starting points, so calibrate them on past hires. The gate values in `ai-mobile-backend.yaml` are placeholders.

## Models (Hugging Face)

| Role | Model | Served by |
|---|---|---|
| VAD | `runanywhere/silero-vad-v5` | local ONNX, CPU |
| STT | `nvidia/nemotron-3.5-asr-streaming-0.6b` | HF Inference Providers (deepinfra; fal-ai also works) |
| Dialog and scorer | `openai/gpt-oss-20b` | HF router `https://router.huggingface.co/v1` |
| TTS | `hexgrad/Kokoro-82M` | HF Inference Providers (deepinfra; fal-ai also works) |

## Setup

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
copy .env.example .env          # then fill in HF_TOKEN (and Plivo values for real calls)
```

## Try it in this order

1. **Unit tests:** `pytest`. These cover the script, gates, quote validation, decision bands, redaction, the audio session, and the console and webhooks.
2. **Model check:** `python scripts/check_models.py`. TTS produces speech, which goes through µ-law phone audio, then VAD, STT and gate extraction, and the script prints each latency.
3. **Simulated screen without a phone:** `python -m sakshi.sim --persona strong`. Other personas are `weak`, `vague`, `overshare`, `reschedule` and `talkover`. Leave out `--persona` to type the answers yourself, or add `--offline` to skip the network.
4. **Console:** `uvicorn sakshi.web.app:app --port 8000`, then open http://localhost:8000.
5. **A real call:**
   - Plivo has to reach your machine over public https. Start a tunnel with `cloudflared tunnel --url http://localhost:8000` and set `PUBLIC_BASE_URL` to the `https://….trycloudflare.com` URL it prints.
   - Quick-tunnel URLs change on every restart. When you restart the tunnel, update `PUBLIC_BASE_URL` and restart the server, or Plivo will reject the call with "answer_url parameter is not valid".
   - Set `PLIVO_AUTH_ID`, `PLIVO_AUTH_TOKEN` and `PLIVO_FROM_NUMBER`. Plivo needs a KYC-approved Indian number to call +91 mobiles.
   - Set `CONSOLE_PASSWORD`, because the console is reachable from the internet once tunnelled.
   - Add yourself as a candidate and click **Call**.

## How a call flows

1. **Placing the call.** **Call** creates a `Call` row with a secret token, starts synthesizing the opening and fixed lines while the phone rings, and places the Plivo call.
2. **Answering.** Plivo hits `/plivo/answer/{id}` and gets `<Stream bidirectional>` XML pointing at `/ws/plivo/{id}`.
3. **The live session** ([agent/session.py](sakshi/agent/session.py)):
   - Every utterance, closed by 700 ms of silence, goes to STT immediately.
   - An answer ends after 1.5 s of silence (0.9 s for gate and confirm replies).
   - Sakshi plays a cached neutral "Okay." straight away, then the script decides what comes next.
   - Speech over the opening line is ignored. Speech over a question barges in and clears the queued audio.
4. **After the call.** The transcript, gate facts, flags, quality metrics and a stereo recording (left channel candidate, right channel Sakshi) are saved, and scoring runs in the background.
5. **Review.** The recruiter opens the call. They see each score with its quote (click to jump in the audio), the recommendation and reasons, and the eligibility facts, and then they record a decision.

## Measured so far (HF providers, from this machine)

- Kokoro TTS: about 1.7 s per sentence uncached. Fixed lines are cached on disk, so repeat calls are instant.
- Nemotron STT: about 2.5 s for a 7 s utterance. On 8 kHz phone audio it heard "Pune" as "Puna" and "lakhs" as "locks". Gate parsing handles both through fuzzy city matching and lakh aliases, and the read-back lets the candidate correct anything left.
- gpt-oss-20b: about 1 s per dialog decision.
- Response time after an answer ends: the ack plays at once, and the next question follows in roughly 2–4 s. That is above the 1.2 s goal. The ways to close the gap: self-host the streaming ASR, or self-host Phonon TTS for streaming audio.

## Not done yet (phase 2+)

- **Real calls work end to end** through Plivo to an Indian mobile number. One early call failed with a carrier "Busy Line" (3010) while ringing, before the answer webhook was ever hit. That was a carrier problem, not an app problem, and calls connected later.
- Retries and a dial queue (no-answer gives up after one attempt), voicemail detection, and Plivo webhook signature checks. Webhooks are protected by an unguessable per-call token for now.
- Recordings aren't encrypted at the application level, so use disk encryption. Audio older than `AUDIO_RETENTION_DAYS` is deleted when the server starts.
- The console transcript shows everything the candidate said, including personal details they volunteered. Only the scorer's input is redacted.
- A fairness dashboard and past-hire calibration (phase 3), and Hindi/Hinglish support (phase 4).
