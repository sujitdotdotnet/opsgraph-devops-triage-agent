"""
devops_graph.py - LangGraph DevOps Log Triage, Ticket/Story & Human Approval Engine.

Demonstrates every core LangGraph capability in a realistic SRE / DevOps workflow:
  1. Nodes & Edges              - Modular 13-node operational pipeline
  2. Custom State & Reducers    - TypedDict with operator.add accumulators (evidence, trace, history)
  3. AI Conditional Routing     - Structured intent router (log triage vs follow-up Q&A vs noise)
  4. Parallel Fan-Out / Fan-In  - 4 concurrent diagnostic checks (Deploys, CMDB, Duplicates, Runbooks/Security)
  5. Cyclic Self-Critique Loop  - AI QA Reviewer scores & sends weak/unsafe tickets back for rewrite
  6. Deterministic Policy Gate  - Plain Python SRE governance rules (Auto-Create vs Human Approval)
  7. Human-in-the-Loop Approval - interrupt() + Command(resume=...) with inline edits, rollback, & revision loop
  8. Durable Checkpointing      - SqliteSaver (survives reruns & restarts) + thread state inspection
"""

from __future__ import annotations

import json
import operator
import os
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Literal, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from devops_data import (
    EXISTING_OPEN_TICKETS,
    RECENT_DEPLOYMENTS,
    SERVICE_CATALOG,
    SRE_RUNBOOKS,
    redact_secrets,
    scan_for_secrets,
)
from llm_config import get_available_providers, get_chat_model

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "devops_triage_state.sqlite")


# ---------------------------------------------------------------------------
# Structured Output Schemas (Pydantic)
# ---------------------------------------------------------------------------
class IntakeRoute(BaseModel):
    intent: Literal["log_triage", "followup_qa", "noise_or_info"] = Field(
        description=(
            "Choose 'log_triage' if the input contains actionable error/warning logs, stack traces, "
            "alerts, or an incident description to triage. "
            "Choose 'noise_or_info' if it is only benign INFO/healthcheck/200 OK logs with no errors or warnings. "
            "Choose 'followup_qa' if the user is asking a question, requesting commands, or chatting about an incident."
        )
    )
    reason: str = Field(description="One concise sentence explaining why this route was chosen.")


class LogTriageSchema(BaseModel):
    service_name: str = Field(
        description="Normalized service name (e.g., checkout-api, payments-worker, auth-gateway, analytics-etl, k8s-ingress, or inferred name)."
    )
    environment: Literal["prod", "staging", "dev", "ci-cd", "unknown"] = Field(
        description="Deployment environment inferred from logs."
    )
    severity: Literal["P1-Critical", "P2-High", "P3-Medium", "P4-Low"] = Field(
        description="Incident severity: P1-Critical (prod outage/5xx/crashloop), P2-High (security leak/degraded prod), P3-Medium (staging/perf warning), P4-Low (minor)."
    )
    incident_type: Literal[
        "outage_crash",
        "performance_latency",
        "security_anomaly",
        "deployment_regression",
        "config_drift",
        "resource_exhaustion",
    ] = Field(description="Primary failure category.")
    ticket_type: Literal["Incident", "Bug", "Tech Debt Story", "Security Advisory"] = Field(
        description="Best Jira/Linear issue type to create."
    )
    error_signature: str = Field(description="Short normalized error fingerprint (max 12 words).")
    blast_radius: Literal["customer_facing", "internal_only", "single_pod", "unknown"] = Field(
        description="Estimated blast radius."
    )
    log_summary: str = Field(description="Concise 2-sentence technical summary of what the logs show.")
    root_cause_hypothesis: str = Field(description="Most likely technical root cause based on the logs.")


class TicketDraftSchema(BaseModel):
    title: str = Field(description="Crisp Jira/Linear ticket title prefixed with [Severity][Service], e.g. [P1][checkout-api] ...")
    priority: Literal["Critical", "High", "Medium", "Low"] = Field(description="Ticket priority.")
    story_points: int = Field(description="Agile story point estimate (1, 2, 3, 5, 8, or 13).")
    labels: List[str] = Field(description="3 to 5 short lowercase labels (e.g. devops, prod, oom, rollback).")
    body_markdown: str = Field(
        description=(
            "Complete engineering-ready Markdown ticket body containing sections: "
            "## Executive Summary & Impact, ## Root Cause & Evidence, "
            "## Immediate Mitigation / Runbook, ## Acceptance Criteria (Given/When/Then checkboxes), "
            "and ## Permanent Remediation Tasks. NEVER include raw secrets or tokens."
        )
    )


class TicketQualityReview(BaseModel):
    score: int = Field(description="Overall engineering quality score from 1 to 10.")
    grounded_in_evidence: bool = Field(description="True if ticket cites parallel findings (deployments, CMDB, runbook).")
    has_actionable_ac: bool = Field(description="True if ticket includes clear, testable Acceptance Criteria.")
    has_mitigation_steps: bool = Field(description="True if ticket includes concrete mitigation or rollback commands.")
    feedback: str = Field(description="One or two crisp sentences describing what is strong or what must be improved.")


# ---------------------------------------------------------------------------
# LangGraph State Schema
# ---------------------------------------------------------------------------
class DevOpsTriageState(TypedDict):
    # Input & conversation memory
    user_input: str
    conversation_history: Annotated[List[Dict[str, str]], operator.add]

    # Routing
    intent: str
    intent_reason: str

    # Structured log triage
    service_name: str
    environment: str
    severity: str
    incident_type: str
    ticket_type: str
    error_signature: str
    blast_radius: str
    log_summary: str
    root_cause_hypothesis: str

    # Parallel fan-out accumulators
    evidence: Annotated[List[Dict[str, str]], operator.add]
    trace: Annotated[List[Dict[str, Any]], operator.add]

    # Extracted correlation signals
    secret_leak_detected: bool
    secret_findings: List[str]
    duplicate_ticket_id: str
    suspect_deployment: str
    matched_runbook: str
    owner_squad: str
    oncall_engineer: str
    slack_channel: str
    rollback_recommended: bool
    correlation_summary: str

    # Draft & QA Review loop
    ticket_title: str
    ticket_priority: str
    ticket_story_points: int
    ticket_labels: List[str]
    ticket_body: str
    review_score: int
    review_feedback: str
    draft_attempts: int
    total_rewrites: Annotated[int, operator.add]

    # Deterministic Policy Gate & Human Approval
    policy_requires_human: bool
    policy_reasons: List[str]
    human_decision: str
    human_feedback: str

    # Final outputs
    final_status: str
    created_ticket: Dict[str, Any]
    assistant_response: str

    # Runtime policy config
    policy_config: Dict[str, Any]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S UTC")


def _trace_entry(node: str, summary: str, status: str = "ok", duration_ms: int = 0) -> Dict[str, Any]:
    return {
        "time": _now_ts(),
        "node": node,
        "summary": summary,
        "status": status,
        "duration_ms": duration_ms,
    }


def _get_models_from_config(config: RunnableConfig, temperature: float = 0.0, max_tokens: int = 900) -> List[Any]:
    """Return ordered list of (provider_name, chat_model) pairs for primary + fallback."""
    llm_cfg = (config or {}).get("configurable", {}).get("llm_settings", {}) or {}
    providers = get_available_providers(
        preferred_provider=llm_cfg.get("preferred_provider"),
        groq_override=llm_cfg.get("groq_key"),
        deepseek_override=llm_cfg.get("deepseek_key"),
    )
    if not providers:
        # Trigger standard clear RuntimeError from get_chat_model
        get_chat_model(temperature=temperature, max_tokens=max_tokens)
    return [
        (
            p,
            get_chat_model(
                temperature=temperature,
                max_tokens=max_tokens,
                preferred_provider=llm_cfg.get("preferred_provider"),
                groq_override=llm_cfg.get("groq_key"),
                deepseek_override=llm_cfg.get("deepseek_key"),
                force_provider=p,
            ),
        )
        for p in providers
    ]


def _is_provider_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("401", "invalid_api_key", "invalid api key", "authentication", "429", "rate limit", "quota")
    )


def _invoke_text(config: RunnableConfig, prompt: str, temperature: float = 0.0, max_tokens: int = 700) -> str:
    """Invoke chat model text response with automatic provider fallback on 401/429."""
    last_exc: Optional[Exception] = None
    for _, model in _get_models_from_config(config, temperature=temperature, max_tokens=max_tokens):
        try:
            return model.invoke(prompt).content.strip()
        except Exception as exc:
            last_exc = exc
            if _is_provider_error(exc):
                continue
            raise
    if last_exc:
        raise last_exc
    raise RuntimeError("No LLM provider available.")


def _invoke_structured_single(model, schema_cls, prompt: str):
    """Invoke structured output on a single model with JSON-mode fallback."""
    try:
        structured = model.with_structured_output(schema_cls)
        result = structured.invoke(prompt)
        if result is not None:
            return result
    except Exception as exc:
        if _is_provider_error(exc):
            raise

    schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
    json_prompt = (
        f"{prompt}\n\n"
        "IMPORTANT: Return ONLY a valid JSON object (no markdown fences, no commentary) "
        f"strictly matching this JSON schema:\n{schema_json}"
    )
    try:
        structured_json = model.with_structured_output(schema_cls, method="json_mode")
        result = structured_json.invoke(json_prompt)
        if result is not None:
            return result
    except Exception as exc:
        if _is_provider_error(exc):
            raise

    raw = model.invoke(json_prompt).content.strip()
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Could not parse structured JSON for {schema_cls.__name__}: {raw[:300]}")
    return schema_cls.model_validate(json.loads(match.group(0)))


def _invoke_structured(config: RunnableConfig, schema_cls, prompt: str, temperature: float = 0.0, max_tokens: int = 900):
    """Invoke structured output with automatic fallback across configured providers on 401/429."""
    last_exc: Optional[Exception] = None
    for _, model in _get_models_from_config(config, temperature=temperature, max_tokens=max_tokens):
        try:
            return _invoke_structured_single(model, schema_cls, prompt)
        except Exception as exc:
            last_exc = exc
            if _is_provider_error(exc):
                continue
            raise
    if last_exc:
        raise last_exc
    raise RuntimeError("No LLM provider available.")


def _match_service_key(raw_service: str, raw_logs: str) -> str:
    combined = f"{raw_service} {raw_logs}".lower()
    for svc in SERVICE_CATALOG:
        if svc in combined:
            return svc
    return (raw_service or "unknown-service").strip().lower()


# ---------------------------------------------------------------------------
# Graph Nodes
# ---------------------------------------------------------------------------
def intake_router(state: DevOpsTriageState, config: RunnableConfig) -> Dict[str, Any]:
    t0 = time.perf_counter()
    has_prior_incident = bool(state.get("service_name") or state.get("ticket_title"))

    prompt = (
        "You are the intake router for a DevOps Log Triage & Ticket Automation Agent.\n"
        f"Context: Prior incident already exists in this thread = {has_prior_incident}.\n"
        "Classify the user's latest message into one of:\n"
        "- 'log_triage': Contains error/warn/fatal logs, exceptions, alerts, Kubernetes/CI/CD failures, or asks to triage an incident.\n"
        "- 'noise_or_info': Contains ONLY benign INFO/healthcheck/200 OK logs with zero errors, zero warnings, and zero anomalies.\n"
        "- 'followup_qa': A conversational question, request for kubectl/SQL commands, summary, Slack update, or follow-up discussion.\n\n"
        f"User message:\n{state['user_input']}"
    )
    res: IntakeRoute = _invoke_structured(config, IntakeRoute, prompt, temperature=0.0, max_tokens=250)
    ms = int((time.perf_counter() - t0) * 1000)

    return {
        "intent": res.intent,
        "intent_reason": res.reason,
        "conversation_history": [{"role": "user", "content": redact_secrets(state["user_input"])}],
        "trace": [_trace_entry("intake_router", f"Routed to `{res.intent}` — {res.reason}", duration_ms=ms)],
    }


def route_after_intake(state: DevOpsTriageState) -> str:
    return state.get("intent", "log_triage")


def chat_assistant(state: DevOpsTriageState, config: RunnableConfig) -> Dict[str, Any]:
    t0 = time.perf_counter()

    context_bits = []
    if state.get("service_name"):
        context_bits.append(
            f"Active Incident Service: {state['service_name']} ({state.get('environment', 'unknown')}) | "
            f"Severity: {state.get('severity', 'N/A')} | Error: {state.get('error_signature', 'N/A')}"
        )
    if state.get("correlation_summary"):
        context_bits.append(f"Correlation Summary: {state['correlation_summary']}")
    if state.get("matched_runbook"):
        context_bits.append(f"Matched Runbook: {state['matched_runbook']}")
    if state.get("created_ticket"):
        tk = state["created_ticket"]
        context_bits.append(
            f"Created Ticket: {tk.get('ticket_id')} — {tk.get('title')} (Status: {tk.get('status')}, Squad: {tk.get('squad')})"
        )
    elif state.get("ticket_title"):
        context_bits.append(f"Latest Draft Ticket: {state['ticket_title']}")

    history_text = "\n".join(
        f"{m['role'].upper()}: {m['content'][:400]}" for m in state.get("conversation_history", [])[-6:]
    )

    prompt = (
        "You are DevOps Log Triage Agent, a Principal SRE & DevOps Assistant.\n"
        "Answer the engineer's question concisely, practically, and accurately using the incident context below. "
        "Include copy-pasteable CLI commands (kubectl, SQL, git, Slack updates) when helpful. Never output raw secrets.\n\n"
        "--- INCIDENT CONTEXT ---\n"
        + ("\n".join(context_bits) if context_bits else "No active incident triaged yet in this thread.")
        + "\n\n--- RECENT CONVERSATION ---\n"
        + history_text
        + f"\n\nEngineer's question:\n{state['user_input']}"
    )
    reply = _invoke_text(config, prompt, temperature=0.2, max_tokens=700)
    ms = int((time.perf_counter() - t0) * 1000)

    return {
        "final_status": "Answered follow-up question",
        "assistant_response": reply,
        "conversation_history": [{"role": "assistant", "content": reply}],
        "trace": [_trace_entry("chat_assistant", "Answered follow-up using checkpointed incident state", duration_ms=ms)],
    }


def suppress_noise(state: DevOpsTriageState, config: RunnableConfig) -> Dict[str, Any]:
    t0 = time.perf_counter()
    prompt = (
        "These logs were classified as benign operational noise (no errors/warnings/outage).\n"
        "Write a concise 3-bullet SRE response explaining:\n"
        "1. Why no ticket was created (preventing alert fatigue)\n"
        "2. What healthy signals were observed\n"
        "3. One concrete log-router / FluentBit / Datadog filter rule to suppress this noise upstream.\n\n"
        f"Logs:\n{redact_secrets(state['user_input'])}"
    )
    reply = _invoke_text(config, prompt, temperature=0.0, max_tokens=300)
    ms = int((time.perf_counter() - t0) * 1000)

    return {
        "final_status": "Suppressed as benign noise (No ticket created)",
        "assistant_response": f"### Alert Suppressed — Benign Operational Noise\n\n{reply}",
        "conversation_history": [{"role": "assistant", "content": reply}],
        "trace": [_trace_entry("suppress_noise", "Suppressed benign logs — prevented ticket spam", status="suppressed", duration_ms=ms)],
    }


def triage_logs(state: DevOpsTriageState, config: RunnableConfig) -> Dict[str, Any]:
    t0 = time.perf_counter()
    safe_logs = redact_secrets(state["user_input"])

    prompt = (
        "You are an expert SRE Incident Triager. Parse the following DevOps/application logs and extract structured triage metadata.\n"
        "Be accurate about environment (prod/staging/dev/ci-cd), severity (P1-Critical for prod crash/outage/5xx spikes, "
        "P2-High for prod security/secret leak or degraded worker, P3-Medium for staging/perf warnings, P4-Low for minor), "
        "and ticket_type ('Incident' for P1/P2 outages, 'Security Advisory' for secret/auth leaks, 'Tech Debt Story' for perf/deprecation, 'Bug' for defects).\n\n"
        f"Logs:\n{safe_logs}"
    )
    res: LogTriageSchema = _invoke_structured(config, LogTriageSchema, prompt, temperature=0.0, max_tokens=500)
    svc = _match_service_key(res.service_name, safe_logs)
    ms = int((time.perf_counter() - t0) * 1000)

    return {
        "service_name": svc,
        "environment": res.environment,
        "severity": res.severity,
        "incident_type": res.incident_type,
        "ticket_type": res.ticket_type,
        "error_signature": res.error_signature,
        "blast_radius": res.blast_radius,
        "log_summary": res.log_summary,
        "root_cause_hypothesis": res.root_cause_hypothesis,
        # Reset per-incident transient fields cleanly
        "draft_attempts": 0,
        "review_score": 0,
        "review_feedback": "",
        "human_decision": "",
        "human_feedback": "",
        "created_ticket": {},
        "trace": [
            _trace_entry(
                "triage_logs",
                f"Classified `{svc}` ({res.environment}) as **{res.severity}** {res.ticket_type} — `{res.error_signature}`",
                duration_ms=ms,
            )
        ],
    }


# ---------------------------------------------------------------------------
# 4 Parallel Fan-Out Diagnostic Nodes (Execute Concurrently!)
# ---------------------------------------------------------------------------
def check_deployments(state: DevOpsTriageState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    time.sleep(0.35)  # Simulates ArgoCD / GitHub Actions API latency
    svc = state.get("service_name", "").lower()
    env = state.get("environment", "").lower()

    matched = [
        d for d in RECENT_DEPLOYMENTS
        if d["service"] == svc and (env in ("unknown", "") or d["environment"] == env)
    ]
    if not matched:
        matched = [d for d in RECENT_DEPLOYMENTS if d["service"] == svc]

    if matched:
        dep = matched[0]
        is_risky = dep["risk_flag"].startswith("HIGH")
        summary = (
            f"Recent deploy **{dep['version']}** ({dep['deployed_ago']}, commit `{dep['commit']}`) "
            f"via {dep['pipeline']}: {dep['pr']}. Risk: {dep['risk_flag']}"
        )
        suspect = f"{dep['version']} ({dep['commit']} - {dep['pr']})" if is_risky else ""
    else:
        is_risky = False
        summary = f"No recent deployments found for `{svc}` in the last 24h."
        suspect = ""

    ms = int((time.perf_counter() - t0) * 1000)
    return {
        "suspect_deployment": suspect,
        "rollback_recommended": is_risky and state.get("environment") == "prod",
        "evidence": [{"source": "CI/CD Deployments", "status": "ALERT" if is_risky else "OK", "detail": summary}],
        "trace": [_trace_entry("check_deployments", f"[Parallel] {summary[:110]}", status="warn" if is_risky else "ok", duration_ms=ms)],
    }


def check_cmdb(state: DevOpsTriageState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    time.sleep(0.30)  # Simulates Service Catalog / CMDB lookup
    svc = state.get("service_name", "").lower()
    info = SERVICE_CATALOG.get(svc)

    if info:
        squad = info["squad"]
        oncall = info["oncall"]
        slack = info["slack_channel"]
        detail = (
            f"Owner: **{squad}** | On-Call: {oncall} | Tier: {info['tier']} | "
            f"Slack: `{slack}` | Dependencies: {', '.join(info['dependencies'])}"
        )
    else:
        squad = "Platform SRE Triage Pool"
        oncall = "SRE Rotation (@sre-oncall)"
        slack = "#sre-triage"
        detail = f"Service `{svc}` not registered in CMDB; routed to default `{squad}` ({slack})."

    ms = int((time.perf_counter() - t0) * 1000)
    return {
        "owner_squad": squad,
        "oncall_engineer": oncall,
        "slack_channel": slack,
        "evidence": [{"source": "CMDB & Ownership", "status": "INFO", "detail": detail}],
        "trace": [_trace_entry("check_cmdb", f"[Parallel] Mapped to {squad} ({oncall})", duration_ms=ms)],
    }


def check_duplicates(state: DevOpsTriageState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    time.sleep(0.32)  # Simulates Jira / Linear JQL search
    svc = state.get("service_name", "").lower()
    blob = f"{state.get('user_input', '')} {state.get('error_signature', '')}".lower()

    best_match = None
    best_hits = 0
    for tk in EXISTING_OPEN_TICKETS:
        hits = sum(1 for kw in tk["keywords"] if kw in blob)
        if tk["service"] == svc:
            hits += 1
        if hits >= 3 and hits > best_hits:
            best_hits = hits
            best_match = tk

    if best_match:
        dup_id = best_match["ticket_id"]
        detail = (
            f"Potential duplicate found: **{dup_id}** (`{best_match['status']}`, assigned to {best_match['assignee']}) — "
            f"{best_match['title']} (opened {best_match['created']})."
        )
        status = "ALERT"
    else:
        dup_id = ""
        detail = "No matching open duplicate tickets found in Jira/Linear."
        status = "OK"

    ms = int((time.perf_counter() - t0) * 1000)
    return {
        "duplicate_ticket_id": dup_id,
        "evidence": [{"source": "Duplicate Ticket Check", "status": status, "detail": detail}],
        "trace": [_trace_entry("check_duplicates", f"[Parallel] {'Matched ' + dup_id if dup_id else 'No duplicates found'}", status="warn" if dup_id else "ok", duration_ms=ms)],
    }


def check_runbooks_security(state: DevOpsTriageState) -> Dict[str, Any]:
    t0 = time.perf_counter()
    time.sleep(0.35)  # Simulates Runbook KEDB search + DLP secret scanner
    raw_text = state.get("user_input", "")
    blob = f"{raw_text} {state.get('service_name', '')} {state.get('error_signature', '')}".lower()

    # 1. Deterministic secret/PII leakage scan
    secret_hits = scan_for_secrets(raw_text)
    has_secret = len(secret_hits) > 0

    # 2. Runbook matching
    best_rb = None
    best_score = 0
    for rb in SRE_RUNBOOKS:
        score = sum(1 for kw in rb["keywords"] if kw in blob)
        if score > best_score:
            best_score = score
            best_rb = rb

    if best_rb and best_score >= 2:
        rb_text = f"{best_rb['id']}: {best_rb['title']}\n" + "\n".join(best_rb["steps"])
        rb_short = f"Matched **{best_rb['id']}** ({best_rb['title']})"
    else:
        rb_text = "No exact runbook match; follow standard SRE incident diagnostics."
        rb_short = "No exact KEDB runbook match"

    sec_note = (
        f"SECURITY ALERT: Detected exposed credential(s): {', '.join(secret_hits)} — mandatory redaction & key rotation!"
        if has_secret
        else "DLP Scan clean (no exposed secrets or credentials detected)."
    )

    ms = int((time.perf_counter() - t0) * 1000)
    return {
        "secret_leak_detected": has_secret,
        "secret_findings": secret_hits,
        "matched_runbook": rb_text,
        "evidence": [{"source": "Runbooks & Security DLP", "status": "ALERT" if has_secret else "OK", "detail": f"{rb_short}. {sec_note}"}],
        "trace": [
            _trace_entry(
                "check_runbooks_security",
                f"[Parallel] {rb_short} | {'SECRET LEAK DETECTED' if has_secret else 'DLP clean'}",
                status="warn" if has_secret else "ok",
                duration_ms=ms,
            )
        ],
    }


# ---------------------------------------------------------------------------
# Fan-In Correlation Node
# ---------------------------------------------------------------------------
def correlate_and_plan(state: DevOpsTriageState, config: RunnableConfig) -> Dict[str, Any]:
    t0 = time.perf_counter()

    latest_evidence = state.get("evidence", [])[-4:]
    ev_lines = "\n".join(f"- [{e['source']}] ({e['status']}): {e['detail']}" for e in latest_evidence)

    prompt = (
        "You are a Staff SRE correlating parallel diagnostic checks after log triage.\n"
        f"Service: {state['service_name']} | Env: {state['environment']} | Severity: {state['severity']}\n"
        f"Error Signature: {state['error_signature']}\n"
        f"Initial Root Cause Hypothesis: {state['root_cause_hypothesis']}\n\n"
        f"Parallel Investigation Results:\n{ev_lines}\n\n"
        "Write a crisp 3-sentence correlated diagnosis explaining the combined root cause, "
        "whether a recent deployment or duplicate ticket is implicated, and the immediate recommended action. "
        "Never include any raw secret strings."
    )
    correlation = _invoke_text(config, prompt, temperature=0.0, max_tokens=350)
    ms = int((time.perf_counter() - t0) * 1000)

    return {
        "correlation_summary": correlation,
        "trace": [_trace_entry("correlate_and_plan", "Synthesized all 4 parallel investigation branches", duration_ms=ms)],
    }


# ---------------------------------------------------------------------------
# Draft Ticket / Story Node & Cyclic AI Quality Gate
# ---------------------------------------------------------------------------
def draft_ticket(state: DevOpsTriageState, config: RunnableConfig) -> Dict[str, Any]:
    t0 = time.perf_counter()

    attempt = state.get("draft_attempts", 0) + 1
    latest_evidence = state.get("evidence", [])[-4:]
    ev_lines = "\n".join(f"- {e['source']}: {e['detail']}" for e in latest_evidence)

    revision_notes = []
    if state.get("review_feedback"):
        revision_notes.append(f"QA Reviewer Feedback to fix: {state['review_feedback']}")
    if state.get("human_feedback"):
        revision_notes.append(f"Human SRE Revision Instructions (MUST FOLLOW): {state['human_feedback']}")

    prompt = (
        f"You are an expert DevOps/SRE Engineering Lead drafting a production-grade Jira/Linear {state['ticket_type']}.\n"
        f"Service: {state['service_name']} | Environment: {state['environment']} | Severity: {state['severity']}\n"
        f"Owner Squad: {state['owner_squad']} | On-Call: {state['oncall_engineer']} | Slack: {state['slack_channel']}\n"
        f"Error Signature: {state['error_signature']}\n"
        f"Correlated Diagnosis: {state['correlation_summary']}\n"
        f"Matched Runbook:\n{state['matched_runbook']}\n\n"
        f"Parallel Evidence:\n{ev_lines}\n\n"
        "STRICT REQUIREMENTS:\n"
        "1. Title must start with [Severity][service-name], concise and specific.\n"
        "2. Body markdown must include: ## Executive Summary & Impact, ## Root Cause & Evidence, "
        "## Immediate Mitigation / Runbook (with concrete commands/steps), "
        "## Acceptance Criteria (at least 3 testable Given/When/Then checkboxes `- [ ] ...`), "
        "and ## Permanent Remediation Tasks.\n"
        "3. CRITICAL SECURITY RULE: NEVER copy any raw API keys, Bearer tokens, passwords, or secrets. Always use [REDACTED].\n"
    )
    if revision_notes:
        prompt += "\n--- REVISION INSTRUCTIONS ---\n" + "\n".join(revision_notes)

    draft: TicketDraftSchema = _invoke_structured(config, TicketDraftSchema, prompt, temperature=0.1, max_tokens=2000)
    ms = int((time.perf_counter() - t0) * 1000)

    return {
        "ticket_title": draft.title,
        "ticket_priority": draft.priority,
        "ticket_story_points": draft.story_points,
        "ticket_labels": draft.labels,
        "ticket_body": draft.body_markdown,
        "draft_attempts": attempt,
        "total_rewrites": 1,
        "trace": [
            _trace_entry(
                "draft_ticket",
                f"Drafted {state['ticket_type']} (Attempt #{attempt}): `{draft.title}`",
                duration_ms=ms,
            )
        ],
    }


def review_ticket(state: DevOpsTriageState, config: RunnableConfig) -> Dict[str, Any]:
    t0 = time.perf_counter()

    # Deterministic DLP guardrail: if the draft accidentally leaked a secret, auto-fail it!
    leaked_in_draft = scan_for_secrets(f"{state.get('ticket_title', '')}\n{state.get('ticket_body', '')}")
    if leaked_in_draft:
        ms = int((time.perf_counter() - t0) * 1000)
        return {
            "review_score": 2,
            "review_feedback": f"SECURITY FAILURE: Draft leaked raw credentials ({', '.join(leaked_in_draft)}). Replace with [REDACTED] immediately.",
            "trace": [
                _trace_entry(
                    "review_ticket",
                    "DLP Guardrail REJECTED draft (Score 2/10) — raw secret detected, forcing rewrite!",
                    status="warn",
                    duration_ms=ms,
                )
            ],
        }

    prompt = (
        "You are a strict SRE & Agile Quality Reviewer grading a drafted Jira/Linear ticket from 1 to 10.\n"
        "Check:\n"
        "1. Does it cite the correlated evidence (deployment/CMDB/runbook/duplicates)?\n"
        "2. Does it have concrete, testable Acceptance Criteria checkboxes?\n"
        "3. Does it include actionable mitigation/rollback steps?\n"
        "4. Is it clean, concise, and free of raw credentials?\n\n"
        f"Title: {state['ticket_title']}\n"
        f"Priority: {state['ticket_priority']} | Story Points: {state['ticket_story_points']}\n\n"
        f"Body:\n{state['ticket_body']}"
    )
    review: TicketQualityReview = _invoke_structured(config, TicketQualityReview, prompt, temperature=0.0, max_tokens=300)
    ms = int((time.perf_counter() - t0) * 1000)

    return {
        "review_score": review.score,
        "review_feedback": review.feedback,
        "trace": [
            _trace_entry(
                "review_ticket",
                f"QA Score: **{review.score}/10** — {review.feedback[:100]}",
                status="ok" if review.score >= 8 else "warn",
                duration_ms=ms,
            )
        ],
    }


def route_after_review(state: DevOpsTriageState) -> str:
    cfg = state.get("policy_config") or {}
    pass_score = int(cfg.get("pass_score", 8))
    max_rewrites = int(cfg.get("max_rewrites", 2))

    # Always force rewrite if a secret leaked and we still have rewrite budget
    if scan_for_secrets(state.get("ticket_body", "")) and state.get("draft_attempts", 1) < max_rewrites + 1:
        return "rewrite"

    if state.get("review_score", 0) >= pass_score:
        return "ready"
    if state.get("draft_attempts", 1) >= max_rewrites:
        return "ready"
    return "rewrite"


# ---------------------------------------------------------------------------
# Deterministic SRE Governance Policy Gate (Plain Python Rules!)
# ---------------------------------------------------------------------------
def policy_gate(state: DevOpsTriageState) -> Dict[str, Any]:
    cfg = state.get("policy_config") or {}
    auto_approve_nonprod_low = bool(cfg.get("auto_approve_nonprod_low", True))
    require_prod_approval = bool(cfg.get("require_prod_approval", True))

    reasons: List[str] = []
    if state.get("severity") in ("P1-Critical", "P2-High"):
        reasons.append(f"High severity incident ({state['severity']})")
    if require_prod_approval and state.get("environment") == "prod":
        reasons.append("Production environment change / incident")
    if state.get("secret_leak_detected"):
        reasons.append(f"Security/DLP alert: exposed {', '.join(state.get('secret_findings', []))}")
    if state.get("duplicate_ticket_id"):
        reasons.append(f"Potential duplicate of open ticket {state['duplicate_ticket_id']}")
    if state.get("rollback_recommended"):
        reasons.append(f"Automated rollback recommended for suspect deploy {state.get('suspect_deployment', '')}")
    if not auto_approve_nonprod_low and not reasons:
        reasons.append("Strict mode enabled: all tickets require human approval")

    requires_human = len(reasons) > 0
    summary = (
        f"Paused for Human Approval ({len(reasons)} policy trigger(s): {'; '.join(reasons[:2])})"
        if requires_human
        else "Passed low-risk non-prod policy -> Auto-Creating ticket"
    )

    return {
        "policy_requires_human": requires_human,
        "policy_reasons": reasons,
        "trace": [
            _trace_entry(
                "policy_gate",
                summary,
                status="warn" if requires_human else "ok",
            )
        ],
    }


def route_after_policy(state: DevOpsTriageState) -> str:
    if state.get("policy_requires_human", True):
        return "human_approval"
    return "auto_create"


# ---------------------------------------------------------------------------
# Human-in-the-Loop Approval Gate (interrupt + Command(resume=...))
# ---------------------------------------------------------------------------
def human_approval(state: DevOpsTriageState) -> Dict[str, Any]:
    """Graph execution PAUSES here and waits for the SRE's decision from Streamlit."""
    decision_payload = interrupt(
        {
            "question": "Review & approve this DevOps ticket/story before publishing to tracker",
            "policy_reasons": state.get("policy_reasons", []),
            "service_name": state.get("service_name", ""),
            "environment": state.get("environment", ""),
            "severity": state.get("severity", ""),
            "ticket_type": state.get("ticket_type", "Incident"),
            "ticket_title": state.get("ticket_title", ""),
            "ticket_priority": state.get("ticket_priority", "High"),
            "ticket_story_points": state.get("ticket_story_points", 3),
            "ticket_labels": state.get("ticket_labels", []),
            "ticket_body": state.get("ticket_body", ""),
            "owner_squad": state.get("owner_squad", ""),
            "oncall_engineer": state.get("oncall_engineer", ""),
            "slack_channel": state.get("slack_channel", ""),
            "review_score": state.get("review_score", 0),
            "review_feedback": state.get("review_feedback", ""),
            "duplicate_ticket_id": state.get("duplicate_ticket_id", ""),
            "suspect_deployment": state.get("suspect_deployment", ""),
            "rollback_recommended": state.get("rollback_recommended", False),
            "secret_leak_detected": state.get("secret_leak_detected", False),
        }
    )

    # Support either structured dict payload (from Streamlit) or simple string (for CLI tests)
    if isinstance(decision_payload, str):
        action = decision_payload.strip().lower()
        edits: Dict[str, Any] = {}
        feedback = ""
    else:
        action = str(decision_payload.get("action", "approve")).strip().lower()
        edits = decision_payload
        feedback = str(decision_payload.get("feedback", "")).strip()

    updates: Dict[str, Any] = {
        "human_decision": action,
        "human_feedback": feedback,
    }

    # Apply any inline human edits to the ticket before publishing
    if edits.get("edited_title"):
        updates["ticket_title"] = str(edits["edited_title"]).strip()
    if edits.get("edited_priority"):
        updates["ticket_priority"] = str(edits["edited_priority"]).strip()
    if edits.get("edited_squad"):
        updates["owner_squad"] = str(edits["edited_squad"]).strip()
    if edits.get("edited_body"):
        updates["ticket_body"] = redact_secrets(str(edits["edited_body"]).strip())

    if action == "revise":
        # Reset draft_attempts so the revision cycle gets a clean pass
        updates["draft_attempts"] = 0
        updates["trace"] = [
            _trace_entry(
                "human_approval",
                f"Human requested AI revision: `{feedback or 'Improve clarity & remediation details'}`",
                status="warn",
            )
        ]
    else:
        updates["trace"] = [
            _trace_entry(
                "human_approval",
                f"Human SRE decision: **{action.upper()}**" + (f" ({feedback})" if feedback else ""),
                status="ok" if action.startswith("approve") else "suppressed",
            )
        ]

    return updates


def route_after_human(state: DevOpsTriageState) -> str:
    decision = state.get("human_decision", "reject")
    if decision == "approve":
        return "create_ticket"
    if decision == "approve_rollback":
        return "create_ticket_and_rollback"
    if decision == "revise":
        return "revise_draft"
    return "reject_and_close"


# ---------------------------------------------------------------------------
# Terminal Action Nodes
# ---------------------------------------------------------------------------
def _build_ticket_record(state: DevOpsTriageState, approval_mode: str, rollback_queued: bool = False) -> Dict[str, Any]:
    prefix = "SEC" if state.get("secret_leak_detected") else ("OPS" if state.get("severity") in ("P1-Critical", "P2-High") else "DEV")
    ticket_id = f"{prefix}-{uuid.uuid4().hex[:4].upper()}"
    return {
        "ticket_id": ticket_id,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "title": redact_secrets(state.get("ticket_title", "")),
        "ticket_type": state.get("ticket_type", "Incident"),
        "severity": state.get("severity", "P3-Medium"),
        "priority": state.get("ticket_priority", "Medium"),
        "service": state.get("service_name", "unknown"),
        "environment": state.get("environment", "unknown"),
        "squad": state.get("owner_squad", "Platform SRE"),
        "oncall": state.get("oncall_engineer", "SRE Rotation"),
        "slack_channel": state.get("slack_channel", "#sre-triage"),
        "story_points": state.get("ticket_story_points", 3),
        "labels": state.get("ticket_labels", []),
        "qa_score": state.get("review_score", 0),
        "approval_mode": approval_mode,
        "rollback_queued": rollback_queued,
        "suspect_deployment": state.get("suspect_deployment", ""),
        "duplicate_ref": state.get("duplicate_ticket_id", ""),
        "status": "Open (Rollback Queued)" if rollback_queued else "Open",
        "body_markdown": redact_secrets(state.get("ticket_body", "")),
    }


def create_ticket(state: DevOpsTriageState) -> Dict[str, Any]:
    mode = "Human Approved" if state.get("policy_requires_human") else "Auto-Created (Low-Risk Policy)"
    record = _build_ticket_record(state, approval_mode=mode, rollback_queued=False)

    pager_note = (
        f" PagerDuty alert dispatched to **{record['oncall']}** & posted to `{record['slack_channel']}`."
        if record["severity"] in ("P1-Critical", "P2-High")
        else f" Posted to `{record['slack_channel']}` backlog."
    )
    msg = (
        f"### Ticket Created: `{record['ticket_id']}` ({mode})\n\n"
        f"**{record['title']}**\n\n"
        f"- **Type:** {record['ticket_type']} | **Severity:** {record['severity']} | **Priority:** {record['priority']} | **Story Points:** {record['story_points']}\n"
        f"- **Owner:** {record['squad']} ({record['oncall']})\n"
        f"- **QA Quality Score:** {record['qa_score']}/10\n\n"
        f"{pager_note}\n\n"
        f"---\n\n{record['body_markdown']}"
    )
    return {
        "final_status": f"Created {record['ticket_id']} ({mode})",
        "created_ticket": record,
        "assistant_response": msg,
        "conversation_history": [{"role": "assistant", "content": f"Created ticket {record['ticket_id']}: {record['title']}"}],
        "trace": [_trace_entry("create_ticket", f"Published `{record['ticket_id']}` ({mode})", status="ok")],
    }


def create_ticket_and_rollback(state: DevOpsTriageState) -> Dict[str, Any]:
    record = _build_ticket_record(state, approval_mode="Human Approved + Rollback", rollback_queued=True)
    dep = state.get("suspect_deployment") or f"latest release on {record['service']}"
    chg_id = f"CHG-{uuid.uuid4().hex[:4].upper()}"
    record["rollback_change_id"] = chg_id

    msg = (
        f"### Ticket Created & Rollback Queued: `{record['ticket_id']}` + `{chg_id}`\n\n"
        f"**{record['title']}**\n\n"
        f"- **Rollback Triggered:** ArgoCD/K8s rollout undo queued for **{dep}** (`{chg_id}`)\n"
        f"- **Command Executed (Simulated):** `kubectl rollout undo deployment/{record['service']} -n {record['environment']}`\n"
        f"- **Incident Bridge:** Paged **{record['oncall']}** in `{record['slack_channel']}`\n\n"
        f"---\n\n{record['body_markdown']}"
    )
    return {
        "final_status": f"Created {record['ticket_id']} & Queued Rollback {chg_id}",
        "created_ticket": record,
        "assistant_response": msg,
        "conversation_history": [{"role": "assistant", "content": f"Created {record['ticket_id']} and queued rollback {chg_id}."}],
        "trace": [_trace_entry("create_ticket_and_rollback", f"Published `{record['ticket_id']}` + queued rollback `{chg_id}`", status="ok")],
    }


def reject_and_close(state: DevOpsTriageState) -> Dict[str, Any]:
    reason = state.get("human_feedback") or (
        f"Linked to existing ticket {state['duplicate_ticket_id']}"
        if state.get("duplicate_ticket_id")
        else "Dismissed by SRE during human review"
    )
    msg = (
        f"### Ticket Creation Rejected / Closed by SRE\n\n"
        f"- **Service:** `{state.get('service_name', 'unknown')}` ({state.get('environment', 'unknown')})\n"
        f"- **Reason:** {reason}\n"
        f"- **Action:** No new ticket created; audit record saved in SQLite checkpoint."
    )
    return {
        "final_status": f"Rejected by Human SRE ({reason})",
        "created_ticket": {},
        "assistant_response": msg,
        "conversation_history": [{"role": "assistant", "content": f"Ticket rejected by SRE: {reason}"}],
        "trace": [_trace_entry("reject_and_close", f"Closed without ticket — {reason}", status="suppressed")],
    }


# ---------------------------------------------------------------------------
# Graph Compilation & Checkpointer Factory
# ---------------------------------------------------------------------------
def build_devops_graph(use_sqlite: bool = True):
    """Compile the complete 13-node LangGraph DevOps Triage workflow."""
    builder = StateGraph(DevOpsTriageState)

    # Register all 13 nodes
    builder.add_node("intake_router", intake_router)
    builder.add_node("chat_assistant", chat_assistant)
    builder.add_node("suppress_noise", suppress_noise)
    builder.add_node("triage_logs", triage_logs)
    builder.add_node("check_deployments", check_deployments)
    builder.add_node("check_cmdb", check_cmdb)
    builder.add_node("check_duplicates", check_duplicates)
    builder.add_node("check_runbooks_security", check_runbooks_security)
    builder.add_node("correlate_and_plan", correlate_and_plan)
    builder.add_node("draft_ticket", draft_ticket)
    builder.add_node("review_ticket", review_ticket)
    builder.add_node("policy_gate", policy_gate)
    builder.add_node("human_approval", human_approval)
    builder.add_node("create_ticket", create_ticket)
    builder.add_node("create_ticket_and_rollback", create_ticket_and_rollback)
    builder.add_node("reject_and_close", reject_and_close)

    # 1. Entry & AI Conditional Routing
    builder.add_edge(START, "intake_router")
    builder.add_conditional_edges(
        "intake_router",
        route_after_intake,
        {
            "log_triage": "triage_logs",
            "followup_qa": "chat_assistant",
            "noise_or_info": "suppress_noise",
        },
    )
    builder.add_edge("chat_assistant", END)
    builder.add_edge("suppress_noise", END)

    # 2. Parallel Fan-Out (4 concurrent SRE checks) & Fan-In
    builder.add_edge("triage_logs", "check_deployments")
    builder.add_edge("triage_logs", "check_cmdb")
    builder.add_edge("triage_logs", "check_duplicates")
    builder.add_edge("triage_logs", "check_runbooks_security")

    builder.add_edge("check_deployments", "correlate_and_plan")
    builder.add_edge("check_cmdb", "correlate_and_plan")
    builder.add_edge("check_duplicates", "correlate_and_plan")
    builder.add_edge("check_runbooks_security", "correlate_and_plan")

    # 3. Draft & Cyclic QA Self-Critique Loop
    builder.add_edge("correlate_and_plan", "draft_ticket")
    builder.add_edge("draft_ticket", "review_ticket")
    builder.add_conditional_edges(
        "review_ticket",
        route_after_review,
        {
            "rewrite": "draft_ticket",
            "ready": "policy_gate",
        },
    )

    # 4. Deterministic Policy Gate -> Auto-Create OR Human-in-the-Loop Interrupt
    builder.add_conditional_edges(
        "policy_gate",
        route_after_policy,
        {
            "human_approval": "human_approval",
            "auto_create": "create_ticket",
        },
    )

    # 5. Human Decision Routing (including Human-in-the-Loop Revision Cycle!)
    builder.add_conditional_edges(
        "human_approval",
        route_after_human,
        {
            "create_ticket": "create_ticket",
            "create_ticket_and_rollback": "create_ticket_and_rollback",
            "revise_draft": "draft_ticket",
            "reject_and_close": "reject_and_close",
        },
    )

    builder.add_edge("create_ticket", END)
    builder.add_edge("create_ticket_and_rollback", END)
    builder.add_edge("reject_and_close", END)

    if use_sqlite:
        try:
            conn = sqlite3.connect(DB_PATH, check_same_thread=False)
            checkpointer = SqliteSaver(conn)
        except Exception:
            checkpointer = MemorySaver()
    else:
        checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)


def make_initial_input(user_input: str, policy_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Create a clean turn input payload while letting SqliteSaver preserve thread reducers."""
    return {
        "user_input": user_input,
        "policy_config": policy_config
        or {
            "pass_score": 8,
            "max_rewrites": 2,
            "auto_approve_nonprod_low": True,
            "require_prod_approval": True,
        },
    }


def get_mermaid_source(graph, executed_nodes: Optional[List[str]] = None, paused_node: Optional[str] = None) -> str:
    """Return Mermaid flowchart syntax from the compiled LangGraph, highlighting visited/paused nodes."""
    base = graph.get_graph().draw_mermaid()
    extra_styles = []
    if executed_nodes:
        for node in sorted(set(executed_nodes)):
            if node != paused_node:
                extra_styles.append(f"    style {node} fill:#0f3d2e,stroke:#10b981,stroke-width:2px,color:#ecfdf5")
    if paused_node:
        extra_styles.append(f"    style {paused_node} fill:#451a03,stroke:#f59e0b,stroke-width:3px,color:#fef3c7")
    if extra_styles:
        return base.rstrip() + "\n" + "\n".join(extra_styles) + "\n"
    return base
