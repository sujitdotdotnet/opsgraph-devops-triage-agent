"""
app.py - DevOps Log Triage Agent: Automated Ticket/Story & Human Approval (Streamlit + LangGraph)

Run locally:
    uv run streamlit run app.py

Deploy to Streamlit Community Cloud:
    Main file path: app.py
    Secrets: GROQ_API_KEY or DEEPSEEK_API_KEY in Streamlit Cloud App Settings -> Secrets
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Dict, List, Optional

import streamlit as st
import streamlit.components.v1 as components
from langgraph.types import Command

from devops_data import (
    EXISTING_OPEN_TICKETS,
    RECENT_DEPLOYMENTS,
    SAMPLE_SCENARIOS,
    SERVICE_CATALOG,
    SRE_RUNBOOKS,
    redact_secrets,
)
from devops_graph import build_devops_graph, get_mermaid_source, make_initial_input
from llm_config import get_active_provider, get_model_name

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DevOps Log Triage Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #064e3b 100%);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
        margin: 0 0 0.25rem 0;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #cbd5e1;
        margin: 0;
    }
    .pill {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.25rem;
    }
    .pill-green { background: #064e3b; color: #a7f3d0; border: 1px solid #10b981; }
    .pill-amber { background: #451a03; color: #fde68a; border: 1px solid #f59e0b; }
    .pill-red   { background: #450a0a; color: #fecaca; border: 1px solid #ef4444; }
    .pill-blue  { background: #172554; color: #bfdbfe; border: 1px solid #3b82f6; }
    .pill-slate { background: #1e293b; color: #e2e8f0; border: 1px solid #475569; }
    .approval-box {
        border: 2px solid #f59e0b;
        background: rgba(69, 26, 3, 0.28);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.75rem 0 1rem 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached LangGraph Engine
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_compiled_graph():
    return build_devops_graph(use_sqlite=True)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def _new_thread_id() -> str:
    return f"inc-{uuid.uuid4().hex[:6]}"


def init_session_state():
    if "threads" not in st.session_state:
        first_id = _new_thread_id()
        st.session_state.threads = {
            first_id: {
                "title": "New Triage Session",
                "messages": [],
                "pending_interrupt": None,
                "last_state": {},
            }
        }
        st.session_state.active_thread_id = first_id

    if "created_tickets" not in st.session_state:
        st.session_state.created_tickets = []

    if "stats" not in st.session_state:
        st.session_state.stats = {
            "total_runs": 0,
            "auto_created": 0,
            "human_approved": 0,
            "rollbacks_queued": 0,
            "rejected": 0,
            "noise_suppressed": 0,
        }

    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    if "sidebar_groq_key" not in st.session_state:
        st.session_state.sidebar_groq_key = ""
    if "sidebar_deepseek_key" not in st.session_state:
        st.session_state.sidebar_deepseek_key = ""
    if "preferred_provider" not in st.session_state:
        st.session_state.preferred_provider = "Auto"


init_session_state()


def get_active_thread() -> Dict[str, Any]:
    tid = st.session_state.active_thread_id
    if tid not in st.session_state.threads:
        st.session_state.threads[tid] = {
            "title": "New Triage Session",
            "messages": [],
            "pending_interrupt": None,
            "last_state": {},
        }
    return st.session_state.threads[tid]


def get_llm_settings() -> Dict[str, Any]:
    pref = st.session_state.preferred_provider
    return {
        "preferred_provider": None if pref == "Auto" else pref,
        "groq_key": st.session_state.sidebar_groq_key.strip() or None,
        "deepseek_key": st.session_state.sidebar_deepseek_key.strip() or None,
    }


def build_run_config(thread_id: str) -> Dict[str, Any]:
    return {
        "configurable": {
            "thread_id": thread_id,
            "llm_settings": get_llm_settings(),
        }
    }


def render_mermaid(mermaid_code: str, height: int = 560):
    """Render interactive Mermaid flowchart via Mermaid.js inside Streamlit."""
    safe_code = mermaid_code.replace("\\", "\\\\").replace("`", "\\`").replace("$", "\\$")
    html = f"""
    <div style="background:#0b1220; border:1px solid #334155; border-radius:12px; padding:12px; overflow:auto;">
      <div class="mermaid" style="display:flex; justify-content:center;">
{mermaid_code}
      </div>
    </div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{
        startOnLoad: true,
        theme: 'dark',
        securityLevel: 'loose',
        flowchart: {{ curve: 'basis', htmlLabels: true }}
      }});
    </script>
    """
    _ = safe_code
    if hasattr(st, "iframe"):
        st.iframe(html, width="stretch", height=height)
    else:
        components.html(html, height=height, scrolling=True)


# ---------------------------------------------------------------------------
# Graph Execution Helpers
# ---------------------------------------------------------------------------
def _record_terminal_outcome(result: Dict[str, Any], thread: Dict[str, Any]):
    """Update ticket board & metrics when a LangGraph run reaches END."""
    intent = result.get("intent", "")
    ticket = result.get("created_ticket") or {}

    if ticket and ticket.get("ticket_id"):
        existing_ids = {t["ticket_id"] for t in st.session_state.created_tickets}
        if ticket["ticket_id"] not in existing_ids:
            st.session_state.created_tickets.insert(0, ticket)
            if ticket.get("rollback_queued"):
                st.session_state.stats["rollbacks_queued"] += 1
                st.session_state.stats["human_approved"] += 1
            elif "Human" in ticket.get("approval_mode", ""):
                st.session_state.stats["human_approved"] += 1
            else:
                st.session_state.stats["auto_created"] += 1
    elif intent == "noise_or_info":
        st.session_state.stats["noise_suppressed"] += 1
    elif result.get("human_decision") == "reject":
        st.session_state.stats["rejected"] += 1

    # Update thread title once service/severity is known
    if result.get("service_name") and result.get("severity"):
        thread["title"] = f"{result['severity'].split('-')[0]} | {result['service_name']}"
    elif intent == "noise_or_info" and thread["title"] == "New Triage Session":
        thread["title"] = "Noise Suppressed"


def run_user_turn(user_text: str, policy_config: Dict[str, Any]):
    graph = get_compiled_graph()
    tid = st.session_state.active_thread_id
    thread = get_active_thread()

    # Show redacted user message immediately in chat history
    thread["messages"].append({"role": "user", "content": redact_secrets(user_text)})
    st.session_state.stats["total_runs"] += 1

    config = build_run_config(tid)
    payload = make_initial_input(user_text, policy_config=policy_config)

    with st.spinner("Running LangGraph DevOps Triage Pipeline (AI Routing -> 4 Parallel Checks -> QA Loop -> Policy Gate)..."):
        result = graph.invoke(payload, config)

    thread["last_state"] = result

    if "__interrupt__" in result:
        req = result["__interrupt__"][0].value
        thread["pending_interrupt"] = req
        summary_msg = (
            f"### Human Approval Required — `{req['service_name']}` ({req['environment']})\n\n"
            f"- **Severity:** `{req['severity']}` | **Drafted Type:** `{req['ticket_type']}` | **QA Score:** `{req['review_score']}/10`\n"
            f"- **Owner Squad:** {req['owner_squad']} ({req['oncall_engineer']})\n"
            f"- **Policy Triggers:** {'; '.join(req.get('policy_reasons', []))}\n\n"
            f"The LangGraph workflow is **paused at the `human_approval` checkpoint**. "
            f"Review, optionally edit, and choose an action in the **Approval Gate** below."
        )
        thread["messages"].append(
            {
                "role": "assistant",
                "content": summary_msg,
                "evidence": result.get("evidence", [])[-4:],
                "triage_meta": {
                    "service": result.get("service_name"),
                    "environment": result.get("environment"),
                    "severity": result.get("severity"),
                    "qa_score": result.get("review_score"),
                    "draft_attempts": result.get("draft_attempts"),
                },
            }
        )
        if result.get("service_name") and result.get("severity"):
            thread["title"] = f"[WAIT] {result['severity'].split('-')[0]} | {result['service_name']}"
    else:
        thread["pending_interrupt"] = None
        _record_terminal_outcome(result, thread)
        assistant_msg = result.get("assistant_response") or result.get("final_status") or "Workflow completed."
        thread["messages"].append(
            {
                "role": "assistant",
                "content": assistant_msg,
                "evidence": result.get("evidence", [])[-4:] if result.get("intent") == "log_triage" else [],
                "triage_meta": (
                    {
                        "service": result.get("service_name"),
                        "environment": result.get("environment"),
                        "severity": result.get("severity"),
                        "qa_score": result.get("review_score"),
                        "draft_attempts": result.get("draft_attempts"),
                    }
                    if result.get("intent") == "log_triage"
                    else None
                ),
            }
        )


def resume_human_decision(resume_payload: Dict[str, Any]):
    graph = get_compiled_graph()
    tid = st.session_state.active_thread_id
    thread = get_active_thread()
    config = build_run_config(tid)

    action = resume_payload.get("action", "approve")
    spinner_text = (
        "Looping back to AI Draft & QA Review with your revision instructions..."
        if action == "revise"
        else f"Resuming paused LangGraph checkpoint with decision: {action.upper()}..."
    )

    with st.spinner(spinner_text):
        result = graph.invoke(Command(resume=resume_payload), config)

    thread["last_state"] = result

    if "__interrupt__" in result:
        # Human asked for a revision; graph looped through draft_ticket -> review_ticket -> policy_gate -> human_approval again!
        req = result["__interrupt__"][0].value
        thread["pending_interrupt"] = req
        thread["messages"].append(
            {
                "role": "assistant",
                "content": (
                    f"### Ticket Revised & Re-Scored (`{req['review_score']}/10`)\n\n"
                    f"Applied your feedback: *\"{resume_payload.get('feedback', '')}\"*. "
                    f"The workflow looped back through `draft_ticket` -> `review_ticket` -> `policy_gate` "
                    f"and is paused again for your final sign-off below."
                ),
            }
        )
    else:
        thread["pending_interrupt"] = None
        _record_terminal_outcome(result, thread)
        thread["messages"].append(
            {
                "role": "assistant",
                "content": result.get("assistant_response") or result.get("final_status") or "Done.",
            }
        )


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛡️ DevOps Log Triage Agent")
    st.caption("LangGraph SRE Logs Triage & Ticket Copilot")

    # 1. Provider & Secrets Status
    st.session_state.preferred_provider = st.selectbox(
        "LLM Provider",
        ["Auto", "DeepSeek", "Groq"],
        index=["Auto", "DeepSeek", "Groq"].index(st.session_state.preferred_provider),
        help="Auto uses the primary configured secret and automatically falls back if a key returns 401/429.",
    )
    active_provider = get_active_provider(
        preferred_provider=None if st.session_state.preferred_provider == "Auto" else st.session_state.preferred_provider,
        groq_override=st.session_state.sidebar_groq_key,
        deepseek_override=st.session_state.sidebar_deepseek_key,
    )
    if active_provider != "none":
        st.success(f"Active LLM: **{active_provider}** (`{get_model_name(active_provider)}`)")
    else:
        st.error("No API key found. Add `GROQ_API_KEY` or `DEEPSEEK_API_KEY` in Streamlit Secrets or below.")

    with st.expander("🔑 Override API Keys (Session Only)", expanded=(active_provider == "none")):
        st.session_state.sidebar_groq_key = st.text_input(
            "Groq API Key (session-only)",
            value=st.session_state.sidebar_groq_key,
            type="password",
            placeholder="gsk_... (or set in secrets.toml)",
        )
        st.session_state.sidebar_deepseek_key = st.text_input(
            "DeepSeek API Key (session-only)",
            value=st.session_state.sidebar_deepseek_key,
            type="password",
            placeholder="sk-... (or set in secrets.toml)",
        )

    st.divider()

    # 2. Policy Governance Settings
    st.markdown("### ⚙️ SRE Policy Gate Rules")
    auto_approve_nonprod = st.toggle(
        "Auto-create P3/P4 Non-Prod Stories",
        value=True,
        help="When enabled, low-risk staging/dev tickets bypass human approval automatically.",
    )
    require_prod_approval = st.toggle(
        "Require Human Approval for Prod",
        value=True,
        help="Deterministic rule: all production incidents pause for SRE approval.",
    )
    pass_score = st.slider(
        "AI QA Pass Score (Rewrite Loop)",
        min_value=5,
        max_value=10,
        value=8,
        help="Drafts scoring below this automatically loop back for AI rewrite.",
    )
    max_rewrites = st.slider(
        "Max Auto-Rewrite Attempts",
        min_value=1,
        max_value=3,
        value=2,
    )

    policy_config = {
        "auto_approve_nonprod_low": auto_approve_nonprod,
        "require_prod_approval": require_prod_approval,
        "pass_score": pass_score,
        "max_rewrites": max_rewrites,
    }

    st.divider()

    # 3. Checkpointed Incident Threads
    st.markdown("### 🧵 Incident Threads (SQLite)")
    if st.button("➕ New Triage Session", width="stretch", type="primary"):
        nid = _new_thread_id()
        st.session_state.threads[nid] = {
            "title": "New Triage Session",
            "messages": [],
            "pending_interrupt": None,
            "last_state": {},
        }
        st.session_state.active_thread_id = nid
        st.rerun()

    thread_ids = list(st.session_state.threads.keys())
    selected_tid = st.radio(
        "Switch Active Thread",
        options=thread_ids,
        index=thread_ids.index(st.session_state.active_thread_id),
        format_func=lambda tid: f"{tid} — {st.session_state.threads[tid]['title']}",
        label_visibility="collapsed",
    )
    if selected_tid != st.session_state.active_thread_id:
        st.session_state.active_thread_id = selected_tid
        st.rerun()

    st.divider()

    # 4. Log File Upload
    st.markdown("### 📂 Upload Log File")
    uploaded = st.file_uploader("Upload .log / .txt / .json", type=["log", "txt", "json"], label_visibility="collapsed")
    if uploaded is not None:
        if st.button("Triage Uploaded Log File", width="stretch"):
            raw_content = uploaded.read().decode("utf-8", errors="replace")[:6000]
            st.session_state.pending_prompt = f"Triage this uploaded log file ({uploaded.name}):\n\n{raw_content}"
            st.rerun()


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
active_thread = get_active_thread()
pending_interrupt = active_thread.get("pending_interrupt")

st.markdown(
    f"""
    <div class="hero-banner">
      <div class="hero-title">🛡️ DevOps Log Triage Agent — Automated Ticket/Story & Human Approval</div>
      <p class="hero-sub">
        Powered by <strong>LangGraph</strong>: AI Intent Routing · 4-Way Parallel SRE Enrichment · Cyclic AI QA + DLP Guardrail Loop ·
        Deterministic Policy Gate · Human-in-the-Loop Approval & Revision · SQLite Checkpointing
      </p>
      <div style="margin-top:0.55rem;">
        <span class="pill pill-green">Provider: {active_provider}</span>
        <span class="pill pill-blue">Thread: {st.session_state.active_thread_id}</span>
        <span class="pill {'pill-amber' if pending_interrupt else 'pill-slate'}">
          {'⏸️ Waiting for Human Approval' if pending_interrupt else '🟢 Ready for Logs or Follow-Up Q&A'}
        </span>
        <span class="pill pill-slate">Tickets Created: {len(st.session_state.created_tickets)}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_chat, tab_graph, tab_board, tab_env = st.tabs(
    [
        "💬 Ops Triage Chat",
        "🕸️ Live LangGraph & Trace",
        f"🎫 Ticket & Story Board ({len(st.session_state.created_tickets)})",
        "🗄️ DevOps Environment & Features",
    ]
)

# ===========================================================================
# TAB 1: OPS TRIAGE CHAT + HUMAN-IN-THE-LOOP APPROVAL GATE
# ===========================================================================
with tab_chat:
    # One-click Sample Log Scenarios
    with st.expander("⚡ One-Click DevOps Log Scenarios (Try All LangGraph Paths!)", expanded=(len(active_thread["messages"]) == 0)):
        cols = st.columns(len(SAMPLE_SCENARIOS))
        for idx, (name, sc) in enumerate(SAMPLE_SCENARIOS.items()):
            with cols[idx]:
                st.caption(f"**{sc['badge']}**")
                st.write(sc["description"])
                if st.button(
                    f"Run Scenario {idx + 1}",
                    key=f"sample_btn_{idx}",
                    width="stretch",
                    disabled=bool(pending_interrupt),
                ):
                    st.session_state.pending_prompt = sc["logs"]
                    st.rerun()

    # Render Chat History
    if not active_thread["messages"]:
        st.info(
            "Paste raw Kubernetes, Docker, CI/CD, database, or application logs below — or pick a **One-Click DevOps Scenario** above. "
            "After triaging an incident, you can ask follow-up questions in the same chat thread!"
        )

    for msg in active_thread["messages"]:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🛡️"):
            if msg["role"] == "user":
                if "\n" in msg["content"] or "ERROR" in msg["content"] or "WARN" in msg["content"]:
                    st.code(msg["content"], language="log")
                else:
                    st.markdown(msg["content"])
            else:
                meta = msg.get("triage_meta")
                if meta and meta.get("service"):
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Service", meta.get("service", "N/A"))
                    m2.metric("Environment", str(meta.get("environment", "N/A")).upper())
                    m3.metric("Severity", meta.get("severity", "N/A"))
                    m4.metric("QA Score / Drafts", f"{meta.get('qa_score', 0)}/10 ({meta.get('draft_attempts', 1)}x)")

                st.markdown(msg["content"])

                evidence = msg.get("evidence") or []
                if evidence:
                    with st.expander("🔍 4 Parallel SRE Investigation Findings (Executed Concurrently)", expanded=False):
                        ev_cols = st.columns(2)
                        for i, ev in enumerate(evidence):
                            icon = "🚨" if ev["status"] == "ALERT" else ("ℹ️" if ev["status"] == "INFO" else "✅")
                            with ev_cols[i % 2]:
                                st.markdown(f"**{icon} {ev['source']}**")
                                st.caption(ev["detail"])

    # Interactive Human-in-the-Loop Approval Gate (when paused at interrupt())
    if pending_interrupt:
        st.markdown('<div class="approval-box">', unsafe_allow_html=True)
        st.markdown("### ⏸️ Human-in-the-Loop Approval Gate (Graph Paused at Checkpoint)")

        reasons_html = "".join(
            f'<span class="pill pill-amber">⚠️ {r}</span>' for r in pending_interrupt.get("policy_reasons", [])
        )
        st.markdown(reasons_html, unsafe_allow_html=True)

        info_c1, info_c2, info_c3 = st.columns(3)
        info_c1.info(f"**Squad / On-Call:** {pending_interrupt.get('owner_squad')} ({pending_interrupt.get('oncall_engineer')})")
        info_c2.info(f"**AI QA Gate:** Score **{pending_interrupt.get('review_score')}/10** — {pending_interrupt.get('review_feedback')}")
        if pending_interrupt.get("duplicate_ticket_id"):
            info_c3.warning(f"**Duplicate Warning:** Matches open `{pending_interrupt['duplicate_ticket_id']}`")
        elif pending_interrupt.get("suspect_deployment"):
            info_c3.error(f"**Suspect Deploy:** {pending_interrupt['suspect_deployment']}")
        elif pending_interrupt.get("secret_leak_detected"):
            info_c3.error("**Security DLP:** Leaked credential redacted; rotation required!")
        else:
            info_c3.success(f"**Slack Channel:** `{pending_interrupt.get('slack_channel')}`")

        st.markdown("#### ✏️ Review or Edit Draft Ticket Before Publishing")
        ed_c1, ed_c2, ed_c3 = st.columns([3, 1, 1.5])
        edited_title = ed_c1.text_input("Ticket Title", value=pending_interrupt.get("ticket_title", ""), key=f"ed_title_{st.session_state.active_thread_id}")
        prio_options = ["Critical", "High", "Medium", "Low"]
        cur_prio = pending_interrupt.get("ticket_priority", "High")
        edited_priority = ed_c2.selectbox(
            "Priority",
            prio_options,
            index=prio_options.index(cur_prio) if cur_prio in prio_options else 1,
            key=f"ed_prio_{st.session_state.active_thread_id}",
        )
        edited_squad = ed_c3.text_input("Owner Squad", value=pending_interrupt.get("owner_squad", ""), key=f"ed_squad_{st.session_state.active_thread_id}")

        edited_body = st.text_area(
            "Ticket Description & Acceptance Criteria (Markdown)",
            value=pending_interrupt.get("ticket_body", ""),
            height=260,
            key=f"ed_body_{st.session_state.active_thread_id}",
        )

        human_feedback = st.text_input(
            "Reviewer Note / AI Revision Instructions (optional for Approve/Reject; required for Request AI Revision)",
            placeholder="e.g., Add Kubernetes HPA checks and mention PgBouncer pool cap of 40...",
            key=f"hr_fb_{st.session_state.active_thread_id}",
        )

        b1, b2, b3, b4 = st.columns(4)
        approve_clicked = b1.button("✅ Approve & Create Ticket", type="primary", width="stretch")
        rollback_clicked = b2.button(
            "⏪ Approve + Queue Rollback",
            type="secondary",
            width="stretch",
            help="Creates the incident ticket AND queues an ArgoCD/Kubernetes rollout undo change request.",
        )
        revise_clicked = b3.button(
            "🔄 Request AI Revision",
            width="stretch",
            help="Loops the LangGraph workflow BACK to draft_ticket with your instructions and pauses again!",
        )
        reject_clicked = b4.button("❌ Reject / Suppress", width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        if approve_clicked:
            resume_human_decision(
                {
                    "action": "approve",
                    "edited_title": edited_title,
                    "edited_priority": edited_priority,
                    "edited_squad": edited_squad,
                    "edited_body": edited_body,
                    "feedback": human_feedback,
                }
            )
            st.rerun()
        elif rollback_clicked:
            resume_human_decision(
                {
                    "action": "approve_rollback",
                    "edited_title": edited_title,
                    "edited_priority": edited_priority,
                    "edited_squad": edited_squad,
                    "edited_body": edited_body,
                    "feedback": human_feedback,
                }
            )
            st.rerun()
        elif revise_clicked:
            if not human_feedback.strip():
                st.warning("Please enter revision instructions above before clicking **Request AI Revision**.")
            else:
                resume_human_decision({"action": "revise", "feedback": human_feedback.strip()})
                st.rerun()
        elif reject_clicked:
            resume_human_decision({"action": "reject", "feedback": human_feedback.strip() or "Dismissed by SRE reviewer"})
            st.rerun()

    # Handle pending one-click prompt or uploaded file
    if st.session_state.pending_prompt:
        queued_prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        if active_provider == "none":
            st.error("Please configure a Groq or DeepSeek API key in Streamlit Secrets or the sidebar first.")
        else:
            try:
                run_user_turn(queued_prompt, policy_config)
                st.rerun()
            except Exception as exc:
                st.error(f"Workflow execution error: {exc}")

    # Chat Input
    prompt_placeholder = (
        "Complete the Human Approval Gate above before sending another message..."
        if pending_interrupt
        else "Paste raw logs/stack traces to triage, or ask a follow-up question (e.g., 'Give me the kubectl rollback commands')..."
    )
    user_input = st.chat_input(prompt_placeholder, disabled=bool(pending_interrupt))
    if user_input:
        if active_provider == "none":
            st.error("Please configure a Groq or DeepSeek API key in Streamlit Secrets or the sidebar first.")
        else:
            try:
                run_user_turn(user_input, policy_config)
                st.rerun()
            except Exception as exc:
                st.error(f"Workflow execution error: {exc}")


# ===========================================================================
# TAB 2: LIVE LANGGRAPH WORKFLOW DIAGRAM & EXECUTION TRACE
# ===========================================================================
with tab_graph:
    graph = get_compiled_graph()
    last_state = active_thread.get("last_state") or {}
    trace_items = last_state.get("trace", [])
    executed_nodes = [t["node"] for t in trace_items]
    paused_node = "human_approval" if pending_interrupt else None

    g_col, t_col = st.columns([1.25, 1])

    with g_col:
        st.markdown("### 🕸️ Live Compiled LangGraph Topology")
        st.caption("Green = executed in this thread · Amber = currently paused waiting for human approval")
        mermaid_src = get_mermaid_source(graph, executed_nodes=executed_nodes, paused_node=paused_node)
        render_mermaid(mermaid_src, height=620)
        with st.expander("View Raw Mermaid Definition"):
            st.code(mermaid_src, language="mermaid")

    with t_col:
        st.markdown("### ⏱️ Node-by-Node Execution Trace")
        if not trace_items:
            st.info("Run any scenario or paste logs in **Ops Triage Chat** to watch the live node execution trace.")
        else:
            for idx, item in enumerate(trace_items, start=1):
                icon = "🟡" if item["status"] == "warn" else ("⚪" if item["status"] == "suppressed" else "🟢")
                dur = f" ({item['duration_ms']}ms)" if item.get("duration_ms") else ""
                st.markdown(f"**{idx}. {icon} `{item['node']}`** `{item['time']}`{dur}  \n{item['summary']}")

        st.divider()
        st.markdown("### 💾 Live SQLite Checkpoint Inspector")
        try:
            snap = graph.get_state(build_run_config(st.session_state.active_thread_id))
            next_nodes = list(snap.next) if snap and snap.next else ["END / Idle"]
            st.write(f"**Thread ID:** `{st.session_state.active_thread_id}` | **Next Scheduled Node(s):** `{', '.join(next_nodes)}`")
            if snap and snap.values:
                preview = {
                    "intent": snap.values.get("intent"),
                    "service_name": snap.values.get("service_name"),
                    "environment": snap.values.get("environment"),
                    "severity": snap.values.get("severity"),
                    "review_score": snap.values.get("review_score"),
                    "draft_attempts": snap.values.get("draft_attempts"),
                    "total_rewrites": snap.values.get("total_rewrites"),
                    "policy_requires_human": snap.values.get("policy_requires_human"),
                    "human_decision": snap.values.get("human_decision"),
                    "final_status": snap.values.get("final_status"),
                }
                st.json(preview)
            else:
                st.caption("No checkpoint saved for this thread yet.")
        except Exception as exc:
            st.caption(f"Checkpoint preview unavailable: {exc}")


# ===========================================================================
# TAB 3: TICKET & STORY BOARD (JIRA / LINEAR TRACKER SIMULATION)
# ===========================================================================
with tab_board:
    st.markdown("### 🎫 Automated Ticket & Agile Story Board")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tickets Created", len(st.session_state.created_tickets))
    k2.metric("Auto-Created", st.session_state.stats["auto_created"])
    k3.metric("Human Approved", st.session_state.stats["human_approved"])
    k4.metric("Rollbacks Queued", st.session_state.stats["rollbacks_queued"])
    k5.metric("Noise Suppressed", st.session_state.stats["noise_suppressed"])

    st.divider()

    if not st.session_state.created_tickets:
        st.info("No new tickets created yet. Triage a log scenario in **Ops Triage Chat** to populate the board!")
    else:
        dl_col1, dl_col2 = st.columns([1, 4])
        dl_col1.download_button(
            "⬇️ Export All Tickets (JSON)",
            data=json.dumps(st.session_state.created_tickets, indent=2),
            file_name="devops_triage_tickets.json",
            mime="application/json",
            width="stretch",
        )

        for tk in st.session_state.created_tickets:
            sev = tk.get("severity", "P3-Medium")
            badge_color = "🔴" if "P1" in sev else ("🟠" if "P2" in sev else "🟢")
            with st.expander(
                f"{badge_color} **{tk['ticket_id']}** | {tk['title']}  —  *{tk['approval_mode']}*",
                expanded=True,
            ):
                tc1, tc2, tc3, tc4 = st.columns(4)
                tc1.write(f"**Type:** {tk['ticket_type']}")
                tc2.write(f"**Priority:** {tk['priority']} ({tk['story_points']} pts)")
                tc3.write(f"**Owner:** {tk['squad']}")
                tc4.write(f"**Status:** {tk['status']}")
                if tk.get("rollback_change_id"):
                    st.warning(f"Rollback Change Request Queued: `{tk['rollback_change_id']}` for `{tk.get('suspect_deployment')}`")
                st.caption(f"Labels: {', '.join(tk.get('labels', []))} | QA Score: {tk.get('qa_score')}/10 | Created: {tk['created_at']}")
                st.markdown(tk["body_markdown"])
                st.download_button(
                    f"📄 Download {tk['ticket_id']}.md",
                    data=f"# {tk['ticket_id']}: {tk['title']}\n\n{tk['body_markdown']}",
                    file_name=f"{tk['ticket_id']}.md",
                    mime="text/markdown",
                    key=f"dl_{tk['ticket_id']}",
                )

    st.divider()
    st.markdown("#### 📌 Pre-Existing Open Tickets (Queried by Duplicate Detection Node)")
    st.dataframe(EXISTING_OPEN_TICKETS, width="stretch", hide_index=True)


# ===========================================================================
# TAB 4: SIMULATED DEVOPS ENVIRONMENT & LANGGRAPH FEATURE MAP
# ===========================================================================
with tab_env:
    st.markdown("### 🧠 Mission 6 LangGraph Features Used in DevOps Log Triage Agent")
    feature_map = [
        {"LangGraph Concept": "1. Nodes & Edges", "Where Used": "16 modular DevOps nodes wired in StateGraph"},
        {"LangGraph Concept": "2. State & Reducers", "Where Used": "TypedDict + operator.add accumulators for evidence, trace, conversation_history, total_rewrites"},
        {"LangGraph Concept": "3. AI Conditional Routing", "Where Used": "intake_router classifies input -> log_triage vs followup_qa vs noise_or_info"},
        {"LangGraph Concept": "4. Parallel Fan-Out / Fan-In", "Where Used": "4 concurrent checks (CI/CD Deployments, CMDB, Duplicate Tickets, Runbooks & Security DLP) join at correlate_and_plan"},
        {"LangGraph Concept": "5. Cycles & Bounded Loops", "Where Used": "draft_ticket <-> review_ticket self-critique + DLP secret-leak guardrail loop (bounded by max_rewrites)"},
        {"LangGraph Concept": "6. Deterministic Policy Gate", "Where Used": "Plain Python SRE governance rules route P3/P4 non-prod -> Auto-Create, and Prod/P1/P2/Duplicates/Security -> Human Approval"},
        {"LangGraph Concept": "7. Human-in-the-Loop (interrupt)", "Where Used": "human_approval pauses via interrupt() and resumes via Command(resume=...) with Inline Edits, Rollback, Reject, or Human Revision Loop"},
        {"LangGraph Concept": "8. Durable Checkpointing", "Where Used": "SqliteSaver persists incident state, multi-turn Q&A context, and paused approvals across Streamlit reruns"},
    ]
    st.dataframe(feature_map, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🚀 Recent CI/CD Deployments (ArgoCD / GitHub Actions)")
        st.dataframe(RECENT_DEPLOYMENTS, width="stretch", hide_index=True)
    with c2:
        st.markdown("#### 🏢 Service Catalog / CMDB")
        cmdb_rows = [{"service": k, **v} for k, v in SERVICE_CATALOG.items()]
        st.dataframe(cmdb_rows, width="stretch", hide_index=True)

    st.markdown("#### 📘 SRE Runbooks & Known Error Database (KEDB)")
    for rb in SRE_RUNBOOKS:
        with st.expander(f"{rb['id']} — {rb['title']}"):
            st.markdown("\n".join(rb["steps"]))
