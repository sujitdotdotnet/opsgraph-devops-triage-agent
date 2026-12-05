"""
devops_data.py - Realistic DevOps operational datasets & sample log incidents.

Provides simulated CMDB service catalog, recent CI/CD deployments, open Jira/Linear
tickets, SRE runbooks, secret-leak scanning, and one-click demo log bundles covering
every path of the LangGraph DevOps Triage workflow.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Simulated CMDB / Service Catalog
# ---------------------------------------------------------------------------
SERVICE_CATALOG: Dict[str, Dict] = {
    "checkout-api": {
        "squad": "Commerce Platform SRE",
        "slack_channel": "#inc-commerce-checkout",
        "tier": "Tier-0 (Revenue Critical)",
        "oncall": "Priya Nair (@pnair)",
        "repo": "github.com/acme-corp/checkout-api",
        "dependencies": ["postgres-orders-primary", "redis-cart-cluster", "payments-worker"],
        "sla": "99.99%",
    },
    "payments-worker": {
        "squad": "Payments & Ledger Squad",
        "slack_channel": "#squad-payments-ops",
        "tier": "Tier-0 (Revenue Critical)",
        "oncall": "Marcus Chen (@mchen)",
        "repo": "github.com/acme-corp/payments-worker",
        "dependencies": ["stripe-webhook-gateway", "kafka-payments-topic", "postgres-ledger"],
        "sla": "99.99%",
    },
    "auth-gateway": {
        "squad": "Identity & Zero-Trust Security",
        "slack_channel": "#sec-auth-alerts",
        "tier": "Tier-0 (Security Critical)",
        "oncall": "Elena Rostova (@erostova)",
        "repo": "github.com/acme-corp/auth-gateway",
        "dependencies": ["redis-session-store", "idp-okta-connector", "vault-kms"],
        "sla": "99.99%",
    },
    "analytics-etl": {
        "squad": "Data Platform Engineering",
        "slack_channel": "#data-pipelines-alerts",
        "tier": "Tier-2 (Internal Analytics)",
        "oncall": "David Kim (@dkim)",
        "repo": "github.com/acme-corp/analytics-etl",
        "dependencies": ["bigquery-warehouse", "airflow-scheduler", "gcs-raw-events"],
        "sla": "99.5%",
    },
    "k8s-ingress": {
        "squad": "Core Cloud Infrastructure",
        "slack_channel": "#infra-k8s-platform",
        "tier": "Tier-0 (Edge Routing)",
        "oncall": "Aisha Patel (@apatel)",
        "repo": "github.com/acme-corp/k8s-platform-gitops",
        "dependencies": ["envoy-edge-proxy", "cert-manager", "coredns"],
        "sla": "99.99%",
    },
}

# ---------------------------------------------------------------------------
# Simulated Recent CI/CD Deployments (ArgoCD / GitHub Actions)
# ---------------------------------------------------------------------------
RECENT_DEPLOYMENTS: List[Dict] = [
    {
        "service": "checkout-api",
        "environment": "prod",
        "version": "v2.18.4",
        "deployed_ago": "14 minutes ago",
        "commit": "a9f3c21",
        "pr": "PR #1842 - Batch cart tax calculation in memory + increase worker concurrency",
        "author": "j.miller",
        "pipeline": "ArgoCD prod-us-east-1",
        "risk_flag": "HIGH — Modified memory buffer size and DB pool max_connections from 40 to 120",
    },
    {
        "service": "auth-gateway",
        "environment": "prod",
        "version": "v4.6.1",
        "deployed_ago": "38 minutes ago",
        "commit": "7b2e904",
        "pr": "PR #911 - Enable verbose JWT debug logging for key rotation diagnostics",
        "author": "s.kapoor",
        "pipeline": "GitHub Actions deploy-prod",
        "risk_flag": "HIGH — Enabled verbose request header logging in prod",
    },
    {
        "service": "payments-worker",
        "environment": "prod",
        "version": "v3.11.0",
        "deployed_ago": "3 days ago",
        "commit": "3c8d112",
        "pr": "PR #1509 - Add exponential backoff to Stripe webhook consumer",
        "author": "m.chen",
        "pipeline": "ArgoCD prod-us-east-1",
        "risk_flag": "LOW — Stable for 72h prior to alert",
    },
    {
        "service": "analytics-etl",
        "environment": "staging",
        "version": "v1.9.2-rc1",
        "deployed_ago": "6 hours ago",
        "commit": "e41a88f",
        "pr": "PR #402 - Upgrade pandas/pyarrow & add daily funnel rollup query",
        "author": "d.kim",
        "pipeline": "GitHub Actions deploy-staging",
        "risk_flag": "LOW — Non-prod staging release",
    },
]

# ---------------------------------------------------------------------------
# Simulated Existing Open Tickets (for Duplicate & Flapping Detection)
# ---------------------------------------------------------------------------
EXISTING_OPEN_TICKETS: List[Dict] = [
    {
        "ticket_id": "OPS-412",
        "service": "payments-worker",
        "title": "[P2][payments-worker] Stripe webhook consumer 504 Gateway Timeout during retry bursts",
        "status": "In Progress",
        "assignee": "Marcus Chen",
        "keywords": ["stripe", "webhook", "504", "timeout", "payments-worker", "retry"],
        "created": "Yesterday 18:20 UTC",
    },
    {
        "ticket_id": "OPS-389",
        "service": "k8s-ingress",
        "title": "[P3][k8s-ingress] TLS handshake warning spikes from legacy mobile clients",
        "status": "Backlog",
        "assignee": "Aisha Patel",
        "keywords": ["tls", "handshake", "cipher", "legacy", "ingress"],
        "created": "4 days ago",
    },
    {
        "ticket_id": "DATA-207",
        "service": "analytics-etl",
        "title": "[P4][analytics-etl] Refactor legacy Spark schema inference job",
        "status": "Open",
        "assignee": "David Kim",
        "keywords": ["spark", "schema inference", "parquet"],
        "created": "2 weeks ago",
    },
]

# ---------------------------------------------------------------------------
# Simulated SRE Runbooks & Known Error Database (KEDB)
# ---------------------------------------------------------------------------
SRE_RUNBOOKS: List[Dict] = [
    {
        "id": "RB-101",
        "title": "Kubernetes OOMKilled (Exit 137) & Postgres Pool Exhaustion Recovery",
        "keywords": ["oomkilled", "137", "crashloopbackoff", "too many connections", "53300", "memory", "checkout-api"],
        "steps": [
            "1. Roll back deployment immediately: `kubectl rollout undo deployment/checkout-api -n prod`",
            "2. Verify pod stability: `kubectl rollout status deployment/checkout-api -n prod`",
            "3. Terminate idle Postgres connections exceeding pool cap via PgBouncer admin console.",
            "4. Capture heap profile before scaling replicas back to baseline.",
        ],
    },
    {
        "id": "RB-204",
        "title": "Secret/Credential Exposure in Application Logs & Key Rotation",
        "keywords": ["bearer", "sk_live", "akia", "secret", "token", "jwt", "unauthorized", "401", "auth-gateway"],
        "steps": [
            "1. Immediately disable verbose debug logging feature flag in prod (`LOG_HEADERS=false`).",
            "2. Revoke and rotate exposed API/JWT signing secrets in HashiCorp Vault.",
            "3. Purge affected log window from Datadog/ELK index to satisfy SOC2 compliance.",
            "4. Add automated log-scrubber middleware & pre-commit secret scanning.",
        ],
    },
    {
        "id": "RB-309",
        "title": "External Webhook 504 Timeout & Dead-Letter Queue (DLQ) Replay",
        "keywords": ["webhook", "504", "timeout", "stripe", "dlq", "payments-worker"],
        "steps": [
            "1. Inspect external provider status page (Stripe API / Webhook latency).",
            "2. Confirm messages are routing cleanly to `kafka-payments-dlq` without data loss.",
            "3. Tune consumer concurrency & circuit breaker threshold before replaying DLQ.",
        ],
    },
    {
        "id": "RB-415",
        "title": "Staging ETL Slow Query & Partition Pruning Optimization",
        "keywords": ["slow query", "deprecation", "partition", "full table scan", "analytics-etl", "staging"],
        "steps": [
            "1. Inspect EXPLAIN plan and add partition filter on `event_date`.",
            "2. Replace deprecated library API call before next minor release.",
            "3. Add query-cost guardrails in staging CI checks.",
        ],
    },
]

# ---------------------------------------------------------------------------
# Secret / Credential Regex Scanner (Deterministic Security Check)
# ---------------------------------------------------------------------------
SECRET_PATTERNS: List[Tuple[str, str]] = [
    ("Stripe/API Live Key", r"\bsk_live_[A-Za-z0-9]{8,}\b"),
    ("AWS Access Key ID", r"\bAKIA[0-9A-Z]{16}\b"),
    ("Bearer Token", r"Authorization:\s*Bearer\s+[A-Za-z0-9\-._~+/]+=*"),
    ("Database Password URI", r"postgres(?:ql)?://[^:\s]+:[^@\s]+@"),
    ("Generic Secret Assignment", r"(?i)(api[_-]?key|client[_-]?secret|password)\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{12,}"),
]


def scan_for_secrets(text: str) -> List[str]:
    """Detect exposed secrets/credentials in raw logs or drafted tickets."""
    findings: List[str] = []
    for label, pattern in SECRET_PATTERNS:
        if re.search(pattern, text or ""):
            findings.append(label)
    return findings


def redact_secrets(text: str) -> str:
    """Redact common secrets before displaying or storing."""
    redacted = text or ""
    redacted = re.sub(r"\bsk_live_[A-Za-z0-9]{8,}\b", "sk_live_[REDACTED]", redacted)
    redacted = re.sub(r"\bAKIA[0-9A-Z]{16}\b", "AKIA[REDACTED]", redacted)
    redacted = re.sub(
        r"(Authorization:\s*Bearer\s+)[A-Za-z0-9\-._~+/]+=*",
        r"\1[REDACTED]",
        redacted,
    )
    redacted = re.sub(
        r"(postgres(?:ql)?://[^:\s]+:)[^@\s]+(@)",
        r"\1[REDACTED]\2",
        redacted,
    )
    return redacted


# ---------------------------------------------------------------------------
# One-Click Sample Scenarios (Covers EVERY LangGraph Path!)
# ---------------------------------------------------------------------------
SAMPLE_SCENARIOS: Dict[str, Dict[str, str]] = {
    "P1 Prod Outage (OOM + DB Pool -> Human Approval & Rollback)": {
        "badge": "P1 PROD -> HUMAN APPROVAL",
        "description": "Triggers parallel deployment correlation (PR #1842), runbook match, QA review loop, and pauses for Human Approval + Rollback.",
        "logs": """2026-12-05T11:14:02Z ERROR [checkout-api] [env=prod] [pod=checkout-api-7d9f8c-x2k9p] sqlalchemy.exc.OperationalError: (psycopg2.OperationalError) FATAL: sorry, too many clients already (SQLSTATE 53300)
2026-12-05T11:14:05Z WARN  [checkout-api] [env=prod] Heap memory usage at 97.8% (1956Mi / 2000Mi) during batch tax calculation
2026-12-05T11:14:09Z FATAL [k8s-kubelet] [env=prod] Container checkout-api terminated: Reason=OOMKilled ExitCode=137 (RestartCount=6, Status=CrashLoopBackOff)
2026-12-05T11:14:15Z ALERT [prometheus] [env=prod] checkout-api HTTP 5xx error rate reached 42.6% across us-east-1 (SLA breach imminent, customer checkout failing)""",
    },
    "P3 Staging Tech Debt (Slow Query -> Auto-Create Story)": {
        "badge": "P3 STAGING -> AUTO-CREATE",
        "description": "Runs full parallel checks & QA review, then auto-creates an Agile Tech Debt Story with zero human interruption.",
        "logs": """2026-12-05T09:40:11Z WARN  [analytics-etl] [env=staging] BigQuery job daily_funnel_rollup scanned 48.2 GB without partition filter on event_date (duration=2410ms, threshold=1000ms)
2026-12-05T09:40:13Z WARN  [analytics-etl] [env=staging] DeprecationWarning: DataFrame.append is deprecated and will be removed in pandas 3.x; migrate to pd.concat
2026-12-05T09:40:18Z INFO  [analytics-etl] [env=staging] Job completed with 2 performance warnings; no data loss or downstream failures.""",
    },
    "P2 Security Secret Leak (Auth Logs -> Human Approval + Redaction)": {
        "badge": "SECURITY -> HUMAN APPROVAL",
        "description": "Detects leaked Bearer/API credentials in prod logs, enforces redaction in QA loop, and pauses for Security/SRE Human Approval.",
        "logs": """2026-12-05T11:22:41Z ERROR [auth-gateway] [env=prod] JWT signature verification failed for 184 requests/min (kid=rot-2026-12 not found in JWKS cache)
2026-12-05T11:22:42Z DEBUG [auth-gateway] [env=prod] Dumping failed request headers: Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.prod_secret_token_9918273645 | stripe_key=sk_live_98a7b6c5d4e3f2a1b0
2026-12-05T11:22:45Z WARN  [auth-gateway] [env=prod] Elevated 401 Unauthorized responses on /v2/oauth/token""",
    },
    "Duplicate Alert (Payments 504 -> Matches Open OPS-412)": {
        "badge": "DUPLICATE -> HUMAN APPROVAL",
        "description": "Parallel duplicate check finds existing open ticket OPS-412 and pauses so the engineer can reject/link instead of creating spam.",
        "logs": """2026-12-05T11:30:10Z ERROR [payments-worker] [env=prod] Stripe webhook delivery retry #4 failed with HTTP 504 Gateway Timeout (upstream latency 30012ms)
2026-12-05T11:30:12Z WARN  [payments-worker] [env=prod] Moving event evt_3Qx91Lm to kafka-payments-dlq after retry exhaustion
2026-12-05T11:30:14Z ERROR [payments-worker] [env=prod] Consumer lag on kafka-payments-topic reached 1,240 messages""",
    },
    "Benign Healthcheck Noise (Suppress Alert -> No Ticket)": {
        "badge": "NOISE -> AUTO-SUPPRESS",
        "description": "AI Router recognizes routine healthcheck/INFO noise and suppresses ticket creation to prevent alert fatigue.",
        "logs": """2026-12-05T11:35:00Z INFO [k8s-ingress] GET /healthz 200 OK 1.2ms
2026-12-05T11:35:05Z INFO [checkout-api] Prometheus metrics scrape completed in 4ms (0 errors)
2026-12-05T11:35:10Z INFO [k8s-ingress] Readiness probe succeeded for all 6 replicas""",
    },
}
