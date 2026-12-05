"""
llm_config.py - Cloud-ready LLM configuration for local (.env) and Streamlit Cloud (st.secrets).

Credential resolution priority:
1. Optional runtime override passed from the Streamlit sidebar (never written to disk)
2. Streamlit secrets (st.secrets, configured in .streamlit/secrets.toml or Streamlit Cloud UI)
3. Environment variables / local .env file
"""

from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv

# Load local .env if present (override=True so local .env wins over stale Windows env vars; no-op on Streamlit Cloud)
_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(_ENV_PATH, override=True)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"


def _clean_key(val: str) -> str:
    return (val or "").strip().strip('"').strip("'")


def _read_secret(key: str, default: str = "") -> str:
    """Read a key from Streamlit secrets first, then environment variables."""
    try:
        import streamlit as st

        if hasattr(st, "secrets") and key in st.secrets:
            val = _clean_key(str(st.secrets[key]))
            if val:
                return val
    except Exception:
        # Outside Streamlit runtime or no secrets.toml present
        pass

    return _clean_key(os.getenv(key, default))


def get_groq_key(override: Optional[str] = None) -> str:
    if override and _clean_key(override):
        return _clean_key(override)
    return _read_secret("GROQ_API_KEY")


def get_deepseek_key(override: Optional[str] = None) -> str:
    if override and _clean_key(override):
        return _clean_key(override)
    return _read_secret("DEEPSEEK_API_KEY")


def get_available_providers(
    preferred_provider: Optional[str] = None,
    groq_override: Optional[str] = None,
    deepseek_override: Optional[str] = None,
) -> list[str]:
    """Return ordered list of configured providers (primary first, fallback second)."""
    pref = (preferred_provider or _read_secret("PREFERRED_PROVIDER", "")).strip().lower()
    has_groq = bool(get_groq_key(groq_override))
    has_deepseek = bool(get_deepseek_key(deepseek_override))

    providers: list[str] = []
    if pref == "deepseek":
        if has_deepseek:
            providers.append("DeepSeek")
        if has_groq:
            providers.append("Groq")
    elif pref == "groq":
        if has_groq:
            providers.append("Groq")
        if has_deepseek:
            providers.append("DeepSeek")
    else:
        if has_groq:
            providers.append("Groq")
        if has_deepseek:
            providers.append("DeepSeek")
    return providers


def get_active_provider(
    preferred_provider: Optional[str] = None,
    groq_override: Optional[str] = None,
    deepseek_override: Optional[str] = None,
) -> str:
    """Return 'Groq', 'DeepSeek', or 'none'."""
    providers = get_available_providers(
        preferred_provider=preferred_provider,
        groq_override=groq_override,
        deepseek_override=deepseek_override,
    )
    return providers[0] if providers else "none"


def get_model_name(provider: str) -> str:
    if provider == "Groq":
        return _read_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL) or DEFAULT_GROQ_MODEL
    if provider == "DeepSeek":
        return _read_secret("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL) or DEFAULT_DEEPSEEK_MODEL
    return "none"


def get_chat_model(
    temperature: float = 0.0,
    max_tokens: int = 900,
    preferred_provider: Optional[str] = None,
    groq_override: Optional[str] = None,
    deepseek_override: Optional[str] = None,
    force_provider: Optional[str] = None,
):
    """Instantiate a LangChain chat model using Groq or DeepSeek."""
    provider = force_provider or get_active_provider(
        preferred_provider=preferred_provider,
        groq_override=groq_override,
        deepseek_override=deepseek_override,
    )

    if provider == "Groq":
        from langchain_groq import ChatGroq

        model_name = get_model_name("Groq")
        kwargs = {
            "model": model_name,
            "api_key": get_groq_key(groq_override),
            "temperature": temperature,
            "max_retries": 4,
        }
        # gpt-oss reasoning models count thinking tokens toward max_tokens
        if "gpt-oss" in model_name.lower():
            kwargs["max_tokens"] = max_tokens + 700
            kwargs["reasoning_effort"] = "low"
        else:
            kwargs["max_tokens"] = max_tokens
        return ChatGroq(**kwargs)

    if provider == "DeepSeek":
        from langchain_deepseek import ChatDeepSeek

        model_name = get_model_name("DeepSeek")
        return ChatDeepSeek(
            model=model_name,
            api_key=get_deepseek_key(deepseek_override),
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=3,
        )

    raise RuntimeError(
        "No LLM API key configured. Add GROQ_API_KEY or DEEPSEEK_API_KEY in "
        "Streamlit Secrets (.streamlit/secrets.toml), .env, or the sidebar."
    )
