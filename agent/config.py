"""Read settings from .env and build the chat model the agent uses.

LLM_PROVIDER=ollama (default, free, local) | groq (free hosted tier, used online) | openai | anthropic.
Keys are read from the environment only; nothing is hard-coded.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def provider() -> str:
    return os.getenv("LLM_PROVIDER", "ollama").lower()


def model_name() -> str:
    p = provider()
    defaults = {"ollama": "qwen3:8b", "groq": "openai/gpt-oss-120b",
                "openai": "gpt-4o-mini", "anthropic": "claude-haiku-5-5"}
    return os.getenv(f"{p.upper()}_MODEL", defaults.get(p, ""))


def describe_llm() -> str:
    return f"{provider()}:{model_name()}"


def _keep_alive():
    """How long Ollama keeps the model in memory after a call. On a low-RAM
    laptop set OLLAMA_KEEP_ALIVE=0 so the memory is free between calls."""
    value = os.getenv("OLLAMA_KEEP_ALIVE", "5m")
    return int(value) if value.lstrip("-").isdigit() else value


def get_llm():
    """Return a LangChain chat model. temperature=0 so runs are as repeatable as possible."""
    p = provider()
    if p == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=model_name(),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
            num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),  # prompt window; smaller = less RAM
            reasoning=False,   # qwen3: skip the slow "thinking" phase
            keep_alive=_keep_alive(),
        )
    if p == "groq":
        # Groq's free tier is rate-limited per minute, so retry with back-off instead of failing.
        from langchain_groq import ChatGroq
        if not os.getenv("GROQ_API_KEY"):
            raise SystemExit("GROQ_API_KEY is not set in .env")
        # Free tier: a token-per-minute limit. The client waits and retries on 429.
        return ChatGroq(model=model_name(), temperature=0, max_retries=12)
    if p == "openai":
        from langchain_openai import ChatOpenAI
        if not os.getenv("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set in .env")
        return ChatOpenAI(model=model_name(), temperature=0)
    if p == "anthropic":
        from langchain_anthropic import ChatAnthropic
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set in .env")
        return ChatAnthropic(model=model_name(), temperature=0)
    raise SystemExit(f"Unknown LLM_PROVIDER '{p}'. Use ollama, groq, openai or anthropic.")
