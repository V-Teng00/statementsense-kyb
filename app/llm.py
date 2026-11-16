"""LLM provider factory. Switch with LLM_PROVIDER in .env (anthropic | gemini | openai)."""
import os
import time
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage

from .config import settings


class LLMNotConfigured(RuntimeError):
    pass


def get_chat_model(provider: Optional[str] = None) -> BaseChatModel:
    provider = (provider or settings.LLM_PROVIDER).lower()
    common = dict(max_retries=settings.LLM_MAX_RETRIES)
    if settings.LLM_TEMPERATURE is not None:
        common["temperature"] = settings.LLM_TEMPERATURE
    if provider == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise LLMNotConfigured("ANTHROPIC_API_KEY is not set")
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=settings.ANTHROPIC_MODEL, timeout=settings.LLM_TIMEOUT_S,
                             max_tokens=2048, **common)
    if provider == "gemini":
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            raise LLMNotConfigured("GOOGLE_API_KEY is not set")
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=settings.GEMINI_MODEL,
                                      google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
                                      timeout=settings.LLM_TIMEOUT_S, **common)
    if provider == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise LLMNotConfigured("OPENAI_API_KEY is not set")
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:
            raise LLMNotConfigured("pip install langchain-openai to use OpenAI") from e
        return ChatOpenAI(model=settings.OPENAI_MODEL, timeout=settings.LLM_TIMEOUT_S, **common)
    raise LLMNotConfigured(f"Unknown LLM_PROVIDER '{provider}'")


def model_label(llm: Any) -> str:
    for attr in ("model", "model_name"):
        v = getattr(llm, attr, None)
        if isinstance(v, str):
            return v.replace("models/", "")
    return type(llm).__name__


def usage_of(msg: Any) -> dict:
    um = getattr(msg, "usage_metadata", None) or {}
    return {"input_tokens": int(um.get("input_tokens", 0) or 0),
            "output_tokens": int(um.get("output_tokens", 0) or 0)}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price = settings.PRICES.get(model)
    if not price:
        return 0.0
    return round(input_tokens / 1e6 * price[0] + output_tokens / 1e6 * price[1], 6)


def timed_invoke(runnable, messages, ctx, purpose: str, model: str) -> Any:
    """Invoke and record model, tokens, cost, latency in the run context."""
    t0 = time.perf_counter()
    out = runnable.invoke(messages)
    latency = round((time.perf_counter() - t0) * 1000)
    raw = out.get("raw") if isinstance(out, dict) else out
    u = usage_of(raw) if isinstance(raw, AIMessage) else {"input_tokens": 0, "output_tokens": 0}
    ctx.record_llm(purpose=purpose, model=model, latency_ms=latency,
                   cost=cost_usd(model, u["input_tokens"], u["output_tokens"]), **u)
    return out
