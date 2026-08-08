"""
llm_factory.py — Hybrid Tiered LLM Factory (OpenRouter)
=========================================================
Single API key (OpenRouter), three different free models — one per
difficulty tier. This keeps cost at $0 while spreading load across three
independent free-tier quotas, so one model's rate limit doesn't block
the entire system.

Tier → Model mapping (one company per tier):
  easy   (heuristic)  → meta-llama/llama-3.3-70b-instruct:free  (Meta)
  medium (symbolic)   → google/gemma-4-31b-it:free          (Google)
  hard   (temporal)   → openai/gpt-oss-120b:free                (OpenAI)

All three are served through OpenRouter's OpenAI-compatible endpoint, so
no extra SDK is needed — just ChatOpenAI with a custom base_url.
"""

from __future__ import annotations
import os
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Tier → free model mapping. One company per tier, picked for the best
# free-tier model that company offers in that capability bracket.
#
# NOTE: OpenRouter's free roster rotates — if a model below stops being
# free, check https://openrouter.ai/models (filter: Price → Free) and
# swap the string. The :free suffix is mandatory; without it OpenRouter
# bills the paid rate even if a free variant exists.
TIER_MODELS = {
    # Env overrides allow quick model swaps without editing code.
    "easy": os.getenv("EASY_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
    "medium": os.getenv("MEDIUM_MODEL", "google/gemma-4-31b-it:free"),
    "hard": os.getenv("HARD_MODEL", "openai/gpt-oss-120b:free"),
}

# Fallback model used if a tier's primary model is rate-limited or removed
# from the free roster. Llama 3.3 70B is currently the most stable free
# model on OpenRouter, so it's a safe universal fallback.
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "openrouter/free")

TierName = Literal["easy", "medium", "hard"]


def get_llm(tier: TierName = "medium", temperature: float = 0.3):
    """
    Return a ChatOpenAI instance pointed at OpenRouter, configured for the
    requested difficulty tier.

    Parameters
    ----------
    tier : "easy" | "medium" | "hard"
        Which free model to use. Defaults to "medium".
    temperature : float
        Sampling temperature.

    Returns
    -------
    ChatOpenAI
        LangChain-compatible chat model talking to OpenRouter.
    """
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to your .env file or export it in your shell. "
            "Get a free key at https://openrouter.ai/keys"
        )

    model_id = TIER_MODELS.get(tier, TIER_MODELS["medium"])

    from langchain_openai import ChatOpenAI

    def _make_client(model: str):
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            max_tokens=2048,
            timeout=int(os.getenv("LLM_TIMEOUT_SECONDS", "35")),
            max_retries=0,  # IMPORTANT: disable SDK sleep/retry; TO-MoE handles fallback itself
            default_headers={
                "HTTP-Referer": "https://to-moe.local",
                "X-Title": "TO-MoE",
            },
        )

    # Try primary model, fall back to configured FALLBACK_MODEL on failure
    try:
        return _make_client(model_id)
    except Exception as exc:
        # Common failure: model removed/unavailable (HTTP 404) or OpenRouter error.
        msg = str(exc) or ""
        try:
            # Attempt fallback model
            fallback = FALLBACK_MODEL
            if fallback and fallback != model_id:
                print(f"[llm_factory] Primary model '{model_id}' failed: {msg}. Falling back to '{fallback}'.")
                return _make_client(fallback)
        except Exception as exc2:
            raise RuntimeError(f"Failed to create ChatOpenAI client for '{model_id}' and fallback '{fallback}': {exc2}") from exc2
        # If no fallback configured, re-raise original
        raise
