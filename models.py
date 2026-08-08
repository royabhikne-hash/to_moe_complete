"""
models.py — TO-MoE Round 2.3 State & Routing Data Structures
=============================================================
Adds router feedback + 5-signal routing metadata while preserving the
existing LangGraph state shape.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class RouterDecision(BaseModel):
    """Structured routing decision.

    Backward-compatible with earlier router versions while allowing Round 2.3
    5-signal confidence metadata and optional LLM verifier data.
    """

    selected_expert: Literal["heuristic", "symbolic", "temporal"] = Field(...)
    difficulty_score: float = Field(..., ge=0.0, le=1.0)
    allocated_loop_depth: int = Field(..., ge=1, le=5)

    # Round 2.3 metadata
    model_tier: Literal["local", "easy", "medium", "hard"] = "easy"
    confidence: float = Field(0.0, ge=0.0, le=100.0)
    route_source: str = "unknown"
    reason: str = ""
    keyword_score: float = Field(0.0, ge=0.0, le=1.0)
    intent_score: float = Field(0.0, ge=0.0, le=1.0)
    complexity_score: float = Field(0.0, ge=0.0, le=1.0)
    history_score: float = Field(0.0, ge=0.0, le=1.0)
    domain_score: float = Field(0.0, ge=0.0, le=1.0)
    llm_verify_used: bool = False
    llm_verify_token: Optional[Literal["E", "M", "H"]] = None

    # Round 5.4 — Capability-Aware Routing Firewall metadata
    capability_required: Literal["low", "medium", "high"] = "low"
    context_dependency: bool = False
    memory_required: bool = False
    easy_allowed: bool = True
    routing_reason: str = ""
    easy_block_reason: str = ""

    # Round 4.3 semantic coordinate routing metadata
    embedding_router_used: bool = False
    embedding_model: str = ""
    embedding_predicted_tier: str = ""
    embedding_confidence: float = 0.0
    embedding_margin: float = 0.0
    embedding_similarities: Dict[str, float] = Field(default_factory=dict)
    embedding_routing_path: List[str] = Field(default_factory=list)


class RouterFeedbackRecord(BaseModel):
    """Saved when the user marks the previous route/answer as bad/good."""

    feedback: Literal["good", "bad"]
    note: str = ""
    query: str = ""
    detected_intent: str = ""
    selected_expert: str = ""
    model_tier: str = ""
    route_source: str = ""
    confidence: float = 0.0
    signal_scores: Dict[str, float] = Field(default_factory=dict)
    answer_preview: str = ""




class MaybeImportantMemory(BaseModel):
    """Round 4 low-confidence semantic memory candidate.

    These are not treated as hard facts. They are searchable hints for future
    context recall when the user forgot to manually say "remember this".
    """

    memory_id: str = ""
    text: str
    reason: str = "candidate"
    confidence: float = Field(0.45, ge=0.0, le=1.0)
    source: str = "auto"
    topic: str = ""
    needs_confirmation: bool = True
    created_at: float = 0.0
    last_recalled_at: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SemanticCacheHit(BaseModel):
    """Round 4 semantic-cache context-assist metadata. A hit must not replace the LLM answer."""

    hit: bool = False
    cache_id: str = ""
    score: float = 0.0
    lexical_score: float = 0.0
    vector_similarity: float = 0.0
    source_query: str = ""
    original_tier: str = ""
    assist_tier: str = "medium"
    cache_route_tier: str = "medium"
    cache_policy_reason: str = ""
    cache_complexity: str = ""
    estimated_tokens_saved: int = 0
    reason: str = ""


class SemanticEmbeddingRoutingRecord(BaseModel):
    """Round 4.3 router telemetry for local sentence-transformer centroid routing."""

    available: bool = False
    model_name: str = ""
    predicted_tier: str = ""
    selected_expert: str = ""
    confidence: float = 0.0
    margin: float = 0.0
    cosine_similarities: Dict[str, float] = Field(default_factory=dict)
    routing_path: List[str] = Field(default_factory=list)
    error: str = ""


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    expert_used: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GraphState(TypedDict, total=False):
    # Core request
    user_input: str
    original_user_input: str
    conversation_history: List[ConversationMessage]
    session_context: str          # last 8-12 raw chat turns for current-session continuity
    session_summary: str          # compressed summary of older turns beyond the raw context cap
    deep_history_summary: str     # explicit alias for compressed older chat history
    profile_context: str          # universal user-context memory header (legacy field name)
    key_value_entities: Dict[str, Any]  # extracted persistent entities/facts
    runtime_context_header: str   # merged global context wrapper injected into every expert tier
    archive_context: str          # retrieved older episodic snippets for current query
    context_update_notice: str    # current-turn memory update note injected into LLM prompt
    semantic_cache_hit: Dict[str, Any]  # Round 4 cache-assist metadata injected before LLM
    semantic_embedding_route: Dict[str, Any]  # Round 4.3 embedding centroid router telemetry
    maybe_important_context: str  # Round 4 low-confidence context candidates retrieved for current query
    micro_anchor_gate: bool       # Round 5.3 <=3-word universal Micro-Anchor route
    micro_anchor_summary: str     # 1-line rolling summary injected for Micro-Anchor turns
    affirmative_trigger_guard: bool  # Round 5.3.3 short affirmative accepted previous action question
    affirmative_parent_tier: str     # parent context tier to restore: medium/hard
    affirmative_parent_summary: str  # compact previous action/question context
    capability_guard: Dict[str, Any] # Round 5.4 local gate deciding whether Easy is safe

    # Perception
    detected_language: str        # english / hindi / hinglish
    detected_intent: str          # coding / explanation / calculation / etc
    is_followup: bool             # is this a follow-up question?
    context_stitched: bool
    response_style: str           # short / medium / detailed

    # Router/expert state
    difficulty_score: float
    loop_depth: int
    active_expert: str
    routing_debug: Dict[str, Any]

    # Context
    memory_context: str
    domain_context: str

    # Output state
    reasoning_traces: Annotated[List[str], operator.add]
    final_output: str
    was_fallback: bool

    # Round 0/transaction metadata
    request_id: str
    is_quarantined: bool

    # Round 2.3 feedback metadata
    route_feedback: Dict[str, Any]
    user_feedback_signal: str

    # Round 3 chat UX metadata
    debug_enabled: bool
    pasted_log_detected: bool
    seamless_mode: bool
