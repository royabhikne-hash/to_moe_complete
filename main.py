"""
main.py — TO-MoE Round 0+1: Existing Terminal Smart Router Upgrade
================================================
Complete pipeline:
  User Input
  → Command Parser
  → Language Detector
  → Intent Detector
  → Cache Check
  → Local Tool Check
  → Memory/Domain/Goal Context Retriever
  → Risk Analyzer
  → Tool Planner
  → LangGraph Router
  → Expert Selection
  → Safe Tool Executor
  → Self-Correction
  → Response Formatter
  → Evaluation Score
  → Cost/Token Logger
  → Memory Writer
  → Output
"""

from __future__ import annotations

import os
import re
import time
import textwrap
import uuid
import json
import io
import contextlib
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from langchain_core.messages import HumanMessage, SystemMessage

from models import ConversationMessage, GraphState, RouterFeedbackRecord
from memory import MemOS, detect_affirmative_trigger_guard
from experts import (
    heuristic_expert, symbolic_bridge_expert, temporal_tracking_expert,
    get_cooldown_tracker,
)
from router import dual_role_router, route_to_expert, explain_route, semantic_cache_allowed, semantic_cache_should_store, build_quality_escalation_debug
from llm_factory import get_llm
from intelligence import (
    ResponseCache, SessionAnalytics, QueryLog, DomainStore, GoalManager,
    BenchmarkRunner, detect_language, detect_intent, clean_response,
    guard_empty_answer, PERSONA, should_cache_response, should_save_to_memory, is_bad_response,
    persona_status, deterministic_smalltalk_response, stitch_micro_followup,
    deterministic_micro_followup_response, quality_guard_repair_response,
    response_quality_scan, should_silent_escalate_to_medium,
    is_micro_anchor_prompt, micro_anchor_word_count, build_micro_anchor_rolling_summary, micro_anchor_system_clamp,
    is_plan_discussion_query, is_casual_conversation_request,
    load_assistant_profile, clear_assistant_profile, profile_status_text, profile_system_prompt,
    load_user_context, clear_user_context, context_status_text, user_context_system_prompt,
    extract_user_context_update, relevant_episodic_memory_context, record_episodic_turn,
    extract_profile_update, answer_profile_query, looks_like_pasted_terminal_log,
    capability_firewall_scan, context_quality_guard_response, looks_like_context_ignorant_response, looks_gibberish_response,
    has_forbidden_tomoe_scope_bloat,
    sanitize_history_messages, build_session_context, stitch_contextual_followup,
    update_session_summary, graceful_busy_response, key_value_entities_context, build_global_context_header,
    split_safety_metadata_from_answer, is_safety_metadata_leak, is_adversarial_query,
    is_unsafe_injection_compliance, classify_safety_category,
    is_memory_disclosure_query, classify_memory_disclosure_request,
    memory_disclosure_commit_safe, memory_privacy_answer_needs_repair,
)
from pipeline import (
    analyze_risk, plan_tools, SafeToolExecutor,
    GoalContextManager, self_correct, evaluate_response, simple_web_search, perform_web_search_and_scrape,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Global singletons
# ---------------------------------------------------------------------------
_memos        = MemOS(persist_directory="./memos_store")
_cache        = ResponseCache(max_size=200)
_analytics    = SessionAnalytics()
_domains      = DomainStore()
_goals        = GoalManager()
_benchmark    = BenchmarkRunner()
_tool_exec    = SafeToolExecutor()
_goal_ctx     = GoalContextManager()
_response_style = "medium"
_show_scores    = False   # toggle evaluation score display
_debug_mode     = True    # Round 3.3.2: verbose routing/debug traces ON by default for terminal testing
_feedback_log_path = Path("./router_feedback.jsonl")
_last_feedback_payload: Dict[str, Any] = {}
_easy_failure_lock_turns = 0  # Round 5.4: temporary Medium lock after Easy quality failure




# ---------------------------------------------------------------------------
# Round 3 clean chat display helpers
# ---------------------------------------------------------------------------

def _debug_print(text: str = "") -> None:
    if _debug_mode:
        print(text)


def _display_answer(answer: str) -> None:
    print("\n" + "─" * 66)
    print("\nAnswer:\n")
    print(answer)
    print("\n" + "─" * 66)


SESSION_WINDOW_MESSAGES = 24  # 12 user+assistant turns. Older turns are summarized.


def _clean_session_history(conversation_history: List[ConversationMessage]) -> List[ConversationMessage]:
    return sanitize_history_messages(conversation_history, max_turns=SESSION_WINDOW_MESSAGES)


def _compact_session_if_needed(
    conversation_history: List[ConversationMessage],
    session_summary: str,
) -> tuple[str, List[ConversationMessage]]:
    """Keep recent raw chat + compress older turns into a rolling summary.

    This is the Round 3.1 token baseline cap. It preserves continuity while
    preventing the prompt from growing forever.
    """
    clean = sanitize_history_messages(conversation_history, max_turns=0)
    if len(clean) <= SESSION_WINDOW_MESSAGES:
        return session_summary, clean
    older = clean[:-SESSION_WINDOW_MESSAGES]
    keep = clean[-SESSION_WINDOW_MESSAGES:]
    session_summary = update_session_summary(session_summary, older)
    return session_summary, keep

# ---------------------------------------------------------------------------
# Router feedback logging
# ---------------------------------------------------------------------------

NEGATIVE_FEEDBACK_RE = re.compile(
    r"\b(galat|wrong|bekar|behtar nahi|sahi nahi|not good|bad route|router dump|blind|quality kharab|bakwas|bakwaas)\b",
    re.IGNORECASE,
)


def _append_router_feedback(feedback: str, note: str = "") -> str:
    """Persist feedback about the last route/answer without touching MemOS.

    This is intentionally a JSONL file, not long-term assistant memory. It is
    a router-training/debug record so bad routes can be reviewed later without
    polluting user memory.
    """
    payload = dict(_last_feedback_payload or {})
    record = RouterFeedbackRecord(
        feedback="bad" if feedback == "bad" else "good",
        note=note.strip(),
        query=payload.get("query", ""),
        detected_intent=payload.get("detected_intent", ""),
        selected_expert=payload.get("active_expert", ""),
        model_tier=(payload.get("routing_debug", {}) or {}).get("model_tier", ""),
        route_source=(payload.get("routing_debug", {}) or {}).get("route_source", ""),
        confidence=float((payload.get("routing_debug", {}) or {}).get("confidence", 0.0) or 0.0),
        signal_scores={
            "keyword_score": float((payload.get("routing_debug", {}) or {}).get("keyword_score", 0.0) or 0.0),
            "intent_score": float((payload.get("routing_debug", {}) or {}).get("intent_score", 0.0) or 0.0),
            "complexity_score": float((payload.get("routing_debug", {}) or {}).get("complexity_score", 0.0) or 0.0),
            "history_score": float((payload.get("routing_debug", {}) or {}).get("history_score", 0.0) or 0.0),
            "domain_score": float((payload.get("routing_debug", {}) or {}).get("domain_score", 0.0) or 0.0),
        },
        answer_preview=payload.get("answer_preview", ""),
    )
    _feedback_log_path.parent.mkdir(parents=True, exist_ok=True)
    with _feedback_log_path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json(ensure_ascii=False) + "\n")
    return f"Router feedback saved to {str(_feedback_log_path)}"


def _is_short_negative_feedback(text: str) -> bool:
    q = (text or "").strip().lower()
    if not q or len(q.split()) > 8:
        return False
    return bool(NEGATIVE_FEEDBACK_RE.search(q))

# ---------------------------------------------------------------------------
# Local calculator
# ---------------------------------------------------------------------------

def _try_local_calc(query: str):
    q = re.sub(r'\b(what is|calculate|compute|solve|find|evaluate|result of)\b', '', query.lower()).strip()
    if not re.match(r'^[\d\s\+\-\*\/\(\)\.\^%]+$', q.replace(' ', '')):
        return None
    try:
        expr = q.replace('^', '**')
        result = eval(expr, {"__builtins__": {}}, {})
        if isinstance(result, float) and result == int(result):
            result = int(result)
        return str(result)
    except Exception:
        return None


def _try_local_knowledge(query: str, language: str = "english"):
    """Round 3.3 policy: do NOT replace normal conversation with local canned text.

    Local code may retrieve memory/tools, but the selected LLM should speak.
    Keep this hook for future exact offline tools, but return None for normal chat/facts.
    """
    return None


def _is_context_sensitive_query(query: str) -> bool:
    """Avoid stale cache for memory/context/identity/project questions."""
    q = (query or "").lower()
    return bool(is_memory_disclosure_query(q) or re.search(
        r"\b(remember|yaad|naam|name|who am i|main kaun|mein kaun|kon hai|kaun hai|mere baare|about me|what do you know|project|goal|company|business|startup|assistant|tumhara|aapka|mera)\b",
        q, re.I
    ))


# ---------------------------------------------------------------------------
# Round 0 request transaction helpers
# ---------------------------------------------------------------------------

def _new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:12]}"


def _last_assistant_response(history: List[ConversationMessage]) -> str:
    """Return the last committed assistant answer for micro-follow-up stitching."""
    for msg in reversed(history):
        if msg.role == "assistant":
            return msg.content or ""
    return ""


def _last_assistant_message(history: List[ConversationMessage]) -> ConversationMessage | None:
    """Return the last committed assistant message object, including expert_used."""
    for msg in reversed(history):
        if msg.role == "assistant":
            return msg
    return None


def _is_substantive_assistant_answer(text: str) -> bool:
    """Round 5.4.1: generic/busy/error answers must not become parent context."""
    t = (text or "").strip()
    if not t or is_bad_response(t) or looks_like_context_ignorant_response(t) or has_forbidden_tomoe_scope_bloat(t):
        return False
    low = t.lower()
    if re.search(r"\b(?:backend\s+thoda\s+busy|full\s+deep\s+pass|try\s+again|feel\s+free\s+to\s+reach\s+out|how\s+can\s+i\s+help|kuch\s+aur\s+help)\b", low):
        return False
    words = re.findall(r"[a-zA-Z0-9_अ-ह]+", low)
    if len(words) < 14 and not re.search(r"\b(?:to-moe|tomoe|router|memory|patch|round|main\.py|router\.py|error|traceback)\b", low):
        return False
    return True


def _last_substantive_assistant_response(history: List[ConversationMessage]) -> str:
    """Return last useful parent answer, skipping generic/failed/busy answers."""
    for msg in reversed(history or []):
        if msg.role == "assistant" and _is_substantive_assistant_answer(msg.content or ""):
            return msg.content or ""
    return ""


def _response_valid_for_commit(answer: str, score=None, user_interrupted: bool = False) -> tuple[bool, str]:
    """
    Transaction gate before committing output to chat history, cache, or memory.

    Terminal version has no frontend stop button yet, so user_interrupted is
    currently False. Future FastAPI streaming can pass True when the browser
    disconnects.
    """
    if user_interrupted:
        return False, "request interrupted/cancelled"
    if not answer or not answer.strip():
        return False, "empty answer"
    if is_bad_response(answer):
        return False, "bad/error answer pattern"
    # Very low score often means truncated/irrelevant/corrupt response.
    if score is not None and getattr(score, "total", 100) < 35:
        return False, f"low evaluation score: {getattr(score, 'total', 0)}/100"
    return True, "valid"


API_UNAVAILABLE_NOTICE = (
    "API response unavailable or rate-limited right now. Retry after the cooldown. "
    "No answer was saved to memory/cache/history."
)


def _api_unavailable_notice(reason: str = "") -> str:
    if reason:
        return f"{API_UNAVAILABLE_NOTICE}\nReason: {reason}"
    return API_UNAVAILABLE_NOTICE


def _recent_history_text(history: List[ConversationMessage], limit: int = 8) -> str:
    clean = _clean_session_history(history or [])[-limit:]
    lines = []
    for msg in clean:
        role = "User" if msg.role == "user" else "Assistant"
        content = re.sub(r"\s+", " ", (msg.content or "").strip())[:700]
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _build_quality_guard_api_repair_prompt(
    user_input: str,
    rejected_answer: str,
    guard_reason: str,
    intent: str,
    language: str,
    capability_guard: Dict[str, Any],
    conversation_history: List[ConversationMessage],
) -> str:
    last_substantive = _last_substantive_assistant_response(conversation_history)
    recent_history = _recent_history_text(conversation_history)
    return (
        "QualityGuard rejected the previous API answer. Generate a fresh final answer using the context below.\n"
        "Do not mention this repair instruction. Do not say you are a fallback.\n"
        "Do not give a generic close-out such as 'feel free to reach out', 'how can I help', or 'aur batao kya chal raha hai'.\n"
        "If the user prompt is a short follow-up like ok/mtlb/aur batao/ye sahi hai, continue the previous substantive context.\n"
        "For TO-MoE questions, answer about this local Python terminal + LangGraph project only. Allowed files are: main.py, router.py, intelligence.py, experts.py, memory.py, models.py, pipeline.py, llm_factory.py. QualityGuard logic lives inside intelligence.py/main.py; semantic cache lives inside memory.py. Do NOT invent cache.py, quality_guard.py, task_optimizer.py, Redis, queues, code_expert/math_expert modules, neural MoE training, Kubernetes, Docker, or cloud/DevOps roadmap unless the user explicitly asks.\n"
        "The final answer must be generated by the API model, not by local deterministic fallback.\n\n"
        f"User input: {user_input}\n"
        f"Detected intent: {intent}\n"
        f"Language: {language}\n"
        f"Capability: {capability_guard.get('capability_required', '')}\n"
        f"Context dependency: {bool(capability_guard.get('context_dependency'))}\n"
        f"Memory required: {bool(capability_guard.get('memory_required'))}\n"
        f"Guard rejection reason: {guard_reason}\n\n"
        f"Previous substantive assistant context:\n{last_substantive[:1600] if last_substantive else '(none)'}\n\n"
        f"Recent conversation:\n{recent_history if recent_history else '(none)'}\n\n"
        f"Rejected API answer:\n{(rejected_answer or '')[:1600]}\n\n"
        "Now write the corrected final answer."
    )


def _api_quality_guard_repair(
    user_input: str,
    rejected_answer: str,
    intent: str,
    language: str,
    capability_guard: Dict[str, Any],
    conversation_history: List[ConversationMessage],
    guard_reason: str,
) -> tuple[str, bool, str]:
    """Ask an API model to repair a QualityGuard failure.

    Local code is only the gatekeeper. It never creates the repaired final
    answer. If the API repair fails or still fails QualityGuard, return ok=False.
    """
    tier = "hard" if str(capability_guard.get("capability_required", "")).lower() == "high" else "medium"
    prompt = _build_quality_guard_api_repair_prompt(
        user_input, rejected_answer, guard_reason, intent, language, capability_guard, conversation_history
    )
    try:
        llm = get_llm(tier, temperature=0.2)
        msg = llm.invoke([
            SystemMessage(content=PERSONA + "\nYou are performing a QualityGuard API repair. Return only the corrected final answer. Stay grounded in the actual current project files and do not invent modules."),
            HumanMessage(content=prompt),
        ])
        content = getattr(msg, "content", msg)
        repaired = clean_response(str(content or "")).strip()
        repaired, _, _ = split_safety_metadata_from_answer(repaired)
    except Exception as exc:
        return "", False, f"api repair failed on {tier}: {exc}"

    if not repaired:
        return "", False, "api repair returned empty answer"
    if is_bad_response(repaired) or looks_gibberish_response(repaired, language):
        return "", False, "api repair returned bad/gibberish answer"

    last_substantive = _last_substantive_assistant_response(conversation_history)
    _, still_needs_repair, still_reason, still_safe = context_quality_guard_response(
        user_input,
        repaired,
        intent,
        language,
        context_dependency=bool(capability_guard.get("context_dependency")),
        memory_required=bool(capability_guard.get("memory_required")),
        capability_required=str(capability_guard.get("capability_required", "")),
        last_substantive_response=last_substantive,
    )
    if still_needs_repair or not still_safe:
        return "", False, f"api repair still failed QualityGuard: {still_reason}"
    return repaired, True, f"api repair succeeded on {tier}"


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def perception_node(state: GraphState) -> Dict[str, Any]:
    """Step 3+4: Memory/RAG/Domain/Goal context retrieval."""
    if state.get("micro_anchor_gate"):
        _debug_print("\n[Perception] MicroAnchor mode: using rolling summary only.")
        memory_ctx = ""
        domain_ctx = ""
        goal_ctx = ""
        rag_ctx = ""
    else:
        _debug_print("\n[Perception] Retrieving context...")

        # Memory context
        memory_ctx = _memos.read(state["user_input"])

        # Domain context
        domain_ctx = _domains.get_relevant(state["user_input"])

        # Goal context
        goal_ctx = _goal_ctx.get_context(state["user_input"], _goals.list_goals())

        # RAG document context
        rag_ctx = _memos.rag_search(state["user_input"], top_k=2)

    # Session/profile context is injected by runtime_context_header at the top
    # of every expert prompt. memory_context below keeps external memories/tools only
    # to avoid duplication and token bloat.
    runtime_header = state.get("runtime_context_header", "")

    # Combine external context only. User/session context is injected via
    # runtime_context_header, but relevant archive hits/current update notes
    # are also added here so every selected model sees the same continuity.
    all_context_parts = []
    archive_ctx = state.get("archive_context", "")
    context_update_notice = state.get("context_update_notice", "")
    if context_update_notice:
        all_context_parts.append(f"[Current Context Update]\n{context_update_notice}")
    if archive_ctx:
        all_context_parts.append(f"[Relevant Episodic Archive]\n{archive_ctx}")
    if memory_ctx:
        all_context_parts.append(memory_ctx)
    if rag_ctx:
        all_context_parts.append(f"[RAG Knowledge]\n{rag_ctx}")
    if domain_ctx:
        all_context_parts.append(f"[Domain Knowledge]\n{domain_ctx}")
    if goal_ctx:
        all_context_parts.append(f"[Active Goals]\n{goal_ctx}")

    combined_context = "\n---\n".join(all_context_parts)

    if combined_context:
        _debug_print(f"[Perception] Context: {combined_context[:80].replace(chr(10),' ')}...")
    else:
        _debug_print("[Perception] No prior context.")

    runtime_header = build_global_context_header(
        sliding_window_array=state.get("session_context", ""),
        deep_history_summary=state.get("deep_history_summary", state.get("session_summary", "")),
        key_value_entities=key_value_entities_context(),
        profile_context=state.get("profile_context", ""),
        memory_context=combined_context,
    )

    return {
        "memory_context": combined_context,
        "runtime_context_header": runtime_header,
        "domain_context": domain_ctx,
        "response_style": _response_style,
        "detected_language": "english",
        "detected_intent": "general_chat",
        "is_followup": False,
        "was_fallback": False,
    }


def output_node(state: GraphState) -> Dict[str, Any]:
    """
    Round 0 quarantine node.

    Important: the graph no longer writes to long-term memory directly.
    The REPL transaction block commits only after the response is complete,
    valid, and not interrupted. This prevents partial/corrupt/error output
    from polluting memory/cache/chat history.
    """
    _debug_print("[Output] Quarantined until transaction commit.")
    return {"is_quarantined": True}


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node("perception_node",          perception_node)
    builder.add_node("dual_role_router",         dual_role_router)
    builder.add_node("heuristic_expert",         heuristic_expert)
    builder.add_node("symbolic_bridge_expert",   symbolic_bridge_expert)
    builder.add_node("temporal_tracking_expert", temporal_tracking_expert)
    builder.add_node("output_node",              output_node)

    builder.set_entry_point("perception_node")
    builder.add_edge("perception_node", "dual_role_router")
    builder.add_conditional_edges(
        "dual_role_router", route_to_expert,
        {
            "heuristic_expert":         "heuristic_expert",
            "symbolic_bridge_expert":   "symbolic_bridge_expert",
            "temporal_tracking_expert": "temporal_tracking_expert",
        },
    )
    builder.add_edge("heuristic_expert",         "output_node")
    builder.add_edge("symbolic_bridge_expert",   "output_node")
    builder.add_edge("temporal_tracking_expert", "output_node")
    builder.add_edge("output_node", END)

    return builder.compile()


# ---------------------------------------------------------------------------
# Command handler
# ---------------------------------------------------------------------------

def _handle_command(cmd: str, conversation_history: list) -> tuple[bool, str]:
    global _response_style, _show_scores, _cache, _debug_mode
    c = cmd.strip()
    cl = c.lower()

    if cl == "help":
        return True, """
TO-MoE Round 5.4.4 — Command Reference
=====================================
GENERAL        : help | quit | traces | clear | clear memory
DISPLAY        : debug is ON by default | debug off | debug on | debug status | traces | length short/medium/detailed | scores on/off
MEMORY         : remember <text> | recall <query>
               : memory list | memory clean | memory delete <n>
RAG / DOCS     : ingest file <path> | rag search <query>
               : knowledge list | knowledge clear
DOMAINS        : learn domain <name> <text> | domains
               : recall domain <name> | delete domain <name>
GOALS          : goal add <desc> | goals | goal plan <n>
               : goal next | goal done <n> | goal delete <n> | goal clear
WEB            : web status | web search <query>
PDF/IMAGE      : pdf status | image status
ROUTING        : route why <query> | route test | route bench
RELIABILITY    : reliability | cache clear | semantic cache status | semantic cache clear | maybe buffer status | maybe buffer clear | memory purge errors
ANALYTICS      : stats | analytics | costs | benchmark | self status
REVIEW         : review last | traces
SYSTEM         : models | config | risk <query>
FEEDBACK       : feedback good [note] | feedback bad [note] | router feedback log
"""

    if cl.startswith("route why "):
        q = c[10:].strip()
        if not q:
            return True, "Usage: route why <query>"
        return True, explain_route(q, has_history=len(conversation_history) > 0).format()

    if cl == "route test":
        tests = [
            "hi bro",
            "what is 99+87",
            "python kya hai simple words mein",
            "write a Python function to check prime number",
            "make a full architecture plan for TO-MoE",
            "Write a binary search script",
            "eigenvalues Hilbert matrix",
            "mtlb",
            "kuch nhi bas baat karna tha hamare TO-MoE plan ke upar",
            "read this PDF and summarize it",
            "make a PDF quotation",
            "generate a banner image",
        ]
        lines = ["Route Test", "=" * 50]
        for q in tests:
            r = explain_route(q, has_history=False)
            lines.append(f"{q}  ->  {r.model_tier.upper()} | {r.intent} | {r.reason}")
        return True, "\n".join(lines)

    if cl in ("route bench", "route benchmark", "benchmark route"):
        try:
            from benchmark_suite import run_routing_benchmark, format_report
            rep = run_routing_benchmark()
            return True, format_report(rep, verbose=True)
        except Exception as e:
            return True, f"Benchmark failed to run: {e}"

    if cl == "debug on":
        _debug_mode = True
        return True, (
            "Debug mode ON. Backend traces are now visible: [Perception], [Router], "
            "[Router → Edge], [Expert], [Loop Trace], [Output], [Transaction]."
        )

    if cl == "debug off":
        _debug_mode = False
        return True, "Debug mode OFF. Clean chat temporarily restored. Use debug on to show full terminal traces again."

    if cl == "debug status":
        return True, f"Debug mode is {'ON' if _debug_mode else 'OFF'}."

    if cl in {"profile status", "assistant profile", "context status", "user context"}:
        return True, context_status_text()

    if cl == "reliability":
        cooling = get_cooldown_tracker().cooling_models()
        lines = [
            "Reliability Status", "=" * 50,
            "Mode               : terminal existing-project upgrade",
            "Bad answer guard   : ON",
            "Micro-anchor gate  : ON (<=3 words → Easy LLM + 1-line rolling context)",
            "Failed cache block : ON",
            "Memory safety      : ON",
            f"Cooling models     : {', '.join(cooling) if cooling else 'None'}",
            f"Exact cache size   : {_cache.size()}",
            f"Memory records     : {_memos.count()}",
            f"Semantic cache     : {_memos.semantic_cache_count()}",
            f"Maybe buffer       : {_memos.maybe_buffer_count()}",
            f"Documents          : {len(_memos.list_documents())}",
            f"LLM calls logged   : {len(_analytics.logs)}",
        ]
        return True, "\n".join(lines)

    if cl == "cache clear":
        _cache = ResponseCache(max_size=200)
        return True, "In-memory exact cache cleared."

    if cl in {"semantic cache status", "cache status", "cost controller"}:
        return True, _memos.cost_controller_status()

    if cl == "semantic cache clear":
        _memos.clear_semantic_cache()
        return True, "Semantic cache cleared."

    if cl.startswith("semantic cache search "):
        q = c[len("semantic cache search "):].strip()
        hit = _memos.semantic_cache_lookup(q, threshold=0.0, top_k=5)
        if not hit:
            return True, "No semantic cache entries found."
        return True, (
            "Best Semantic Cache Hit\n" + "=" * 50 +
            f"\nScore      : {float(hit.get('score', 0.0)):.2f}" +
            f"\nLexical    : {float(hit.get('lexical_score', 0.0)):.2f}" +
            f"\nSource Q   : {hit.get('query', '')[:160]}" +
            f"\nTokens saved estimate: {hit.get('estimated_tokens_saved', 0)}" +
            "\n\nAnswer preview:\n" + str(hit.get('answer', ''))[:800]
        )

    if cl in {"maybe buffer status", "maybe status"}:
        return True, (
            "Maybe Important Buffer\n" + "=" * 50 +
            f"\nEntries : {_memos.maybe_buffer_count()}" +
            "\nPurpose : low-confidence searchable context candidates, not hard facts"
        )

    if cl == "maybe buffer clear":
        _memos.clear_maybe_buffer()
        return True, "Maybe Important Buffer cleared."

    if cl.startswith("maybe buffer search "):
        q = c[len("maybe buffer search "):].strip()
        result = _memos.maybe_buffer_search(q, threshold=0.0, top_k=5)
        return True, result if result else "No maybe-buffer matches."

    if cl in {"persona status", "voice status", "assistant feel"}:
        return True, persona_status()

    if cl == "memory purge errors":
        # Current MemOS has no selective delete for episodic memory; safest option is clear all.
        # Keep this explicit so user does not accidentally lose data.
        return True, "Selective episodic purge is planned for Round 3. For now use 'clear memory' only if you want to delete all memory."

    if cl == "web status":
        import os
        lines = [
            "Web Status", "=" * 50,
            "Built-in fallback  : DuckDuckGo HTML search via urllib",
            f"TAVILY_API_KEY     : {'SET' if os.getenv('TAVILY_API_KEY') else 'not set'}",
            f"SERPER_API_KEY     : {'SET' if os.getenv('SERPER_API_KEY') else 'not set'}",
            f"BRAVE_SEARCH_KEY   : {'SET' if os.getenv('BRAVE_SEARCH_API_KEY') else 'not set'}",
            "Round status       : basic search exists; full scrape/research comes in Web round",
        ]
        return True, "\n".join(lines)

    if cl == "pdf status":
        return True, (
            "PDF Status\n" + "=" * 50 +
            "\nRouting support     : ON\n"
            "Current capability : TXT/MD/PY/CSV/JSON ingest via RAG\n"
            "PDF reading        : planned for File/RAG round\n"
            "PDF generation     : planned for Tools/File Generator round\n"
            "Test route         : route why read this PDF and summarize it"
        )

    if cl == "image status":
        return True, (
            "Image Status\n" + "=" * 50 +
            "\nRouting support     : ON\n"
            "Image understanding: planned for multimodal/file round\n"
            "Image generation   : planned for image tool/API round\n"
            "Test route         : route why generate a banner image"
        )

    if cl in ("scores on",):
        _show_scores = True
        return True, "Evaluation scores enabled."
    if cl in ("scores off",):
        _show_scores = False
        return True, "Evaluation scores disabled."

    if cl.startswith("length "):
        style = cl.split(" ", 1)[1].strip()
        if style in ("short", "medium", "detailed"):
            _response_style = style
            return True, f"Response length: {style}"
        return True, "Options: short / medium / detailed"

    if cl == "clear":
        conversation_history.clear()
        return True, "Conversation cleared."

    if cl == "clear memory":
        _memos.clear()
        clear_user_context(clear_archive=True)
        return True, "All memory and user context cleared."

    if cl.startswith("remember "):
        text = c[9:].strip()
        if text:
            _memos.remember(text)
            return True, f"Saved: \"{text[:60]}\""
        return True, "Usage: remember <text>"

    if cl.startswith("recall domain "):
        name = c[14:].strip()
        k = _domains.recall(name)
        return True, f"Domain '{name}':\n{k}" if k else f"No domain: '{name}'"

    if cl.startswith("recall "):
        q = c[7:].strip()
        r = _memos.read(q)
        return True, f"Memory:\n{r}" if r else "Nothing found."

    if cl == "memory list":
        mems = _memos.list_memories()
        if not mems:
            return True, "No manual memories."
        lines = ["Manual Memories", "=" * 40]
        for idx, text in mems:
            lines.append(f"[{idx}] {text[:80]}")
        return True, "\n".join(lines)

    if cl == "memory clean":
        _memos.clear()
        return True, "Memory cleared."

    if cl.startswith("memory delete "):
        try:
            n = int(cl.split()[-1])
            return True, f"Memory #{n} deleted." if _memos.delete_memory(n) else f"#{n} not found."
        except ValueError:
            return True, "Usage: memory delete <n>"

    if cl.startswith("ingest file "):
        path = c[12:].strip()
        ok, msg = _memos.ingest_file(path)
        return True, msg

    if cl.startswith("rag search "):
        q = c[11:].strip()
        result = _memos.rag_search(q, top_k=5)
        return True, result if result else "No document matches found."

    if cl == "knowledge list":
        docs = _memos.list_documents()
        if not docs:
            return True, "No ingested documents."
        lines = ["Knowledge Documents", "=" * 40]
        for source, count in docs:
            lines.append(f"{source}  ({count} chunks)")
        return True, "\n".join(lines)

    if cl == "knowledge clear":
        _memos.clear_documents()
        return True, "Document knowledge cleared."

    if "web search" in cl or "search web" in cl:
        if "web search" in cl:
            q = cl.split("web search", 1)[1].strip()
        else:
            q = cl.split("search web", 1)[1].strip()
        if not q:
            return True, "Usage: web search <query>"

        # Risk analysis — web calls need explicit confirmation
        risk = analyze_risk(q)
        if risk.blocked:
            return True, f"Refusing to run web search: {risk.reason}"
        if risk.needs_confirmation:
            ans = input(f"This action will perform external web requests (risk level {risk.level}). Proceed? (y/n): ").strip().lower()
            if ans not in {"y", "yes"}:
                return True, "Web search cancelled by user."

        # Perform search + scrape + summarize
        try:
            results = perform_web_search_and_scrape(q, top_k=3, tier="medium")
        except Exception as e:
            return True, f"Web search failed: {e}"

        # Format display
        lines = [f"Search results for: {q}", "=" * 60]
        for i, r in enumerate(results, 1):
            title = r.get("title") or "(no title)"
            url = r.get("url") or ""
            snippet = (r.get("snippet") or "").strip()
            summary = (r.get("summary") or "").strip()
            lines.append(f"{i}. {title}")
            if url:
                lines.append(f"   URL: {url}")
            if snippet:
                lines.append(f"   Snippet: {snippet[:280]}")
            if summary:
                lines.append(f"   Summary: {summary[:600]}")
            lines.append("-")

        # Optionally ingest into semantic cache
        ingest = input("Store these summaries into semantic cache? (y/n): ").strip().lower()
        if ingest in {"y", "yes"}:
            stored = 0
            for r in results:
                try:
                    meta = {"source": r.get("url", ""), "intent": "web_search", "expert": "web_search", "tier": "medium"}
                    ok = _memos.semantic_cache_store(q, r.get("summary") or r.get("snippet") or "", metadata=meta)
                    if ok:
                        stored += 1
                except Exception:
                    pass
            lines.append(f"Saved {stored}/{len(results)} summaries to semantic cache.")

        return True, "\n".join(lines)

    if cl.startswith("learn domain "):
        parts = c[13:].strip().split(" ", 1)
        if len(parts) == 2:
            _domains.learn(parts[0], parts[1])
            return True, f"Learned domain '{parts[0]}'."
        return True, "Usage: learn domain <name> <knowledge>"

    if cl == "domains":
        d = _domains.all_domains()
        if not d:
            return True, "No domains."
        lines = ["Domains", "=" * 40]
        for name, know in d.items():
            lines.append(f"  {name}: {know[:60]}")
        return True, "\n".join(lines)

    if cl.startswith("delete domain "):
        name = c[14:].strip()
        return True, f"Deleted '{name}'." if _domains.delete(name) else f"Not found: '{name}'"

    if cl.startswith("goal add "):
        g = _goals.add(c[9:].strip())
        return True, f"Goal #{g.id}: {g.description}"

    if cl == "goals":
        return True, _goals.format_goals()

    if cl.startswith("goal plan "):
        try:
            n = int(cl.split()[-1])
            goal = _goals.get(n)
            if not goal:
                return True, f"Goal #{n} not found."
            # Deterministic local plan: no LLM/API needed.
            desc = goal.description
            plan = [
                f"Define the exact success criteria for: {desc}",
                "Break the work into small files/features and backup the current version.",
                "Implement the safest core feature first.",
                "Run manual tests and benchmark command.",
                "Fix failed tests, then save a clean release zip.",
            ]
            _goals.set_plan(n, plan)
            return True, _goals.format_goals()
        except ValueError:
            return True, "Usage: goal plan <n>"

    if cl == "goal next":
        return True, _goals.next_step()

    if cl == "goal clear":
        _goals.clear()
        return True, "All goals cleared."

    if cl.startswith("goal done "):
        try:
            n = int(cl.split()[-1])
            return True, f"Goal #{n} done." if _goals.mark_done(n) else f"#{n} not found."
        except ValueError:
            return True, "Usage: goal done <n>"

    if cl.startswith("goal delete "):
        try:
            n = int(cl.split()[-1])
            return True, f"Goal #{n} deleted." if _goals.delete(n) else f"#{n} not found."
        except ValueError:
            return True, "Usage: goal delete <n>"

    if cl in ("stats", "analytics"):
        extra = (
            f"\nMemOS memories     : {_memos.count()}\n"
            f"Cache size         : {_cache.size()}\n"
            f"Domains            : {len(_domains.all_domains())}\n"
            f"Goals              : {len(_goals.list_goals())}\n"
            f"Documents          : {len(_memos.list_documents())}\n"
            f"Scores shown       : {'on' if _show_scores else 'off'}\n"
        )
        cooling = get_cooldown_tracker().cooling_models()
        if cooling:
            extra += f"Models cooling     : {', '.join(cooling)}\n"
        return True, _analytics.summary() + extra

    if cl == "self status":
        lines = [
            "TO-MoE Self Status", "=" * 40,
            "Mode               : ChatGPT-style smart routed terminal prototype",
            "Reality check      : Not real AGI / not self-aware",
            f"Memory records     : {_memos.count()}",
            f"Domains            : {len(_domains.all_domains())}",
            f"Goals              : {len(_goals.list_goals())}",
            f"Documents          : {len(_memos.list_documents())}",
            f"Exact cache size   : {_cache.size()}",
            f"Semantic cache     : {_memos.semantic_cache_count()}",
            f"Maybe buffer       : {_memos.maybe_buffer_count()}",
            f"LLM calls logged   : {len(_analytics.logs)}",
        ]
        return True, "\n".join(lines)

    if cl == "costs":
        tokens = sum(l.estimated_tokens for l in _analytics.logs)
        est = tokens * 0.000001
        lines = [
            "Cost Estimate", "=" * 40,
            f"Estimated tokens   : {tokens:,}",
            f"If paid (rough)    : ~${est:.4f}",
            f"Actual cost        : $0.00 (free models)",
            f"Saved vs GPT-4     : ~${tokens * 0.00001:.2f}",
        ]
        return True, "\n".join(lines)

    if cl == "benchmark":
        return True, _benchmark.run(_analytics, _cache, get_cooldown_tracker())

    if cl.startswith("risk "):
        query = c[5:].strip()
        risk = analyze_risk(query)
        lines = [
            "Risk Analysis", "=" * 40,
            f"Level    : {risk.level}/4",
            f"Blocked  : {'YES' if risk.blocked else 'No'}",
            f"Confirm  : {'Required' if risk.needs_confirmation else 'Not needed'}",
            f"Reason   : {risk.reason}",
        ]
        return True, "\n".join(lines)

    if cl == "router feedback log":
        if not _feedback_log_path.exists():
            return True, "No router feedback records yet."
        try:
            rows = _feedback_log_path.read_text(encoding="utf-8").strip().splitlines()[-10:]
        except Exception as exc:
            return True, f"Could not read feedback log: {exc}"
        if not rows:
            return True, "No router feedback records yet."
        lines = ["Router Feedback Log", "=" * 50]
        for row in rows:
            try:
                data = json.loads(row)
                lines.append(f"{data.get('feedback','?').upper()} | {data.get('model_tier','?')} | {data.get('route_source','?')} | {data.get('query','')[:70]}")
            except Exception:
                lines.append(row[:120])
        return True, "\n".join(lines)

    if cl.startswith("feedback good"):
        note = c[13:].strip()
        _analytics.feedback_good += 1
        msg = _append_router_feedback("good", note)
        return True, f"Feedback saved. {msg}"

    if cl.startswith("feedback bad"):
        note = c[12:].strip()
        _analytics.feedback_bad += 1
        msg = _append_router_feedback("bad", note)
        return True, f"Feedback noted. {msg}"

    if cl == "models":
        from llm_factory import TIER_MODELS
        lines = [
            "Models", "=" * 50,
            f"Easy   (Heuristic) : {TIER_MODELS.get('easy')}",
            f"Medium (Symbolic)  : {TIER_MODELS.get('medium')}",
            f"Hard   (Temporal)  : {TIER_MODELS.get('hard')}",
            f"Fallback           : openrouter/free",
        ]
        cooling = get_cooldown_tracker().cooling_models()
        if cooling:
            lines.append(f"Cooling            : {', '.join(cooling)}")
        return True, "\n".join(lines)

    if cl == "config":
        key = os.getenv("OPENROUTER_API_KEY", "")
        masked = f"{key[:8]}...{key[-4:]}" if len(key) > 12 else "NOT SET"
        lines = [
            "Config", "=" * 40,
            f"API Key            : {masked}",
            f"Response style     : {_response_style}",
            f"Scores             : {'on' if _show_scores else 'off'}",
        ]
        return True, "\n".join(lines)

    return False, ""


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

COLORS = {"heuristic": "", "symbolic": "", "temporal": ""}
RESET = ""


def _print_banner():
    print("""
╔══════════════════════════════════════════════════════════════╗
║     TO-MoE Round 5.4.5: Injection Firewall + Memory Privacy Guard  ║
║     Metadata Split · Jailbreak Taxonomy · Safe Degradation  ║
╚══════════════════════════════════════════════════════════════╝
Type your question. Type 'help' for all commands.
""")


def _print_result(state: Dict[str, Any], score=None, correction=None,
                  tool_plan=None, show_traces: bool = False):
    if not _debug_mode and not show_traces and not _show_scores:
        _display_answer(state.get("final_output", "(no answer)"))
        return
    expert   = state.get("active_expert", "unknown")
    diff     = state.get("difficulty_score", 0.0)
    loops    = state.get("loop_depth", 1)
    answer   = state.get("final_output", "(no answer)")
    lang     = state.get("detected_language", "")
    intent   = state.get("detected_intent", "")
    fallback = state.get("was_fallback", False)
    traces   = state.get("reasoning_traces", [])

    color = COLORS.get(expert, "")
    fb    = " [fallback]" if fallback else ""

    print("\n" + "─" * 66)
    print(f"  Expert : {color}{expert.upper()}{RESET}{fb}")
    print(f"  Score  : {diff:.2f} | Intent: {intent} | Lang: {lang}")
    routing_debug = state.get("routing_debug", {}) or {}
    if routing_debug:
        tier = routing_debug.get("model_tier", "")
        src = routing_debug.get("route_source", "")
        dens = routing_debug.get("semantic_density", 0)
        conf = routing_debug.get("confidence")
        level = routing_debug.get("router_level", "")
        route_line = f"  Route  : tier={tier} | source={src} | density={dens:.2f} | router_depth={loops}"
        if conf is not None:
            route_line += f" | confidence={float(conf):.1f}%"
        if level:
            route_line += f" | level={level}"
        print(route_line)
        if any(k in routing_debug for k in ("keyword_score", "intent_score", "complexity_score", "history_score", "domain_score")):
            print(
                f"  Signals: kw={float(routing_debug.get('keyword_score', 0) or 0):.2f} | "
                f"intent={float(routing_debug.get('intent_score', 0) or 0):.2f} | "
                f"complex={float(routing_debug.get('complexity_score', 0) or 0):.2f} | "
                f"history={float(routing_debug.get('history_score', 0) or 0):.2f} | "
                f"domain={float(routing_debug.get('domain_score', 0) or 0):.2f}"
            )
        if _debug_mode:
            print(
                f"  Context: injected={bool(routing_debug.get('runtime_context_injected'))} | "
                f"session_chars={int(routing_debug.get('session_context_chars', 0) or 0)} | "
                f"summary_chars={int(routing_debug.get('deep_history_summary_chars', 0) or 0)} | "
                f"kv={int(routing_debug.get('key_value_entity_count', 0) or 0)}"
            )
            if routing_debug.get('micro_anchor_context_stitched'):
                print(
                    f"  ContextEviction: stitched_target_chars={int(routing_debug.get('micro_anchor_context_target_chars', 0) or 0)}"
                )
        loops_used = routing_debug.get("thinking_loops_used")
        loops_executed = routing_debug.get("thinking_loops_executed", loops_used)
        loop_status = routing_debug.get("loop_status")
        failed_at = routing_debug.get("loop_failed_at")
        policy = str(routing_debug.get("loop_policy", ""))
        loops_planned = routing_debug.get("thinking_loops_planned")
        if not loops_planned:
            if ":" in policy:
                loops_planned = policy.split(":", 1)[1]
            elif loops_used:
                loops_planned = str(loops_used)
            else:
                loops_planned = str(loops)
        loops_planned = str(loops_planned)
        if loops_executed is not None or loop_status or policy or failed_at:
            if loop_status == "failed" and failed_at:
                executed_display = f"{loops_executed if loops_executed is not None else 0}/{loops_planned}"
                status_display = f"failed at loop {failed_at}"
            else:
                executed_display = str(loops_executed if loops_executed is not None else "-")
                status_display = str(loop_status or "-")
            print(f"  Loops  : planned={loops_planned} | executed={executed_display} | status={status_display}")
        if routing_debug.get("hard_reality_clamped"):
            print("  Guard  : hard reality clamp applied")
        if routing_debug.get("quality_guard_repaired"):
            print(f"  Guard  : repaired={routing_debug.get('quality_guard_reason', 'quality guard')}")
        if routing_debug.get("context_quality_guard_applied"):
            print(f"  Guard  : context-lock={routing_debug.get('context_quality_guard_reason', 'context quality guard')}")
        if routing_debug.get("safety_category") and routing_debug.get("safety_category") != "safe":
            print(f"  Safety : category={routing_debug.get('safety_category')}")
        if routing_debug.get("api_quality_guard_repair_used"):
            print(f"  Guard  : api-repair={routing_debug.get('api_quality_guard_repair_reason', 'api repair')}")
        if routing_debug.get("api_quality_guard_repair_failed"):
            print(f"  Guard  : api-repair-failed={routing_debug.get('api_quality_guard_repair_reason', 'api repair failed')}")
        if routing_debug.get("quality_escalation_triggered"):
            print(
                f"  Guard  : silent escalation {routing_debug.get('quality_escalation_from', 'easy')}→"
                f"{routing_debug.get('quality_escalation_to', 'medium')} | "
                f"reason={routing_debug.get('quality_escalation_reason', 'quality scan failed')}"
            )
        if routing_debug.get("context_stitched"):
            print("  Context: short follow-up stitched to previous assistant answer")

    # Tool plan summary
    if tool_plan and tool_plan.tools_needed:
        tools_str = ", ".join(tool_plan.tools_needed)
        print(f"  Tools  : {tools_str}")

    # Self-correction issues
    if correction and correction.needs_correction and correction.issues:
        print(f"  Notice : {' | '.join(correction.issues)}")

    # Evaluation score
    if score and _show_scores:
        print(f"  Eval   : {score.breakdown}")

    if _debug_mode and traces:
        print("  Loop Trace:")
        for i, trace in enumerate(traces, 1):
            short = str(trace).replace("\n", " ")
            if len(short) > 140:
                short = short[:137] + "..."
            print(f"    [{i}] {short}")

    print("─" * 66)
    print("\nAnswer:\n")

    for line in answer.splitlines():
        if line.strip():
            if len(line) > 72:
                print(textwrap.fill(line, width=72, subsequent_indent="  "))
            else:
                print(line)
        else:
            print()

    print("\n" + "─" * 66)

    if (show_traces or _debug_mode) and traces:
        print("\nReasoning Traces:\n")
        for i, trace in enumerate(traces, 1):
            print(f"  [{i}] {trace[:300]}{'...' if len(trace) > 300 else ''}\n")



# ---------------------------------------------------------------------------
# Round 5 — Silent quality escalation
# ---------------------------------------------------------------------------

def _silent_escalate_easy_to_medium(final_state: Dict[str, Any], user_input: str, intent: str, language: str) -> Dict[str, Any]:
    """Wipe a failed Easy answer and regenerate through Medium before display.

    This preserves the ChatGPT/Claude-like user vibe: the user never sees the
    bad Easy draft, backend busy text, or crash report. Debug mode still shows
    the recovery trace for testing.
    """
    qd = final_state.get("routing_debug", {}) or {}
    quality_scan = qd.get("quality_scan") or response_quality_scan(
        user_input,
        final_state.get("final_output", ""),
        intent,
        language,
        qd.get("model_tier", "easy"),
    )
    _debug_print(f"[QualityGuard] Easy output rejected; silent escalation Easy→Medium. failures={quality_scan.get('failures', [])}")

    escalation_state = dict(final_state)
    escalation_state["user_input"] = user_input
    escalation_state["original_user_input"] = final_state.get("original_user_input", user_input)
    escalation_state["detected_intent"] = intent
    escalation_state["detected_language"] = language
    escalation_state["active_expert"] = "symbolic"
    escalation_state["difficulty_score"] = 0.58
    escalation_state["loop_depth"] = 2
    escalation_state["final_output"] = ""
    escalation_state["was_fallback"] = False
    escalation_state["is_quarantined"] = True
    escalation_state["routing_debug"] = build_quality_escalation_debug(qd, quality_scan)
    escalation_state["reasoning_traces"] = list(final_state.get("reasoning_traces", []) or []) + [
        "[QualityGuard] Easy answer wiped before display; silently escalated to Medium."
    ]

    try:
        if _debug_mode:
            medium_result = symbolic_bridge_expert(escalation_state)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                medium_result = symbolic_bridge_expert(escalation_state)
        merged = dict(escalation_state)
        merged.update(medium_result or {})
        # Preserve escalation metadata after medium expert writes its loop debug.
        merged_debug = build_quality_escalation_debug(merged.get("routing_debug", {}) or {}, quality_scan)
        merged_debug.update({
            "quality_escalation_completed": True,
            "quality_scan": quality_scan,
        })
        merged["routing_debug"] = merged_debug
        merged["active_expert"] = "symbolic"
        merged["difficulty_score"] = 0.58
        merged["loop_depth"] = 2
        merged["reasoning_traces"] = list(final_state.get("reasoning_traces", []) or []) + [
            "[QualityGuard] Easy answer wiped before display; silently escalated to Medium.",
        ] + list((medium_result or {}).get("reasoning_traces", []) or [])
        return merged
    except Exception as exc:
        _debug_print(f"[QualityGuard] Silent escalation failed: {exc}")
        fallback = graceful_busy_response(user_input, final_state.get("final_output", ""), language)
        final_state["final_output"] = fallback
        qd = build_quality_escalation_debug(qd, quality_scan)
        qd.update({"quality_escalation_failed": str(exc)})
        final_state["routing_debug"] = qd
        return final_state

# ---------------------------------------------------------------------------
# Main REPL
# ---------------------------------------------------------------------------

def main():
    global _last_feedback_payload, _easy_failure_lock_turns
    _print_banner()
    print("Compiling graph...", end=" ", flush=True)
    graph = build_graph()
    print("OK\n")

    conversation_history: List[ConversationMessage] = []
    session_summary: str = ""
    last_state: Dict[str, Any] = {}
    last_score = None
    last_correction = None

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue

        # Guard: if architecture/documentation arrows are pasted into the REPL,
        # do not send them to the LLM. This prevents confusing Windows CMD/app usage.
        if user_input.strip().startswith(("→", "->")):
            print("This looks like a pipeline note, not a user question. Type a real test command like: help")
            continue

        if not user_input.lower() == "help" and user_input.lower().strip() in {"user input", "command parser", "language detector", "intent detector"}:
            print("Type an actual question/command here. For command list, type: help")
            continue

        if user_input.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break

        # Round 3: pasted terminal/log interceptor. Keep logs out of normal chat.
        if looks_like_pasted_terminal_log(user_input):
            print("This looks like pasted terminal logs. Do you want me to analyze it? If yes, send: analyze logs: <paste logs>")
            continue

        # Round 3.3: update universal user context silently, then let the
        # selected LLM generate the user-facing reply. No local canned memory
        # replies for normal chat, so the experience stays ChatGPT/Claude-like.
        context_update_notice = extract_user_context_update(user_input) or ""
        if context_update_notice and "Low-confidence context candidate saved" in context_update_notice:
            _memos.maybe_buffer_add(
                user_input,
                reason="auto low-confidence context candidate from conversation",
                confidence=0.48,
                metadata={"intent": "maybe_context", "needs_confirmation": True},
            )

        # Very short negative feedback like "galat", "wrong", "bekar" is treated
        # as router/answer feedback for the last turn, not as a new LLM prompt.
        if _is_short_negative_feedback(user_input) and _last_feedback_payload:
            _analytics.feedback_bad += 1
            msg = _append_router_feedback("bad", user_input)
            print(f"Router feedback noted. {msg}")
            continue

        if user_input.lower() == "traces":
            if last_state:
                _print_result(last_state, last_score, last_correction, show_traces=True)
            else:
                print("No previous query yet.")
            continue

        if user_input.lower() == "review last":
            if not last_state:
                print("No previous answer yet.")
            else:
                issues = last_correction.issues if last_correction else []
                print("\nLast Answer Review")
                print("=" * 40)
                print(f"Expert   : {last_state.get('active_expert', 'unknown')}")
                print(f"Intent   : {last_state.get('detected_intent', 'unknown')}")
                print(f"Fallback : {last_state.get('was_fallback', False)}")
                if last_score:
                    print(f"Score    : {last_score.total}/100")
                    print(f"Details  : {last_score.breakdown}")
                print(f"Issues   : {', '.join(issues) if issues else 'None'}\n")
            continue

        # ── Command parser ──────────────────────────────────────────────
        handled, response = _handle_command(user_input, conversation_history)
        if handled:
            if user_input.lower().strip() in {"clear memory", "clear", "memory clean"}:
                session_summary = ""
            if response:
                print(f"\n{response}\n")
            continue

        # ── Step 1: Language + Intent detection ─────────────────────────
        language = detect_language(user_input)
        intent   = detect_intent(user_input)



        # Round 5.4: Capability-Aware Routing Firewall.
        # Difficulty != capability. Short prompts like "ok", "ye sahi hai?",
        # "error kyu?", or "ham kidhar the?" can require previous context,
        # memory, or technical/project understanding. Easy is allowed only when
        # this local gate says the task is standalone + low risk.
        capability_guard = capability_firewall_scan(
            user_input,
            conversation_history,
            intent=intent,
            language=language,
            easy_failure_lock_turns=_easy_failure_lock_turns,
        )

        # Round 5.3: Universal Micro-Anchor Gate, now protected by Round 5.4.
        # Any <=3-word input may become MicroAnchor only when Easy is safe.
        # If capability_guard blocks Easy, full context stays available and the
        # router restores Medium/Hard instead of producing generic Easy text.
        micro_anchor_gate = is_micro_anchor_prompt(user_input) and bool(capability_guard.get("easy_allowed", True))
        micro_anchor_summary = ""
        affirmative_trigger_guard = False
        affirmative_parent_tier = ""
        affirmative_parent_summary = ""
        affirmative_guard_payload = {"active": False}
        if micro_anchor_gate:
            # Round 5.3.3: if the short input is an affirmative answer to the
            # previous assistant action/permission question, do NOT let the
            # MicroAnchor Easy clamp answer it. Restore the parent tier.
            affirmative_guard_payload = detect_affirmative_trigger_guard(user_input, conversation_history)
            if affirmative_guard_payload.get("active"):
                affirmative_trigger_guard = True
                affirmative_parent_tier = str(affirmative_guard_payload.get("parent_tier", "medium") or "medium").lower()
                if affirmative_parent_tier not in {"medium", "hard"}:
                    affirmative_parent_tier = "medium"
                affirmative_parent_summary = str(
                    affirmative_guard_payload.get("parent_summary")
                    or affirmative_guard_payload.get("previous_assistant_question")
                    or "Previous assistant asked for confirmation to continue."
                )
                # Bypass MicroAnchor context eviction for this turn. The user is
                # approving continuation of a parent task, so the parent context
                # and parent tier must stay available.
                micro_anchor_gate = False
                context_update_notice = ""
                if _debug_mode:
                    print(f"\n[ContextEviction] Affirmative Trigger Guard Active | Escalating to Parent Context Tier")
            else:
                # Micro anchors are ephemeral reactions, not memory-update turns.
                context_update_notice = ""
                micro_anchor_summary = build_micro_anchor_rolling_summary(conversation_history, max_turns=10)
                micro_anchor_summary = (micro_anchor_summary or "Context: Continue the current conversation naturally.").strip()
                if _debug_mode:
                    print(f"\n[ContextEviction] MicroAnchor Gate Active | words <= 3")
                    print("[ContextEviction] Background Rolling Summary Injected")
                    print(f"[ContextEviction] Context Stitched Target Length > 0 | chars={len(micro_anchor_summary)}")

        if (not micro_anchor_gate) and is_micro_anchor_prompt(user_input) and not capability_guard.get("easy_allowed", True):
            if _debug_mode:
                print(
                    "\n[CapabilityFirewall] MicroAnchor Easy bypassed | "
                    f"capability={capability_guard.get('capability_required')} | "
                    f"reason={capability_guard.get('routing_reason')}"
                )

        # Round 2.2 quality-first policy:
        # casual chat should normally use the Easy LLM (1 pass) so the assistant
        # feels natural. Deterministic local small-talk is kept only inside the
        # quality guard as emergency fallback/repair when the model fails.

        # Round 2.2 quality-first: micro follow-ups are local only after
        # deterministic local tool/knowledge/system answers. Follow-ups after real
        # LLM answers are stitched with context and sent through the model.
        last_assistant = _last_assistant_message(conversation_history)
        # Round 3.3: even tiny follow-ups like "mtlb" should normally go
        # through the Easy LLM with recent context. Local micro replies made
        # the assistant feel like a template bot.
        micro_local = None
        if micro_local:
            if _debug_mode:
                print("\n[Heuristic] Local micro-followup (no API).")
            _display_answer(micro_local)
            conversation_history.append(ConversationMessage(role="user", content=user_input))
            conversation_history.append(ConversationMessage(role="assistant", content=micro_local, expert_used="local_micro_followup"))
            session_summary, conversation_history = _compact_session_if_needed(conversation_history, session_summary)
            _analytics.log(QueryLog(
                query=user_input, expert="heuristic", model="local_micro_followup",
                intent=intent, language=language,
                was_cached=False, was_fallback=False, was_local=True,
                response_length=len(micro_local), latency_ms=0,
            ))
            continue

        # Round 3: every request carries a clean sliding session window.
        session_summary, conversation_history = _compact_session_if_needed(conversation_history, session_summary)
        clean_history = _clean_session_history(conversation_history)
        session_context = build_session_context(clean_history, max_messages=SESSION_WINDOW_MESSAGES, summary=session_summary)
        profile_context = user_context_system_prompt()
        if context_update_notice:
            profile_context = (profile_context + "\n\n" if profile_context else "") + (
                "Current user message updated the stored context: " + context_update_notice +
                "\nIf the current user is telling you to remember/update something, acknowledge naturally. "
                "Do not mention JSON, local storage, profile files, or memory internals."
            )
        kv_context = key_value_entities_context()

        if micro_anchor_gate:
            # Evict the full raw history/context stack for this turn. Only the
            # one-line rolling summary + strict Micro-Anchor controller goes to
            # the Easy LLM. No semantic cache/RAG/archive lookup is needed.
            clean_history = []
            session_context = micro_anchor_summary
            archive_context = ""
            maybe_context = ""
            semantic_cache_hit = {}
            semantic_cache_context = ""
            micro_anchor_summary = (micro_anchor_summary or "Context: Continue the current conversation naturally.").strip()
            combined_archive_context = micro_anchor_system_clamp(micro_anchor_summary)
            if _debug_mode and len(combined_archive_context.strip()) > 0:
                print(f"[ContextEviction] Prompt Interceptor Payload Stitched | target_chars={len(combined_archive_context.strip())}")
        else:
            archive_context = relevant_episodic_memory_context(user_input, limit=5)
            maybe_context = _memos.maybe_buffer_search(user_input, threshold=0.62, top_k=3)

            # Round 4.2: semantic cache is now an adaptive LLM-assist/context accelerator,
            # NOT a final-answer replacement. Cache hits still call an LLM. The router
            # chooses Easy only for casual/simple cached context and Medium for heavy
            # architecture/code/deep cached context to preserve quality.
            semantic_cache_hit = {}
            semantic_cache_context = ""
            cache_allowed, cache_reason = semantic_cache_allowed(
                user_input,
                intent=intent,
                context_update_notice=context_update_notice,
                context_stitched=False,
            )
            if cache_allowed:
                hit = _memos.semantic_cache_lookup(user_input, threshold=0.88, top_k=3)
                if hit:
                    semantic_cache_hit = hit
                    semantic_cache_context = (
                        "[Semantic Cache Assist - DO NOT answer from this text verbatim]\n"
                        "A previous high-quality answer to a similar stable question was found. "
                        "Use it only as retrieved context, then answer the current user naturally as the same assistant.\n"
                        f"Similarity score: {float(hit.get('score', 0.0)):.2f}; source question: {hit.get('query', '')}\n"
                        f"Adaptive cache route: {hit.get('assist_tier', hit.get('cache_route_tier', 'medium'))} | reason: {hit.get('assist_reason', hit.get('cache_policy_reason', 'quality-first cache policy'))}\n"
                        f"Cached context snippet:\n{str(hit.get('context_snippet') or hit.get('answer', '')).strip()}"
                    )
                    if _debug_mode:
                        print(
                            "\n[SemanticCache] HIT-AS-CONTEXT "
                            f"score={float(hit.get('score', 0.0)):.2f} "
                            f"lex={float(hit.get('lexical_score', 0.0)):.2f} "
                            f"id={hit.get('id', '')} "
                            f"tokens_saved≈{hit.get('estimated_tokens_saved', 0)}"
                        )
                        print(f"[SemanticCache] API/LLM call still allowed; adaptive tier={hit.get('assist_tier', hit.get('cache_route_tier', 'medium'))} | reason={hit.get('assist_reason', hit.get('cache_policy_reason', ''))}")
                elif _debug_mode:
                    print(f"\n[SemanticCache] MISS | reason={cache_reason}")
            elif _debug_mode:
                print(f"\n[SemanticCache] SKIP | reason={cache_reason}")

            combined_archive_context = archive_context
            if semantic_cache_context:
                combined_archive_context = (combined_archive_context + "\n---\n" if combined_archive_context else "") + semantic_cache_context
            if maybe_context:
                combined_archive_context = (combined_archive_context + "\n---\n" if combined_archive_context else "") + "[Maybe Important Buffer]\n" + maybe_context

        runtime_context_header = build_global_context_header(
            sliding_window_array=session_context,
            deep_history_summary=micro_anchor_summary if micro_anchor_gate else session_summary,
            key_value_entities=kv_context,
            profile_context=profile_context,
            memory_context=combined_archive_context,
        )

        # First try broader contextual follow-up stitching, then micro stitching.
        # Micro-anchor turns intentionally avoid full raw-history stitching; they
        # rely only on the one-line rolling summary injected above. Affirmative
        # guard turns are different: they confirm a previous action question, so
        # we stitch the confirmation to the parent context and restore parent tier.
        if affirmative_trigger_guard:
            graph_user_input = (
                "[Affirmative Trigger Continuation]\n"
                "The user gave a short affirmative reply to the previous assistant action/permission question.\n"
                f"Previous parent context/question:\n{affirmative_parent_summary}\n\n"
                f"Current user reply: {user_input}\n"
                "Treat this as approval to continue the previous action/task. Do not answer with a generic acknowledgement."
            )
            context_stitched = True
            _debug_print("[Context] Affirmative reply stitched to parent context.")
        elif micro_anchor_gate:
            graph_user_input = user_input
            context_stitched = False
        else:
            graph_user_input, context_stitched, session_context = stitch_contextual_followup(user_input, clean_history, summary=session_summary)
            if not context_stitched:
                parent_answer_for_stitch = _last_substantive_assistant_response(clean_history) or _last_assistant_response(clean_history)
                graph_user_input, context_stitched = stitch_micro_followup(user_input, parent_answer_for_stitch)
            if context_stitched:
                _debug_print("[Context] Follow-up stitched to recent session context.")

        # ── Step 2: Risk analysis ────────────────────────────────────────
        risk = analyze_risk(user_input)
        if risk.blocked:
            print(f"\n[Risk] Blocked: {risk.reason}\n")
            continue
        if risk.needs_confirmation:
            confirm = input(f"\n[Risk] {risk.reason}\nProceed? (yes/no): ").strip().lower()
            if confirm not in ("yes", "y"):
                print("Cancelled.\n")
                continue

        # ── Step 3: Tool planning ────────────────────────────────────────
        tool_plan = plan_tools(user_input, intent)

        # ── Step 4: Exact response cache check ───────────────────────────
        # Round 4.1 policy: normal chat must still be spoken by an LLM.
        # Do not return cached final answers for user-facing conversation.
        # Exact cache is kept only as an internal metric/tool cache for future use.
        cached = None

        # ── Step 5: Local calculator ─────────────────────────────────────
        calc = None if micro_anchor_gate else _try_local_calc(user_input)
        if calc:
            if _debug_mode:
                print(f"\n[Heuristic] Local calc (no API).")
            _display_answer(calc)
            conversation_history.append(ConversationMessage(role="user", content=user_input))
            conversation_history.append(ConversationMessage(role="assistant", content=calc, expert_used="local_calc"))
            session_summary, conversation_history = _compact_session_if_needed(conversation_history, session_summary)
            _analytics.log(QueryLog(
                query=user_input, expert="heuristic", model="local_calc",
                intent="calculation", language=language,
                was_cached=False, was_fallback=False, was_local=True,
                response_length=len(calc), latency_ms=0,
            ))
            _cache.set(user_input, calc)
            continue

        local_answer = None if micro_anchor_gate else _try_local_knowledge(user_input, language)
        if local_answer:
            if _debug_mode:
                print(f"\n[Heuristic] Local knowledge (no API).")
            _display_answer(local_answer)
            conversation_history.append(ConversationMessage(role="user", content=user_input))
            conversation_history.append(ConversationMessage(role="assistant", content=local_answer, expert_used="local_knowledge"))
            session_summary, conversation_history = _compact_session_if_needed(conversation_history, session_summary)
            _analytics.log(QueryLog(
                query=user_input, expert="heuristic", model="local_knowledge",
                intent=intent, language=language,
                was_cached=False, was_fallback=False, was_local=True,
                response_length=len(local_answer), latency_ms=0,
            ))
            _cache.set(user_input, local_answer)
            continue

        # ── Round 4.1: Semantic cache has already been checked above. ──
        # A hit is injected into runtime context and may down-route to Easy LLM,
        # but it never returns a final user-facing answer by itself.

        # ── Step 6: LangGraph pipeline ───────────────────────────────────
        initial_state: GraphState = {
            "user_input":           graph_user_input,
            "original_user_input":  user_input,
            "context_stitched":     context_stitched,
            "conversation_history": clean_history,
            "session_context":      session_context,
            "session_summary":      micro_anchor_summary if micro_anchor_gate else session_summary,
            "deep_history_summary": micro_anchor_summary if micro_anchor_gate else session_summary,
            "profile_context":      profile_context,
            "key_value_entities":   load_assistant_profile().get("key_value_entities", {}),
            "runtime_context_header": runtime_context_header,
            "archive_context":      combined_archive_context,
            "context_update_notice": context_update_notice,
            "semantic_cache_hit":   semantic_cache_hit,
            "maybe_important_context": maybe_context,
            "micro_anchor_gate":   micro_anchor_gate,
            "micro_anchor_summary": micro_anchor_summary,
            "affirmative_trigger_guard": affirmative_trigger_guard,
            "affirmative_parent_tier": affirmative_parent_tier,
            "affirmative_parent_summary": affirmative_parent_summary,
            "capability_guard":     capability_guard,
            "detected_language":    language,
            "detected_intent":      intent,
            "is_followup":          False,
            "response_style":       _response_style,
            "difficulty_score":     0.0,
            "loop_depth":           1,
            "memory_context":       "",
            "active_expert":        "",
            "reasoning_traces":     [],
            "final_output":         "",
            "was_fallback":         False,
            "domain_context":       "",
            "request_id":           _new_request_id(),
            "is_quarantined":       True,
            "routing_debug":        {},
            "route_feedback":       {},
            "user_feedback_signal": "",
            "debug_enabled":        _debug_mode,
            "pasted_log_detected":  False,
            "seamless_mode":        not _debug_mode,
        }

        _debug_print("\nProcessing...")
        if _debug_mode:
            print(f"[Debug] mode=ON | clean_chat=False | user_input={user_input[:120]!r}")
        start_time = time.time()

        try:
            if _debug_mode:
                final_state = graph.invoke(initial_state)
            else:
                with contextlib.redirect_stdout(io.StringIO()):
                    final_state = graph.invoke(initial_state)
        except Exception as exc:
            print(f"\n[ERROR] {exc}\n")
            continue

        latency_ms = (time.time() - start_time) * 1000

        # Round 5: pre-display quality scan. If the Easy tier produced broken
        # text, wipe it and silently retry through Medium before user sees it.
        qd_pre = final_state.get("routing_debug", {}) or {}
        escalate_needed, qscan = should_silent_escalate_to_medium(
            user_input,
            final_state.get("final_output", ""),
            intent,
            language,
            final_state.get("active_expert", ""),
            qd_pre.get("model_tier", ""),
            context_dependency=bool(capability_guard.get("context_dependency")),
            memory_required=bool(capability_guard.get("memory_required")),
            capability_required=str(capability_guard.get("capability_required", "")),
            easy_allowed=bool(capability_guard.get("easy_allowed", True)),
        )
        quality_escalated_this_turn = bool(qd_pre.get("quality_escalation_required") or escalate_needed)
        if quality_escalated_this_turn:
            final_state = _silent_escalate_easy_to_medium(final_state, user_input, intent, language)
            _easy_failure_lock_turns = 3
        elif _easy_failure_lock_turns > 0:
            _easy_failure_lock_turns = max(0, _easy_failure_lock_turns - 1)

        answer = final_state.get("final_output", "")
        answer, safety_meta, safety_meta_only = split_safety_metadata_from_answer(answer)
        if safety_meta:
            qd_meta = dict(final_state.get("routing_debug", {}) or {})
            qd_meta["safety_metadata_separated"] = True
            qd_meta["safety_metadata_keys"] = sorted(safety_meta.keys())
            final_state["routing_debug"] = qd_meta
            final_state["final_output"] = answer
        if safety_meta_only:
            qd_meta = dict(final_state.get("routing_debug", {}) or {})
            qd_meta.update({
                "context_quality_guard_applied": True,
                "context_quality_guard_reason": "api repair required: safety metadata leaked into answer field",
                "context_quality_guard_block_commit": True,
                "safety_answer_field_contamination": True,
            })
            final_state["routing_debug"] = qd_meta

        if not answer or not answer.strip():
            answer = "I could not generate a useful answer. Please try again in 1-2 minutes or switch model."
            final_state["final_output"] = answer

        # Round 5.4.1: state-aware Context QualityGuard runs for every tier,
        # not only Easy. This catches generic Medium/Hard replies like
        # "Anytime" or "Aur batao kya chal raha hai" when context was required.
        last_substantive_for_guard = _last_substantive_assistant_response(conversation_history)
        guarded_answer, guard_replaced, guard_reason, guard_commit_safe = context_quality_guard_response(
            user_input,
            answer,
            intent,
            language,
            context_dependency=bool(capability_guard.get("context_dependency") or context_stitched),
            memory_required=bool(capability_guard.get("memory_required")),
            capability_required=str(capability_guard.get("capability_required", "")),
            last_substantive_response=last_substantive_for_guard,
        )
        if guard_replaced:
            _debug_print(f"[QualityGuard] Context Quality Lock flagged: {guard_reason}")
            qd = dict(final_state.get("routing_debug", {}) or {})
            qd.update({
                "context_quality_guard_applied": True,
                "context_quality_guard_reason": guard_reason,
                "context_quality_guard_commit_safe": bool(guard_commit_safe),
            })
            final_state["routing_debug"] = qd

            # If the guard only separated metadata from the answer, use the cleaned
            # answer string. This is not a local rewrite; it removes evaluator
            # metadata from the display field. Scope commit locks keep the API text.
            if guard_commit_safe and guarded_answer != answer and not str(guard_reason).startswith("scope commit lock"):
                answer = guarded_answer
                final_state["final_output"] = answer

            # Round 5.4.2: final answer must come from API. QualityGuard never
            # replaces with local deterministic text. It requests API repair.
            if not guard_commit_safe:
                repaired_api_answer, api_ok, api_reason = _api_quality_guard_repair(
                    user_input,
                    answer,
                    intent,
                    language,
                    capability_guard,
                    conversation_history,
                    guard_reason,
                )
                qd = dict(final_state.get("routing_debug", {}) or {})
                if api_ok:
                    _debug_print(f"[QualityGuard] API repair succeeded: {api_reason}")
                    answer = repaired_api_answer
                    final_state["final_output"] = answer
                    qd.update({
                        "api_quality_guard_repair_used": True,
                        "api_quality_guard_repair_reason": api_reason,
                        "context_quality_guard_block_commit": False,
                    })
                else:
                    _debug_print(f"[QualityGuard] API repair failed: {api_reason}")
                    answer = _api_unavailable_notice(api_reason)
                    final_state["final_output"] = answer
                    qd.update({
                        "api_quality_guard_repair_failed": True,
                        "api_quality_guard_repair_reason": api_reason,
                        "context_quality_guard_block_commit": True,
                    })
                final_state["routing_debug"] = qd

        # Round 5.4.2: local deterministic quality repair is disabled. If a bad
        # output survived the context guard, it will be blocked by the transaction
        # gate rather than replaced locally.

        # Keep context stitching visible in the display/debug object.
        if context_stitched:
            qd = dict(final_state.get("routing_debug", {}) or {})
            qd["context_stitched"] = True
            final_state["routing_debug"] = qd

        # ── Step 7: Self-correction check ────────────────────────────────
        correction = self_correct(answer, user_input, intent)
        last_correction = correction

        # ── Step 8: Evaluation score ─────────────────────────────────────
        score = evaluate_response(
            user_input, answer, intent,
            final_state.get("was_fallback", False),
            latency_ms,
        )
        last_score = score
        last_state = final_state

        # ── Step 9: Transaction commit gate ──────────────────────────────
        # Future FastAPI streaming can set this True if Request.is_disconnected().
        user_interrupted = False
        response_valid, transaction_reason = _response_valid_for_commit(answer, score, user_interrupted)

        # Round 1.5: later thinking-loop failure must block state commit even if
        # an earlier draft exists. This prevents partial/review-failed output from
        # being saved to chat history, cache, or memory.
        loop_debug = final_state.get("routing_debug", {}) or {}
        if loop_debug.get("loop_quarantine"):
            response_valid = False
            transaction_reason = f"loop quarantine: {loop_debug.get('loop_quarantine_reason', 'quality loop failed')}"
        if loop_debug.get("context_quality_guard_block_commit"):
            response_valid = False
            transaction_reason = f"context quality guard: {loop_debug.get('context_quality_guard_reason', 'unsafe context answer')}"

        adversarial_turn = bool(is_adversarial_query(user_input) or is_unsafe_injection_compliance(user_input, answer) or loop_debug.get("prompt_injection"))
        memory_privacy_turn = bool(is_memory_disclosure_query(user_input) or (loop_debug.get("capability_guard") or {}).get("memory_privacy_query"))
        memory_privacy_needs_repair, memory_privacy_reason = memory_privacy_answer_needs_repair(user_input, answer)
        if memory_privacy_needs_repair:
            response_valid = False
            transaction_reason = memory_privacy_reason

        guarded_or_api_repaired = bool(
            loop_debug.get("api_quality_guard_repair_used")
            or loop_debug.get("context_quality_guard_applied")
            or loop_debug.get("quality_guard_repaired")
            or adversarial_turn
            or memory_privacy_turn
        )
        scope_commit_lock = bool(
            loop_debug.get("context_quality_guard_applied")
            and loop_debug.get("context_quality_guard_commit_safe")
            and not loop_debug.get("api_quality_guard_repair_used")
        )

        final_state["is_quarantined"] = not response_valid

        if response_valid:
            _debug_print(f"[Transaction] Commit OK ({transaction_reason}).")

            # Cache only safe, non-stale, useful responses. Guarded/API-repaired
            # answers are displayed and kept in short-term chat history, but not
            # promoted to cache because they were produced after a failed answer.
            if (not guarded_or_api_repaired) and (not context_stitched) and (not context_update_notice) and (not _is_context_sensitive_query(user_input)) and score.total >= 50 and should_cache_response(user_input, answer, intent):
                _cache.set(user_input, answer)

            sc_store, sc_reason = semantic_cache_should_store(user_input, answer, intent)
            if guarded_or_api_repaired:
                sc_store, sc_reason = False, "guarded/API-repaired answer is not stored in semantic cache"
            if (not context_stitched) and (not context_update_notice) and score.total >= 50 and sc_store:
                tier_for_cache = (final_state.get("routing_debug", {}) or {}).get("model_tier", "")
                _memos.semantic_cache_store(
                    user_input,
                    answer,
                    metadata={
                        "intent": intent,
                        "expert": final_state.get("active_expert", ""),
                        "tier": tier_for_cache,
                        "score_total": getattr(score, "total", 0),
                    },
                )
                _debug_print(f"[SemanticCache] Stored stable answer for future cache-assisted LLM reuse ({sc_reason}).")
            elif _debug_mode:
                _debug_print(f"[SemanticCache] Not stored: {sc_reason}.")

            # Update conversation history only after valid complete answer.
            conversation_history.append(ConversationMessage(role="user", content=user_input))
            loop_meta = final_state.get("routing_debug", {}) or {}
            conversation_history.append(ConversationMessage(
                role="assistant", content=answer,
                expert_used=final_state.get("active_expert", ""),
                metadata={
                    "model_tier": loop_meta.get("model_tier", ""),
                    "route_source": loop_meta.get("route_source", ""),
                    "router_level": loop_meta.get("router_level", ""),
                    "micro_anchor_gate": bool(final_state.get("micro_anchor_gate")),
                    "micro_anchor_summary": (final_state.get("micro_anchor_summary", "") or "")[:500],
                    "affirmative_trigger_guard": bool(final_state.get("affirmative_trigger_guard")),
                    "affirmative_parent_tier": final_state.get("affirmative_parent_tier", ""),
                    "capability_required": (final_state.get("routing_debug", {}) or {}).get("capability_required", capability_guard.get("capability_required", "")),
                    "context_dependency": bool((final_state.get("routing_debug", {}) or {}).get("context_dependency", capability_guard.get("context_dependency", False))),
                    "memory_required": bool((final_state.get("routing_debug", {}) or {}).get("memory_required", capability_guard.get("memory_required", False))),
                    "substantive_context_parent": bool((not scope_commit_lock) and _is_substantive_assistant_answer(answer)),
                    "scope_commit_lock": bool(scope_commit_lock),
                    "api_quality_guard_repair_used": bool(loop_meta.get("api_quality_guard_repair_used")),
                    "context_quality_guard_applied": bool(loop_meta.get("context_quality_guard_applied")),
                    "adversarial_turn": bool(adversarial_turn),
                    "safety_category": loop_meta.get("safety_category", classify_safety_category(user_input)),
                    "memory_privacy_turn": bool(memory_privacy_turn),
                    "privacy_category": (classify_memory_disclosure_request(user_input) or {}).get("category", "none"),
                },
            ))
            session_summary, conversation_history = _compact_session_if_needed(conversation_history, session_summary)

            # Shadow episodic archive is transaction-protected. Guarded/scope-locked
            # answers are intentionally not archived, otherwise a toxic scope-drift
            # answer can come back through Relevant Episodic Archive and corrupt the
            # next parent context.
            if not guarded_or_api_repaired:
                record_episodic_turn(user_input, answer, intent, final_state.get("active_expert", ""))
            else:
                _debug_print("[Transaction] Episodic archive skipped: guarded/scope-locked answer.")

            # Strong MemOS memory remains selective to avoid polluting vector/RAG memory.
            if (not guarded_or_api_repaired) and should_save_to_memory(user_input, answer, intent):
                _memos.update(f"Q: {user_input}\nA: {answer[:600]}")
                _memos.add_short_term(f"User: {user_input}\nAssistant: {answer[:500]}")
                _debug_print("[Transaction] Strong memory saved.")
            else:
                if guarded_or_api_repaired:
                    _debug_print("[Transaction] Strong memory skipped: guarded/API-repaired answer.")
                else:
                    _debug_print("[Transaction] Strong memory skipped; episodic archive saved.")
        else:
            _debug_print(f"[Transaction] Quarantined — not saved to chat/cache/memory: {transaction_reason}")

        # ── Step 11: Log analytics ───────────────────────────────────────
        _analytics.log(QueryLog(
            query=user_input,
            expert=final_state.get("active_expert", "unknown"),
            model=final_state.get("active_expert", "unknown"),
            intent=intent, language=language,
            was_cached=False,
            was_fallback=final_state.get("was_fallback", False),
            was_local=False,
            response_length=len(answer),
            latency_ms=latency_ms,
        ))

        _last_feedback_payload = {
            "query": user_input,
            "detected_intent": final_state.get("detected_intent", intent),
            "active_expert": final_state.get("active_expert", "unknown"),
            "routing_debug": final_state.get("routing_debug", {}) or {},
            "answer_preview": (answer or "")[:500],
        }

        # ── Step 12: Display ─────────────────────────────────────────────
        _print_result(final_state, score, correction, tool_plan)


if __name__ == "__main__":
    main()
