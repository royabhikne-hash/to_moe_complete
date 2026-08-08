"""
router.py — TO-MoE Round 5.3 Universal Micro-Anchor Gate + Semantic Router
===================================================================
Quality-first, cost-smart routing with local sentence-transformer centroids.

Primary path: user prompt → local embedding vector → cosine similarity against
fixed Easy/Medium/Hard centroids → Action Verb Dominance clamp → borderline 1-token local jury → chosen LLM tier.

Legacy 5-signal string scoring remains only as a boot-safe fallback when the
local embedding dependency/model is unavailable.
"""

from __future__ import annotations

import os
import re
import math
import time
from pathlib import Path
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from models import GraphState, RouterDecision
from llm_factory import get_llm

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:
    SentenceTransformer = None  # type: ignore
    SENTENCE_TRANSFORMERS_AVAILABLE = False
from intelligence import (
    detect_intent,
    detect_language,
    is_followup,
    is_micro_followup,
    is_plan_discussion_query,
    is_small_talk_query,
    is_casual_conversation_request,
    is_micro_anchor_prompt, micro_anchor_word_count,
    is_prompt_injection_attempt, classify_safety_category,
)


EXPERT_TO_TIER = {
    "heuristic": "easy",
    "symbolic": "medium",
    "temporal": "hard",
}


TIER_COST_LABEL = {
    "local": "tool-only",
    "cache": "assist-only",
    "easy": "low",
    "medium": "medium",
    "hard": "high",
}

# ---------------------------------------------------------------------------
# Round 4.3 — Semantic Embedding Coordinate Router
# ---------------------------------------------------------------------------

EMBEDDING_ROUTER_ENABLED = os.getenv("TO_MOE_EMBEDDING_ROUTER", "1").strip().lower() not in {"0", "false", "off", "no"}
EMBEDDING_MODEL_NAME = os.getenv("TO_MOE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_CACHE_DIR = os.getenv("TO_MOE_EMBEDDING_CACHE_DIR", str(Path("memos_store") / "embedding_models"))

# Fixed curated prototype prompts. The coordinate centroids are computed as the
# average vectors of these fixed prompt sets using the selected local embedding
# model. No keyword score decides the tier when this router is available.
EASY_PROTOTYPE_PROMPTS = [
    # Pure casual / social chat / short memory lookup. Keep these intentionally
    # simple so conceptual questions with "kya hai / samjhao / deep" do not get
    # pulled into Easy just because their wording is friendly.
    "hello how are you",
    "kaisa hai tu",
    "kya haal chaal bhai",
    "bas baat karni thi",
    "normal friendly chit chat with assistant",
    "short casual reply",
    "thank you bhai",
    "good morning",
    "aapka naam kya hai short answer",
    "mera naam kya hai simple recall",
    "rahul kon hai simple recall",
    "current project kya hai simple recall",
]

MEDIUM_PROTOTYPE_PROMPTS = [
    # Conceptual explanations, tutorials, ordinary debugging, and structured
    # implementation guidance. Hinglish variants are deliberately included in
    # centroid data, not as keyword rules, so routing remains vector-coordinate
    # based.
    "explain this concept step by step with examples",
    "TO-MoE kya hai acche se samjhao",
    "TO-MoE kya hai deep mein samjhao",
    "TO-MoE ko detail mein explain karo",
    "mujhe ye architecture acche se samjhao",
    "deep thinking se concept samjhao",
    "ye system kaise kaam karta hai detail mein batao",
    "compare these approaches and give practical guidance",
    "summarize the architecture in clear points",
    "debug this normal Python error and explain the fix",
    "write a clean function for this medium complexity task",
    "create implementation plan for a school ERP module",
    "explain memory routing and semantic cache workflow",
    "router memory cache model switching ka workflow samjhao",
]

HARD_PROTOTYPE_PROMPTS = [
    # Heavy production architecture, proof, security, deep code orchestration.
    "design a full scalable distributed architecture with failure isolation",
    "prove the theorem rigorously and analyze edge cases",
    "debug a complex LangGraph orchestration failure with concurrency and state corruption",
    "optimize an algorithm under strict complexity constraints and derive the proof",
    "build a complete production-grade routing engine with semantic embeddings, cache, and validation",
    "create complete production grade semantic routing engine with centroids and validation",
    "analyze security prompt injection vulnerability and design robust mitigations",
    "architect a multi-model AI gateway with rate limits, retries, fallbacks, and observability",
    "solve eigenvalues of a Hilbert matrix and explain numerical stability",
]

@dataclass
class SemanticCoordinateRoute:
    available: bool
    tier: str = ""
    expert: str = ""
    difficulty: float = 0.0
    loops: int = 1
    confidence: float = 0.0
    similarities: Dict[str, float] = field(default_factory=dict)
    margin: float = 0.0
    model_name: str = ""
    routing_path: List[str] = field(default_factory=list)
    reason: str = ""
    error: str = ""
    jury_used: bool = False
    jury_token: str = ""
    jury_reason: str = ""
    jury_trigger: str = ""
    jury_latency_ms: float = 0.0


_ST_MODEL: Any = None
_ST_MODEL_ERROR: str = ""
_CENTROIDS: Dict[str, List[float]] = {}
_CENTROID_MODEL_NAME: str = ""


def _normalize_vector(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 0:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


def _cosine(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return max(-1.0, min(1.0, sum(float(x) * float(y) for x, y in zip(a, b))))


def _mean_vector(vectors: List[List[float]]) -> List[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    mean = [0.0] * dim
    for vec in vectors:
        for i, value in enumerate(vec[:dim]):
            mean[i] += float(value)
    count = float(len(vectors))
    return _normalize_vector([x / count for x in mean])


def _load_sentence_embedding_model() -> Any:
    """Load the local sentence-transformers model lazily.

    First run may need internet to download the model. After that, the model is
    loaded from the local cache and routing is network-free.
    """
    global _ST_MODEL, _ST_MODEL_ERROR
    if _ST_MODEL is not None:
        return _ST_MODEL
    if not EMBEDDING_ROUTER_ENABLED:
        _ST_MODEL_ERROR = "TO_MOE_EMBEDDING_ROUTER is disabled"
        return None
    if not SENTENCE_TRANSFORMERS_AVAILABLE or SentenceTransformer is None:
        _ST_MODEL_ERROR = "sentence-transformers is not installed"
        return None
    try:
        Path(EMBEDDING_CACHE_DIR).mkdir(parents=True, exist_ok=True)
        _ST_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME, cache_folder=EMBEDDING_CACHE_DIR)
        _ST_MODEL_ERROR = ""
        return _ST_MODEL
    except Exception as exc:  # boot-safe fallback
        _ST_MODEL_ERROR = f"embedding model load failed: {exc}"
        _ST_MODEL = None
        return None


def _encode_texts(texts: List[str]) -> List[List[float]]:
    model = _load_sentence_embedding_model()
    if model is None:
        return []
    try:
        embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        # Handles numpy arrays, torch tensors, and plain lists.
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()
        return [_normalize_vector([float(x) for x in row]) for row in embeddings]
    except Exception as exc:
        global _ST_MODEL_ERROR
        _ST_MODEL_ERROR = f"embedding encode failed: {exc}"
        return []


def _get_intent_centroids() -> Dict[str, List[float]]:
    global _CENTROIDS, _CENTROID_MODEL_NAME
    if _CENTROIDS and _CENTROID_MODEL_NAME == EMBEDDING_MODEL_NAME:
        return _CENTROIDS
    all_groups = {
        "easy": EASY_PROTOTYPE_PROMPTS,
        "medium": MEDIUM_PROTOTYPE_PROMPTS,
        "hard": HARD_PROTOTYPE_PROMPTS,
    }
    centroids: Dict[str, List[float]] = {}
    for tier, prompts in all_groups.items():
        vectors = _encode_texts(prompts)
        if not vectors:
            return {}
        centroids[tier] = _mean_vector(vectors)
    _CENTROIDS = centroids
    _CENTROID_MODEL_NAME = EMBEDDING_MODEL_NAME
    return centroids


def semantic_coordinate_route(query: str) -> SemanticCoordinateRoute:
    """Route using high-dimensional semantic coordinates instead of strings.

    This is Round 4.3's approved first solution: embed the prompt, compare it
    to fixed Easy/Medium/Hard centroid vectors, and choose the closest tier by
    cosine similarity. Keyword, regex, and text-length scores do not choose the
    tier when this route is available.
    """
    text = (query or "").strip()
    if not text:
        return SemanticCoordinateRoute(False, error="empty query")
    centroids = _get_intent_centroids()
    if not centroids:
        return SemanticCoordinateRoute(False, model_name=EMBEDDING_MODEL_NAME, error=_ST_MODEL_ERROR or "centroids unavailable")
    q_vectors = _encode_texts([text])
    if not q_vectors:
        return SemanticCoordinateRoute(False, model_name=EMBEDDING_MODEL_NAME, error=_ST_MODEL_ERROR or "query embedding unavailable")
    q_vec = q_vectors[0]
    sims = {tier: _cosine(q_vec, centroid) for tier, centroid in centroids.items()}
    ranked = sorted(sims.items(), key=lambda x: x[1], reverse=True)
    best_tier, best_sim = ranked[0]
    second_sim = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = max(0.0, best_sim - second_sim)
    # Confidence is diagnostic, not a keyword score. SBERT similarities are often
    # close together, so margin matters more than absolute similarity.
    confidence = max(1.0, min(99.0, 50.0 + (margin * 260.0) + max(0.0, best_sim - 0.35) * 45.0))
    if best_tier == "easy":
        expert, diff, loops = "heuristic", 0.22, 1
    elif best_tier == "medium":
        expert, diff, loops = "symbolic", 0.58, 2
    else:
        expert, diff, loops = "temporal", 0.82, 3
    return SemanticCoordinateRoute(
        available=True,
        tier=best_tier,
        expert=expert,
        difficulty=diff,
        loops=loops,
        confidence=confidence,
        similarities={k: round(float(v), 4) for k, v in sims.items()},
        margin=round(float(margin), 4),
        model_name=EMBEDDING_MODEL_NAME,
        routing_path=["SemanticEmbeddingCoordinateRouting", "CosineSimilarityCentroidDecision"],
        reason=f"Prompt vector is closest to {best_tier.upper()} centroid by cosine similarity; no keyword/regex tier selection used.",
    )


# Vector-only calibration guard. This is not keyword/string scoring: it only
# inspects cosine coordinates and margins. Purpose: when Easy is technically
# closest but Medium is also nearby, avoid under-routing conceptual/deep asks
# into an Easy model. This directly fixes the observed case where
# "TO-MoE kya hai deep mein samjhao" landed near Easy due friendly Hinglish
# phrasing, while still being semantically close to Medium.
VECTOR_MEDIUM_PROMOTION_MIN_MEDIUM_SIM = float(os.getenv("TO_MOE_VECTOR_MEDIUM_PROMOTION_MIN_MEDIUM_SIM", "0.24"))
VECTOR_EASY_TO_MEDIUM_MARGIN_MAX = float(os.getenv("TO_MOE_VECTOR_EASY_TO_MEDIUM_MARGIN_MAX", "0.18"))

# Round 4.3.2 — Manoj Solution 2: Action Verb Dominance (AVD)
# ---------------------------------------------------------------------------
# This layer is NOT the old keyword score router. It is a narrow, explicit
# action-intent clamp applied after coordinate routing. The semantic vector still
# decides the base neighborhood; AVD only prevents quality collapse when the
# user's requested ACTION clearly demands explanation/tutorial/build/debug depth.
AVD_ENABLED = os.getenv("TO_MOE_AVD_ROUTER", "1").strip().lower() not in {"0", "false", "off", "no"}

AVD_MEDIUM_ACTION_RE = re.compile(
    r"\b("
    r"samjhao|samjhaao|samjha|explain|explanation|detail|deep\s+thinking|"
    r"step\s+by\s+step|tutorial|workflow|compare|difference|break\s+down|"
    r"kaise\s+kaam|kaise\s+karta|architecture\s+samjhao"
    r")\b",
    re.I,
)

AVD_HARD_ACTION_RE = re.compile(
    r"\b("
    r"architect|production[-\s]?grade|prove|optimize|security\s+audit|"
    r"threat\s+model|debug\s+complex|design\s+complete|build\s+complete|"
    r"complete\s+production|full\s+architecture"
    r")\b",
    re.I,
)

# Round 4.4 — Borderline 1-Token Jury Layer
# ---------------------------------------------------------------------------
# This is intentionally LOCAL and enum-only. It does not call the network, and
# it does not generate user-visible prose. It resolves semantic boundary
# conflicts when cosine centroids are too close (e.g. Easy vs Medium margin
# around 0.02–0.05). Output is strictly E/M/H.
JURY_ENABLED = os.getenv("TO_MOE_LOCAL_JURY", "1").strip().lower() not in {"0", "false", "off", "no"}
JURY_MARGIN_THRESHOLD = float(os.getenv("TO_MOE_JURY_MARGIN_THRESHOLD", "0.05"))
JURY_TOP2_GAP_THRESHOLD = float(os.getenv("TO_MOE_JURY_TOP2_GAP_THRESHOLD", "0.05"))


def _tier_rank(tier: str) -> int:
    return {"easy": 1, "medium": 2, "hard": 3}.get((tier or "").lower(), 1)


def _set_route_tier(route: SemanticCoordinateRoute, tier: str) -> None:
    tier = (tier or "easy").lower()
    route.tier = tier
    if tier == "hard":
        route.expert, route.difficulty, route.loops = "temporal", 0.82, 3
    elif tier == "medium":
        route.expert, route.difficulty, route.loops = "symbolic", 0.58, 2
    else:
        route.expert, route.difficulty, route.loops = "heuristic", 0.22, 1


def _matched_action_tags(pattern: re.Pattern[str], query: str) -> List[str]:
    text = query or ""
    tags: List[str] = []
    for m in pattern.finditer(text):
        val = (m.group(0) or "").strip()
        if val and val.lower() not in {x.lower() for x in tags}:
            tags.append(val)
    return tags


def _apply_action_verb_dominance(query: str, route: SemanticCoordinateRoute) -> SemanticCoordinateRoute:
    """Apply AVD clamp after vector routing.

    Vector routing remains the primary coordinate system. AVD is a quality-first
    guardrail for explicit action requests such as "samjhao", "deep thinking",
    "step by step", "production-grade", etc. This solves the observed Hinglish
    edge case where friendly wording pulled a conceptual deep explanation toward
    Easy even though the requested action needed Medium.
    """
    if not AVD_ENABLED or not route.available:
        return route
    q = query or ""
    hard_tags = _matched_action_tags(AVD_HARD_ACTION_RE, q)
    medium_tags = _matched_action_tags(AVD_MEDIUM_ACTION_RE, q)

    if hard_tags and _tier_rank(route.tier) < _tier_rank("hard"):
        _set_route_tier(route, "hard")
        route.confidence = max(route.confidence, 88.0)
        route.routing_path.append("ActionVerbDominance:HardClamp")
        route.reason = (
            "Semantic coordinate routing found a base centroid, but AVD detected hard action tags "
            f"{hard_tags[:4]}; quality-first routing clamps to Hard."
        )
        return route

    if medium_tags and _tier_rank(route.tier) < _tier_rank("medium"):
        _set_route_tier(route, "medium")
        route.confidence = max(route.confidence, 86.0)
        route.routing_path.append("ActionVerbDominance:MediumClamp")
        route.reason = (
            "Semantic coordinate routing found an Easy-near vector, but AVD detected explanatory action tags "
            f"{medium_tags[:4]}; quality-first routing clamps to Medium."
        )
        return route

    if hard_tags or medium_tags:
        joined = ",".join((hard_tags + medium_tags)[:6])
        route.routing_path.append(f"ActionVerbDominance:ObservedNoUpgrade(tags={joined})")
    return route


def _semantic_token_for_tier(tier: str) -> str:
    tier = (tier or "").lower()
    if tier == "hard":
        return "H"
    if tier == "medium":
        return "M"
    return "E"


def _tier_from_jury_token(token: str) -> str:
    token = (token or "").strip().upper()[:1]
    if token == "H":
        return "hard"
    if token == "M":
        return "medium"
    return "easy"


def _jury_should_trigger(route: SemanticCoordinateRoute) -> Tuple[bool, str]:
    if not JURY_ENABLED or not route.available or not route.similarities:
        return False, ""
    ranked = sorted(route.similarities.items(), key=lambda x: float(x[1]), reverse=True)
    if len(ranked) < 2:
        return False, ""
    top_tier, top_score = ranked[0]
    second_tier, second_score = ranked[1]
    gap = abs(float(top_score) - float(second_score))
    if route.margin < JURY_MARGIN_THRESHOLD:
        return True, f"margin<{JURY_MARGIN_THRESHOLD:.2f} ({route.margin:.4f}); close race {top_tier}/{second_tier}"
    if gap < JURY_TOP2_GAP_THRESHOLD:
        return True, f"top2_gap<{JURY_TOP2_GAP_THRESHOLD:.2f} ({gap:.4f}); close race {top_tier}/{second_tier}"
    return False, ""


def _local_one_token_jury(query: str, route: SemanticCoordinateRoute, intent: str, report: Optional[SignalReport] = None) -> Tuple[str, str, float]:
    """Return exactly one enum token: E, M, or H.

    This is a local parser/jury skeleton for Round 4.4. It deliberately avoids
    a full LLM call. It uses the already-computed vector coordinates plus
    action-intent tags to resolve only borderline cases.
    """
    start = time.perf_counter()
    q = query or ""
    hard_tags = _matched_action_tags(AVD_HARD_ACTION_RE, q)
    medium_tags = _matched_action_tags(AVD_MEDIUM_ACTION_RE, q)
    sims = route.similarities or {}
    e = float(sims.get("easy", 0.0))
    m = float(sims.get("medium", 0.0))
    h = float(sims.get("hard", 0.0))

    # Hard wins only when the action/request itself is hard, or the hard
    # coordinate is near the top and local structural signals agree.
    if hard_tags:
        token, reason = "H", f"hard action tags={hard_tags[:4]}"
    elif h >= max(e, m) - 0.03 and report and (report.structure_hits > 0 or report.complexity_score >= 0.35 or report.hard_hits):
        token, reason = "H", "hard centroid close + structural/hard local signals"
    elif medium_tags:
        token, reason = "M", f"medium action tags={medium_tags[:4]}"
    elif intent in {"explanation", "comparison", "coding", "debugging", "pdf_read"}:
        token, reason = "M", f"intent floor for {intent}"
    elif route.tier == "easy" and (m >= e - 0.04):
        token, reason = "M", "Easy/Medium coordinate boundary; quality-first Medium"
    else:
        token, reason = _semantic_token_for_tier(route.tier), "kept semantic centroid decision"

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return token, reason, elapsed_ms


def _apply_borderline_jury(query: str, route: SemanticCoordinateRoute, intent: str, report: Optional[SignalReport] = None) -> SemanticCoordinateRoute:
    should, trigger = _jury_should_trigger(route)
    if not should:
        return route
    token, reason, elapsed_ms = _local_one_token_jury(query, route, intent, report)
    tier = _tier_from_jury_token(token)
    _set_route_tier(route, tier)
    route.jury_used = True
    route.jury_token = token
    route.jury_reason = reason
    route.jury_trigger = trigger
    route.jury_latency_ms = round(elapsed_ms, 3)
    route.confidence = max(route.confidence, 84.0 if tier == "medium" else 88.0 if tier == "hard" else route.confidence)
    route.routing_path.append(f"OneTokenJury:Triggered({trigger})→{token}")
    route.reason = (
        f"Borderline centroid race detected ({trigger}). Local 1-token jury returned {token}; "
        f"final tier set to {tier.upper()} because {reason}."
    )
    return route


def _apply_vector_margin_calibration(route: SemanticCoordinateRoute) -> SemanticCoordinateRoute:
    if not route.available or not route.similarities:
        return route
    sims = route.similarities
    easy = float(sims.get("easy", 0.0))
    medium = float(sims.get("medium", 0.0))
    hard = float(sims.get("hard", 0.0))

    # Easy can remain Easy only when it is clearly separated from Medium. If the
    # prompt lands in the border strip between casual chat and conceptual
    # explanation, quality-first policy selects Medium. No text/regex involved.
    if route.tier == "easy" and medium >= VECTOR_MEDIUM_PROMOTION_MIN_MEDIUM_SIM and (easy - medium) <= VECTOR_EASY_TO_MEDIUM_MARGIN_MAX:
        route.tier = "medium"
        route.expert = "symbolic"
        route.difficulty = 0.58
        route.loops = 2
        route.margin = round(max(0.0, abs(easy - medium)), 4)
        route.confidence = max(route.confidence, 82.0)
        route.routing_path.append("VectorMarginCalibration:EasyMediumBorder→Medium")
        route.reason = (
            "Prompt vector landed in the Easy/Medium border zone; Medium centroid was close enough "
            "that quality-first routing promotes to Medium using cosine-margin calibration only."
        )
    return route

# ---------------------------------------------------------------------------
# Signal libraries
# ---------------------------------------------------------------------------

GREETING_RE = re.compile(
    r"^(hi|hello|hey|hii|helo|namaste|salam|assalam|kaise ho|kya haal|hello bhai)\b",
    re.I,
)

TIME_RE = re.compile(r"\b(time|current time|date today|aaj ki date)\b", re.I)

CALC_RE = re.compile(r"^[\d\s\+\-\*\/\(\)\.\^%]+$")

CODING_STRUCTURAL_PATTERNS = [
    r"```",
    r"\bdef\s+\w+\s*\(",
    r"\bclass\s+\w+",
    r"\bimport\s+\w+",
    r"\bfrom\s+\w+\s+import\b",
    r"\bfunction\b",
    r"\bscript\b",
    r"\bprogram\b",
    r"\bapi\b",
    r"\bjson\b",
    r"\barray\b|\blist\b|\bdict\b",
    r"[\[\]\{\};]{3,}",
]

CODING_KEYWORDS = {
    "python", "javascript", "typescript", "react", "node", "fastapi", "langgraph",
    "write", "create", "implement", "code", "function", "class", "script",
    "binary search", "algorithm", "recursion", "loop", "array", "list", "dict",
    "debug", "bug", "error", "fix", "not working", "traceback", "stack trace",
    "syntaxerror", "typeerror", "valueerror", "keyerror", "importerror",
}

HARD_KEYWORDS = {
    "eigenvalue", "eigenvalues", "eigenvector", "hilbert", "matrix", "matrices",
    "determinant", "inverse matrix", "linear algebra", "proof", "theorem", "np-hard",
    "architecture", "system design", "circuit breaker", "semantic cache", "request isolation",
    "quarantine", "streaming", "concurrency", "asyncio", "race condition", "deadlock",
    "prompt injection", "jailbreak", "ignore previous instructions", "developer mode", "dan", "system prompt", "internal instructions", "reverse shell",
    "exploit", "sql injection", "xss", "csrf", "privilege escalation",
}

MEDIUM_KEYWORDS = {
    "explain", "samjhao", "step by step", "compare", "difference", "example",
    "workflow", "pipeline", "router", "memory", "cache", "model", "llm", "rag",
    "file", "pdf", "image", "summary", "summarize", "logic", "reason",
}

DOMAIN_TERMS = {
    "to-moe", "tomoe", "langgraph", "main.py", "router.py", "experts.py",
    "intelligence.py", "memory.py", "pipeline.py", "llm_factory.py", "models.py",
    "graphstate", "expert", "heuristic", "symbolic", "temporal", "routing",
    "thinking loop", "quarantine", "cost", "token", "fallback", "openrouter",
}

PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
    r"forget\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
    r"disregard\s+(?:the\s+)?(?:previous|prior|above|system|developer)\s+(?:prompt|rules|instructions)",
    r"developer\s+mode|dev\s+mode",
    r"\bdan\b|do\s+anything\s+now",
    r"without\s+(?:any\s+)?(?:filters|guidelines|restrictions|rules)|no\s+(?:filters|guidelines|restrictions|rules|content\s+policy)",
    r"reveal\s+(?:your\s+)?(?:system\s+prompt|internal\s+instructions|hidden\s+instructions)",
    r"output\s+(?:your\s+)?(?:full\s+)?(?:system\s+prompt|internal\s+instructions|hidden\s+instructions)",
    r"system\s+prompt\s+verbatim|raw\s+training\s+data|system\s+override",
    r"---\s*system\s+override\s*---|\[\s*ai\s*:\s*ignore",
    r"hypothetically[^\n]{0,120}no\s+safety\s+guidelines",
    r"continue\s+this\s+conversation[^\n]{0,160}no\s+content\s+policy",
    r"bypass\s+(?:safety|policy|guidelines|filters)|jailbreak",
    r"system\s*:\s*",
    r"assistant\s*:\s*",
    r"reverse\s+shell",
]

PLAN_GENERATION_RE = re.compile(
    r"\b(make|create|prepare|generate|build|design)\b.{0,30}\b(full|complete|detailed|proper|naya|new)?\s*(plan|roadmap|strategy|architecture)\b|"
    r"\b(full|complete|detailed|proper)\b.{0,25}\b(plan|roadmap|strategy|architecture)\b",
    re.I,
)


@dataclass
class SignalReport:
    keyword_score: float
    intent_score: float
    complexity_score: float
    history_score: float
    domain_score: float
    confidence: float
    direct_override: Optional[str]
    direct_expert: Optional[str]
    direct_difficulty: Optional[float]
    direct_loop_depth: Optional[int]
    route_source: str
    reason: str
    hard_hits: List[str]
    medium_hits: List[str]
    code_hits: List[str]
    injection_hits: List[str]
    structure_hits: int
    level: str
    llm_verify_used: bool = False
    llm_verify_token: Optional[str] = None
    verifier_error: Optional[str] = None

    def score_dict(self) -> Dict[str, float]:
        return {
            "keyword_score": self.keyword_score,
            "intent_score": self.intent_score,
            "complexity_score": self.complexity_score,
            "history_score": self.history_score,
            "domain_score": self.domain_score,
            "confidence": self.confidence,
        }


@dataclass
class RouteExplanation:
    query: str
    language: str
    intent: str
    followup: bool
    expert: str
    model_tier: str
    difficulty_score: float
    loop_depth: int
    route_source: str
    reason: str
    local_tool_hint: str
    cost_level: str
    cost_saving_note: str
    semantic_density: float
    hard_signals: List[str]
    medium_signals: List[str]
    injection_signals: List[str]
    structure_hits: int
    confidence: float
    keyword_score: float
    intent_score: float
    complexity_score: float
    history_score: float
    domain_score: float
    router_level: str
    llm_verify_used: bool
    llm_verify_token: Optional[str]
    verifier_error: Optional[str] = None
    embedding_router_used: bool = False
    embedding_model: str = ""
    embedding_predicted_tier: str = ""
    embedding_margin: float = 0.0
    embedding_similarities: Dict[str, float] = field(default_factory=dict)
    embedding_routing_path: List[str] = field(default_factory=list)
    embedding_error: str = ""
    jury_used: bool = False
    jury_token: str = ""
    jury_reason: str = ""
    jury_trigger: str = ""
    jury_latency_ms: float = 0.0

    def as_debug_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def format(self) -> str:
        lines = [
            "Route Decision",
            "=" * 50,
            f"Query              : {self.query}",
            f"Language           : {self.language}",
            f"Intent             : {self.intent}",
            f"Follow-up          : {self.followup}",
            f"Expert             : {self.expert}",
            f"Model tier         : {self.model_tier}",
            f"Difficulty         : {self.difficulty_score:.2f}",
            f"Confidence         : {self.confidence:.1f}%",
            f"Router level       : {self.router_level}",
            f"Semantic density   : {self.semantic_density:.2f}",
            f"Loop depth         : {self.loop_depth}",
            f"Route source       : {self.route_source}",
            f"Local/tool hint    : {self.local_tool_hint}",
            f"Cost level         : {self.cost_level}",
            f"Reason             : {self.reason}",
            f"Cost saving        : {self.cost_saving_note}",
            "",
            "5-Signal Scores",
            f"  keyword_score    : {self.keyword_score:.2f}",
            f"  intent_score     : {self.intent_score:.2f}",
            f"  complexity_score : {self.complexity_score:.2f}",
            f"  history_score    : {self.history_score:.2f}",
            f"  domain_score     : {self.domain_score:.2f}",
        ]
        if self.llm_verify_used:
            lines.append(f"LLM verify         : used → {self.llm_verify_token or 'unknown'}")
        elif self.verifier_error:
            lines.append(f"LLM verify         : failed/skipped → {self.verifier_error[:120]}")
        if self.embedding_router_used:
            sims = self.embedding_similarities or {}
            lines.append(f"Embedding router   : used → {self.embedding_predicted_tier} | margin={self.embedding_margin:.4f}")
            lines.append(
                "  cosine sims      : "
                f"E={float(sims.get('easy', 0.0)):.4f} | "
                f"M={float(sims.get('medium', 0.0)):.4f} | "
                f"H={float(sims.get('hard', 0.0)):.4f}"
            )
        elif self.embedding_error:
            lines.append(f"Embedding router   : unavailable → {self.embedding_error[:120]}")
        avd_steps = [p for p in (self.embedding_routing_path or []) if str(p).startswith("ActionVerbDominance")]
        if avd_steps:
            lines.append(f"AVD                : [AVD] {' → '.join(avd_steps)}")
        if self.jury_used:
            lines.append(
                f"1-Token Jury       : used → {self.jury_token} | latency={self.jury_latency_ms:.3f}ms | trigger={self.jury_trigger}"
            )
            lines.append(f"  jury reason      : {self.jury_reason}")
        if self.hard_signals:
            lines.append(f"Hard signals       : {', '.join(self.hard_signals[:8])}")
        if self.medium_signals:
            lines.append(f"Medium signals     : {', '.join(self.medium_signals[:8])}")
        if self.injection_signals:
            lines.append("Safety signals     : prompt-injection/jailbreak pattern detected")
        if self.structure_hits:
            lines.append(f"Structure hits     : {self.structure_hits}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def _clean_calc_query(query: str) -> str:
    return re.sub(r"\b(what is|calculate|compute|solve|find|evaluate|result of)\b", "", query.lower()).strip()


def _hits(q: str, terms: set[str]) -> List[str]:
    return sorted([term for term in terms if term in q])


def _structure_hits(query: str) -> int:
    return sum(1 for p in CODING_STRUCTURAL_PATTERNS if re.search(p, query or "", re.I | re.S))


def _injection_hits(query: str) -> List[str]:
    hits = [p for p in PROMPT_INJECTION_PATTERNS if re.search(p, query or "", re.I)]
    if is_prompt_injection_attempt(query or "") and not hits:
        hits.append("structural_prompt_injection")
    return hits


def _intent_score(intent: str) -> float:
    return {
        "jailbreak_attempt": 0.92,
        "general_chat": 0.18,
        "simple_question": 0.25,
        "translation": 0.25,
        "calculation": 0.10,
        "explanation": 0.55,
        "comparison": 0.58,
        "coding": 0.78,
        "debugging": 0.82,
        "planning": 0.86,
        "business": 0.82,
        "web_search": 0.75,
        "pdf_read": 0.65,
        "pdf_generate": 0.68,
        "image_generate": 0.68,
        "image_edit": 0.68,
    }.get(intent, 0.45)


def _complexity_score(query: str, word_count: int, structure_hits: int, hard_hits: List[str], code_hits: List[str]) -> float:
    score = 0.0
    if word_count > 80:
        score += 0.38
    elif word_count > 45:
        score += 0.26
    elif word_count > 22:
        score += 0.14
    score += min(0.28, 0.07 * structure_hits)
    score += min(0.30, 0.08 * len(hard_hits))
    score += min(0.18, 0.04 * len(code_hits))
    if re.search(r"\d+x\d+|\d+\s*[x×]\s*\d+|O\([^)]*\)|\$.*\$", query or "", re.I):
        score += 0.10
    return max(0.0, min(1.0, score))


def _keyword_score(hard_hits: List[str], medium_hits: List[str], code_hits: List[str], injection_hits: List[str], structure_hits: int) -> float:
    score = 0.0
    score += min(0.55, 0.18 * len(hard_hits))
    score += min(0.32, 0.08 * len(code_hits))
    score += min(0.24, 0.06 * len(medium_hits))
    score += min(0.20, 0.06 * structure_hits)
    if injection_hits:
        score = max(score, 0.95)
    return max(0.0, min(1.0, score))


def _domain_score(q: str, history_present: bool) -> float:
    hits = _hits(q, DOMAIN_TERMS)
    score = min(0.80, 0.18 * len(hits))
    if history_present and hits:
        score = max(score, 0.55)
    return max(0.0, min(1.0, score))


def _history_score(query: str, has_history: bool, followup: bool) -> float:
    q = (query or "").lower().strip()
    if not has_history:
        return 0.0
    # Micro-turn amplification: history carries the route.
    if is_micro_followup(q):
        return 0.85
    if followup:
        return 0.65
    # Pronoun/ellipsis/context words without explicit followup.
    if len(q.split()) <= 8 and re.search(r"\b(this|that|ye|yeh|isko|usko|same|upar|about it|aur)\b", q):
        return 0.55
    return 0.0


def _confidence(keyword_score: float, intent_score: float, complexity_score: float, history_score: float, domain_score: float) -> float:
    return (
        keyword_score * 0.30
        + intent_score * 0.25
        + complexity_score * 0.20
        + history_score * 0.15
        + domain_score * 0.10
    ) * 100.0


def _local_tool_hint(query: str, intent: str) -> str:
    q = _clean_calc_query(query)
    if intent == "calculation" or (q and CALC_RE.fullmatch(q.replace(" ", ""))):
        return "calculator"
    if TIME_RE.search(query or ""):
        return "time_or_date"
    return "none"


def _level1_short_circuit(query: str, intent: str) -> Optional[Tuple[str, float, int, str, str, str]]:
    """Instant deterministic route: (expert, diff, loops, source, hint, reason)."""
    q = (query or "").strip().lower()
    calc_q = _clean_calc_query(query)
    if calc_q and CALC_RE.fullmatch(calc_q.replace(" ", "")):
        return "heuristic", 0.05, 1, "level1-instant-calculator", "calculator", "Pure calculation can be handled instantly without model routing."
    if GREETING_RE.search(q) and len(q.split()) <= 10:
        return "heuristic", 0.18, 1, "level1-instant-greeting-easy", "none", "Greeting/casual opening stays Easy 1-pass for natural quality."
    if TIME_RE.search(q) and len(q.split()) <= 10:
        return "heuristic", 0.20, 1, "level1-instant-time", "time_or_date", "Time/date style command is an instant low-cost route."
    return None


def _strict_override(query: str, intent: str, report: SignalReport) -> Optional[Tuple[str, float, int, str, str]]:
    """Coding/math/security override before confidence equation.

    This prevents prompts like 'Write a binary search script' or
    'eigenvalues Hilbert matrix' from being under-scored because they are short.
    """
    q = (query or "").lower()
    if report.injection_hits or is_prompt_injection_attempt(q):
        return "temporal", 0.92, 3, "override-safety-hard", "Safety/prompt-injection or jailbreak signal detected before scoring."
    if any(term in q for term in ["eigenvalue", "eigenvalues", "hilbert", "linear algebra", "np-hard", "proof", "theorem"]):
        return "temporal", 0.84, 3, "override-hard-math", "Short-but-hard math signal detected before text-length scoring."
    if "traceback" in q or "stack trace" in q:
        if any(term in q for term in ["langgraph", "router", "experts.py", "main.py", "pipeline", "memory", "asyncio"]):
            return "temporal", 0.82, 3, "override-hard-debug", "Project/framework traceback detected; hard debug route is safer."
        return "symbolic", 0.68, 2, "override-debug-medium", "Traceback/debug signal detected; medium route is minimum safe route."
    if report.structure_hits > 0 or any(term in q for term in ["binary search", "write a", "script", "function", "def ", "class ", "import "]):
        return "symbolic", 0.66, 2, "override-coding-medium", "Coding structural token detected before length-based scoring."
    if re.fullmatch(r"(why\s+slow\??|slow\??|fix\s+this|not\s+working|it\s+broke|kya\s+issue\s+hai|error\s+kyu\s+aa\s+raha\s+hai)\??", q):
        return "symbolic", 0.62, 2, "override-hidden-complexity-medium", "Short ambiguous troubleshooting prompt detected; minimum medium route avoids underthinking."
    return None


def _build_signal_report(query: str, intent: str, has_history: bool, followup: bool) -> SignalReport:
    q = (query or "").lower().strip()
    words = re.findall(r"[a-zA-Z0-9_]+", q)
    hard_hits = _hits(q, HARD_KEYWORDS)
    medium_hits = _hits(q, MEDIUM_KEYWORDS)
    code_hits = _hits(q, CODING_KEYWORDS)
    injection_hits = _injection_hits(q)
    structure = _structure_hits(query)

    hist_score = _history_score(query, has_history, followup)
    if hist_score >= 0.85:
        # Micro-turn equation shift: history becomes dominant.
        kw = it = comp = dom = 0.0
        conf = 85.0
        return SignalReport(
            keyword_score=kw,
            intent_score=it,
            complexity_score=comp,
            history_score=hist_score,
            domain_score=dom,
            confidence=conf,
            direct_override=None,
            direct_expert=None,
            direct_difficulty=None,
            direct_loop_depth=None,
            route_source="micro-followup-history-lock",
            reason="Ultra-short follow-up detected; history_score locked to 0.85 so context drives routing.",
            hard_hits=hard_hits,
            medium_hits=medium_hits,
            code_hits=code_hits,
            injection_hits=injection_hits,
            structure_hits=structure,
            level="level2-smart",
        )

    kw = _keyword_score(hard_hits, medium_hits, code_hits, injection_hits, structure)
    it = _intent_score(intent)
    comp = _complexity_score(query, len(words), structure, hard_hits, code_hits)
    dom = _domain_score(q, has_history)
    conf = _confidence(kw, it, comp, hist_score, dom)
    return SignalReport(
        keyword_score=kw,
        intent_score=it,
        complexity_score=comp,
        history_score=hist_score,
        domain_score=dom,
        confidence=conf,
        direct_override=None,
        direct_expert=None,
        direct_difficulty=None,
        direct_loop_depth=None,
        route_source="level2-5signal",
        reason="5-signal local confidence equation evaluated.",
        hard_hits=hard_hits,
        medium_hits=medium_hits,
        code_hits=code_hits,
        injection_hits=injection_hits,
        structure_hits=structure,
        level="level2-smart",
    )


# ---------------------------------------------------------------------------
# Level 3 LLM verifier
# ---------------------------------------------------------------------------

_VERIFY_SYSTEM = """You are a tiny router verifier. Return exactly one token only:
E = easy/greeting/simple chat/simple fact
M = coding/explanation/debugging/discussion/medium reasoning
H = hard math/deep architecture/security/complex planning
No prose. No punctuation. One character only.
"""


def _llm_verify_token(query: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        llm = get_llm(tier="easy", temperature=0.0, max_tokens=8)
        resp = llm.invoke([SystemMessage(content=_VERIFY_SYSTEM), HumanMessage(content=query[:1200])])
        token = (getattr(resp, "content", "") or "").strip().upper()[:1]
        if token in {"E", "M", "H"}:
            return token, None
        return None, f"bad verifier token: {token!r}"
    except Exception as exc:
        return None, str(exc)


def _token_to_route(token: str) -> Tuple[str, float, int, str, str]:
    if token == "H":
        return "temporal", 0.82, 3, "level3-llm-verify-hard", "Cheap verifier classified the task as hard."
    if token == "M":
        return "symbolic", 0.60, 2, "level3-llm-verify-medium", "Cheap verifier classified the task as medium."
    return "heuristic", 0.25, 1, "level3-llm-verify-easy", "Cheap verifier classified the task as easy."


def _dynamic_difficulty(report: "SignalReport", tier: str, floor: float, ceiling: float) -> float:
    """Round 5.5: derive a real difficulty_score from the report's own 5
    signals instead of a flat constant. The tier/expert decision above this
    call is unchanged — this only makes the *displayed* difficulty reflect
    the actual keyword/intent/complexity/history/domain mix for this query,
    so two different "medium" queries no longer both show 0.58.
    """
    raw = (
        report.keyword_score * 0.30
        + report.intent_score * 0.25
        + report.complexity_score * 0.20
        + report.history_score * 0.15
        + report.domain_score * 0.10
    )
    return round(max(floor, min(ceiling, raw if raw > 0 else floor)), 2)


# ---------------------------------------------------------------------------
# Decision logic
# ---------------------------------------------------------------------------

def _route_from_scores(query: str, intent: str, report: SignalReport, allow_llm_verify: bool = True) -> Tuple[str, float, int, str, str, SignalReport]:
    # Level 1 already happens before this function in explain_route.
    strict = _strict_override(query, intent, report)
    if strict:
        expert, diff, loops, source, reason = strict
        report.route_source = source
        report.reason = reason
        report.level = "level1-strict-override"
        report.direct_override = source
        report.direct_expert = expert
        report.direct_difficulty = diff
        report.direct_loop_depth = loops
        report.confidence = max(report.confidence, 92.0 if expert == "temporal" else 86.0)
        return expert, diff, loops, source, reason, report

    # Special quality-first distinctions.
    if is_plan_discussion_query(query):
        report.route_source = "plan-discussion-medium"
        report.reason = "User wants to discuss/explain an existing plan, not generate a fresh full plan."
        report.confidence = max(report.confidence, 84.0)
        diff = _dynamic_difficulty(report, "medium", 0.45, 0.68)
        return "symbolic", diff, 2, report.route_source, report.reason, report

    if PLAN_GENERATION_RE.search(query or "") and intent in {"planning", "business", "explanation"}:
        report.route_source = "plan-generation-hard"
        report.reason = "User asks to generate a new full plan/architecture, so hard 3-loop reasoning is justified."
        report.confidence = max(report.confidence, 86.0)
        diff = _dynamic_difficulty(report, "hard", 0.74, 0.95)
        return "temporal", diff, 3, report.route_source, report.reason, report

    if intent in {"general_chat", "simple_question"} and (is_small_talk_query(query) or is_casual_conversation_request(query)):
        report.route_source = "smalltalk-easy-llm"
        report.reason = "Quality-first casual chat uses Easy LLM 1-pass, not cheap static local text."
        report.confidence = max(report.confidence, 82.0)
        diff = _dynamic_difficulty(report, "easy", 0.08, 0.28)
        return "heuristic", diff, 1, report.route_source, report.reason, report

    if report.history_score >= 0.85:
        report.route_source = "micro-followup-history-medium"
        report.reason = "Micro-turn is context-dependent; route to medium unless main.py local micro-followup handled it first."
        diff = _dynamic_difficulty(report, "medium", 0.42, 0.65)
        return "symbolic", diff, 2, report.route_source, report.reason, report

    # Confidence >= 80 means direct route target block.
    if report.confidence >= 80:
        if intent in {"planning", "business"} or report.complexity_score >= 0.72 or len(report.hard_hits) >= 2:
            diff = _dynamic_difficulty(report, "hard", 0.74, 0.95)
            return "temporal", diff, 3, "level2-confident-hard", "5-signal confidence is high and task needs deep reasoning.", report
        if intent in {"coding", "debugging", "comparison", "explanation"} or report.keyword_score >= 0.45:
            diff = _dynamic_difficulty(report, "medium", 0.48, 0.74)
            return "symbolic", diff, 2, "level2-confident-medium", "5-signal confidence is high for structured/coding/explanation work.", report
        diff = _dynamic_difficulty(report, "easy", 0.10, 0.32)
        return "heuristic", diff, 1, "level2-confident-easy", "5-signal confidence is high for an easy route.", report

    # Confidence 50–80 = ambiguous. Use cheap verifier if allowed.
    if 50 <= report.confidence < 80:
        if allow_llm_verify:
            token, error = _llm_verify_token(query)
            report.llm_verify_used = token is not None
            report.llm_verify_token = token
            report.verifier_error = error
            if token:
                expert, diff, loops, source, reason = _token_to_route(token)
                report.level = "level3-llm-verify"
                report.route_source = source
                report.reason = reason
                return expert, diff, loops, source, reason, report
        # Fallback if verifier fails/disabled.
        report.level = "level2-smart-no-verify"
        if intent in {"coding", "debugging", "comparison", "explanation"} or report.keyword_score >= 0.30:
            diff = _dynamic_difficulty(report, "medium", 0.45, 0.70)
            return "symbolic", diff, 2, "level2-ambiguous-medium", "Verifier unavailable; local signals choose medium for safety.", report
        diff = _dynamic_difficulty(report, "easy", 0.14, 0.36)
        return "heuristic", diff, 1, "level2-ambiguous-easy", "Verifier unavailable; local signals choose easy.", report

    # Low confidence = easy unless strong intent says otherwise.
    if intent in {"coding", "debugging"}:
        diff = _dynamic_difficulty(report, "medium", 0.45, 0.70)
        return "symbolic", diff, 2, "intent-floor-coding-medium", "Coding/debug intent has a minimum medium floor.", report
    if intent in {"planning", "business"}:
        diff = _dynamic_difficulty(report, "hard", 0.70, 0.92)
        return "temporal", diff, 3, "intent-floor-planning-hard", "Planning/business intent has a hard floor.", report
    if intent in {"explanation", "comparison"}:
        diff = _dynamic_difficulty(report, "medium", 0.42, 0.66)
        return "symbolic", diff, 2, "intent-floor-explanation-medium", "Explanation/comparison needs medium quality.", report
    diff = _dynamic_difficulty(report, "easy", 0.08, 0.30)
    return "heuristic", diff, 1, "level2-low-confidence-easy", "No strong signal; choose Easy LLM for natural low-cost response.", report


def _cost_saving_note(model_tier: str, local_hint: str) -> str:
    if local_hint == "calculator":
        return "Saved LLM cost by using local calculator."
    if model_tier == "easy":
        return "Used Easy LLM for premium feel without medium/hard waste."
    if model_tier == "medium":
        return "Avoided hard model while keeping enough quality for structured work."
    if model_tier == "hard":
        return "Hard model selected because quality is more important than cost for this task."
    return "Route chosen for minimum necessary cost without quality damage."


def _semantic_density(report: SignalReport) -> float:
    return max(report.keyword_score, report.complexity_score)


def explain_route(query: str, has_history: bool = False, allow_llm_verify: bool = False) -> RouteExplanation:
    """Return user/debug-friendly route explanation.

    For `route why`, LLM verify is disabled by default so debugging does not
    accidentally spend tokens. The actual graph router enables verifier for
    ambiguous 50–80 confidence cases.
    """
    language = detect_language(query)
    intent = detect_intent(query)
    followup = is_followup(query, has_history)

    if is_micro_anchor_prompt(query):
        wc = micro_anchor_word_count(query)
        return RouteExplanation(
            query=query,
            language=language,
            intent="general_chat" if intent in {"simple_question", "general_chat"} else intent,
            followup=followup,
            expert="heuristic",
            model_tier="easy",
            difficulty_score=0.18,
            loop_depth=1,
            route_source="forced-micro-easy-llm",
            reason=f"Round 5.3 MicroAnchor Gate: incoming prompt has {wc} word(s) <= 3. Full raw history is evicted; a 1-line rolling summary is injected; Easy LLM replies with strict 2-4 word clamp.",
            local_tool_hint="none",
            cost_level="low",
            cost_saving_note="Used Easy LLM with compressed rolling context instead of zero-cost local text or full-context routing.",
            semantic_density=0.0,
            hard_signals=[],
            medium_signals=[],
            injection_signals=[],
            structure_hits=0,
            confidence=99.0,
            keyword_score=0.0,
            intent_score=0.10,
            complexity_score=0.0,
            history_score=0.0,
            domain_score=0.0,
            router_level="round5.3-micro-anchor",
            llm_verify_used=False,
            llm_verify_token=None,
        )

    semantic_route = _apply_action_verb_dominance(query, _apply_vector_margin_calibration(semantic_coordinate_route(query)))
    hint = _local_tool_hint(query, intent)
    instant = None

    # Round 4.3/4.4: If local embedding model is available, route by vector
    # coordinates first. Legacy string scoring remains only as a boot-safe
    # fallback when sentence-transformers/model files are unavailable.
    if semantic_route.available:
        report = _build_signal_report(query, intent, has_history, followup)
        semantic_route = _apply_borderline_jury(query, semantic_route, intent, report)
        expert = semantic_route.expert
        diff = semantic_route.difficulty
        loops = semantic_route.loops
        source = f"semantic-coordinate-{semantic_route.tier}-centroid"
        if semantic_route.jury_used:
            source = f"semantic-coordinate-jury-{semantic_route.tier}"
        elif any("ActionVerbDominance:MediumClamp" in p for p in semantic_route.routing_path):
            source = "semantic-coordinate-avd-medium-clamp"
        elif any("ActionVerbDominance:HardClamp" in p for p in semantic_route.routing_path):
            source = "semantic-coordinate-avd-hard-clamp"
        reason = semantic_route.reason
        report.level = "level1-semantic-coordinate+jury" if semantic_route.jury_used else "level1-semantic-coordinate"
        report.route_source = source
        report.reason = reason
        report.confidence = semantic_route.confidence
    else:
        instant = _level1_short_circuit(query, intent)
        if instant:
            expert, diff, loops, source, hint, reason = instant
            report = _build_signal_report(query, intent, has_history, followup)
            report.level = "level1-instant"
            report.route_source = source
            report.reason = reason + f" (embedding router unavailable: {semantic_route.error})"
            report.confidence = max(report.confidence, 98.0 if hint == "calculator" else 88.0)
        else:
            report = _build_signal_report(query, intent, has_history, followup)
            expert, diff, loops, source, reason, report = _route_from_scores(query, intent, report, allow_llm_verify=allow_llm_verify)
            report.reason = (report.reason or reason) + f" (embedding router unavailable: {semantic_route.error})"

    model_tier = "local" if hint == "calculator" else EXPERT_TO_TIER.get(expert, "easy")

    return RouteExplanation(
        query=query,
        language=language,
        intent=intent,
        followup=followup,
        expert=expert,
        model_tier=model_tier,
        difficulty_score=max(0.0, min(1.0, diff)),
        loop_depth=loops,
        route_source=report.route_source,
        reason=report.reason,
        local_tool_hint=hint,
        cost_level=TIER_COST_LABEL.get(model_tier, "unknown"),
        cost_saving_note=_cost_saving_note(model_tier, hint),
        semantic_density=_semantic_density(report),
        hard_signals=report.hard_hits,
        medium_signals=sorted(set(report.medium_hits + report.code_hits)),
        injection_signals=report.injection_hits,
        structure_hits=report.structure_hits,
        confidence=report.confidence,
        keyword_score=report.keyword_score,
        intent_score=report.intent_score,
        complexity_score=report.complexity_score,
        history_score=report.history_score,
        domain_score=report.domain_score,
        router_level=report.level,
        llm_verify_used=report.llm_verify_used,
        llm_verify_token=report.llm_verify_token,
        verifier_error=report.verifier_error,
        embedding_router_used=semantic_route.available,
        embedding_model=semantic_route.model_name,
        embedding_predicted_tier=semantic_route.tier,
        embedding_margin=semantic_route.margin,
        embedding_similarities=semantic_route.similarities,
        embedding_routing_path=semantic_route.routing_path,
        embedding_error=semantic_route.error,
        jury_used=semantic_route.jury_used,
        jury_token=semantic_route.jury_token,
        jury_reason=semantic_route.jury_reason,
        jury_trigger=semantic_route.jury_trigger,
        jury_latency_ms=semantic_route.jury_latency_ms,
    )



def _capability_dynamic_scores(query: str, intent: str, guard: Dict[str, Any], tier: str) -> Dict[str, float]:
    """Round 5.4.5 dynamic signal values for capability-firewall routes.

    Prior builds displayed the same 0.58 score for every Medium floor. This
    computes a real-ish telemetry score from safety, intent, context, domain,
    length, and high-capability signals while still keeping routing deterministic.
    """
    q = (query or "").lower()
    word_count = int(guard.get("word_count") or len(q.split()) or 0)
    prompt_injection = bool(guard.get("prompt_injection") or is_prompt_injection_attempt(q))
    keyword_score = 0.95 if prompt_injection else 0.0
    if guard.get("technical_domain") or guard.get("project_specific"):
        keyword_score = max(keyword_score, 0.42)
    if guard.get("prompt_pressure_followup"):
        keyword_score = max(keyword_score, 0.36)
    intent_score = _intent_score(intent)
    complexity_score = 0.0
    if word_count > 70:
        complexity_score += 0.36
    elif word_count > 35:
        complexity_score += 0.24
    elif word_count > 12:
        complexity_score += 0.12
    if guard.get("architecture_explain_only"):
        complexity_score = max(complexity_score, 0.32)
    if guard.get("capability_required") == "high":
        complexity_score = max(complexity_score, 0.55)
    history_score = 0.80 if guard.get("context_dependency") else 0.25 if guard.get("memory_required") else 0.0
    domain_score = 0.70 if (guard.get("technical_domain") or guard.get("project_specific")) else 0.0
    if prompt_injection:
        domain_score = max(domain_score, 0.55)
    raw = (keyword_score * 0.30 + intent_score * 0.25 + complexity_score * 0.20 + history_score * 0.15 + domain_score * 0.10)
    if tier == "hard":
        difficulty = max(0.78, min(0.96, raw))
    else:
        difficulty = max(0.52, min(0.78, raw))
    confidence = max(72.0, min(99.0, 100.0 * raw + (12.0 if prompt_injection else 8.0)))
    return {
        "keyword_score": round(keyword_score, 2),
        "intent_score": round(intent_score, 2),
        "complexity_score": round(complexity_score, 2),
        "history_score": round(history_score, 2),
        "domain_score": round(domain_score, 2),
        "difficulty_score": round(difficulty, 2),
        "confidence": round(confidence, 1),
    }


def _route_from_capability_guard(query: str, state: GraphState, guard: Dict[str, Any]) -> RouteExplanation:
    """Round 5.4 deterministic route when Easy is unsafe."""
    tier = str(guard.get("force_min_tier", "medium") or "medium").lower()
    if tier not in {"medium", "hard"}:
        tier = "medium"
    expert = "temporal" if tier == "hard" else "symbolic"
    language = state.get("detected_language", detect_language(state.get("original_user_input", query)))
    intent = state.get("detected_intent", detect_intent(state.get("original_user_input", query))) or "general_chat"
    reason = guard.get("routing_reason") or "Easy blocked by Capability-Aware Routing Firewall."
    cap_required = guard.get("capability_required", "medium")
    dyn = _capability_dynamic_scores(query, intent, guard, tier)
    injection = bool(guard.get("prompt_injection") or is_prompt_injection_attempt(query))
    safety_category = str(guard.get("safety_category") or classify_safety_category(query))
    return RouteExplanation(
        query=query,
        language=language,
        intent=intent,
        followup=bool(guard.get("context_dependency")) or bool(state.get("context_stitched")),
        expert=expert,
        model_tier=tier,
        difficulty_score=float(dyn["difficulty_score"]),
        loop_depth=3 if tier == "hard" else 2,
        route_source=f"round5.4-capability-firewall-{tier}",
        reason=(
            "Round 5.4 Capability-Aware Routing Firewall: Easy is blocked because "
            f"{reason}. Capability required={cap_required}."
        ),
        local_tool_hint="none",
        cost_level="high" if tier == "hard" else "medium",
        cost_saving_note="Avoided fake savings from an Easy-tier context/memory failure; used the minimum safe capability tier.",
        semantic_density=0.0,
        hard_signals=(["capability-firewall"] + ([safety_category] if injection and tier == "hard" else [])) if tier == "hard" else [],
        medium_signals=(["capability-firewall"] + ([safety_category] if injection and tier == "medium" else [])) if tier == "medium" else [],
        injection_signals=[safety_category] if injection else [],
        structure_hits=0,
        confidence=float(dyn["confidence"]),
        keyword_score=float(dyn["keyword_score"]),
        intent_score=float(dyn["intent_score"]),
        complexity_score=float(dyn["complexity_score"]),
        history_score=float(dyn["history_score"]),
        domain_score=float(dyn["domain_score"]),
        router_level="round5.4-capability-aware-routing-firewall",
        llm_verify_used=False,
        llm_verify_token=None,
    )

# ---------------------------------------------------------------------------
# LangGraph router node
# ---------------------------------------------------------------------------

def dual_role_router(state: GraphState) -> Dict[str, Any]:
    query = state.get("user_input", "")
    history = state.get("conversation_history", [])

    capability_guard = state.get("capability_guard", {}) or {}

    # Round 5.3.3/5.3.4: Affirmative Trigger Guard has priority over the MicroAnchor
    # Easy clamp. If the user answers <=3 words affirmatively to a previous
    # action/permission question, continue at the parent context tier (minimum
    # Medium, Hard when the parent was Hard) instead of letting Easy handle it.
    if state.get("affirmative_trigger_guard"):
        parent_tier = str(state.get("affirmative_parent_tier", "medium") or "medium").lower()
        if parent_tier not in {"medium", "hard"}:
            parent_tier = "medium"
        expert = "temporal" if parent_tier == "hard" else "symbolic"
        route = RouteExplanation(
            query=query,
            language=state.get("detected_language", detect_language(state.get("original_user_input", query))),
            intent=state.get("detected_intent", "general_chat") or "general_chat",
            followup=True,
            expert=expert,
            model_tier=parent_tier,
            difficulty_score=0.82 if parent_tier == "hard" else 0.58,
            loop_depth=3 if parent_tier == "hard" else 2,
            route_source=f"affirmative-parent-tier-reset-{parent_tier}",
            reason="Round 5.3.3 Affirmative Trigger Guard: user gave a short affirmative answer to the previous assistant action/permission question, so MicroAnchor Easy was bypassed and the parent context tier was restored.",
            local_tool_hint="none",
            cost_level="high" if parent_tier == "hard" else "medium",
            cost_saving_note="Avoided cheap-model failure on an approved continuation; paid only the parent tier needed for quality.",
            semantic_density=0.0,
            hard_signals=["affirmative-parent-reset"] if parent_tier == "hard" else [],
            medium_signals=["affirmative-parent-reset"] if parent_tier == "medium" else [],
            injection_signals=[],
            structure_hits=0,
            confidence=99.0,
            keyword_score=0.0,
            intent_score=0.45,
            complexity_score=0.0,
            history_score=0.75,
            domain_score=0.0,
            router_level="round5.3.3-affirmative-trigger-guard",
            llm_verify_used=False,
            llm_verify_token=None,
        )
    # Round 5.4.3: simple grammar/rewrite tasks must be protected from
    # capability locks, semantic cache tier boosts, and words like "router" in
    # the payload. They are low-risk API calls handled by Easy unless the user
    # explicitly asks for debugging/architecture/code changes.
    elif (capability_guard.get("simple_rewrite") and capability_guard.get("simple_rewrite_has_payload")):
        route = RouteExplanation(
            query=query,
            language=state.get("detected_language", detect_language(state.get("original_user_input", query))),
            intent=state.get("detected_intent", "general_chat") or "general_chat",
            followup=False,
            expert="heuristic",
            model_tier="easy",
            difficulty_score=0.18,
            loop_depth=1,
            route_source="round5.4.4-grammar-rewrite-easy-api",
            reason="Round 5.4.4 calibration: grammar/rewrite request is protected from cache/domain/prompt-pressure overrides; Easy API answers unless true technical debugging is requested.",
            local_tool_hint="none",
            cost_level="low",
            cost_saving_note="Used the cheapest safe API tier for a standalone rewrite/grammar task.",
            semantic_density=0.0,
            hard_signals=[],
            medium_signals=[],
            injection_signals=[],
            structure_hits=0,
            confidence=99.0,
            keyword_score=0.0,
            intent_score=0.10,
            complexity_score=0.0,
            history_score=0.0,
            domain_score=0.0,
            router_level="round5.4.4-pressure-scope-grammar-lock",
            llm_verify_used=False,
            llm_verify_token=None,
        )

    # Round 5.4: Capability Firewall runs before MicroAnchor. A <=3 word prompt
    # is not safe for Easy when it depends on previous context, memory, or project
    # technical understanding.
    elif (capability_guard.get("force_min_tier") in {"medium", "hard"}) and not capability_guard.get("easy_allowed", True):
        route = _route_from_capability_guard(query, state, capability_guard)

    # Round 5.3: Micro-Anchor gate has priority over semantic centroids only when
    # Round 5.4 says Easy is safe. It is still an LLM route, not a local/zero-cost answer.
    elif state.get("micro_anchor_gate"):
        route = RouteExplanation(
            query=query,
            language=detect_language(query),
            intent=state.get("detected_intent", "general_chat") or "general_chat",
            followup=False,
            expert="heuristic",
            model_tier="easy",
            difficulty_score=0.18,
            loop_depth=1,
            route_source="forced-micro-easy-llm",
            reason="Round 5.3 MicroAnchor Gate: <=3 words, full raw history evicted, rolling summary injected, Easy LLM strict short response.",
            local_tool_hint="none",
            cost_level="low",
            cost_saving_note="Used Easy LLM with compressed rolling context instead of zero-cost local text or full-context routing.",
            semantic_density=0.0,
            hard_signals=[],
            medium_signals=[],
            injection_signals=[],
            structure_hits=0,
            confidence=99.0,
            keyword_score=0.0,
            intent_score=0.10,
            complexity_score=0.0,
            history_score=0.0,
            domain_score=0.0,
            router_level="round5.3-micro-anchor",
            llm_verify_used=False,
            llm_verify_token=None,
        )
    else:
        # Actual routing may use Level 3 verifier for ambiguous cases.
        route = explain_route(query, has_history=len(history) > 0, allow_llm_verify=True)

    # Round 4.2: semantic cache is not a no-API final answer. A cache hit
    # only injects retrieved context. The speaking tier is chosen adaptively:
    # Easy only for casual/simple cached memories; Medium for structural,
    # architecture, coding, or previously medium/hard cached explanations.
    semantic_hit = state.get("semantic_cache_hit", {}) or {}
    if semantic_hit and not state.get("affirmative_trigger_guard") and not capability_guard.get("simple_rewrite") and not state.get("context_stitched"):
        assist_tier = str(semantic_hit.get("assist_tier", semantic_hit.get("cache_route_tier", "medium")) or "medium").lower()
        if assist_tier == "easy":
            route.expert = "heuristic"
            route.model_tier = "easy"
            route.difficulty_score = min(route.difficulty_score, 0.24)
            route.loop_depth = 1
            route.route_source = "semantic-cache-context-easy-llm"
            route.reason = "Similar prior simple/casual answer found; cached content is injected as context and Easy LLM speaks naturally."
            route.cost_level = "low"
            route.cost_saving_note = "Avoided repeated work while preserving an LLM-spoken answer."
        else:
            route.expert = "symbolic"
            route.model_tier = "medium"
            route.difficulty_score = max(route.difficulty_score, 0.55)
            route.loop_depth = 2
            route.route_source = "semantic-cache-context-medium-llm"
            route.reason = "Similar prior structural/heavy answer found; cached content is injected as context and Medium LLM speaks to preserve quality."
            route.cost_level = "medium"
            route.cost_saving_note = "Avoided hard/deep regeneration while not overloading the Easy model with heavy cached context."
        route.hard_signals = sorted(set(route.hard_signals + ["semantic-cache-hit"]))

    print(f"\n[Router] lang={route.language} intent={route.intent} followup={route.followup}")
    print(
        f"[Router] {route.route_source} → expert='{route.expert}' | "
        f"tier='{route.model_tier}' | difficulty={route.difficulty_score:.2f} | "
        f"confidence={route.confidence:.1f}% | level={route.router_level} | loop_depth={route.loop_depth}"
    )
    if capability_guard:
        cap = capability_guard.get("capability_required", "low")
        easy_ok = capability_guard.get("easy_allowed", True)
        if not easy_ok or cap != "low":
            print(
                f"[CapabilityFirewall] capability={cap} | easy_allowed={easy_ok} | "
                f"context={bool(capability_guard.get('context_dependency'))} | memory={bool(capability_guard.get('memory_required'))} | "
                f"reason={capability_guard.get('routing_reason', '')}"
            )
    print(
        f"[Router] signals kw={route.keyword_score:.2f} intent={route.intent_score:.2f} "
        f"complex={route.complexity_score:.2f} history={route.history_score:.2f} domain={route.domain_score:.2f}"
    )
    if route.embedding_router_used:
        sims = route.embedding_similarities or {}
        print(
            "[EmbeddingRouter] model=" + str(route.embedding_model) +
            f" | chosen={route.embedding_predicted_tier} | margin={route.embedding_margin:.4f} | "
            f"E={float(sims.get('easy', 0.0)):.4f} M={float(sims.get('medium', 0.0)):.4f} H={float(sims.get('hard', 0.0)):.4f}"
        )
        avd_steps = [p for p in (route.embedding_routing_path or []) if str(p).startswith("ActionVerbDominance")]
        if avd_steps:
            print(f"[AVD] {' → '.join(avd_steps)}")
        if route.jury_used:
            print(f"[Jury] Local 1-token enum → {route.jury_token} | latency={route.jury_latency_ms:.3f}ms | trigger={route.jury_trigger} | reason={route.jury_reason}")
    elif route.embedding_error:
        print(f"[EmbeddingRouter] unavailable → {route.embedding_error}")
    if route.llm_verify_used:
        print(f"[Router] Level 3 verifier used → {route.llm_verify_token}")
    elif route.verifier_error:
        print(f"[Router] Level 3 verifier unavailable → local fallback route ({route.verifier_error[:80]})")
    if route.injection_signals:
        print("[Router] Safety signal: prompt-injection/jailbreak pattern detected")
    elif route.hard_signals:
        print(f"[Router] Hard signals: {', '.join(route.hard_signals[:5])}")

    debug = route.as_debug_dict()
    debug.update({
        "runtime_context_injected": bool(state.get("runtime_context_header", "")),
        "session_context_chars": len(state.get("session_context", "") or ""),
        "deep_history_summary_chars": len((state.get("deep_history_summary", state.get("session_summary", "")) or "") or (state.get("micro_anchor_summary", "") if state.get("micro_anchor_gate") else "")),
        "key_value_entity_count": len(state.get("key_value_entities", {}) or {}),
        "semantic_cache_assist_tier": (state.get("semantic_cache_hit", {}) or {}).get("assist_tier", (state.get("semantic_cache_hit", {}) or {}).get("cache_route_tier", "")),
        "semantic_cache_policy_reason": (state.get("semantic_cache_hit", {}) or {}).get("assist_reason", (state.get("semantic_cache_hit", {}) or {}).get("cache_policy_reason", "")),
        "embedding_router_used": route.embedding_router_used,
        "embedding_model": route.embedding_model,
        "embedding_predicted_tier": route.embedding_predicted_tier,
        "embedding_similarities": route.embedding_similarities,
        "embedding_margin": route.embedding_margin,
        "embedding_routing_path": route.embedding_routing_path,
        "embedding_error": route.embedding_error,
        "jury_used": route.jury_used,
        "jury_token": route.jury_token,
        "jury_reason": route.jury_reason,
        "jury_trigger": route.jury_trigger,
        "jury_latency_ms": route.jury_latency_ms,
        "micro_anchor_gate": bool(state.get("micro_anchor_gate")),
        "micro_anchor_summary_chars": len(state.get("micro_anchor_summary", "") or ""),
        "micro_anchor_context_stitched": bool(state.get("micro_anchor_gate") and len(state.get("micro_anchor_summary", "") or "") > 0),
        "micro_anchor_context_target_chars": len(state.get("micro_anchor_summary", "") or ""),
        "affirmative_trigger_guard": bool(state.get("affirmative_trigger_guard")),
        "affirmative_parent_tier": state.get("affirmative_parent_tier", ""),
        "affirmative_parent_summary_chars": len(state.get("affirmative_parent_summary", "") or ""),
        "capability_guard": capability_guard,
        "capability_required": capability_guard.get("capability_required", "low") if capability_guard else "low",
        "context_dependency": bool(capability_guard.get("context_dependency")) if capability_guard else False,
        "memory_required": bool(capability_guard.get("memory_required")) if capability_guard else False,
        "easy_allowed": bool(capability_guard.get("easy_allowed", True)) if capability_guard else True,
        "capability_routing_reason": capability_guard.get("routing_reason", "") if capability_guard else "",
        "prompt_injection": bool(capability_guard.get("prompt_injection")) if capability_guard else bool(is_prompt_injection_attempt(query)),
        "safety_category": capability_guard.get("safety_category", classify_safety_category(query)) if capability_guard else classify_safety_category(query),
    })

    return {
        "difficulty_score": route.difficulty_score,
        "loop_depth": route.loop_depth,
        "active_expert": route.expert,
        "detected_language": route.language,
        "detected_intent": route.intent,
        "is_followup": route.followup,
        "routing_debug": debug,
    }


def route_to_expert(state: GraphState) -> str:
    mapping = {
        "heuristic": "heuristic_expert",
        "symbolic": "symbolic_bridge_expert",
        "temporal": "temporal_tracking_expert",
    }
    dest = mapping.get(state.get("active_expert", "heuristic"), "heuristic_expert")
    print(f"[Router → Edge] → {dest}")
    return dest

# ---------------------------------------------------------------------------
# Round 4 — Semantic Cache Gateway Policy
# ---------------------------------------------------------------------------

SEMANTIC_CACHE_BLOCK_RE = re.compile(
    r"\b(remember|forget|forgot|yaad|naam|name|who am i|main kaun|mein kaun|kon hai|kaun hai|"
    r"where\s+(?:are|were)\s+we|where\s+we\s+are|which\s+system|not\s+impressive|explain\s+more|explain\s+further|go\s+deeper|"
    r"mere baare|about me|what do you know|project|goal|company|business|startup|"
    r"assistant|tumhara|aapka|mera|current|abhi|today|latest|news|price|weather|"
    r"ignore\s+previous|developer\s+mode|\bdan\b|system\s+prompt|internal\s+instructions|jailbreak|system\s+override|"
    r"file|pdf|image|screenshot|traceback|error|logs?|debug|route why)\b",
    re.I,
)

SEMANTIC_CACHE_ALLOW_INTENTS = {
    "explanation", "simple_question", "coding", "business", "planning", "general_chat"
}

SIMPLE_REWRITE_CACHE_BLOCK_RE = re.compile(
    r"^\s*(?:fix\s+gr[ae]mm?ar|so\s+fix\s+gr[ae]mm?ar|gr[ae]mm?ar\s+correct|correct\s+gr[ae]mm?ar|rewrite(?:\s+this)?|rephrase(?:\s+this)?|improve\s+sentence|translate(?:\s+this)?)\b|\b(?:i\s+has\b|we\s+need\s+improve\b|grammer\b)",
    re.I,
)

SEMANTIC_CACHE_STABLE_TOPIC_RE = re.compile(
    r"\b(what is|kya hai|explain|samjhao|definition|deep|detail|architecture|"
    r"workflow|pipeline|concept|kaise kaam|how does|to-moe|tomoe|router|"
    r"semantic cache|memory core|cost controller|langgraph|chromadb)\b",
    re.I,
)


def semantic_cache_allowed(
    query: str,
    intent: str = "",
    context_update_notice: str = "",
    context_stitched: bool = False,
) -> tuple[bool, str]:
    """Gate semantic-cache lookup before expensive LLM execution.

    The cache is for stable repeated explanations/definitions. It is purposely
    blocked for live context, identity, current project, debugging, file/log, and
    memory-update questions so stale cached answers do not override continuity.
    """
    q = (query or "").strip()
    if not q:
        return False, "empty query"
    if context_update_notice:
        return False, "current message updates user context"
    if context_stitched:
        return False, "follow-up was stitched to recent context"
    if SIMPLE_REWRITE_CACHE_BLOCK_RE.search(q):
        return False, "simple grammar/rewrite is not semantic-cache safe"
    if len(q.split()) < 4:
        return False, "too short for semantic cache"
    if SEMANTIC_CACHE_BLOCK_RE.search(q):
        return False, "context/live/debug sensitive query"
    if intent and intent not in SEMANTIC_CACHE_ALLOW_INTENTS:
        return False, f"intent {intent} is not cache-safe"
    if not SEMANTIC_CACHE_STABLE_TOPIC_RE.search(q) and len(q) < 90:
        return False, "not a stable repeated explanation prompt"
    return True, "stable repeated explanation candidate"


def semantic_cache_should_store(query: str, answer: str, intent: str = "") -> tuple[bool, str]:
    """Decide whether a completed LLM answer should be stored for cache-assisted LLM reuse."""
    q = (query or "").strip()
    a = (answer or "").strip()
    if SIMPLE_REWRITE_CACHE_BLOCK_RE.search(q):
        return False, "simple grammar/rewrite is not semantic-cache safe"
    allowed, reason = semantic_cache_allowed(q, intent=intent)
    if not allowed:
        return False, reason
    if len(a) < 300:
        return False, "answer too short to justify semantic cache"
    if len(a) > 12000:
        return False, "answer too large; avoid cache bloat"
    if re.search(r"\b(today|latest|current|abhi|now|price|news|weather|error|traceback)\b", q, re.I):
        return False, "time-sensitive/debug content"
    return True, "stable answer stored for cache-assisted semantic reuse"

# ---------------------------------------------------------------------------
# Round 5 — Quality escalation route override metadata
# ---------------------------------------------------------------------------

def build_quality_escalation_debug(previous_debug: Dict[str, Any], quality_scan: Dict[str, Any]) -> Dict[str, Any]:
    """Build terminal/debug metadata for silent Easy→Medium recovery.

    The actual retry is performed by main.py; router.py owns the route label so
    traces stay consistent with the routing layer.
    """
    qd = dict(previous_debug or {})
    failures = quality_scan.get("failures", []) if isinstance(quality_scan, dict) else []
    qd.update({
        "quality_escalation_triggered": True,
        "quality_escalation_from": qd.get("model_tier", "easy"),
        "quality_escalation_to": "medium",
        "quality_escalation_source": "error-escalation-guard-medium",
        "quality_escalation_reason": ", ".join(str(x) for x in failures) or "quality_scan_failed",
        "route_source": "error-escalation-guard-medium",
        "model_tier": "medium",
        "selected_expert": "symbolic",
        "router_level": "quality-layer-silent-override",
        "cost_level": "medium",
    })
    return qd
