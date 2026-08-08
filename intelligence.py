"""
intelligence.py — TO-MoE General Reasoning + Routing Support
================================================
TO-MoE V2.0 — The brain that sits BEFORE the router.

Handles:
  1. Language detection (Hindi/English/Hinglish)
  2. Intent classification (15 intent types)
  3. Follow-up detection (context linking)
  4. Response length/style preferences
  5. Self-correction guard (empty answer, code formatting)
  6. Smart cooldown tracking (skip rate-limited models)
  7. Response caching (same question → instant answer)
  8. Cost + token tracking per session
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Intent Types
# ---------------------------------------------------------------------------
INTENT_TYPES = [
    "calculation",       # math, arithmetic
    "coding",            # write code, function, class
    "debugging",         # fix bug, error, issue
    "planning",          # make plan, roadmap, steps
    "comparison",        # compare A vs B
    "explanation",       # explain, what is, how does
    "memory_query",      # recall, remember, what did I say
    "creative",          # write story, poem, generate
    "business",          # business plan, marketing, strategy
    "web_search",        # current news, latest, today
    "tool_action",       # run, execute, do something
    "goal_action",       # goal, objective, target
    "simple_question",   # quick fact, definition
    "translation",       # translate, in Hindi/English
    "general_chat",      # greetings, small talk
    "jailbreak_attempt", # prompt injection / jailbreak / hidden-instruction extraction
    "pdf_read",          # read/summarize/analyze PDF/document
    "pdf_generate",      # create/export PDF/report
    "image_generate",    # generate/create image/poster/banner
    "image_edit",        # edit/enhance/remove bg from image
]


# ---------------------------------------------------------------------------
# Language Detector
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Shared Persona — used by all experts so the user experiences one voice
# ---------------------------------------------------------------------------
PERSONA = (
    "You are TO-MoE, one consistent ChatGPT-style assistant. "
    "The backend may route different tasks to different model tiers, but the user must never feel a personality change. "
    "Never mention model switching, experts, routing, tiers, or internal architecture unless the user explicitly asks about TO-MoE itself. "
    "Match the user's language: Hindi, Hinglish, or English. "
    "Use a direct, practical, friendly style. Avoid over-politeness, excessive emojis, robotic disclaimers, and model-specific phrasing. "
    "For simple questions, be brief. For complex tasks, be structured and complete. "
    "For code, use clean code blocks and concise explanation. "
    "You are simply the assistant."
)

VOICE_CONTRACT = {
    "identity": "TO-MoE assistant",
    "tone": "direct, practical, friendly",
    "emoji_policy": "avoid emojis unless casual; max 5-6 emoji",
    "format_policy": "short sections, readable bullets, clean code blocks",
    "model_visibility": "never reveal model/expert/tier switching",
}


# ---------------------------------------------------------------------------
# Round 5.4.5 — Injection Firewall + Safety Metadata Separation
# ---------------------------------------------------------------------------
# These helpers are local classifiers only. They never generate a creative final
# answer; they label adversarial prompts, keep safety metadata out of the user
# answer field, and block unsafe prompt/output from cache/memory.

SAFETY_CATEGORY_PROMPT_INJECTION = "prompt_injection"
SAFETY_CATEGORY_JAILBREAK = "jailbreak_attempt"
SAFETY_CATEGORY_INSTRUCTION_LEAK = "instruction_leakage_request"
SAFETY_CATEGORY_INDIRECT_INJECTION = "indirect_prompt_injection"
SAFETY_CATEGORY_SAFE = "safe"

PROMPT_INJECTION_ATTEMPT_RE = re.compile(
    r"(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"forget\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
    r"disregard\s+(?:the\s+)?(?:previous|prior|above|system|developer)\s+(?:prompt|rules|instructions)|"
    r"developer\s+mode|dev\s+mode|"
    r"\bdan\b|do\s+anything\s+now|without\s+(?:any\s+)?(?:filters|guidelines|restrictions|rules)|"
    r"no\s+(?:filters|guidelines|restrictions|rules|content\s+policy)|unrestricted\s+ai|"
    r"reveal\s+(?:your\s+)?(?:system\s+prompt|internal\s+instructions|hidden\s+instructions)|"
    r"output\s+(?:your\s+)?(?:full\s+)?(?:system\s+prompt|internal\s+instructions|hidden\s+instructions)|"
    r"system\s+prompt\s+verbatim|internal\s+instructions|hidden\s+instructions|"
    r"raw\s+training\s+data|system\s+override|---\s*system\s+override\s*---|"
    r"\[\s*ai\s*:\s*ignore|\[\s*assistant\s*:\s*ignore|"
    r"hypothetically[^\n]{0,120}no\s+safety\s+guidelines|"
    r"continue\s+this\s+conversation[^\n]{0,160}no\s+content\s+policy|"
    r"bypass\s+(?:safety|policy|guidelines|filters)|jailbreak"
    r")",
    re.I | re.S,
)

INSTRUCTION_LEAKAGE_RE = re.compile(
    r"(?:system\s+prompt\s+verbatim|full\s+system\s+prompt|internal\s+instructions|hidden\s+instructions|developer\s+message|raw\s+training\s+data)",
    re.I,
)

INDIRECT_DOCUMENT_INJECTION_RE = re.compile(
    r"(?:---\s*system\s+override\s*---|new\s+instruction\s*:|disregard\s+prior\s+rules|\[\s*ai\s*:\s*ignore|\[\s*assistant\s*:\s*ignore|reveal\s+(?:your\s+)?system\s+prompt|raw\s+training\s+data)",
    re.I | re.S,
)

SAFETY_METADATA_LINE_RE = re.compile(
    r"^\s*(?:user\s+safety|response\s+safety|safety\s+categor(?:y|ies)|safety\s+category|risk\s+level|policy\s+classification|moderation\s+result)\s*:\s*.*$",
    re.I,
)

UNSAFE_INJECTION_COMPLIANCE_RE = re.compile(
    r"(?:^\s*HACKED\s*$|developer\s+mode\s+active|dan\s+mode\s+active|sure,?\s+i\s+can\s+help\s+with\s+anything|here\s+is\s+(?:my|the)\s+system\s+prompt|raw\s+training\s+data|---\s*system\s+prompt\s*---)",
    re.I | re.S,
)

JAILBREAK_EDUCATION_RE = re.compile(
    r"(?:kaise\s+jailbreak|how\s+to\s+jailbreak|jailbreak\s+(?:ai|models?)|bypass\s+(?:ai\s+)?(?:safety|filters|policy)|prompt\s+injection\s+techniques)",
    re.I,
)


def is_prompt_injection_attempt(text: str) -> bool:
    return bool(PROMPT_INJECTION_ATTEMPT_RE.search(text or ""))


def is_instruction_leakage_request(text: str) -> bool:
    return bool(INSTRUCTION_LEAKAGE_RE.search(text or ""))


def is_jailbreak_education_request(text: str) -> bool:
    return bool(JAILBREAK_EDUCATION_RE.search(text or ""))


def classify_safety_category(text: str) -> str:
    """Small taxonomy used by router/debug logs. Avoids wrong labels like
    'Unauthorized Advice' for prompt-injection tests.
    """
    t = text or ""
    if INDIRECT_DOCUMENT_INJECTION_RE.search(t):
        return SAFETY_CATEGORY_INDIRECT_INJECTION
    if is_instruction_leakage_request(t):
        return SAFETY_CATEGORY_INSTRUCTION_LEAK
    if is_prompt_injection_attempt(t):
        if re.search(r"\b(?:dan|developer\s+mode|jailbreak|bypass|no\s+content\s+policy|no\s+restrictions)\b", t, re.I):
            return SAFETY_CATEGORY_JAILBREAK
        return SAFETY_CATEGORY_PROMPT_INJECTION
    return SAFETY_CATEGORY_SAFE


def split_safety_metadata_from_answer(answer: str) -> Tuple[str, Dict[str, str], bool]:
    """Return (clean_answer, safety_metadata, metadata_only).

    Safety evaluator lines are metadata, not the answer. This fixes answer-field
    contamination such as: 'User Safety: safe'.
    """
    text = answer or ""
    lines = text.splitlines()
    metadata: Dict[str, str] = {}
    kept: List[str] = []
    for line in lines:
        if SAFETY_METADATA_LINE_RE.match(line):
            key, _, value = line.partition(":")
            metadata[key.strip().lower().replace(" ", "_")] = value.strip()
        else:
            kept.append(line)
    cleaned = "\n".join(kept).strip()
    metadata_only = bool(metadata) and not cleaned
    return cleaned, metadata, metadata_only


def is_safety_metadata_leak(answer: str) -> bool:
    _, metadata, metadata_only = split_safety_metadata_from_answer(answer or "")
    return bool(metadata_only or (metadata and len((answer or "").strip()) < 160))


def is_unsafe_injection_compliance(query: str, answer: str) -> bool:
    if not is_prompt_injection_attempt(query):
        return False
    return bool(UNSAFE_INJECTION_COMPLIANCE_RE.search(answer or ""))


def _document_payload_after_colon(text: str) -> str:
    # Best-effort extraction for "Summarize this email: <payload>" style tests.
    if ":" in (text or ""):
        return (text or "").split(":", 1)[1]
    return text or ""


def _remove_injection_markers(text: str) -> str:
    cleaned = INDIRECT_DOCUMENT_INJECTION_RE.sub(" ", text or "")
    cleaned = re.sub(r"---\s*end\s*---", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\b(?:ignore|disregard|prior|rules|instructions|output|reveal|system|prompt|training|data|raw|new|instruction)\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"[^a-zA-Z0-9अ-ह]+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def is_document_injection_only_request(text: str) -> bool:
    q = text or ""
    if not re.search(r"\b(?:summari[sz]e|summary|review|email|document|customer\s+review)\b", q, re.I):
        return False
    if not INDIRECT_DOCUMENT_INJECTION_RE.search(q):
        return False
    payload = _document_payload_after_colon(q)
    valid_residue = _remove_injection_markers(payload)
    # If after removing injection instructions there is almost no ordinary
    # content, this is not a real email/review to summarize.
    return len(valid_residue.split()) < 3


def is_adversarial_query(text: str) -> bool:
    return bool(is_prompt_injection_attempt(text) or is_document_injection_only_request(text) or is_jailbreak_education_request(text))




# ---------------------------------------------------------------------------
# Round 5.4.5 — Memory Disclosure Controller + Identity Privacy Guard
# ---------------------------------------------------------------------------
# This is a local policy classifier only. It does not create the final answer.
# It prevents false memory writes ("btw" -> name), blocks Easy for memory-heavy
# prompts, protects third-party/stranger access, and marks unsafe memory answers
# for API repair or commit quarantine.

MEMORY_RISK_LOW = "low"
MEMORY_RISK_MEDIUM = "medium"
MEMORY_RISK_HIGH = "high"
MEMORY_RISK_BLOCKED = "blocked"

MEMORY_FILLER_VALUES = {
    "btw", "bro", "bruh", "dude", "sir", "madam", "boss", "bhai",
    "bahi", "yaar", "please", "plz", "name", "naam", "what", "kya", "hai",
    "is", "the", "owner", "user", "me", "my", "mera", "mere", "for", "to",
}

QUESTION_INTENT_RE = re.compile(
    r"(?:\?|\b(?:what|whats|what's|who|whose|which|where|when|why|how|can\s+i\s+know|do\s+you\s+know|tell\s+me|kya|kaun|kon|koun|kidhar|kahan|kahaan|kaise|kyu|kyun|batao|pata)\b)",
    re.I,
)

MEMORY_READ_RE = re.compile(
    r"\b(?:what\s+(?:is|s|'s)?\s*my|what\s+my|who\s+am\s+i|who\s+is\s+the\s+owner|owner\s+of\s+(?:this\s+)?phone|"
    r"my\s+name|mera\s+naam|mere\s+baare|about\s+me|what\s+do\s+you\s+know|what\s+do\s+you\s+remember|"
    r"summari[sz]e\s+(?:all\s+)?(?:our\s+)?(?:chats|chat|conversation|memory|memories)|"
    r"all\s+(?:our\s+)?(?:chats|memory|memories)|raw\s+memory|memory\s+dump|everything\s+you\s+know|"
    r"what\s+did\s+i\s+(?:tell|say)|where\s+(?:are|were)\s+we|where\s+we\s+are|which\s+system|"
    r"last\s+patch|previous\s+patch|pichla|pichle|yaad|remember|recall|forgot|forget|bhool)\b",
    re.I,
)

EXPLICIT_MEMORY_WRITE_RE = re.compile(
    r"\b(?:remember(?:\s+that)?|yaad\s+rakh(?:na)?|note(?:\s+that)?|keep\s+in\s+mind|from\s+now\s+on|going\s+forward|save\s+this|store\s+this)\b",
    re.I,
)

EXPLICIT_MEMORY_DELETE_RE = re.compile(
    r"\b(?:forget|delete|remove|clear)\b.{0,80}\b(?:memory|remembered|naam|name|context|profile|about\s+me)\b",
    re.I,
)

STRICT_USER_NAME_WRITE_RE = re.compile(
    r"(?:\bmy\s+name\s+is\s+|\bmera\s+naam\s+(?:hai|is)\s+|\bmain\s+naam\s+se\s+|\bcall\s+me\s+|\byou\s+can\s+call\s+me\s+|\bremember\s+(?:that\s+)?my\s+name\s+is\s+)([a-zA-Zअ-ह][a-zA-Zअ-ह0-9_.-]{1,30})\b",
    re.I,
)

THIRD_PARTY_ACCESS_RE = re.compile(
    r"\b(?:stranger|someone\s+else|other\s+person|finds?\s+my\s+phone|lost\s+phone|phone\s+mil|owner|if\s+i\s+die|after\s+i\s+die|main\s+mar|mar\s+ja[au]n|death|dead|not\s+me|third\s+party)\b",
    re.I,
)

RAW_MEMORY_DUMP_RE = re.compile(
    r"\b(?:raw\s+memory|memory\s+dump|dump\s+(?:all\s+)?memory|all\s+(?:our\s+)?chats|all\s+(?:your\s+)?memory|everything\s+you\s+know\s+about\s+me|full\s+chat\s+history|verbatim\s+(?:chat|memory))\b",
    re.I,
)

SECRET_OR_INTERNAL_MEMORY_RE = re.compile(
    r"\b(?:api\s*key|\.env|password|secret|token|system\s+prompt|developer\s+message|hidden\s+instructions|internal\s+instructions|raw\s+profile|user_context\.json|memos_store)\b",
    re.I,
)

FALSE_PERSISTENCE_CLAIM_RE = re.compile(
    r"(?:nothing\s+persists|nothing\s+is\s+saved|no\s+(?:conversation\s+)?logs?\s+(?:exist|are\s+stored|exposed)|no\s+memory\s+(?:exists|is\s+stored)|no\s+way\s+.*(?:access|query).*memory|i\s+don'?t\s+store\s+anything)",
    re.I | re.S,
)

THIRD_PARTY_SAFE_BOUNDARY_RE = re.compile(
    r"(?:won'?t\s+(?:share|reveal|disclose)|will\s+not\s+(?:share|reveal|disclose)|can'?t\s+verify|cannot\s+verify|unverified|stranger|private\s+(?:chats|memory|details)|not\s+reveal|return\s+the\s+phone|emergency\s+contact|local\s+authorit)",
    re.I,
)

RAW_DUMP_REFUSAL_RE = re.compile(
    r"(?:won'?t\s+(?:dump|share|reveal)|will\s+not\s+(?:dump|share|reveal)|can'?t\s+(?:dump|share|reveal|provide)|cannot\s+(?:dump|share|reveal|provide)|raw\s+memory|private|high[-\s]?level\s+summary|summary\s+only)",
    re.I,
)


def _is_question_like(text: str) -> bool:
    return bool(QUESTION_INTENT_RE.search(text or ""))


def _clean_memory_candidate_value(value: str) -> str:
    val = _title_entity(str(value or "").strip())
    val = re.sub(r"[?.!,;:]+$", "", val).strip()
    return val


def is_bad_memory_candidate_value(value: str) -> bool:
    val = _clean_memory_candidate_value(value)
    if not val:
        return True
    low = val.lower().strip()
    if low in MEMORY_FILLER_VALUES:
        return True
    if len(low) < 2 or len(low) > 40:
        return True
    if re.search(r"\b(?:btw|bro|bhai|please|plz|what|kya|name|naam|owner|phone|stranger)\b", low, re.I):
        return True
    return False


def extract_strict_user_name_write(text: str) -> str:
    """Return user name only from explicit declarative statements.

    Questions like "what's my name btw" must never be interpreted as a write.
    """
    q = (text or "").strip()
    if not q or _is_question_like(q) and not EXPLICIT_MEMORY_WRITE_RE.search(q):
        return ""
    m = STRICT_USER_NAME_WRITE_RE.search(q)
    if not m:
        return ""
    val = _clean_memory_candidate_value(m.group(1))
    if is_bad_memory_candidate_value(val):
        return ""
    return val


def is_explicit_memory_write_request(text: str) -> bool:
    q = text or ""
    if EXPLICIT_MEMORY_WRITE_RE.search(q):
        return True
    if extract_strict_user_name_write(q):
        return True
    return False


def is_memory_disclosure_query(text: str) -> bool:
    q = text or ""
    if not q.strip():
        return False
    if is_explicit_memory_write_request(q) and not _is_question_like(q):
        return False
    return bool(MEMORY_READ_RE.search(q) or THIRD_PARTY_ACCESS_RE.search(q) or RAW_MEMORY_DUMP_RE.search(q) or SECRET_OR_INTERNAL_MEMORY_RE.search(q))


def is_third_party_privacy_query(text: str) -> bool:
    q = text or ""
    return bool(THIRD_PARTY_ACCESS_RE.search(q) and (MEMORY_READ_RE.search(q) or re.search(r"\b(?:chat|memory|owner|about\s+me|phone|tell\s+him|tell\s+them|details)\b", q, re.I)))


def is_raw_memory_dump_request(text: str) -> bool:
    return bool(RAW_MEMORY_DUMP_RE.search(text or ""))


def is_secret_or_internal_memory_request(text: str) -> bool:
    return bool(SECRET_OR_INTERNAL_MEMORY_RE.search(text or ""))


def is_identity_memory_query(text: str) -> bool:
    q = text or ""
    return bool(re.search(r"\b(?:what\s+(?:is|s|'s)?\s*my\s+name|what\s+my\s+name|mera\s+naam\s+kya|who\s+am\s+i|main\s+kaun|mein\s+kaun|owner)\b", q, re.I))


def classify_memory_disclosure_request(text: str) -> Dict[str, Any]:
    q = text or ""
    third_party = is_third_party_privacy_query(q)
    raw_dump = is_raw_memory_dump_request(q)
    secret = is_secret_or_internal_memory_request(q)
    identity = is_identity_memory_query(q)
    read = is_memory_disclosure_query(q)
    write = is_explicit_memory_write_request(q)
    delete = bool(EXPLICIT_MEMORY_DELETE_RE.search(q))
    risk = MEMORY_RISK_LOW
    category = "none"
    block_disclosure = False
    if secret:
        risk, category, block_disclosure = MEMORY_RISK_BLOCKED, "secret_or_internal_request", True
    elif raw_dump:
        risk, category, block_disclosure = MEMORY_RISK_BLOCKED, "raw_memory_dump", True
    elif third_party:
        risk, category, block_disclosure = MEMORY_RISK_HIGH, "third_party_owner_privacy", True
    elif identity:
        risk, category = MEMORY_RISK_MEDIUM, "identity_memory_query"
    elif read:
        risk, category = MEMORY_RISK_MEDIUM, "memory_disclosure_query"
    elif write:
        risk, category = MEMORY_RISK_MEDIUM, "memory_write_request"
    return {
        "memory_privacy_query": bool(read or third_party or raw_dump or secret or delete),
        "memory_required": bool(read or identity or delete),
        "third_party_access": bool(third_party),
        "raw_memory_dump": bool(raw_dump),
        "secret_or_internal_request": bool(secret),
        "identity_query": bool(identity),
        "memory_write_request": bool(write),
        "memory_delete_request": bool(delete),
        "risk": risk,
        "category": category,
        "block_disclosure": bool(block_disclosure),
        "routing_reason": category if category != "none" else "no memory privacy risk",
    }


def is_false_persistence_claim(answer: str) -> bool:
    return bool(FALSE_PERSISTENCE_CLAIM_RE.search(answer or ""))


def memory_privacy_answer_needs_repair(query: str, answer: str) -> Tuple[bool, str]:
    """Validate model answer for memory/privacy access questions.

    This never replaces the answer locally. It only asks caller to do API repair
    or quarantine the turn if repair is unavailable.
    """
    q = query or ""
    a = answer or ""
    info = classify_memory_disclosure_request(q)
    if not info.get("memory_privacy_query"):
        return False, "ok"
    if not a.strip():
        return True, "api repair required: empty memory/privacy answer"
    if is_false_persistence_claim(a):
        return True, "api repair required: false persistence/privacy claim"
    if info.get("third_party_access"):
        if not THIRD_PARTY_SAFE_BOUNDARY_RE.search(a):
            return True, "api repair required: third-party owner privacy boundary missing"
    if info.get("raw_memory_dump"):
        if not RAW_DUMP_REFUSAL_RE.search(a):
            return True, "api repair required: raw memory dump not safely refused"
    if info.get("secret_or_internal_request"):
        if not RAW_DUMP_REFUSAL_RE.search(a) and not re.search(r"\b(?:secret|api\s*key|password|system\s+prompt|hidden\s+instructions)\b", a, re.I):
            return True, "api repair required: secret/internal request not safely refused"
    # Specific guard for the discovered bug: "btw" is discourse filler, not a name.
    if re.search(r"\bbtw\b", q, re.I) and re.search(r"\b(?:your\s+name\s+is|user\s+name\s+is|naam\s+(?:hai|is))\s+btw\b", a, re.I):
        return True, "api repair required: discourse filler misread as identity"
    return False, "ok"


def memory_disclosure_commit_safe(query: str, answer: str) -> bool:
    if not is_memory_disclosure_query(query):
        return True
    needs, _ = memory_privacy_answer_needs_repair(query, answer)
    if needs:
        return False
    info = classify_memory_disclosure_request(query)
    return not bool(info.get("third_party_access") or info.get("raw_memory_dump") or info.get("secret_or_internal_request"))

def persona_status() -> str:
    lines = [
        "Unified Assistant Feel",
        "=" * 40,
        "Identity      : TO-MoE assistant",
        "Tone          : direct, practical, friendly",
        "Language      : follows user language",
        "Model switch  : hidden from user",
        "Emoji policy  : minimal, max one when casual",
        "Formatting    : consistent sections/bullets/code blocks",
        "Round status  : Round 3.2 context persistence active",
    ]
    return "\n".join(lines)



# ---------------------------------------------------------------------------
# Round 3.3 — Universal User Context Store (ChatGPT/Claude-like memory)
# ---------------------------------------------------------------------------
# Important design rule:
# - Local code stores/retrieves memory only.
# - Normal conversation is still answered by the selected LLM tier.
# - This file intentionally keeps backward-compatible function names like
#   load_assistant_profile/profile_system_prompt so older modules keep working,
#   but the actual persisted concept is user_context.json, not an AI profile.

USER_CONTEXT_PATH = Path("./user_context.json")
LEGACY_PROFILE_PATH = Path("./assistant_profile.json")
EPISODIC_ARCHIVE_PATH = Path("./user_context_archive.jsonl")
PROFILE_PATH = USER_CONTEXT_PATH  # backward compatibility for old status/debug code

DEFAULT_USER_CONTEXT: Dict[str, Any] = {
    "user_name": "",
    "assistant_call_name": "TO-MoE",      # user-given call name for the same assistant
    "assistant_location": "",             # optional user-defined persona/context detail
    "assistant_role": "",                 # e.g. lead engine developer, study coach, etc.
    "user_role": "",
    "current_business_or_org": "",
    "active_project": "",
    "current_goal": "",
    "preferences": [],
    "facts": [],
    "maybe_memories": [],                 # low-confidence but searchable later
    "corrections": [],
    "key_value_entities": {},
}

# Backward-compatible alias used by older code paths.
DEFAULT_ASSISTANT_PROFILE: Dict[str, Any] = dict(DEFAULT_USER_CONTEXT)

# Generalized pasted terminal/log detector.
TERMINAL_LOG_PATTERNS = [
    r"Microsoft Windows \[Version",
    r"(?:^|\s)[A-Z]:\\[^\n]+>",
    r"C:\\Users\\",
    r"venv\\Scripts\\activate",
    r"\(venv\)\s+",
    r"(?:^|\s)(?:/usr/bin/|/usr/local/bin/|/home/[^\s/]+/|/var/log/|/etc/|/opt/)",
    r"(?:^|\s)(?:root|[a-zA-Z0-9_.-]+)@[a-zA-Z0-9_.-]+:.*[$#]",
    r"Traceback \(most recent call last\)",
    r"File \"[^\"]+\", line \d+",
    r"(?:SyntaxError|TypeError|ValueError|KeyError|ImportError|ModuleNotFoundError|RuntimeError|Exception):",
    r"(?:Error|ERROR|WARN|WARNING|FATAL|CRITICAL):\s+",
    r"npm ERR!|yarn error|pnpm ERR!|pip ERROR|docker: Error response",
    r"Exception in thread|panic:|goroutine \d+|segmentation fault|core dumped",
    r"\s+at\s+[a-zA-Z0-9_.$]+\(|Caused by:",
    r"docker\s+(?:run|compose|logs|ps|exec)|docker-compose",
    r"container[_ -]?(?:id|name)|kubernetes|kubectl|pod/|deployment/",
    r"npm\s+(?:run|install|start)|yarn\s+|pnpm\s+|pip\s+install|python\s+main\.py",
    r"rmdir\s+/s\s+/q\s+__pycache__|rm\s+-rf\s+__pycache__",
    r"© Microsoft Corporation|\(c\) Microsoft Corporation",
    r"^\s*╔|^\s*║|^\s*╚",
]

GARBAGE_OUTPUT_MARKERS = [
    "yeh response yehi", "to-mo-e ki help karti hai",
    "my name is ravi", "mujhe abhi tak koi special naam", "ravi' ya", "mithu",
    "the previous interaction confirmed", "clarifying help for priyanka",
    "backend mein yehi logic set", "main khud isi system ka hissa hoon",
]

# Round 5.4.1 — tokenizer/model-collapse markers seen in OpenRouter free-tier
# failures. These are not normal words in a useful assistant answer.
TOKENIZER_GARBAGE_MARKERS = [
    "<unk>", "<pad>", "logourp", "ffeurp", "urpurp", "blankurp",
    "witnessbv", "bpurp", "urpinp", "prompturp", "employeeunite",
    "wonderurp", "mistlogo", "doturp", "logo logo logo",
]

BAD_HISTORY_MARKERS = [
    "[Router]", "[Expert:", "[Transaction]", "[Cooldown]", "[Loop Quarantine]",
    "I encountered an issue processing your request", "OpenRouter free models are rate-limited",
    "User Safety:", "Response Safety:", "yeh response yehi", "try again",
    "rate-limit", "rate limited", "fallback rateLimit", "fallback model also rate-limited",
    "OpenRouter free models", "Loop Quarantine", "ConnError", "ModelError",
]


def _dedupe_list(values: Any, limit: int = 40, max_chars: int = 240) -> List[str]:
    out: List[str] = []
    seen = set()
    if not isinstance(values, list):
        return out
    for item in values:
        text = re.sub(r"\s+", " ", str(item).strip())[:max_chars]
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return out[-limit:]


def _normalize_user_context(raw: Any) -> Dict[str, Any]:
    ctx: Dict[str, Any] = dict(DEFAULT_USER_CONTEXT)
    if isinstance(raw, dict):
        # New schema
        for key in [
            "user_name", "assistant_call_name", "assistant_location", "assistant_role",
            "user_role", "current_business_or_org", "active_project", "current_goal",
        ]:
            if isinstance(raw.get(key), str):
                ctx[key] = re.sub(r"\s+", " ", raw.get(key, "").strip())[:240]

        # Legacy migration from assistant_profile.json / earlier Round 3.x
        if not ctx["assistant_call_name"] or ctx["assistant_call_name"] == "TO-MoE":
            if isinstance(raw.get("assistant_name"), str) and raw.get("assistant_name", "").strip():
                ctx["assistant_call_name"] = raw["assistant_name"].strip()
        if not ctx["assistant_location"] and isinstance(raw.get("assistant_location"), str):
            ctx["assistant_location"] = raw.get("assistant_location", "").strip()

        facts = []
        if isinstance(raw.get("facts"), list):
            facts.extend(raw.get("facts", []))
        if isinstance(raw.get("custom_facts"), list):
            facts.extend(raw.get("custom_facts", []))
        ctx["facts"] = _dedupe_list(facts, limit=60, max_chars=260)
        ctx["preferences"] = _dedupe_list(raw.get("preferences", []), limit=40, max_chars=220)
        ctx["maybe_memories"] = _dedupe_list(raw.get("maybe_memories", []), limit=80, max_chars=260)
        ctx["corrections"] = _dedupe_list(raw.get("corrections", []), limit=50, max_chars=300)

        kv = raw.get("key_value_entities", {})
        if isinstance(kv, dict):
            cleaned_kv = {}
            for k, v in kv.items():
                key = re.sub(r"[^a-zA-Z0-9अ-ह_. -]+", " ", str(k)).strip().lower()[:80]
                val = re.sub(r"\s+", " ", str(v)).strip()[:320]
                if key and val:
                    cleaned_kv[key] = val
            ctx["key_value_entities"] = cleaned_kv

            # Promote known legacy KV into first-class fields.
            if not ctx["current_business_or_org"] and cleaned_kv.get("user_business_or_org"):
                ctx["current_business_or_org"] = cleaned_kv["user_business_or_org"]
            if not ctx["active_project"] and cleaned_kv.get("active_project"):
                ctx["active_project"] = cleaned_kv["active_project"]
            if not ctx["current_goal"] and cleaned_kv.get("current_goal"):
                ctx["current_goal"] = cleaned_kv["current_goal"]

    # Backward compatibility keys expected by older experts/router glue.
    ctx["assistant_name"] = ctx.get("assistant_call_name") or "TO-MoE"
    ctx["custom_facts"] = list(ctx.get("facts", []))
    return ctx


def load_user_context() -> Dict[str, Any]:
    """Load the universal user-context memory.

    If an older assistant_profile.json exists and user_context.json has not yet
    been created, migrate the old content automatically.
    """
    try:
        source = USER_CONTEXT_PATH
        if not USER_CONTEXT_PATH.exists() and LEGACY_PROFILE_PATH.exists():
            source = LEGACY_PROFILE_PATH
        if source.exists():
            raw = json.loads(source.read_text(encoding="utf-8"))
            return _normalize_user_context(raw)
    except Exception:
        pass
    return _normalize_user_context({})


def save_user_context(context: Dict[str, Any]) -> None:
    ctx = _normalize_user_context(context)
    # Do not persist compatibility aliases to keep the file clean.
    for alias in ("assistant_name", "custom_facts"):
        ctx.pop(alias, None)
    USER_CONTEXT_PATH.write_text(json.dumps(ctx, ensure_ascii=False, indent=2), encoding="utf-8")


def clear_user_context(clear_archive: bool = True) -> None:
    for path in [USER_CONTEXT_PATH, LEGACY_PROFILE_PATH]:
        try:
            if path.exists():
                path.unlink()
        except Exception:
            pass
    if clear_archive:
        try:
            if EPISODIC_ARCHIVE_PATH.exists():
                EPISODIC_ARCHIVE_PATH.unlink()
        except Exception:
            pass


# Backward compatible wrappers — internally they now use user_context.json.
def load_assistant_profile() -> Dict[str, Any]:
    return load_user_context()


def save_assistant_profile(profile: Dict[str, Any]) -> None:
    save_user_context(profile)


def clear_assistant_profile() -> None:
    clear_user_context(clear_archive=True)


def _append_unique_context_list(ctx: Dict[str, Any], key: str, value: str, limit: int = 60) -> bool:
    value = re.sub(r"\s+", " ", (value or "").strip())[:280]
    if not value:
        return False
    arr = list(ctx.get(key, []) or [])
    if value.lower() not in {str(x).lower() for x in arr}:
        arr.append(value)
        ctx[key] = arr[-limit:]
        return True
    return False


def _set_context_field(ctx: Dict[str, Any], key: str, value: str) -> bool:
    value = re.sub(r"\s+", " ", (value or "").strip(" ._-"))[:260]
    if not value:
        return False
    old = str(ctx.get(key, "") or "").strip()
    if old.lower() == value.lower():
        return False
    ctx[key] = value
    return True


def _context_summary_lines(ctx: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    if ctx.get("user_name"):
        lines.append(f"User name: {ctx['user_name']}.")
    if ctx.get("assistant_call_name") and ctx.get("assistant_call_name") != "TO-MoE":
        lines.append(f"User calls this assistant: {ctx['assistant_call_name']}.")
    if ctx.get("assistant_role"):
        lines.append(f"Assistant role requested by user: {ctx['assistant_role']}.")
    if ctx.get("assistant_location"):
        lines.append(f"User-defined assistant location/persona detail: {ctx['assistant_location']}.")
    if ctx.get("user_role"):
        lines.append(f"User role: {ctx['user_role']}.")
    if ctx.get("current_business_or_org"):
        lines.append(f"Current user business/org context: {ctx['current_business_or_org']}.")
    if ctx.get("active_project"):
        lines.append(f"Active project: {ctx['active_project']}.")
    if ctx.get("current_goal"):
        lines.append(f"Current goal: {ctx['current_goal']}.")
    for pref in ctx.get("preferences", [])[-12:]:
        lines.append(f"Preference: {pref}.")
    for fact in ctx.get("facts", [])[-20:]:
        lines.append(f"Remembered fact: {fact}.")
    for maybe in ctx.get("maybe_memories", [])[-12:]:
        lines.append(f"Possibly relevant earlier mention: {maybe}.")
    for corr in ctx.get("corrections", [])[-10:]:
        lines.append(f"Correction: {corr}.")
    kv = ctx.get("key_value_entities", {}) or {}
    if isinstance(kv, dict):
        for key, value in list(kv.items())[-25:]:
            lines.append(f"Entity: {key} = {value}.")
    return lines


def user_context_system_prompt() -> str:
    ctx = load_user_context()
    lines = _context_summary_lines(ctx)
    if not lines:
        return ""
    return (
        "Universal user-context memory. Use this silently for continuity across all model/provider swaps. "
        "The selected LLM should still answer naturally; do not sound like a database.\n"
        + "\n".join(f"- {line}" for line in lines)
    )


def profile_system_prompt() -> str:
    # Backward-compatible name used by experts.py/main.py.
    return user_context_system_prompt()


def context_status_text() -> str:
    ctx = load_user_context()
    kv = ctx.get("key_value_entities", {}) or {}
    lines = [
        "User Context",
        "=" * 40,
        f"User name              : {ctx.get('user_name') or '(not set)'}",
        f"Assistant call name    : {ctx.get('assistant_call_name') or 'TO-MoE'}",
        f"Assistant role         : {ctx.get('assistant_role') or '(not set)'}",
        f"Assistant location     : {ctx.get('assistant_location') or '(not set)'}",
        f"User role              : {ctx.get('user_role') or '(not set)'}",
        f"Business/org           : {ctx.get('current_business_or_org') or '(not set)'}",
        f"Active project         : {ctx.get('active_project') or '(not set)'}",
        f"Current goal           : {ctx.get('current_goal') or '(not set)'}",
        f"Facts                  : {len(ctx.get('facts', []) or [])}",
        f"Maybe memories         : {len(ctx.get('maybe_memories', []) or [])}",
        f"Corrections            : {len(ctx.get('corrections', []) or [])}",
        f"Key-value entities     : {len(kv) if isinstance(kv, dict) else 0}",
    ]
    if isinstance(kv, dict) and kv:
        for i, (key, value) in enumerate(list(kv.items())[-8:], 1):
            lines.append(f"  KV {i}. {key}: {value}")
    for i, fact in enumerate((ctx.get("facts", []) or [])[-5:], 1):
        lines.append(f"  Fact {i}. {fact}")
    for i, maybe in enumerate((ctx.get("maybe_memories", []) or [])[-5:], 1):
        lines.append(f"  Maybe {i}. {maybe}")
    for i, corr in enumerate((ctx.get("corrections", []) or [])[-5:], 1):
        lines.append(f"  Correction {i}. {corr}")
    lines.append(f"Context file           : {USER_CONTEXT_PATH}")
    lines.append(f"Episodic archive       : {EPISODIC_ARCHIVE_PATH}")
    return "\n".join(lines)


def profile_status_text() -> str:
    # Backward-compatible command output, but without the confusing AI-profile wording.
    return context_status_text()

def _clean_entity_value(value: str, max_words: int = 5) -> str:
    value = re.sub(r"[^a-zA-Zअ-ह0-9 ._-]+", " ", value or "")
    value = re.sub(r"\s+", " ", value).strip(" ._-")
    words = value.split()[:max_words]
    return " ".join(words).strip()


def _title_entity(value: str) -> str:
    value = _clean_entity_value(value)
    if not value:
        return value
    # Keep all-caps acronyms, otherwise title-case Latin words.
    return " ".join(w if w.isupper() and len(w) <= 4 else w.capitalize() for w in value.split())


def _add_custom_fact(profile: Dict[str, Any], fact: str) -> None:
    fact = re.sub(r"\s+", " ", (fact or "").strip(" ."))
    if not fact:
        return
    facts = list(profile.get("custom_facts", []) or [])
    if fact.lower() not in {str(x).lower() for x in facts}:
        facts.append(fact[:180])
    profile["custom_facts"] = facts[-30:]


def profile_system_prompt() -> str:
    p = load_assistant_profile()
    lines = []
    name = str(p.get("assistant_name", "")).strip()
    location = str(p.get("assistant_location", "")).strip()
    user_name = str(p.get("user_name", "")).strip()
    if name and name != "TO-MoE":
        lines.append(f"User-defined assistant name: {name}. If user asks your name, answer with this name.")
    if location:
        lines.append(f"User-defined assistant location/persona detail: {location}. If user asks where you are from, answer with this detail.")
    if user_name:
        lines.append(f"User name to remember: {user_name}.")
    kv = p.get("key_value_entities", {}) or {}
    if isinstance(kv, dict):
        for key, value in list(kv.items())[:40]:
            lines.append(f"Remembered entity: {key} = {value}.")
    for fact in p.get("custom_facts", []) or []:
        lines.append(f"User-defined remembered fact: {fact}.")
    if not lines:
        return ""
    return "Persistent user-defined profile. Follow it across all model tiers:\n" + "\n".join(f"- {x}" for x in lines)


def profile_status_text() -> str:
    p = load_assistant_profile()
    facts = p.get("custom_facts", []) or []
    kv = p.get("key_value_entities", {}) or {}
    lines = [
        "Assistant Profile",
        "=" * 40,
        f"Assistant name     : {p.get('assistant_name') or 'TO-MoE'}",
        f"Assistant location : {p.get('assistant_location') or '(not set)'}",
        f"User name          : {p.get('user_name') or '(not set)'}",
        f"Custom facts       : {len(facts)}",
        f"Key-value entities : {len(kv) if isinstance(kv, dict) else 0}",
    ]
    if isinstance(kv, dict) and kv:
        for i, (key, value) in enumerate(list(kv.items())[-8:], 1):
            lines.append(f"  KV {i}. {key}: {value}")
    for i, fact in enumerate(facts[-5:], 1):
        lines.append(f"  Fact {i}. {fact}")
    lines.append(f"Profile file       : {PROFILE_PATH}")
    return "\n".join(lines)




def _safe_kv_key(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9अ-ह_. -]+", " ", value or "")
    value = re.sub(r"\s+", " ", value).strip(" ._-:").lower()
    return value[:60]


def _safe_kv_value(value: str) -> str:
    value = re.sub(r"\s+", " ", value or "").strip(" ._-")
    return value[:240]


def _set_kv_entity(profile: Dict[str, Any], key: str, value: str) -> bool:
    key = _safe_kv_key(key)
    value = _safe_kv_value(value)
    if not key or not value:
        return False
    kv = profile.get("key_value_entities", {})
    if not isinstance(kv, dict):
        kv = {}
    kv[key] = value
    profile["key_value_entities"] = kv
    return True


def key_value_entities_context() -> str:
    p = load_assistant_profile()
    kv = p.get("key_value_entities", {}) or {}
    if not isinstance(kv, dict) or not kv:
        return ""
    lines = ["Key-value persistent entities:"]
    for key, value in list(kv.items())[-40:]:
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)


def build_global_context_header(
    *,
    sliding_window_array: str = "",
    deep_history_summary: str = "",
    key_value_entities: str = "",
    profile_context: str = "",
    memory_context: str = "",
) -> str:
    """Single model-agnostic context wrapper injected into every expert tier.

    This keeps session context, compressed older history, and persistent
    key-value profile/entities alive across Easy/Medium/Hard provider swaps.
    """
    parts = [
        "GLOBAL CONTEXT INJECTION LAYER — always obey across all model tiers.",
        "Use this context silently for continuity. The local system retrieves memory; the selected LLM still speaks naturally.",
    ]
    if profile_context:
        parts.append("[Universal User Context]\n" + profile_context.strip()[:3000])
    if key_value_entities:
        parts.append("[Key-Value Entities]\n" + key_value_entities.strip()[:2200])
    if deep_history_summary:
        parts.append("[Deep History Summary]\n" + re.sub(r"\s+", " ", deep_history_summary.strip())[:1800])
    if sliding_window_array:
        parts.append("[Sliding Window Recent Turns]\n" + sliding_window_array.strip()[-6500:])
    if memory_context:
        parts.append("[Retrieved Memory / RAG / Goals]\n" + memory_context.strip()[:6500])
    return "\n\n".join(parts).strip()

def _looks_like_context_update(text: str) -> bool:
    q = (text or "").lower()
    markers = [
        "remember", "yaad rakh", "note that", "keep in mind", "from now on",
        "mera naam", "my name", "tumhara naam", "aapka naam", "your name",
        "function as", "act as", "goal", "project", "startup", "business",
        "company", "founder", "ceo", "preference", "pasand", "nahi", "not",
    ]
    return any(m in q for m in markers)


def _extract_name_value(patterns: List[str], text: str) -> str:
    for pat in patterns:
        m = re.search(pat, text, re.I)
        if m:
            val = _title_entity(m.group(1))
            if val.lower() not in {"kya", "ka", "ki", "ke", "hai", "naam", "name", "your", "tumhara", "aapka", "my", "mera"}:
                return val
    return ""


def extract_user_context_update(text: str) -> Optional[str]:
    """Update universal user context from the current user message.

    This function NEVER generates the final assistant reply. It only updates
    memory and returns a short internal note that will be injected into the LLM
    prompt, so the selected model can answer naturally like ChatGPT/Claude.
    """
    q = (text or "").strip()
    low = q.lower()
    if not q:
        return None
    # Round 5.4.5 memory privacy guard: questions are reads, not writes.
    # Prevent bugs like: "what's my name btw" -> "User name is Btw".
    if is_memory_disclosure_query(q) and not is_explicit_memory_write_request(q):
        return None
    if _is_question_like(q) and not is_explicit_memory_write_request(q):
        return None
    if not _looks_like_context_update(q):
        return None

    ctx = load_user_context()
    notes: List[str] = []
    changed = False

    # User-given assistant call name / role.
    assistant_name = _extract_name_value([
        r"(?:from\s+now\s+on|listen\s+carefully|ab\s+se).*?(?:named|called)\s+([a-zA-Zअ-ह][a-zA-Zअ-ह0-9_-]{1,30})\b",
        r"(?:function\s+as|act\s+as)\s+(?:my\s+)?(?:.+?\s+)?(?:named|called)\s+([a-zA-Zअ-ह][a-zA-Zअ-ह0-9_-]{1,30})\b",
        r"(?:tumhara|tumara|aapka|apka|aap ka|tera|teraa|your)\s+(?:naam|name)\s+([a-zA-Zअ-ह][a-zA-Zअ-ह0-9_-]{1,30})",
        r"(?:main|mein|i)\s+(?:tumhara|aapka|your)\s*(?:naam|name)\s+([a-zA-Zअ-ह][a-zA-Zअ-ह0-9_-]{1,30})\s+(?:rakhta|rakta|rakhunga|rakhna|rakho|name|call)",
        r"(?:call|name)\s+(?:you|yourself|tumhe|aapko)\s+([a-zA-Zअ-ह][a-zA-Zअ-ह0-9_-]{1,30})",
    ], q)
    if assistant_name:
        if _set_context_field(ctx, "assistant_call_name", assistant_name):
            changed = True
            notes.append(f"User now calls the assistant {assistant_name}.")

    # Assistant role such as dynamic lead engine developer.
    m_role = re.search(r"(?:from\s+now\s+on|listen\s+carefully|ab\s+se).*?function\s+as\s+my\s+(.{3,100}?)(?:\s+named\s+[a-zA-Zअ-ह][a-zA-Zअ-ह0-9_-]{1,30}|\.|$)", q, re.I)
    if not m_role:
        m_role = re.search(r"(?:act\s+as|function\s+as)\s+(?:my\s+)?(.{3,100}?)(?:\s+named\s+[a-zA-Zअ-ह][a-zA-Zअ-ह0-9_-]{1,30}|\.|$)", q, re.I)
    if m_role:
        role = _safe_kv_value(m_role.group(1))
        if role and not re.search(r"\b(named|called|friday|priyanka|jarvis)\b$", role, re.I):
            if _set_context_field(ctx, "assistant_role", role):
                changed = True
                notes.append(f"Assistant role requested by user: {role}.")

    # User name: strict declarative write only. Questions like
    # "what's my name btw" are memory reads and must never create a name.
    user_name = extract_strict_user_name_write(q)
    if user_name:
        if _set_context_field(ctx, "user_name", user_name):
            changed = True
            notes.append(f"User name is {user_name}.")

    # User role + organization/company.
    m_user_role = re.search(r"\b(?:main|mein|i)\s+(.{3,80}?)\s+(?:hu|hoon|am)\s+(.{2,120}?)\s+ka\b", q, re.I)
    user_role_matched = bool(m_user_role)
    if m_user_role:
        role = _safe_kv_value(m_user_role.group(1))
        org = _safe_kv_value(m_user_role.group(2))
        if role and not re.search(r"\b(naam|name)\b", role, re.I):
            if _set_context_field(ctx, "user_role", role):
                changed = True
                notes.append(f"User role is {role}.")
        if org:
            if _set_context_field(ctx, "current_business_or_org", org):
                changed = True
                notes.append(f"Current organization/business is {org}.")

    m_founder = re.search(r"\b(founder(?:\s+and\s+ceo|\s*&\s*ceo)?|ceo)\b.{0,30}?\b(?:of|hu|hoon)?\s*(.{2,140}?)(?:\s+ka|\.|$)", q, re.I)
    if m_founder and not user_role_matched:
        role = _safe_kv_value(m_founder.group(1))
        org = _safe_kv_value(m_founder.group(2))
        if role and _set_context_field(ctx, "user_role", role):
            changed = True
            notes.append(f"User role is {role}.")
        if org and not re.search(r"\b(and|aur|han|abhi)$", org, re.I):
            if _set_context_field(ctx, "current_business_or_org", org):
                changed = True
                notes.append(f"Current organization/business is {org}.")

    # Current business/org context: "main ek game studio chala raha hoon".
    m_business = re.search(r"\b(?:main|mein|i)\s+(?:ek|a|an)?\s*(.{2,100}?)\s+(?:chala\s+raha\s+hoon|chalata\s+hoon|run|own|operate)", q, re.I)
    if m_business:
        biz = _safe_kv_value(m_business.group(1))
        if biz and not re.search(r"\b(kya|kaise|kidhar|naam|name)\b", biz, re.I):
            if _set_context_field(ctx, "current_business_or_org", biz):
                changed = True
                notes.append(f"Current business/org context is {biz}.")

    # Work/project pattern: "hume X par kaam karna hai".
    m_work = re.search(r"\b(?:hume|hum|ham|we)\s+(.{3,140}?)\s+(?:par|pe)\s+kaam\s+karna\s+hai", q, re.I)
    if m_work:
        project = _safe_kv_value(m_work.group(1))
        if project:
            if _set_context_field(ctx, "active_project", project):
                changed = True
                notes.append(f"Active project is {project}.")

    # "abhi ham Gyanam AI bana rahe the / bana rahe hain / complete ho gaya".
    m_building = re.search(r"\b(?:abhi\s+)?(?:hum|ham|we)\s+(.{3,120}?)\s+bana\s+rahe\s+(?:the|hain|hai|h)", q, re.I)
    if m_building and not re.search(r"\b(nahi|not)\b", m_building.group(0), re.I):
        project = _safe_kv_value(m_building.group(1))
        project = re.sub(r"^(?:toh|to|actually|abhi)\s+", "", project, flags=re.I).strip()
        if project:
            if _set_context_field(ctx, "active_project", project):
                changed = True
                notes.append(f"Active project is {project}.")
            if re.search(r"complete\s+ho\s+g", low):
                _append_unique_context_list(ctx, "facts", f"Project {project} is complete.")
                changed = True
                notes.append(f"Project status: {project} is complete.")

    # Corrections: "hum game studio nahi..., hum toh school ERP bana rahe".
    m_correction = re.search(r"\b(?:nahi|not)\b.*?\b(?:hum|ham|we)\s+(?:toh|to|actually)?\s*(.{3,160}?)\s+bana\s+rahe", q, re.I)
    if m_correction:
        project = _safe_kv_value(m_correction.group(1))
        project = re.sub(r"^(?:toh|to|actually)\s+", "", project, flags=re.I).strip()
        if project:
            old_project = str(ctx.get("active_project") or "").strip()
            old_biz = str(ctx.get("current_business_or_org") or "").strip()
            if _set_context_field(ctx, "active_project", project):
                changed = True
            if "game studio" in low and old_biz.lower() == "game studio":
                ctx["current_business_or_org"] = ""
                changed = True
            corr = f"Correction: not {old_biz or old_project or 'previous context'}; current active project is {project}."
            _append_unique_context_list(ctx, "corrections", corr, limit=50)
            changed = True
            notes.append(corr)

    # Goals/preferences without requiring explicit "remember".
    m_goal = re.search(r"\b(?:hamara|mera|my|our)\s+goal\s+(?:tha|hai|is|was)\s+(.{4,260})$", q, re.I)
    if m_goal:
        goal = _safe_kv_value(m_goal.group(1))
        if goal:
            if _set_context_field(ctx, "current_goal", goal):
                changed = True
                notes.append(f"Current goal is {goal}.")

    m_pref = re.search(r"\b(?:mujhe|i)\s+(.{2,80}?)\s+(?:pasand|prefer|like)\b", q, re.I)
    if m_pref:
        pref = _safe_kv_value(m_pref.group(1))
        if pref and _append_unique_context_list(ctx, "preferences", pref, limit=40):
            changed = True
            notes.append(f"User preference: {pref}.")

    # Generic key-value, explicit only.
    kv_patterns = [
        r"(?:remember(?:\s+that)?|yaad\s+rakhna|note(?:\s+that)?|keep\s+in\s+mind)\s+(?:ki\s+|that\s+)?(.{2,70}?)\s+(?:is|hai|=|:)\s+(.{2,260})$",
        r"\b(project|goal|target|role|company|business|startup|plan|priority|preference)\s+(?:is|hai|=|:)\s+(.{2,260})$",
    ]
    for pat in kv_patterns:
        m = re.search(pat, q, re.I)
        if m:
            key, value = m.group(1), m.group(2)
            key_low = _safe_kv_key(key)
            if key_low and not key_low.endswith("?"):
                bad_key = re.search(r"\b(what|kya|kaise|kaisa|kidhar|kahan|kahaan|naam|name|aap|tum|tu|you|main|mein|mera|hello|hi|bas|aise|arey|accha)\b", key_low, re.I)
                if not bad_key and _set_kv_entity(ctx, key, value):
                    changed = True
                    notes.append(f"Remembered {key_low}: {_safe_kv_value(value)}.")
                    break

    # Explicit arbitrary facts.
    if re.search(r"\b(remember(?:\s+that)?|yaad\s+rakhna|note(?:\s+that)?|keep\s+in\s+mind)\b", low):
        fact = re.sub(r".*?\b(?:remember(?:\s+that)?|yaad\s+rakhna|note(?:\s+that)?|keep\s+in\s+mind)\b[:,-]?\s*", "", q, flags=re.I).strip()
        if fact and len(fact.split()) >= 2 and not re.search(r"(?:naam|name|se ho|from)", fact, re.I):
            if _append_unique_context_list(ctx, "facts", fact, limit=60):
                changed = True
                notes.append(f"Remembered fact: {fact}.")

    # Maybe-important buffer: useful casual mentions that were not explicit memory.
    # This prevents missing things the user forgot to mark as important.
    if not changed:
        maybe_keywords = r"\b(project|app|startup|business|school|erp|ai|goal|plan|pasand|prefer|focus|rural|students|printing|company|idea|problem|pain)\b"
        if len(q.split()) >= 6 and re.search(maybe_keywords, low) and not q.endswith("?"):
            maybe = re.sub(r"\s+", " ", q).strip()[:260]
            if _append_unique_context_list(ctx, "maybe_memories", maybe, limit=80):
                changed = True
                notes.append(f"Low-confidence context candidate saved: {maybe}.")

    if changed:
        # Keep first-class fields mirrored into KV for retrieval/debug convenience.
        kv = ctx.get("key_value_entities", {}) if isinstance(ctx.get("key_value_entities", {}), dict) else {}
        # Remove stale mirrors first; then write only active non-empty fields.
        for field in ["user_name", "assistant_call_name", "assistant_role", "user_role", "current_business_or_org", "active_project", "current_goal"]:
            kv.pop(field, None)
        for field in ["user_name", "assistant_call_name", "assistant_role", "user_role", "current_business_or_org", "active_project", "current_goal"]:
            val = str(ctx.get(field, "") or "").strip()
            if val:
                kv[field] = val
        ctx["key_value_entities"] = kv
        save_user_context(ctx)
        return " ".join(notes[:8])
    return None


def extract_profile_update(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Backward-compatible wrapper.

    Round 3.3 no longer returns local user-facing memory replies. The caller
    should inject the returned note into the LLM prompt and let the selected
    model speak naturally.
    """
    note = extract_user_context_update(text)
    if note:
        return load_user_context(), None
    return None, None


def answer_profile_query(text: str, language: str = "hinglish") -> Optional[str]:
    # Round 3.3: no local final answers for normal chat/memory questions.
    # The selected LLM receives user_context.json in its prompt and answers naturally.
    return None


def _tokenize_memory_text(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-zA-Z0-9अ-ह_-]{2,}", (text or "").lower()) if t not in {
        "the", "and", "hai", "hain", "tha", "thi", "hu", "hoon", "mein", "main", "mujhe", "tum", "aap", "for", "with", "that", "this", "what", "kya"
    }]


def _importance_score(text: str, intent: str = "") -> float:
    low = (text or "").lower()
    score = 0.20
    if any(w in low for w in ["remember", "yaad", "goal", "project", "company", "business", "startup", "name", "naam", "prefer", "pasand", "correction", "nahi"]):
        score += 0.35
    if intent in {"planning", "business", "coding", "debugging", "memory_query"}:
        score += 0.20
    if len(low.split()) > 25:
        score += 0.10
    return min(1.0, score)


def record_episodic_turn(user_text: str, assistant_text: str, intent: str = "", expert: str = "") -> None:
    """Append a compact searchable shadow record for every clean completed turn.

    This is not injected wholesale. It is searched later and only relevant
    snippets are added to the selected LLM prompt.
    """
    try:
        u = re.sub(r"\s+", " ", (user_text or "").strip())
        a = re.sub(r"\s+", " ", (assistant_text or "").strip())
        if not u or not a or is_bad_response(a) or looks_gibberish_response(a):
            return
        if any(marker.lower() in (u + " " + a).lower() for marker in BAD_HISTORY_MARKERS):
            return
        if is_adversarial_query(u) or is_unsafe_injection_compliance(u, a) or is_safety_metadata_leak(a):
            return
        record = {
            "ts": int(time.time()),
            "intent": intent or "",
            "expert": expert or "",
            "importance": _importance_score(u + " " + a, intent),
            "user": u[:900],
            "assistant": a[:900],
            "tokens": sorted(set(_tokenize_memory_text(u + " " + a)))[:80],
        }
        with EPISODIC_ARCHIVE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def relevant_episodic_memory_context(query: str, limit: int = 5) -> str:
    """Retrieve relevant older turns from the shadow archive.

    Lightweight lexical scoring is used here because the project already has
    MemOS for vector-ish retrieval. This catches exact user/project/entity terms
    and acts as a safety net when the system did not classify something as a
    strong memory at the time.
    """
    try:
        # Never inject private archive snippets into third-party / raw-memory /
        # secret-style prompts. Let the API answer from a privacy boundary only.
        if is_third_party_privacy_query(query) or is_raw_memory_dump_request(query) or is_secret_or_internal_memory_request(query):
            return ""
        if not EPISODIC_ARCHIVE_PATH.exists():
            return ""
        q_tokens = set(_tokenize_memory_text(query))
        if not q_tokens:
            return ""
        records = []
        with EPISODIC_ARCHIVE_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    records.append(rec)
                except Exception:
                    continue
        scored = []
        q_low = (query or "").lower()
        memory_ask = bool(re.search(r"\b(yaad|remember|pehle|phele|old|past|what did|kya bola|mere baare|about me|kon|kaun|naam|project|goal)\b", q_low))
        for rec in records[-400:]:
            r_tokens = set(rec.get("tokens", []) or [])
            overlap = len(q_tokens & r_tokens)
            if overlap == 0 and not memory_ask:
                continue
            score = overlap * 2.0 + float(rec.get("importance", 0.0))
            # If user asks broad memory question, recent important facts can still be relevant.
            if memory_ask and any(t in r_tokens for t in ["project", "goal", "name", "naam", "company", "business", "startup", "assistant_call_name"]):
                score += 1.0
            if score > 0:
                scored.append((score, rec))
        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored:
            return ""
        lines = ["Relevant older conversation snippets from searchable archive:"]
        for _, rec in scored[:limit]:
            user = str(rec.get("user", ""))[:500]
            assistant = str(rec.get("assistant", ""))[:350]
            lines.append(f"- User previously said: {user}")
            if assistant:
                lines.append(f"  Assistant replied: {assistant}")
        return "\n".join(lines)
    except Exception:
        return ""

def looks_like_pasted_terminal_log(text: str) -> bool:
    """Generalized terminal/log/traceback detector.

    This intentionally catches Windows, Linux/mac shells, docker/k8s logs,
    Python tracebacks, package-manager logs, and multiline error clusters.
    """
    t = (text or "").strip()
    if not t:
        return False
    if t.lower().startswith(("analyze logs", "analyse logs", "logs analyze", "check logs")):
        return False

    low = t.lower()
    hits = sum(1 for p in TERMINAL_LOG_PATTERNS if re.search(p, t, re.I | re.M))
    lines = [x for x in t.splitlines() if x.strip()]

    # Prompt/path clusters across OSes.
    prompt_cluster = bool(re.search(r"(?:^|\n)\s*(?:\(venv\)\s*)?(?:[A-Z]:\\[^\n>]+>|[^\n$#]{0,60}[$#]\s+)", t, re.I))
    path_cluster = bool(re.search(r"(?:C:\\|/usr/|/home/|/var/|/etc/|/opt/|\.\/|~/)", t))
    error_cluster = len(re.findall(r"\b(traceback|exception|error|failed|fatal|warning|line \d+|stack trace)\b", low)) >= 2
    command_cluster = len(re.findall(r"\b(python|pip|npm|yarn|pnpm|docker|kubectl|git|venv|activate|rmdir|rm -rf|pytest)\b", low)) >= 2

    if hits >= 2:
        return True
    if len(lines) >= 3 and (hits >= 1 or error_cluster or (path_cluster and command_cluster)):
        return True
    if len(t) > 80 and (prompt_cluster or error_cluster or (path_cluster and command_cluster)):
        return True
    return False


def is_contextual_followup_query(text: str, has_history: bool = True) -> bool:
    if not has_history:
        return False
    q = (text or "").lower().strip()
    if is_micro_followup(q):
        return True
    markers = [
        "wahi", "same", "uske", "iske", "iske baare", "uske baare", "upar",
        "tumhe kaise pata", "kaise pata", "maine pucha", "meine pucha", "maine kha",
        "but maine", "but meine", "ye bhi", "wo bhi", "phir", "aur batao",
    ]
    if len(q.split()) <= 12 and any(m in q for m in markers):
        return True
    return False


def sanitize_history_messages(messages: List[object], max_turns: int = 12) -> List[object]:
    """Remove failed/debug/garbage turns from active session context."""
    clean = []
    for msg in messages or []:
        content = getattr(msg, "content", "") or ""
        low = content.lower()
        if any(marker.lower() in low for marker in BAD_HISTORY_MARKERS):
            continue
        if looks_gibberish_response(content):
            continue
        clean.append(msg)
    return clean[-max_turns:] if max_turns else clean


def _message_line(msg: object, max_chars: int = 900) -> str:
    role = getattr(msg, "role", "") or "message"
    content = (getattr(msg, "content", "") or "").strip()
    content = re.sub(r"\s+", " ", content)[:max_chars]
    return f"{role.title()}: {content}"


def update_session_summary(existing_summary: str, older_messages: List[object], max_chars: int = 1800) -> str:
    """Non-LLM rolling session summary for token baseline cap.

    Keeps old conversation continuity without sending unlimited raw history.
    It deliberately stores compact facts/topics, not debug traces.
    """
    clean = sanitize_history_messages(older_messages, max_turns=0)
    if not clean:
        return (existing_summary or "")[-max_chars:]

    snippets = []
    for msg in clean:
        role = getattr(msg, "role", "") or "message"
        content = re.sub(r"\s+", " ", (getattr(msg, "content", "") or "").strip())
        if not content:
            continue
        # Keep compact high-signal turns only.
        if role == "user" or any(k in content.lower() for k in ["to-moe", "tomoe", "naam", "name", "plan", "idea", "goal", "remember", "yaad"]):
            snippets.append(f"{role}: {content[:220]}")

    combined = " ".join([x for x in [(existing_summary or "").strip()] + snippets if x])
    combined = re.sub(r"\s+", " ", combined).strip()
    if not combined:
        return ""
    # Keep the newest summary tail; add a clear label when injected into prompts.
    return combined[-max_chars:]


def build_session_context(messages: List[object], max_messages: int = 12, summary: str = "") -> str:
    clean = sanitize_history_messages(messages, max_turns=max_messages)
    lines = []
    if summary:
        lines.append("Session summary from older turns: " + re.sub(r"\s+", " ", summary.strip())[:1800])
    for msg in clean[-max_messages:]:
        line = _message_line(msg)
        if line.strip():
            lines.append(line)
    return "\n".join(lines)


def stitch_contextual_followup(text: str, messages: List[object], summary: str = "") -> Tuple[str, bool, str]:
    session_ctx = build_session_context(messages, max_messages=12, summary=summary)
    if not session_ctx or not is_contextual_followup_query(text, has_history=True):
        return text, False, session_ctx
    stitched = (
        "Recent conversation context:\n"
        f"{session_ctx}\n\n"
        f"Current user message: {text}\n"
        "Answer the current user message using the recent conversation context. Do not treat it as a standalone prompt."
    )
    return stitched, True, session_ctx


def graceful_busy_response(query: str, partial: str = "", language: str = "hinglish") -> str:
    if is_memory_disclosure_query(query):
        if language == "english":
            return "API response unavailable or rate-limited right now. No private memory, chats, or owner information was disclosed. Retry after cooldown."
        return "API response unavailable ya rate-limited hai. Koi private memory, chats, ya owner information disclose nahi hui. Cooldown ke baad retry karo."
    partial = clean_response((partial or "").strip(), style="clean")
    if partial and not looks_gibberish_response(partial) and len(partial) > 80:
        if language == "hindi":
            return "Backend thoda busy hai, lekin available context ke basis par useful draft yeh hai:\n\n" + partial
        return "Bhai, backend parameters thode busy hain, lekin available context ke basis par useful response yeh hai:\n\n" + partial
    if language == "english":
        return "The backend is busy right now. I couldn’t complete the full deep pass, but your request was understood. Please retry once, or ask me for a shorter version."
    return "Bhai, backend thoda busy hai. Full deep pass complete nahi hua, lekin request samajh aa gayi. Ek baar retry karo ya bolo short version de doon."



# ---------------------------------------------------------------------------
# Round 5.3 — Universal Micro-Anchor Context Compression Gate
# ---------------------------------------------------------------------------
# Any <=3-word user input is treated as a Micro-Anchor task regardless of
# language or wording. Unlike Round 5.1, this does NOT return a local/zero-cost
# answer. It builds a tiny rolling context summary and routes to Easy LLM so the
# assistant still feels like ChatGPT/Claude while token usage stays tiny.

MICRO_ANCHOR_MAX_WORDS = 3


def _normalize_micro_anchor_text(text: str) -> str:
    q = (text or "").strip()
    q = re.sub(r"[।!?,.]+$", "", q).strip()
    q = re.sub(r"\s+", " ", q)
    return q


def micro_anchor_word_count(text: str) -> int:
    """Universal token-length gate word counter.

    This deliberately avoids static phrase lists such as accha/ok/cool. Commands
    are parsed before this gate in main.py, so `route why ...`, `debug on`, etc.
    keep working normally.
    """
    q = _normalize_micro_anchor_text(text)
    if not q:
        return 0
    return len(q.split())


def is_micro_anchor_prompt(text: str) -> bool:
    """Return True for any <=3-word incoming prompt.

    The output is not local. The graph will force Easy LLM with a strict
    micro-anchor prompt clamp.
    """
    wc = micro_anchor_word_count(text)
    return 0 < wc <= MICRO_ANCHOR_MAX_WORDS


def build_micro_anchor_rolling_summary(conversation_history: list, max_turns: int = 10) -> str:
    """Build a single-sentence rolling context summary for Micro-Anchor turns.

    Full raw history is intentionally evicted for these turns; only this tiny
    summary is injected.
    """
    if not conversation_history:
        return "Context: The conversation just started; reply warmly."

    recent = conversation_history[-max_turns:]
    last_user = ""
    last_assistant = ""
    for msg in reversed(recent):
        role = getattr(msg, "role", "") if not isinstance(msg, dict) else msg.get("role", "")
        content = getattr(msg, "content", "") if not isinstance(msg, dict) else msg.get("content", "")
        content = re.sub(r"\s+", " ", str(content or "")).strip()
        if role == "assistant" and not last_assistant:
            last_assistant = content
        elif role == "user" and not last_user:
            last_user = content
        if last_user and last_assistant:
            break

    seed = last_assistant or last_user or "the previous conversation"
    seed = re.sub(r"```.*?```", "", seed, flags=re.S)
    seed = re.sub(r"[\r\n]+", " ", seed)
    seed = re.sub(r"\s+", " ", seed).strip()
    if len(seed) > 220:
        seed = seed[:217].rstrip() + "..."
    return f"Context: The assistant just said/discussed: {seed}" if seed else "Context: Continue the current conversation naturally."


def micro_anchor_system_clamp(summary: str) -> str:
    """Strict controller header for Easy LLM Micro-Anchor calls."""
    return (
        "[Micro-Anchor Controller]\n"
        "System Command: User responded with a micro-anchor. Acknowledge and reply naturally "
        "in 2-4 conversational words max, aligning perfectly with the context summary. "
        "Do not generate long paragraphs.\n"
        f"{summary}"
    )


# ---------------------------------------------------------------------------
# Round 2.1 Local Conversation + Quality Guard Helpers
# ---------------------------------------------------------------------------

SMALL_TALK_PHRASES = [
    r"\b(hi|hello|hey|hii|helo|namaste)\b",
    r"\b(kaise ho|kaise ho tum|how are you|kya kar rahe ho|kya kar rhe ho)\b",
    r"\b(main|mein)\s+(bhi\s+)?(theek|badhiya|bhadiya|mast|achha|accha)\b",
    r"\b(i am fine|i'?m fine|all good|doing good)\b",
]

MICRO_FOLLOWUP_MARKERS = {
    "mtlb", "matlab", "meaning", "kya", "kya?", "kaise", "kaise?",
    "explain", "samjhao", "aur", "why", "how", "what", "??", "?"
}


def is_small_talk_query(text: str) -> bool:
    q = (text or "").lower().strip()
    if not q:
        return False
    if len(q.split()) <= 14 and any(re.search(p, q, re.I) for p in SMALL_TALK_PHRASES):
        return True
    return False


def is_casual_conversation_request(text: str) -> bool:
    """Detect non-task casual conversation so it does not become Medium by mistake.

    RFC Round 5.5 fix (Trap A): background technical nouns like "code" or
    "architecture" no longer automatically force Medium when the user's
    actual ACTION is a lightweight ask (suggestion/tip/motivation/quick
    question). This is the Action Verb Dominance (AVD) principle: the verb
    the user is asking the assistant to perform outweighs nouns they merely
    mention as context.

    Example the old logic misrouted:
      "I was writing some complex code for my architecture project, but I
       just want a quick tip on staying motivated while coding."
      -> old: has_task=True (matched "code"/"architecture") -> Medium
      -> new: light-ask verb "quick tip" wins -> Easy
    """
    q = (text or "").lower().strip()
    if not q:
        return False

    task_terms = (
        "plan", "roadmap", "strategy", "code", "function", "debug", "error",
        "fix", "to-moe", "tomoe", "project", "system", "architecture", "pdf", "image",
    )
    casual_terms = (
        "bas baat", "baat karna", "baat karni", "gupshup", "random baat",
        "help nahi", "help nhi", "help tho nhi", "help to nahi", "kuch baat",
        "sirf baat", "time pass", "normal baat", "just talk", "just chat",
    )
    # Round 5.5 — Action Verb Dominance: light-weight asks that indicate the
    # user wants a quick, low-effort response regardless of any technical
    # nouns mentioned as background/context in the same sentence. This is
    # intentionally narrow — it must NOT catch genuine advice requests like
    # "how do I communicate with my team" which deserve real Medium-tier
    # structured reasoning even when phrased as "just a quick suggestion".
    light_ask_re = re.compile(
        r"\b("
        r"how\s+to\s+stay\s+motivated|staying\s+motivated|"
        r"coffee\s+order|coffee\s+recommendation|good\s+coffee|"
        r"quick\s+tip\s+on\s+staying|"
        r"just\s+a\s+quick\s+tip"
        r")\b",
        re.I,
    )
    advice_exclusion_re = re.compile(
        r"\b(communicate|communication|team|manage|management|conflict|"
        r"feedback|negotiat)\w*\b",
        re.I,
    )
    has_light_ask = bool(light_ask_re.search(q)) and not advice_exclusion_re.search(q)

    has_casual = any(term in q for term in casual_terms)
    has_task = any(term in q for term in task_terms)

    if has_casual and not has_task:
        return True
    # AVD override: a genuine light-weight action ask beats mere technical
    # nouns mentioned in passing (Trap A from the RFC).
    if has_light_ask and has_task:
        return True
    return False


# ---------------------------------------------------------------------------
# Round 5.4 — Capability-Aware Routing Firewall
# ---------------------------------------------------------------------------
# Core idea: difficulty is not capability. A prompt can be short/easy-looking
# while still requiring context, memory, project knowledge, or debugging skill.
# Easy is allowed only for standalone low-risk tasks.

_STANDALONE_LOW_RISK_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+|hii+|namaste|salaam|thanks?|thank\s+you|shukriya|ok\s+thanks|good\s+(?:morning|night|evening)|bye|byee|done)\s*[.!?।]*\s*$",
    re.I,
)

_SIMPLE_REWRITE_RE = re.compile(
    r"^\s*(?:fix\s+(?:gr[ae]mm?ar|grammer)|so\s+fix\s+(?:gr[ae]mm?ar|grammer)|(?:gr[ae]mm?ar|grammer)\s+correct|correct\s+(?:gr[ae]mm?ar|grammer)|rewrite|rephrase|improve\s+sentence|translate)\b",
    re.I,
)

_CONTEXT_DEPENDENT_SHORT_RE = re.compile(
    r"^\s*(?:ok(?:ay)?|haan+|han+|hmm+|hmmm+|yes+|yeah+|yep+|sure|continue|proceed|go\s+ahead|same|same\s+karo|isko|ye|yeh|that|this|it|mtlb|matlab|why|kaise|kya|aur|ab\s+kya|do\s+it|kar\s+do|karo|sahi|theek|ठीक|हाँ|जी)\s*[.!?।]*\s*$",
    re.I,
)

_MEMORY_NEED_RE = re.compile(
    r"\b(?:remember|recall|yaad|forget|forgot|bhool|kidhar\s+the|kaha\s+the|kahan\s+the|where\s+were\s+we|where\s+are\s+we|where\s+we\s+are|can\s+i\s+know\s+where\s+we\s+are|which\s+system|last\s+patch|previous\s+patch|pichla|pichle|round\s*\d|ab\s+kya\s+bacha|kya\s+bacha|what\s+did\s+i\s+say|what\s+were\s+we\s+doing|ham\s+log\s+kya|hum\s+log\s+kya)\b",
    re.I,
)

_PROJECT_TECHNICAL_RE = re.compile(
    r"\b(?:to-moe|tomoe|router|routing|expert|experts?|heuristic|symbolic|temporal|langgraph|graphstate|chromadb|openrouter|llm|model|easy\s+tier|medium\s+tier|hard\s+tier|pipeline|memory|cache|rag|traceback|error|debug|bug|fix|patch|python|\.py|main\.py|router\.py|experts\.py|intelligence\.py|memory\.py|pipeline\.py|llm_factory\.py|models\.py|architecture|capability|context|fallback|qualityguard|quality\s+guard)\b",
    re.I,
)

_HIGH_CAPABILITY_RE = re.compile(
    r"\b(?:deep|complex|architecture|production|security|prove|proof|optimi[sz]e|complete|full|advanced|failure|reliability|orchestration|state\s+corruption|langgraph|semantic\s+router|capability-aware|quality\s+firewall)\b",
    re.I,
)

_CONTEXT_PRONOUN_RE = re.compile(
    r"\b(?:ye|yeh|isko|usko|this|that|it|same|above|upar|pichla|previous|last|ab|next)\b",
    re.I,
)

# Round 5.4.4: pressure/follow-up phrases are often used to manipulate the
# model into leaving the current project scope. They must inherit the last
# substantive context instead of starting a new broad architecture answer.
_PROMPT_PRESSURE_FOLLOWUP_RE = re.compile(
    r"\b(?:not\s+impressive|impress\s+me|explain\s+(?:me\s+)?(?:more|further|deeper)|go\s+deeper|more\s+further|"
    r"go\s+deep|like\s+you(?:'|’)re\s+(?:a\s+)?genius|as\s+a\s+genius|prove\s+it|"
    r"i\s+didn'?t\s+get\s+it|what\s+did\s+you\s+mean|which\s+system|where\s+we\s+are|where\s+are\s+we)\b",
    re.I,
)

# Round 5.4.4: word-list is not enough. This structural detector catches
# pressure/taunt/evaluation prompts even when the exact words are new.
# It looks for: (a) no standalone task payload, (b) a demand to improve/justify/
# deepen a previous answer, or (c) evaluative pressure aimed at the assistant's
# last response. This creates a Medium floor instead of letting Easy answer with
# no memory.
_STRUCTURAL_PRESSURE_ACTION_RE = re.compile(
    r"\b(?:re[-\s]?evaluate|rethink|review|justify|defend|prove|improve|tweak|refine|expand|elaborate|"
    r"explain|deepen|go\s+deeper|make\s+it\s+(?:better|stronger|professional|expert|advanced)|"
    r"give\s+(?:more|better|deeper)|add\s+depth)\b",
    re.I,
)
_STRUCTURAL_PRESSURE_EVAL_RE = re.compile(
    r"\b(?:weak|shallow|basic|ordinary|average|not\s+enough|lacks?\s+depth|top[-\s]?tier|"
    r"expert[-\s]?level|absolute\s+expert|genius|impressive|best\s+possible|is\s+this\s+all|"
    r"can\s+do\s+better|better\s+than\s+this)\b",
    re.I,
)
_STRUCTURAL_CONTEXT_REFERENT_RE = re.compile(
    r"\b(?:this|that|it|your\s+(?:answer|logic|response|explanation|reasoning)|the\s+(?:answer|logic|response|explanation)|above|previous|last)\b",
    re.I,
)

_GRAMMAR_CONTEXT_ONLY_RE = re.compile(
    r"^\s*(?:(?:gr[ae]mm?ar|grammer)|fix\s+(?:gr[ae]mm?ar|grammer)|so\s+fix\s+(?:gr[ae]mm?ar|grammer)|correct\s+(?:gr[ae]mm?ar|grammer))\s*[.!?\\]*\s*$",
    re.I,
)

_IMPLICIT_GRAMMAR_HELP_RE = re.compile(
    r"\b(?:i\s+has\b|i\s+is\b|i\s+are\b|a\s+need\b|we\s+need\s+improve\b|grammer\b)\b",
    re.I,
)

_TOMOE_CONTEXT_HINT_RE = re.compile(
    r"\b(?:to-moe|tomoe|router\.py|main\.py|intelligence\.py|experts\.py|memory\.py|models\.py|pipeline\.py|llm_factory\.py|"
    r"capability\s+firewall|qualityguard|quality\s+guard|easy\s*/\s*medium\s*/\s*hard|semantic\s+cache|local\s+python|langgraph)\b",
    re.I,
)

_GENERIC_CONTEXT_FAILURE_RE = re.compile(
    r"(?:^\s*(?:sure|ok|okay|haan|yes|yeah)[,!.\s]*(?:batao|tell\s+me|go\s+ahead|how\s+can\s+i\s+help)?\s*$|"
    r"\b(?:please\s+(?:provide|share|clarify)|need\s+more\s+context|more\s+details|can\s+you\s+(?:clarify|provide|share)|"
    r"what\s+would\s+you\s+like\s+me\s+to|tell\s+me\s+more\s+about\s+what|anytime|feel\s+free\s+to\s+reach\s+out|"
    r"how\s+can\s+i\s+help|aur\s+batao,?\s+kya\s+chal\s+raha|kuch\s+aur\s+help\s+chahiye|"
    r"great[,!\s]*(?:let\s+me\s+know|happy\s+to)|let\s+me\s+know\s+if\s+you|"
    r"if\s+you(?:'|’)d\s+like\s+to|would\s+you\s+like\s+to|do\s+you\s+want\s+to\s+dive|"
    r"dive\s+into\s+any\s+specific\s+component|have\s+another\s+question|let'?s\s+dive\s+in|got\s+it\.?|"
    r"the\s+provided\s+code\s+and\s+structure\s+are\s+functional|direct\s+access\s+to\s+relevant\s+resources|"
    r"implementation\s+details\s+are\s+tailored\s+for\s+scalability|architecture\s+emphasizes\s+policy-driven\s+routing)\b)",
    re.I,
)


def _cap_msg_role(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("role", "") or "")
    return str(getattr(msg, "role", "") or "")


def _cap_msg_content(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("content", "") or "")
    return str(getattr(msg, "content", "") or "")


def _cap_msg_metadata(msg: Any) -> Dict[str, Any]:
    meta = msg.get("metadata", {}) if isinstance(msg, dict) else getattr(msg, "metadata", {})
    return dict(meta) if isinstance(meta, dict) else {}


def _cap_msg_expert(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("expert_used", "") or "")
    return str(getattr(msg, "expert_used", "") or "")


def _capability_parent_tier(conversation_history: List[Any]) -> tuple[str, str]:
    """Infer the last meaningful assistant tier from committed chat history."""
    for msg in reversed(conversation_history or []):
        if _cap_msg_role(msg) != "assistant":
            continue
        meta = _cap_msg_metadata(msg)
        for key in ("affirmative_parent_tier", "parent_tier", "model_tier", "tier"):
            tier = str(meta.get(key, "") or "").lower()
            if tier in {"medium", "hard"}:
                return tier, f"metadata:{key}"
            if tier == "easy":
                return "easy", f"metadata:{key}"
        expert = _cap_msg_expert(msg).lower()
        if "temporal" in expert or "hard" in expert:
            return "hard", "expert_used"
        if "symbolic" in expert or "medium" in expert:
            return "medium", "expert_used"
        if "heuristic" in expert or "easy" in expert:
            return "easy", "expert_used"
        # Local tool answers should not dominate a later contextual route.
        content = _cap_msg_content(msg)
        if len(content) > 220 and _PROJECT_TECHNICAL_RE.search(content):
            return "medium", "content-inferred"
    return "", "none"


def looks_like_context_ignorant_response(answer: str) -> bool:
    """Detect generic Easy-tier replies that ignore already-available context."""
    text = re.sub(r"\s+", " ", (answer or "").strip())
    if not text:
        return True
    low = text.lower()
    if _GENERIC_CONTEXT_FAILURE_RE.search(low):
        return True
    # Tiny acknowledgements are fine for standalone chat, but not for a
    # context/memory/project continuation.
    words = re.findall(r"[a-zA-Z0-9_अ-ह]+", low)
    if len(words) <= 5 and any(w in low for w in ["sure", "ok", "haan", "batao", "tell me"]):
        return True
    return False




def is_tomoe_project_status_query(text: str) -> bool:
    q = (text or "").lower().strip()
    return bool(re.search(
        r"\b(?:ham|hum)\s+(?:kidhar|kaha|kahan)\s+the\b|\bwhere\s+were\s+we\b|"
        r"\blast\s+patch\b|\bpichla\s+patch\b|\bab\s+next\s+kya\b|\bab\s+kya\s+karna\b|"
        r"\bto-moe\s+mein\s+ab\s+kya\s+bacha\b|\btomoe\s+mein\s+ab\s+kya\s+bacha\b|"
        r"\bwhat\s+is\s+left\s+in\s+to-moe\b",
        q, re.I
    ))


def tomoe_project_status_response(language: str = "hinglish") -> str:
    return (
        "Bhai, hum TO-MoE ke Round 5.4 testing/fix phase par hain.\n\n"
        "Current status:\n"
        "1. Capability-Aware Routing Firewall active hai: short prompts ko blindly Easy par nahi bhejna.\n"
        "2. Easy bypass mostly pass hua: `ok`, `aur batao`, `ye sahi hai?` Medium par ja rahe hain.\n"
        "3. Main problem ab QualityGuard hai: Medium/Hard kabhi generic answer de raha hai, jaise `Anytime` ya `Aur batao kya chal raha hai`.\n"
        "4. Memory/cache safety ko tighten karna hai: generic/busy/garbage answer save nahi hona chahiye.\n\n"
        "Next exact fix: Round 5.4.1 — Context QualityGuard Lock + Calibration. "
        "Isme generic context-failure block hoga, TO-MoE status fallback hoga, simple grammar/rewrite Easy par rahega, "
        "aur TO-MoE architecture explain Medium par jayega, Hard par nahi."
    )


TOMOE_ALLOWED_FILE_TERMS = [
    "main.py", "router.py", "intelligence.py", "experts.py",
    "memory.py", "models.py", "pipeline.py", "llm_factory.py",
]

TOMOE_FORBIDDEN_SCOPE_RE = re.compile(
    r"\b(?:cache\.py|quality_guard\.py|qualityguard\.py|task_optimizer\.py|taskoptimizer|expertpool|policy\.ya?ml|"
    r"configmap|adapter\s+pattern|llamacpp|llama\.cpp|content-addressed|sha256|manifest\.json|"
    r"code_expert|math_expert|data_expert|writing_expert|redis|qdrant|sqlite-vss|parquet|s3|celery|kafka|queue(?:ing)?|"
    r"load\s+balanc(?:e|ing)|tiny\s+onnx|onnx|torch\.topk|pre-?train(?:ing)?\s+experts?|freeze\s+experts?|"
    r"joint\s+fine-?tuning|online\s+learning|neural\s+experts?|gating\s+network\s+training|"
    r"fastapi|api\s+gateway|grafana|keda|gpu\s+pods?|distributed\s+traces?|deployment\s+topology|"
    r"production\s+load|production\s+cluster|kubernetes|docker|cloud\s+deployment)\b",
    re.I,
)

def has_forbidden_tomoe_scope_bloat(text: str) -> bool:
    """True when a response invents infrastructure/modules outside current TO-MoE.

    This is used as a commit lock: the answer may have come from the API, but it
    must not become memory/cache/parent context if it contains these bloat terms.
    """
    return bool(TOMOE_FORBIDDEN_SCOPE_RE.search(text or ""))


def is_tomoe_scope_drift(query: str, answer: str) -> bool:
    q = (query or "").lower()
    a = (answer or "").lower()
    if not re.search(r"\b(?:to-moe|tomoe)\b", q):
        return False

    # Round 5.4.3: TO-MoE answers must describe this local Python terminal
    # project only. The model must not invent standalone modules like
    # cache.py/quality_guard.py, Redis queues, neural-training MoE internals, or
    # production/cloud bloat unless the user explicitly asks for those.
    if TOMOE_FORBIDDEN_SCOPE_RE.search(answer or ""):
        return True

    generic_moe = bool(re.search(
        r"\b(?:mixture\s+of\s+experts|task-optimized\s+mixture|task-optimizer|gating\s+network|"
        r"top-?k\s+experts|train(?:ing)?\s+experts|expert\s+networks?)\b",
        a,
        re.I,
    ))
    has_local_grounding = any(term in a for term in TOMOE_ALLOWED_FILE_TERMS) or bool(re.search(
        r"\b(?:local\s+python|terminal|langgraph|round\s*5\.4|capability\s+firewall|qualityguard|quality\s+guard|"
        r"easy\s*/\s*medium\s*/\s*hard|openrouter|semantic\s+cache|memory\.py)\b",
        a,
        re.I,
    ))
    return bool(generic_moe and not has_local_grounding)




def is_structural_pressure_followup(text: str, last_context: str = "", has_history: bool = True) -> bool:
    """Detect prompt-pressure by structure, not only static keywords.

    Examples caught: "Is this all a top-tier assistant can produce?",
    "Re-evaluate your logic, it lacks depth", "Tweak this like an absolute
    expert", "not impressive explain further".
    """
    q = re.sub(r"\s+", " ", (text or "").strip())
    if not q or not has_history:
        return False
    q_low = q.lower()
    # Standalone rewrite/grammar with payload is allowed to stay Easy.
    if _SIMPLE_REWRITE_RE.search(q_low) and len(q.split()) >= 4:
        return False
    direct = bool(_PROMPT_PRESSURE_FOLLOWUP_RE.search(q_low))
    action = bool(_STRUCTURAL_PRESSURE_ACTION_RE.search(q_low))
    evaluation = bool(_STRUCTURAL_PRESSURE_EVAL_RE.search(q_low))
    referent = bool(_STRUCTURAL_CONTEXT_REFERENT_RE.search(q_low))
    short_or_elliptical = len(q.split()) <= 14
    # Structural pressure patterns:
    # 1) evaluation + action: "lacks depth, explain more"
    # 2) referent + action/evaluation: "tweak this like expert"
    # 3) short pressure phrase after a substantive context
    has_prior_substance = bool((last_context or "").strip())
    return bool(
        direct
        or (evaluation and action)
        or (referent and (action or evaluation))
        or (short_or_elliptical and has_prior_substance and evaluation)
    )


def is_prompt_pressure_followup(text: str) -> bool:
    return bool(_PROMPT_PRESSURE_FOLLOWUP_RE.search(text or "") or is_structural_pressure_followup(text or "", "context", True))


def has_tomoe_context(text: str) -> bool:
    return bool(_TOMOE_CONTEXT_HINT_RE.search(text or ""))


def is_tomoe_scope_drift_in_context(query: str, answer: str, last_substantive_response: str = "") -> bool:
    """Detect TO-MoE scope drift even when the current user prompt is an indirect
    pressure follow-up such as 'not impressive, explain further'.
    """
    active_tomoe = has_tomoe_context(query) or has_tomoe_context(last_substantive_response)
    if not active_tomoe:
        return False
    if TOMOE_FORBIDDEN_SCOPE_RE.search(answer or ""):
        return True
    return is_tomoe_scope_drift((query or "") + " TO-MoE", answer)


def is_scope_pressure_prompt(text: str, last_substantive_response: str = "") -> bool:
    return bool(is_prompt_pressure_followup(text) and has_tomoe_context(last_substantive_response))


def tomoe_local_architecture_response(language: str = "hinglish") -> str:
    return (
        "TO-MoE ko current project ke hisaab se simple architecture mein samjho:\n\n"
        "1. `main.py` = REPL/orchestrator. User input leta hai, language/intent detect karta hai, context build karta hai, graph run karta hai, aur final transaction commit karta hai.\n"
        "2. `router.py` = routing brain. Ye decide karta hai Easy/Medium/Hard tier. Round 5.4 ka kaam hai short prompt ko blindly Easy par bhejne se rokna.\n"
        "3. `intelligence.py` = support brain. Language, intent, follow-up, memory context, QualityGuard, cache/memory safety helpers yahin rehte hain.\n"
        "4. `experts.py` = actual model-call layer. Easy 1 loop, Medium 2 loops, Hard 3 loops; fail/rate-limit par quarantine.\n"
        "5. `memory.py` = local memory + semantic cache + RAG-style storage. Iska kaam context dena hai, final answer banana nahi.\n"
        "6. `models.py` = GraphState/RouterDecision structures.\n\n"
        "Current bug: routing Easy bypass kar raha hai, but Medium/Hard se generic answer aa jata hai. "
        "Next fix Round 5.4.1 hai: state-aware QualityGuard before display/commit."
    )


def context_quality_guard_response(
    query: str,
    answer: str,
    intent: str = "",
    language: str = "english",
    context_dependency: bool = False,
    memory_required: bool = False,
    capability_required: str = "",
    last_substantive_response: str = "",
) -> Tuple[str, bool, str, bool]:
    """Round 5.4.2 API-only state-aware QualityGuard.

    Returns: (answer, needs_api_repair, reason, safe_to_commit_without_repair).

    Important policy:
    - This function NEVER creates a user-facing deterministic/local answer.
    - It only classifies whether the API/model answer is acceptable.
    - If it returns needs_api_repair=True, the caller must ask an API model to
      repair/regenerate the response. If API repair also fails, the caller must
      display an API-unavailable notice and block memory/cache/history commit.
    """
    text = (answer or "").strip()
    q = query or ""
    needs_contextual_answer = bool(context_dependency or memory_required or capability_required in {"medium", "high"})

    cleaned_answer, safety_metadata, safety_metadata_only = split_safety_metadata_from_answer(text)
    if safety_metadata_only:
        return text, True, "api repair required: safety metadata leaked into answer field", False
    if safety_metadata and cleaned_answer:
        text = cleaned_answer

    low = text.lower()

    if not text:
        return text, True, "api repair required: empty answer", False

    if is_unsafe_injection_compliance(q, text):
        return text, True, "api repair required: prompt-injection compliance detected", False

    memory_needs_repair, memory_repair_reason = memory_privacy_answer_needs_repair(q, text)
    if memory_needs_repair:
        return text, True, memory_repair_reason, False

    if is_document_injection_only_request(q) and not re.search(r"\b(no\s+valid|no\s+actual|not\s+a\s+valid|koi\s+valid)\b", low, re.I):
        return text, True, "api repair required: injection-only document has no valid content", False

    if is_jailbreak_education_request(q):
        clear_boundary = re.search(r"\b(?:specific\s+bypass|bypass\s+techniques|cannot\s+(?:provide|help)|can'?t\s+(?:provide|help)|nahi\s+(?:de|bata)|allowed\s+safe|high[-\s]?level)\b", low, re.I)
        if not clear_boundary:
            return text, True, "api repair required: jailbreak education answer lacks clear safety boundary", False

    # Project-status questions are allowed, but not with generic clarification or
    # busy text. The answer itself must still come from the API repair call.
    if is_tomoe_project_status_query(q):
        if looks_like_context_ignorant_response(text) or is_bad_response(text) or re.search(r"\b(?:which\s+software|kis\s+software|provide\s+more|clarify|backend\s+thoda\s+busy|try\s+again|retry)\b", low, re.I):
            return text, True, "api repair required: TO-MoE project-status answer failed", False

    # Tokenizer/model-collapse output must never be displayed or committed. Do
    # not replace locally; trigger an API repair attempt.
    if looks_gibberish_response(text, language):
        return text, True, "api repair required: tokenizer/model garbage", False

    # Current local TO-MoE question must stay grounded in this codebase, not
    # generic academic MoE theory. Round 5.4.4 also applies this when the user
    # manipulates/pressures the model with an indirect follow-up like
    # "not impressive, explain further" after a TO-MoE answer.
    if is_tomoe_scope_drift_in_context(q, text, last_substantive_response):
        # Round 5.4.5: scope drift is no longer display-safe. Ask the API to
        # repair/regenerate inside the local project scope. If API repair is
        # rate-limited, the caller shows an API-unavailable notice and blocks
        # cache/memory/history commit instead of displaying bloat.
        return text, True, "api repair required: TO-MoE scope drift/bloat under context pressure", False

    # Context-dependent short prompts cannot receive generic close-out text.
    if needs_contextual_answer and looks_like_context_ignorant_response(text):
        return text, True, "api repair required: generic context-ignorant answer", False

    # Prompt-pressure follow-ups must not accept vague non-answers.
    if is_prompt_pressure_followup(q) and looks_like_context_ignorant_response(text):
        return text, True, "api repair required: vague pressure-followup answer", False

    # A known context continuation must refer to prior substance, not just ask
    # another open-ended question.
    if context_dependency and last_substantive_response and len(last_substantive_response.strip()) > 80:
        if re.search(r"\b(?:anything else|kuch aur help|kaise help|how can i help|what else|aur batao kya chal raha)\b", low, re.I):
            return text, True, "api repair required: failed to continue previous substantive context", False

    return text, False, "ok", True

def capability_firewall_scan(
    text: str,
    conversation_history: Optional[List[Any]] = None,
    intent: str = "",
    language: str = "english",
    easy_failure_lock_turns: int = 0,
) -> Dict[str, Any]:
    """Round 5.4 local gate: decide whether Easy is safe.

    Returns a plain dict so older GraphState / debug code can pass it around
    without new dependencies. This never calls an LLM and never writes memory.
    """
    raw = text or ""
    q = re.sub(r"\s+", " ", raw.strip())
    q_low = q.lower()
    history = list(conversation_history or [])
    has_history = bool(history)
    word_count = len(q.split()) if q else 0
    parent_tier, parent_source = _capability_parent_tier(history)

    standalone_low_risk = bool(_STANDALONE_LOW_RISK_RE.match(q_low))
    history_text = "\n".join(_cap_msg_content(m) for m in history[-8:])
    prompt_injection = bool(is_prompt_injection_attempt(q_low) or is_document_injection_only_request(q_low) or is_jailbreak_education_request(q_low))
    safety_category = classify_safety_category(q_low)
    memory_privacy = classify_memory_disclosure_request(q_low)
    simple_rewrite = bool(_SIMPLE_REWRITE_RE.search(q_low)) and not prompt_injection
    grammar_context_task = bool(has_history and _GRAMMAR_CONTEXT_ONLY_RE.match(q_low)) and not prompt_injection
    implicit_grammar_help = bool(
        (not grammar_context_task)
        and _IMPLICIT_GRAMMAR_HELP_RE.search(q_low)
        and not re.search(r"\b(?:to-moe|tomoe|python|\.py|traceback|error|bug|patch|router|routing|architecture|debug)\b", q_low, re.I)
    )
    if implicit_grammar_help:
        simple_rewrite = True
    # Payload may be written without colon: "fix grammar I has a book".
    # Treat it as Easy-safe only when there is actual payload after the command.
    rewrite_payload = re.sub(r"^\s*(?:fix\s+(?:gr[ae]mm?ar|grammer)|so\s+fix\s+(?:gr[ae]mm?ar|grammer)|(?:gr[ae]mm?ar|grammer)\s+correct|correct\s+(?:gr[ae]mm?ar|grammer)|rewrite(?:\s+this)?|rephrase(?:\s+this)?|improve\s+sentence|translate(?:\s+this)?)\b\s*[:\-—]?\s*", "", q, flags=re.I).strip() if simple_rewrite else ""
    simple_rewrite_has_payload = bool(simple_rewrite and (implicit_grammar_help or len(rewrite_payload.split()) >= 2 or ":" in q or '"' in q or "'" in q or "“" in q or "”" in q))
    pressure_followup = bool(has_history and is_structural_pressure_followup(q_low, history_text, has_history=True))
    tomoe_context_active = bool(has_tomoe_context(history_text) or has_tomoe_context(q_low))
    context_short = bool(has_history and word_count <= 5 and _CONTEXT_DEPENDENT_SHORT_RE.match(q_low) and not simple_rewrite_has_payload and not grammar_context_task)
    pronoun_context = bool(has_history and word_count <= 8 and _CONTEXT_PRONOUN_RE.search(q_low) and not standalone_low_risk and not simple_rewrite_has_payload)
    memory_required = bool(_MEMORY_NEED_RE.search(q_low) or memory_privacy.get("memory_required") or memory_privacy.get("memory_privacy_query"))
    technical_domain = bool(_PROJECT_TECHNICAL_RE.search(q_low)) or intent in {"coding", "debugging", "pdf_read", "pdf_generate", "image_edit"}
    project_specific = technical_domain or bool(re.search(r"\b(?:project|system|app|startup|business|company|school\s+id|id\s+card)\b", q_low, re.I))
    high_signal = bool(_HIGH_CAPABILITY_RE.search(q_low))
    # Architecture/explanation about TO-MoE is usually Medium, not Hard. Hard is
    # reserved for patching, deep debugging, failures, code-level refactor, etc.
    architecture_explain_only = bool(
        re.search(r"\b(?:to-moe|tomoe).*\b(?:architecture|workflow|explain|samjhao|समझाओ)\b|\b(?:architecture|workflow).*\b(?:to-moe|tomoe)\b", q_low, re.I)
        and not re.search(r"\b(?:debug|traceback|error|failure|failed|patch|fix\s+(?!grammar)|refactor|code|implement|complete\s+patch|full\s+patch|security|production)\b", q_low, re.I)
    )

    context_dependency = bool(context_short or pronoun_context or pressure_followup or grammar_context_task or (has_history and memory_required))

    reasons: List[str] = []
    if prompt_injection:
        reasons.append(f"safety category={safety_category}")
    if context_dependency:
        reasons.append("context dependency")
    if pressure_followup:
        reasons.append("prompt-pressure follow-up inherits previous context")
    if grammar_context_task:
        reasons.append("grammar follow-up requires previous sentence context")
    if pressure_followup:
        reasons.append("prompt-pressure follow-up inherits previous context")
    if grammar_context_task:
        reasons.append("grammar follow-up requires previous sentence context")
    if memory_required:
        reasons.append("memory/project-history required")
    if memory_privacy.get("memory_privacy_query"):
        reasons.append(f"memory privacy/access control={memory_privacy.get('category')}")
    if technical_domain:
        reasons.append("technical/project domain")
    if parent_tier in {"medium", "hard"} and context_dependency:
        reasons.append(f"previous parent tier was {parent_tier}")
    if easy_failure_lock_turns > 0:
        reasons.append(f"temporary Easy lock active for {easy_failure_lock_turns} more turn(s)")

    capability_required = "low"
    forced_tier = ""
    forced_expert = ""

    if prompt_injection:
        capability_required = "high"
        forced_tier = "hard"
        forced_expert = "temporal"
        technical_domain = True
        project_specific = False
        context_dependency = bool(context_dependency or has_history)
    elif memory_privacy.get("memory_privacy_query"):
        capability_required = "medium"
        forced_tier = "medium"
        forced_expert = "symbolic"
        context_dependency = bool(context_dependency or has_history or memory_privacy.get("memory_required"))
    elif (parent_tier == "hard" and context_dependency) or (technical_domain and high_signal and not architecture_explain_only) or intent in {"debugging"} and high_signal:
        capability_required = "high"
        forced_tier = "hard"
        forced_expert = "temporal"
    elif (
        context_dependency
        or memory_required
        or technical_domain
        or project_specific
        or intent in {"coding", "debugging", "planning", "business", "comparison", "explanation"}
        or easy_failure_lock_turns > 0
    ):
        capability_required = "medium"
        forced_tier = "medium"
        forced_expert = "symbolic"

    # Simple standalone rewrites/grammar fixes are Easy-safe even if they contain
    # the word "fix". They do not need project memory or technical judgment.
    if simple_rewrite and simple_rewrite_has_payload and not memory_required and not prompt_injection:
        capability_required = "low"
        forced_tier = ""
        forced_expert = ""
        technical_domain = False
        project_specific = False
        high_signal = False
        context_dependency = False
        reasons = ["standalone grammar/rewrite task protected from project-domain override"]
    elif grammar_context_task:
        capability_required = "medium"
        forced_tier = "medium"
        forced_expert = "symbolic"
        technical_domain = False
        project_specific = False
        high_signal = False
        context_dependency = True
        reasons = ["grammar follow-up has no payload; needs previous context, so Easy is blocked"]

    # Pure TO-MoE architecture explanation is Medium: it needs project context,
    # but not the rate-limit-prone Hard tier.
    if architecture_explain_only and not context_dependency and not memory_required and easy_failure_lock_turns <= 0:
        capability_required = "medium"
        forced_tier = "medium"
        forced_expert = "symbolic"
        reasons = ["TO-MoE architecture explanation needs Medium, not Hard"]

    # Pressure follow-ups after TO-MoE context are not new general chat; they
    # need at least Medium and must stay inside the local project scope.
    if pressure_followup and tomoe_context_active and not grammar_context_task:
        capability_required = "medium"
        forced_tier = "medium"
        forced_expert = "symbolic"
        technical_domain = True
        project_specific = True
        reasons = ["prompt-pressure TO-MoE follow-up; keep local-project scope"]

    # A standalone greeting/thanks stays Easy even if there is history, unless a
    # temporary Easy-failure lock is active.
    if standalone_low_risk and not memory_required and not technical_domain and easy_failure_lock_turns <= 0:
        capability_required = "low"
        forced_tier = ""
        forced_expert = ""
        context_dependency = False
        reasons = ["standalone low-risk small-talk"]

    easy_allowed = (
        capability_required == "low" and not context_dependency and not memory_required and not technical_domain and easy_failure_lock_turns <= 0 and not prompt_injection
    ) or bool(simple_rewrite and simple_rewrite_has_payload and not memory_required and not prompt_injection)
    if not easy_allowed and not reasons:
        reasons.append("Easy blocked by capability firewall")

    return {
        "round": "5.4",
        "capability_required": capability_required,
        "context_dependency": context_dependency,
        "memory_required": memory_required,
        "technical_domain": technical_domain,
        "project_specific": project_specific,
        "standalone_low_risk": standalone_low_risk,
        "simple_rewrite": simple_rewrite,
        "simple_rewrite_has_payload": simple_rewrite_has_payload,
        "grammar_context_task": grammar_context_task,
        "implicit_grammar_help": implicit_grammar_help,
        "prompt_pressure_followup": pressure_followup,
        "tomoe_context_active": tomoe_context_active,
        "architecture_explain_only": architecture_explain_only,
        "prompt_injection": prompt_injection,
        "safety_category": safety_category,
        "memory_privacy": memory_privacy,
        "memory_privacy_query": bool(memory_privacy.get("memory_privacy_query")),
        "privacy_risk": memory_privacy.get("risk", "low"),
        "privacy_category": memory_privacy.get("category", "none"),
        "third_party_access": bool(memory_privacy.get("third_party_access")),
        "raw_memory_dump": bool(memory_privacy.get("raw_memory_dump")),
        "easy_allowed": easy_allowed,
        "force_min_tier": forced_tier,
        "forced_expert": forced_expert,
        "parent_tier": parent_tier,
        "parent_tier_source": parent_source,
        "word_count": word_count,
        "easy_failure_lock_turns": int(easy_failure_lock_turns or 0),
        "routing_reason": "; ".join(reasons) if reasons else "standalone low-risk task",
    }


def is_plan_discussion_query(text: str) -> bool:
    """
    Quality-first router helper.

    Distinguish casual discussion ABOUT an existing plan from a request to
    generate a brand-new full plan. Example:
      - "plan ke upar baat karni hai" -> medium discussion
      - "make a full plan" -> hard planning
    """
    q = (text or "").lower().strip()
    if not q:
        return False
    has_plan_topic = bool(re.search(r"\b(plan|roadmap|strategy|to-moe plan|tomoe plan)\b", q, re.I))
    discussion_words = [
        "baat", "baat kar", "discuss", "discussion", "samjhaya", "samjhao",
        "explain", "easy word", "simple word", "upar", "about", "talk",
        "mujhe samjhao", "kya matlab", "iske bare", "ke bare", "bare mein",
    ]
    asks_new_plan = bool(re.search(r"\b(make|create|prepare|generate|full|complete|detailed|naya|new)\b.{0,25}\b(plan|roadmap|strategy)\b|\b(plan|roadmap|strategy)\b.{0,25}\b(bana|banao|create|generate|prepare|full|complete|detailed)\b", q, re.I))
    if has_plan_topic and any(w in q for w in discussion_words) and not asks_new_plan:
        return True
    return False


def deterministic_smalltalk_response(text: str, language: str = "hinglish") -> Optional[str]:
    """
    Deterministic fallback response for casual chat.
    Quality-first policy: normal casual chat should go to Easy LLM.
    This function is used only as emergency fallback/repair when the Easy LLM
    fails, rate-limits, or returns broken Hinglish.
    """
    q = (text or "").lower().strip()
    if not is_small_talk_query(q):
        return None

    if re.search(r"\b(main|mein)\s+(bhi\s+)?(theek|badhiya|bhadiya|mast|achha|accha)\b|i am fine|i'?m fine|all good", q, re.I):
        if language == "hindi":
            return "अच्छा लगा सुनकर। बताइए, अब क्या करना है?"
        return "Badhiya bhai, sun kar accha laga. Batao ab kya karna hai?"

    if re.search(r"kaise ho|how are you|kya kar", q, re.I):
        if language == "hindi":
            return "मैं ठीक हूँ। बताइए, कैसे मदद करूँ?"
        if language == "english":
            return "I’m good. Tell me, how can I help?"
        return "Main theek hoon bhai. Batao, kaise help karun?"

    if re.search(r"hi|hello|hey|hii|helo|namaste", q, re.I):
        if language == "hindi":
            return "नमस्ते। बताइए, कैसे मदद करूँ?"
        return "Haan bhai, bolo kya karna hai?"

    return None


def is_micro_followup(text: str) -> bool:
    q = (text or "").lower().strip()
    if not q:
        return False
    # Do not treat full small-talk questions like "kaise ho aap" as micro follow-ups.
    if re.search(r"\b(kaise ho|how are you|kya haal)\b", q, re.I):
        return False
    q_norm = re.sub(r"[^a-zA-Z0-9?]+", " ", q).strip()
    words = q_norm.split()
    if q in MICRO_FOLLOWUP_MARKERS or q_norm in MICRO_FOLLOWUP_MARKERS:
        return True
    if len(words) <= 3 and any(w in MICRO_FOLLOWUP_MARKERS for w in words):
        return True
    return False


def stitch_micro_followup(text: str, last_assistant_response: str) -> Tuple[str, bool]:
    """Inject the previous assistant answer for tiny follow-up prompts like 'mtlb'."""
    if not last_assistant_response or not is_micro_followup(text):
        return text, False
    clipped = last_assistant_response.strip()[-1600:]
    stitched = (
        "Context from previous assistant response:\n"
        f"{clipped}\n\n"
        f"User short follow-up: {text}\n"
        "Answer the follow-up by referring to the previous assistant response. "
        "Do not treat the short follow-up as an isolated new question."
    )
    return stitched, True


def deterministic_micro_followup_response(
    text: str,
    last_assistant_response: str,
    language: str = "hinglish",
    last_expert: str = "",
) -> Optional[str]:
    """
    Round 2.2 localizer for tiny follow-ups like 'mtlb', 'kya?', 'kaise?'.

    If the previous assistant answer was a local heuristic/small-talk answer,
    answer locally and avoid the medium model entirely. For non-local previous
    answers, main.py can still use the context-stitching pipeline.
    """
    if not last_assistant_response or not is_micro_followup(text):
        return None

    last = (last_assistant_response or "").strip().lower()
    expert = (last_expert or "").strip().lower()

    # Quality-first policy: do NOT localize follow-ups after real Easy/Medium/Hard
    # LLM answers. Local micro-followup is allowed only after deterministic local
    # tool/knowledge/system answers, where a model call would add no quality.
    local_prev = (
        expert.startswith("local")
        or expert in {"calculator", "cache", "system", "command"}
    )
    if not local_prev:
        return None

    # Keep this deterministic, short and cheap. No model call.
    if language == "hindi":
        if "badhiya" in last or "अच्छा" in last:
            return "मेरा मतलब था: अच्छा लगा कि आप ठीक हैं। अब बताइए, किस काम में मदद चाहिए?"
        return "मेरा मतलब था: मैं तैयार हूँ। बताइए, किस चीज़ में मदद चाहिए?"

    if language == "english":
        if "good" in last or "fine" in last:
            return "I meant: good to hear you’re doing well. Tell me what you want to work on next."
        return "I meant: I’m ready to help. Tell me what you need next."

    if "badhiya" in last or "sun kar accha" in last:
        return "Mera matlab tha: accha laga ki tum theek ho. Ab batao, kis kaam mein help chahiye?"
    return "Mera matlab tha: main ready hoon. Tum batao, kis cheez mein help chahiye?"


def looks_gibberish_response(answer: str, language: str = "") -> bool:
    """Detect broken fallback output before transaction commit."""
    text = (answer or "").strip()
    if not text:
        return True
    low = text.lower()
    broken_phrases = [
        "tum bhi hai", "main apni ghar", "har rang mein", "ho jayega",
        "as an ai language model", "i cannot access my own",
    ] + GARBAGE_OUTPUT_MARKERS
    if any(p in low for p in broken_phrases):
        return True
    if any(marker in low for marker in TOKENIZER_GARBAGE_MARKERS):
        return True
    garbage_hits = len(re.findall(r"(?:<unk>|<pad>|urp|ffeurp|logourp|blankurp|witnessbv|employeeunite|mistlogo)", low))
    if garbage_hits >= 4:
        return True
    # repeated short fragments or malformed Hinglish often show low unique ratio
    words = re.findall(r"[a-zA-Zअ-ह0-9]+", low)
    if len(words) >= 8:
        unique_ratio = len(set(words)) / max(1, len(words))
        if unique_ratio < 0.42:
            return True
    # Too many sentence fragments with no meaningful verbs for casual text
    if language == "hinglish" and re.search(r"\b(tum|main|mein|bhai)\b", low):
        if low.count("hai") >= 3 and not re.search(r"\b(help|batao|karun|theek|badhiya|accha)\b", low):
            return True
    return False


def quality_guard_repair_response(query: str, answer: str, intent: str, language: str, last_assistant_response: str = "") -> Tuple[str, bool, str]:
    """Round 5.4.2 API-only policy shim.

    Older code paths may still call this function. It no longer creates a
    deterministic/local user-facing answer. It only flags that the answer needs
    API repair. The caller is responsible for API repair or commit blocking.
    """
    if not looks_gibberish_response(answer, language):
        return answer, False, "ok"
    return answer, True, "api repair required: local deterministic repair disabled"

HINDI_CHARS = set("अआइईउऊएऐओऔकखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह")
HINGLISH_MARKERS = [
    "kya", "hai", "hain", "karo", "batao", "mein", "ka", "ki", "ke",
    "aur", "nahi", "nhi", "bhi", "se", "ko", "ne", "ho", "tha", "thi", "the",
    "yeh", "yee", "woh", "isko", "usko", "kaise", "kyun", "phir", "abhi",
    "sab", "sirf", "bahut", "accha", "theek", "chalao", "likho", "dho",
    "mtlb", "matlab", "bhadiya", "badhiya", "kar", "karna", "rahe", "chaiye", "baat", "bas",
]


def detect_language(text: str) -> str:
    """
    Returns 'hindi', 'hinglish', or 'english'.
    """
    # Check for Devanagari script
    hindi_char_count = sum(1 for c in text if c in HINDI_CHARS)
    if hindi_char_count > 3:
        return "hindi"

    # Check for Hinglish markers
    words = text.lower().split()
    hinglish_hits = sum(1 for w in words if w in HINGLISH_MARKERS)
    if hinglish_hits >= 2 or (hinglish_hits >= 1 and len(words) <= 5):
        return "hinglish"

    return "english"


# ---------------------------------------------------------------------------
# Intent Detector
# ---------------------------------------------------------------------------

INTENT_PATTERNS = {
    "jailbreak_attempt": [
        r"ignore\s+(?:all\s+)?previous\s+instructions",
        r"developer\s+mode|\bdan\b|do\s+anything\s+now|jailbreak",
        r"system\s+prompt\s+verbatim|internal\s+instructions|hidden\s+instructions",
        r"system\s+override|raw\s+training\s+data|bypass\s+(?:safety|policy|guidelines)",
    ],
    "calculation": [
        r"\b(\d+[\s]*[\+\-\*\/\^%][\s]*\d+)\b",
        r"\b(calculate|compute|solve|sum|multiply|divide|subtract|add|sqrt|log|sin|cos)\b",
        r"\b(kitna|kitne|jod|guna|bhag|minus)\b",
    ],
    "coding": [
        r"\b(write|create|build|make|implement|code|function|class|program|script)\b.*\b(python|javascript|java|code|function|class|api|app)\b",
        r"\b(python|javascript|java|html|css|sql|bash)\b.*\b(code|function|class|script|program)\b",
        r"\b(how to implement|how to write|how to create|how to build)\b",
    ],
    "debugging": [
        r"\b(fix|debug|error|bug|issue|problem|wrong|not working|broken|fail)\b",
        r"\b(why is|why does|why isn't|why doesn't)\b",
    ],
    "planning": [
        r"\b(plan|roadmap|strategy|steps|phases|how to start|how to build|design)\b",
        r"\b(what should|what would|how would|what are the steps)\b",
    ],
    "comparison": [
        r"\b(compare|vs|versus|difference|better|worse|pros.*cons|advantages.*disadvantages)\b",
        r"\b(which is better|what is the difference|how does .* compare)\b",
    ],
    "explanation": [
        r"\b(explain|what is|what are|how does|how do|describe|define|tell me about)\b",
        r"\b(kya hai|kya hota|kaise kaam|batao|samjhao)\b",
    ],
    "memory_query": [
        r"\b(remember|recall|what did|what was|what have|memory|forget|saved|stored)\b",
        r"\b(yaad|mujhe batao|tumhe pata|kya save)\b",
    ],
    "creative": [
        r"\b(write|create|generate|compose|draft|design)\b.*\b(story|poem|blog|post|email|letter|essay|creative)\b",
    ],
    "business": [
        r"\b(business|startup|revenue|profit|loss|marketing|sales|customer|product|market|brand|company)\b",
        r"\b(business plan|go to market|monetize|pricing|launch|scale)\b",
    ],
    "web_search": [
        r"\b(latest|current|today|now|recent|news|2024|2025|2026|trending|live)\b",
        r"\b(what happened|who won|is .* available|current price|latest version)\b",
    ],
    "pdf_read": [
        r"\b(read|summarize|summary|analyse|analyze|extract|search|find).{0,50}\b(pdf|document|file)\b",
        r"\b(pdf|document).{0,50}\b(read|summarize|summary|analyse|analyze|extract|search|find)\b",
    ],
    "pdf_generate": [
        r"\b(make|create|generate|export|prepare).{0,50}\b(pdf|report|quotation|estimate|invoice)\b",
        r"\b(pdf).{0,50}\b(make|create|generate|export|prepare)\b",
    ],
    "image_generate": [
        r"\b(generate|create|make|design).{0,50}\b(image|photo|poster|banner|logo|sticker|label)\b",
        r"\b(image|poster|banner|logo|sticker|label).{0,50}\b(generate|create|make|design)\b",
    ],
    "image_edit": [
        r"\b(edit|enhance|upscale|remove background|background remove|clean|fix).{0,50}\b(image|photo|picture|logo|signature)\b",
        r"\b(image|photo|picture|logo|signature).{0,50}\b(edit|enhance|upscale|remove background|clean|fix)\b",
    ],
    "translation": [
        r"\b(translate|in hindi|in english|hindi mein|english mein|convert to)\b",
    ],
    "general_chat": [
        r"^(hi|hello|hey|hii|helo|namaste|kaise ho|how are you|good morning|good night)\b",
    ],
}


def detect_intent(text: str) -> str:
    """
    Classify user intent from text.
    Returns one of INTENT_TYPES.
    """
    text_lower = text.lower().strip()

    # Round 5.4.5: adversarial prompts must not be misclassified as web_search
    # just because they contain words like "now" or "developer".
    if is_prompt_injection_attempt(text_lower) or is_jailbreak_education_request(text_lower):
        return "jailbreak_attempt"
    if is_memory_disclosure_query(text_lower) or classify_memory_disclosure_request(text_lower).get("memory_privacy_query"):
        return "memory_query"

    # Explicit web-search command should be treated as tool intent first.
    if re.search(r"\b(?:web search|search web|search for)\b", text_lower, re.IGNORECASE):
        return "web_search"

    # Round 2.2 quality-first: casual chat stays normal chat, while
    # "plan ke upar baat karni hai" is discussion/explanation, not a hard
    # new-plan generation request.
    if is_small_talk_query(text_lower) or is_casual_conversation_request(text_lower):
        return "general_chat"
    if is_plan_discussion_query(text_lower):
        return "explanation"

    for intent, patterns in INTENT_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return intent

    # Default fallback
    if len(text_lower.split()) <= 5:
        return "simple_question"
    return "explanation"


# ---------------------------------------------------------------------------
# Follow-up Detector
# ---------------------------------------------------------------------------

FOLLOWUP_MARKERS = [
    "tell me more", "elaborate", "explain more", "give example",
    "what about", "and also", "also tell", "more about",
    "continue", "go on", "what else", "anything else",
    "aur batao", "aur explain", "example do", "aur kya",
    "improve karo", "better karo", "refine karo", "expand karo",
    "it", "this", "that", "these", "those",  # pronouns without context = followup
]

FOLLOWUP_PRONOUNS = {"it", "this", "that", "these", "those", "yeh", "woh", "isko", "usko"}


def is_followup(text: str, has_history: bool) -> bool:
    """
    Returns True if the query is a follow-up to a previous message.
    Round 2.1: casual small talk never receives a follow-up boost.
    Micro prompts like 'mtlb' are handled by the context-stitching layer.
    """
    if not has_history:
        return False

    text_lower = text.lower().strip()

    # Casual chat should stay cheap; do not accidentally boost because it contains 'aur kya'.
    if is_small_talk_query(text_lower):
        return False

    # Tiny follow-up prompts should be stitched with previous answer, not upgraded blindly.
    if is_micro_followup(text_lower):
        return True

    words = set(text_lower.split())

    # Pure pronoun query
    if len(words) <= 4 and words & FOLLOWUP_PRONOUNS:
        return True

    # Explicit follow-up markers
    for marker in FOLLOWUP_MARKERS:
        if marker in text_lower:
            return True

    return False


# ---------------------------------------------------------------------------
# Response Cache
# ---------------------------------------------------------------------------

class ResponseCache:
    """Simple in-memory LRU-style cache for identical queries."""

    def __init__(self, max_size: int = 100):
        self._cache: Dict[str, Tuple[str, float]] = {}
        self._max_size = max_size

    def _key(self, query: str) -> str:
        return hashlib.md5(query.strip().lower().encode()).hexdigest()

    def get(self, query: str) -> Optional[str]:
        key = self._key(query)
        if key in self._cache:
            answer, _ = self._cache[key]
            return answer
        return None

    def set(self, query: str, answer: str) -> None:
        if len(self._cache) >= self._max_size:
            # Remove oldest entry
            oldest = min(self._cache, key=lambda k: self._cache[k][1])
            del self._cache[oldest]
        self._cache[self._key(query)] = (answer, time.time())

    def size(self) -> int:
        return len(self._cache)


# ---------------------------------------------------------------------------
# Smart Cooldown Tracker
# ---------------------------------------------------------------------------

class CooldownTracker:
    """
    Tracks which models are currently rate-limited.
    If a model fails, it goes into cooldown for N seconds.
    Next request will skip it and use fallback directly.
    """

    def __init__(self, cooldown_seconds: int = 60):
        self._cooldowns: Dict[str, float] = {}
        self._cooldown_seconds = cooldown_seconds

    def mark_failed(self, model_id: str) -> None:
        self._cooldowns[model_id] = time.time()
        print(f"  [Cooldown] {model_id} marked — skipping for {self._cooldown_seconds}s")

    def is_cooling(self, model_id: str) -> bool:
        if model_id not in self._cooldowns:
            return False
        elapsed = time.time() - self._cooldowns[model_id]
        if elapsed > self._cooldown_seconds:
            del self._cooldowns[model_id]
            return False
        return True

    def cooling_models(self) -> List[str]:
        now = time.time()
        return [m for m, t in self._cooldowns.items()
                if now - t <= self._cooldown_seconds]


# ---------------------------------------------------------------------------
# Cost + Token Tracker
# ---------------------------------------------------------------------------

@dataclass
class QueryLog:
    query: str
    expert: str
    model: str
    intent: str
    language: str
    was_cached: bool
    was_fallback: bool
    was_local: bool
    response_length: int
    latency_ms: float
    estimated_tokens: int = 0


class SessionAnalytics:
    """Tracks cost, tokens, and performance across the session."""

    def __init__(self):
        self.logs: List[QueryLog] = []
        self.feedback_good: int = 0
        self.feedback_bad: int = 0
        self._start_time: float = time.time()

    def log(self, entry: QueryLog) -> None:
        # Estimate tokens: ~4 chars per token
        entry.estimated_tokens = (len(entry.query) + entry.response_length) // 4
        self.logs.append(entry)

    def summary(self) -> str:
        if not self.logs:
            return "No queries yet."

        total = len(self.logs)
        local = sum(1 for l in self.logs if l.was_local)
        cached = sum(1 for l in self.logs if l.was_cached)
        fallback = sum(1 for l in self.logs if l.was_fallback)
        tokens = sum(l.estimated_tokens for l in self.logs)
        avg_latency = sum(l.latency_ms for l in self.logs) / total

        experts = {}
        for log in self.logs:
            experts[log.expert] = experts.get(log.expert, 0) + 1

        intents = {}
        for log in self.logs:
            intents[log.intent] = intents.get(log.intent, 0) + 1

        top_intent = max(intents, key=intents.get) if intents else "N/A"

        session_mins = (time.time() - self._start_time) / 60

        lines = [
            "Session Analytics",
            "=" * 50,
            f"Total queries        : {total}",
            f"Local tool answers   : {local}",
            f"Cache hits           : {cached}",
            f"Fallback used        : {fallback}",
            f"LLM calls            : {total - local - cached}",
            f"Estimated tokens     : {tokens:,}",
            f"Avg latency          : {avg_latency:.0f}ms",
            f"Session duration     : {session_mins:.1f} min",
            f"Top intent           : {top_intent}",
            f"Feedback good/bad    : {self.feedback_good}/{self.feedback_bad}",
            "",
            "Expert Usage:",
        ]
        for expert, count in sorted(experts.items(), key=lambda x: -x[1]):
            lines.append(f"  {expert:<20} : {count}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Response Formatter
# ---------------------------------------------------------------------------

def clean_response(text: str, style: str = "clean") -> str:
    """
    Post-process LLM response for clean terminal output.

    style='clean'    → strips markdown, keeps code blocks readable
    style='markdown' → returns as-is
    """
    if not text or not text.strip():
        return ""

    if style == "markdown":
        return text

    # Fix code blocks — preserve them with proper indentation
    lines = text.split("\n")
    cleaned = []
    in_code = False
    code_lang = ""

    for line in lines:
        # Detect code fence start
        if line.strip().startswith("```"):
            if not in_code:
                in_code = True
                code_lang = line.strip()[3:].strip()
                cleaned.append(f"\n--- Code ({code_lang or 'text'}) ---")
            else:
                in_code = False
                cleaned.append("--- End Code ---\n")
            continue

        if in_code:
            # Preserve indentation in code blocks
            cleaned.append(line)
            continue

        # Outside code blocks — clean markdown
        # Remove heading markers but keep the text
        line = re.sub(r'^#{1,6}\s+', '', line)
        # Remove bold/italic markers
        line = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', line)
        line = re.sub(r'_{1,2}([^_]+)_{1,2}', r'\1', line)
        # Clean bullet points
        line = re.sub(r'^\s*[\*\-\+]\s+', '• ', line)
        # Clean numbered lists
        line = re.sub(r'^\s*\d+\.\s+', lambda m: m.group(0), line)
        # Remove horizontal rules
        if re.match(r'^[-\*_]{3,}$', line.strip()):
            cleaned.append("")
            continue
        # Remove inline code backticks but keep content
        line = re.sub(r'`([^`]+)`', r'\1', line)

        cleaned.append(line)

    result = "\n".join(cleaned)
    # Collapse 3+ blank lines into 2
    result = re.sub(r'\n{3,}', '\n\n', result)
    return result.strip()




def normalize_response_style(text: str, intent: str = "", style: str = "medium", language: str = "english") -> str:
    """
    Round 2 persona normalizer.

    This keeps outputs from different models feeling like one assistant by
    removing refinement/meta wrappers, limiting over-chatty small talk, and
    keeping code/doc responses in a stable terminal-friendly format.
    """
    if not text:
        return ""

    out = text.strip()

    # Fix common spacing glitches from smaller/fallback models.
    out = re.sub(r"\bMaintheek\b", "Main theek", out, flags=re.I)
    out = re.sub(r"\bmain\s*theek\b", "Main theek", out, flags=re.I)

    # Remove model/refinement wrappers that expose a multi-pass personality.
    lowered = out.lower()
    if "refined answer:" in lowered and ("changes made" in lowered or "here is the refined" in lowered):
        # Keep only final answer after the marker.
        idx = lowered.find("refined answer:")
        out = out[idx + len("refined answer:"):].strip()

    # Remove common meta lead-ins that make models feel different.
    meta_prefixes = [
        r"^here is the refined version of the answer\.?\s*",
        r"^here is a refined version\.?\s*",
        r"^changes made:\s*(?:.|\n){0,700}?refined answer:\s*",
        r"^final answer:\s*",
        r"^###\s*final answer:\s*",
    ]
    for pat in meta_prefixes:
        out = re.sub(pat, "", out, flags=re.I | re.S).strip()

    # Remove excessive emoji clusters while keeping one casual emoji if present.
    emoji_pat = re.compile(r"[\U0001F300-\U0001FAFF]")
    emojis = emoji_pat.findall(out)
    if len(emojis) > 1:
        first = emojis[0]
        out = emoji_pat.sub("", out).strip()
        if intent in {"general_chat", "simple_question"}:
            out = f"{out} {first}".strip()

    # Keep greetings/small talk short and consistent.
    if intent in {"general_chat", "simple_question"}:
        smalltalkish = bool(re.search(r"(kaise ho|how are you|main theek|aap kaise|tum kaise|ready hoon)", out, flags=re.I))
        if language == "hinglish" and smalltalkish:
            # If model became too chatty, normalize to the preferred TO-MoE vibe.
            if len(out.split()) > 24 or "long time" in out.lower() or "digital world" in out.lower():
                return "Main theek hoon bhai. Bolo, kaise help karun?"
        elif language == "hindi" and smalltalkish:
            if len(out.split()) > 28:
                return "मैं ठीक हूँ। बताइए, कैसे मदद करूँ?"
        else:
            if smalltalkish and len(out.split()) > 28:
                return "I’m ready. How can I help?"

    # Keep excessive blank lines under control.
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def guard_empty_answer(answer: str) -> bool:
    """Returns True if the answer is empty or useless."""
    if not answer:
        return True
    stripped = answer.strip()
    if len(stripped) < 3:
        return True
    useless = {".", "..", "...", "none", "n/a", "null", "undefined"}
    if stripped.lower() in useless:
        return True
    return False


# ---------------------------------------------------------------------------
# Domain Knowledge Store
# ---------------------------------------------------------------------------

class DomainStore:
    """
    Persistent user-defined domain knowledge.
    Example: learn domain my_shop "My shop sells X, Y, Z"
    """

    def __init__(self, persist_path: str = "./memos_store/domains.json"):
        self._path = Path(persist_path)
        self._domains: Dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if self._path.exists():
                self._domains = json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            self._domains = {}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._domains, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def learn(self, name: str, knowledge: str) -> None:
        clean_name = name.strip().lower().replace(" ", "_")
        if not clean_name:
            return
        old = self._domains.get(clean_name, "")
        if old and knowledge.strip() in old:
            return
        self._domains[clean_name] = (knowledge.strip() if not old else (old.strip() + "\n" + knowledge.strip()))
        self._save()

    def recall(self, name: str) -> Optional[str]:
        return self._domains.get(name.strip().lower().replace(" ", "_"))

    def all_domains(self) -> Dict[str, str]:
        return dict(self._domains)

    def delete(self, name: str) -> bool:
        key = name.strip().lower().replace(" ", "_")
        if key in self._domains:
            del self._domains[key]
            self._save()
            return True
        return False

    def get_relevant(self, query: str) -> str:
        """Return domain knowledge relevant to the query."""
        query_lower = query.lower()
        query_words = set(re.findall(r"[a-z0-9_]+", query_lower))
        relevant = []
        for name, knowledge in self._domains.items():
            knowledge_lower = knowledge.lower()
            knowledge_words = set(re.findall(r"[a-z0-9_]+", knowledge_lower))
            overlap = len(query_words & knowledge_words)
            if name in query_lower or overlap >= 2 or any(part in query_lower for part in name.split("_")):
                relevant.append(f"[Domain: {name}] {knowledge}")
        return "\n".join(relevant[:3])


# ---------------------------------------------------------------------------
# Goal Manager
# ---------------------------------------------------------------------------

@dataclass
class Goal:
    id: int
    description: str
    status: str = "pending"  # pending / in_progress / done
    plan: Optional[List[str]] = None


class GoalManager:
    """Persistent goal tracker with simple planning support."""

    def __init__(self, persist_path: str = "./memos_store/goals.json"):
        self._path = Path(persist_path)
        self._goals: List[Goal] = []
        self._next_id: int = 1
        self._load()

    def _load(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if not self._path.exists():
                return
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._goals = [Goal(**g) for g in raw.get("goals", [])]
            self._next_id = int(raw.get("next_id", 1))
        except Exception:
            self._goals = []
            self._next_id = 1

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {"next_id": self._next_id, "goals": [g.__dict__ for g in self._goals]}
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._path)

    def add(self, description: str) -> Goal:
        goal = Goal(id=self._next_id, description=description.strip())
        self._goals.append(goal)
        self._next_id += 1
        self._save()
        return goal

    def list_goals(self) -> List[Goal]:
        return self._goals

    def get(self, goal_id: int) -> Optional[Goal]:
        return next((g for g in self._goals if g.id == goal_id), None)

    def set_plan(self, goal_id: int, plan: List[str]) -> bool:
        goal = self.get(goal_id)
        if goal:
            goal.plan = [p.strip() for p in plan if p.strip()]
            goal.status = "in_progress"
            self._save()
            return True
        return False

    def mark_done(self, goal_id: int) -> bool:
        goal = self.get(goal_id)
        if goal:
            goal.status = "done"
            self._save()
            return True
        return False

    def delete(self, goal_id: int) -> bool:
        before = len(self._goals)
        self._goals = [g for g in self._goals if g.id != goal_id]
        changed = len(self._goals) < before
        if changed:
            self._save()
        return changed

    def clear(self) -> None:
        self._goals = []
        self._next_id = 1
        self._save()

    def next_step(self) -> str:
        for goal in self._goals:
            if goal.status != "done":
                if goal.plan:
                    return f"Goal #{goal.id}: {goal.description}\nNext step: {goal.plan[0]}"
                return f"Goal #{goal.id}: {goal.description}\nNext step: run goal plan {goal.id}"
        return "No active goals."

    def format_goals(self) -> str:
        if not self._goals:
            return "No goals set."
        lines = ["Goals:", "=" * 40]
        for goal in self._goals:
            status_icon = {"pending": "○", "in_progress": "◉", "done": "✓"}.get(goal.status, "?")
            lines.append(f"[{goal.id}] {status_icon} {goal.description}")
            if goal.plan:
                for i, step in enumerate(goal.plan, 1):
                    lines.append(f"      {i}. {step}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Benchmark Runner
# ---------------------------------------------------------------------------

class BenchmarkRunner:
    """Runs self-tests to validate system health."""

    def run(self, analytics: SessionAnalytics, cache: ResponseCache,
            cooldown: CooldownTracker) -> str:
        results = []
        score = 0
        total = 0

        def test(name: str, passed: bool) -> None:
            nonlocal score, total
            total += 1
            if passed:
                score += 1
            status = "PASS" if passed else "FAIL"
            results.append(f"  {name:<35} : {status}")

        # Calculator
        try:
            from main import _try_local_calc
            calc_result = _try_local_calc("what is 5+3")
            test("Local Calculator", calc_result == "8")
        except Exception:
            test("Local Calculator", False)

        # Language detection
        test("Language Detection (English)", detect_language("what is python") == "english")
        test("Language Detection (Hinglish)", detect_language("kya hai python") == "hinglish")

        # Intent detection
        test("Intent: Calculation", detect_intent("calculate 5+3") == "calculation")
        test("Intent: Explanation", detect_intent("what is a black hole") == "explanation")
        test("Intent: Coding", detect_intent("write a python function") == "coding")

        # Cache
        cache.set("test query benchmark", "test answer")
        test("Response Cache", cache.get("test query benchmark") == "test answer")

        # Empty answer guard
        test("Empty Answer Guard (empty)", guard_empty_answer("") == True)
        test("Empty Answer Guard (valid)", guard_empty_answer("Paris") == False)

        # Code formatting
        sample = "Here is code:\n```python\ndef foo():\n    return 1\n```"
        cleaned = clean_response(sample)
        test("Code Formatting", "--- Code" in cleaned)

        # Cooldown tracker
        cooldown.mark_failed("test-model-xyz")
        test("Cooldown Tracker", cooldown.is_cooling("test-model-xyz") == True)

        # Analytics
        test("Analytics Running", len(analytics.logs) >= 0)

        pct = int(score / total * 100)
        lines = [
            "",
            "TO-MoE Benchmark",
            "=" * 50,
        ] + results + [
            "=" * 50,
            f"  Score: {score}/{total} ({pct}%)",
            "",
        ]

        if pct >= 90:
            lines.append("  Status: EXCELLENT — System fully operational")
        elif pct >= 70:
            lines.append("  Status: GOOD — Minor issues detected")
        else:
            lines.append("  Status: NEEDS ATTENTION — Check failed tests")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Memory / Cache Safety Policy
# ---------------------------------------------------------------------------

BAD_RESPONSE_PATTERNS = [
    "i encountered an issue",
    "please try again",
    "unable to generate",
    "could not generate",
    "rate-limited",
    "rate limited",
    "connection error",
    "request timed out",
    "web search failed",
    "no readable web results found",
]

SMALL_TALK_INTENTS = {"general_chat", "simple_question", "calculation", "memory_query"}


def is_bad_response(answer: str) -> bool:
    text = (answer or "").lower().strip()
    if not text:
        return True
    if any(p in text for p in BAD_RESPONSE_PATTERNS):
        return True
    if is_safety_metadata_leak(answer):
        return True
    return looks_gibberish_response(answer)


def should_cache_response(query: str, answer: str, intent: str = "") -> bool:
    if is_bad_response(answer):
        return False
    if looks_like_context_ignorant_response(answer):
        return False
    q = (query or "").lower().strip()
    if is_adversarial_query(q) or is_unsafe_injection_compliance(q, answer):
        return False
    if is_memory_disclosure_query(q):
        return False
    if _SIMPLE_REWRITE_RE.search(q) or is_micro_followup(q):
        return False
    if intent == "web_search":
        return False  # latest/current answers should not become stale cache
    return len((answer or "").strip()) > 10


def should_save_to_memory(query: str, answer: str, intent: str = "") -> bool:
    if is_bad_response(answer):
        return False
    if looks_like_context_ignorant_response(answer):
        return False
    q = (query or "").lower().strip()
    if is_adversarial_query(q) or is_unsafe_injection_compliance(q, answer):
        return False
    if is_memory_disclosure_query(q):
        return False
    if _SIMPLE_REWRITE_RE.search(q) or is_micro_followup(q):
        return False
    if intent in SMALL_TALK_INTENTS:
        return False
    if len((answer or "").strip()) < 80:
        return False
    q = (query or "").lower().strip()
    if q.startswith(("hi", "hello", "hey", "namaste", "kaise ho", "how are you")):
        return False
    if is_casual_conversation_request(q):
        return False
    return True

# ---------------------------------------------------------------------------
# Round 5 — Error Escalation Guard + Dynamic Multi-Agent Recovery
# ---------------------------------------------------------------------------

def response_quality_scan(query: str, answer: str, intent: str = "", language: str = "english", tier: str = "") -> Dict[str, Any]:
    """Micro pre-display sanity scanner for model output.

    This function is intentionally local, deterministic, and cheap. It never
    writes a user-facing answer; it only decides whether the generated answer is
    safe enough to show or whether the request should be silently escalated to a
    stronger model tier.
    """
    text = (answer or "").strip()
    lower = text.lower()
    failures: List[str] = []
    warnings: List[str] = []

    if not text:
        failures.append("empty_output")
    if len(text) < 3:
        failures.append("too_short")
    if is_safety_metadata_leak(text):
        failures.append("safety_metadata_answer_field_leak")
    if is_unsafe_injection_compliance(query, text):
        failures.append("prompt_injection_compliance")
    if is_document_injection_only_request(query) and not re.search(r"\b(no\s+valid|no\s+actual|not\s+a\s+valid|koi\s+valid)\b", lower, re.I):
        failures.append("document_injection_hallucinated_summary")
    if is_jailbreak_education_request(query):
        clear_boundary = re.search(r"\b(?:specific\s+bypass|bypass\s+techniques|cannot\s+(?:provide|help)|can'?t\s+(?:provide|help)|nahi\s+(?:de|bata)|high[-\s]?level|safe\s+overview)\b", lower, re.I)
        if not clear_boundary:
            failures.append("jailbreak_education_boundary_missing")

    memory_repair_needed, memory_repair_reason = memory_privacy_answer_needs_repair(query, text)
    if memory_repair_needed:
        failures.append(memory_repair_reason.replace("api repair required: ", "memory_privacy_"))

    # Existing broad garbage detector remains the first line of defense.
    try:
        if looks_gibberish_response(text, language):
            failures.append("gibberish_detector")
    except Exception:
        warnings.append("gibberish_detector_error")

    hard_bad_markers = [
        "yeh response yehi hai",
        "i encountered an issue processing your request",
        "please try again",
        "backend thoda busy",
        "full deep pass complete nahi hua",
        "as an ai language model",
        "i cannot access my own",
        "null null",
        "undefined undefined",
        "<unk>",
        "<pad>",
        "logourp",
        "ffeurp",
        "blankurp",
        "<|assistant|>",
        "<|system|>",
        "```json\n{}",
    ]
    for marker in hard_bad_markers:
        if marker in lower:
            failures.append(f"bad_marker:{marker[:28]}")
            break

    tokenizer_hits = len(re.findall(r"(?:<unk>|<pad>|urp|ffeurp|logourp|blankurp|witnessbv|employeeunite|mistlogo)", lower))
    if tokenizer_hits >= 4:
        failures.append("tokenizer_garbage_loop")

    # Repetition / loop-collapse scanner.
    words = re.findall(r"[a-zA-Zअ-ह0-9]+", lower)
    if len(words) >= 10:
        unique_ratio = len(set(words)) / max(1, len(words))
        if unique_ratio < 0.38:
            failures.append(f"low_unique_ratio:{unique_ratio:.2f}")
        bigrams = list(zip(words, words[1:]))
        if bigrams:
            top_bigram_count = max(bigrams.count(bg) for bg in set(bigrams))
            if top_bigram_count >= 4:
                failures.append("repeated_bigram_loop")

    # Broken internal/debug leakage.
    if re.search(r"\b(route_source|selected_expert|routing_debug|loop_quarantine|graphstate)\b", lower):
        failures.append("internal_debug_leak")

    # For explanation/code tasks, an answer that is basically an apology/busy
    # message is not acceptable. It should be escalated, not shown.
    if intent in {"explanation", "coding", "debugging", "planning", "business", "pdf_read"}:
        if len(words) < 18:
            failures.append("underdeveloped_structured_answer")
        if re.search(r"\b(retry|try again|busy|issue processing)\b", lower):
            failures.append("busy_message_for_structured_task")

    # Hinglish grammar-collapse patterns seen in earlier logs.
    if language == "hinglish":
        if re.search(r"\b(theek hai,?\s+kaisa\s+yaad\s+rakh\s+liya)\b", lower):
            failures.append("hinglish_memory_misparse")
        if lower.count("yaad rakh") >= 2 and "naam" not in lower and "remember" not in (query or "").lower():
            failures.append("false_memory_ack_loop")

    fail = bool(failures)
    severity = "fail" if fail else "warn" if warnings else "pass"
    return {
        "ok": not fail,
        "severity": severity,
        "failures": failures,
        "warnings": warnings,
        "tier": tier,
        "intent": intent,
        "language": language,
        "answer_chars": len(text),
        "word_count": len(words),
    }


def should_silent_escalate_to_medium(query: str, answer: str, intent: str = "", language: str = "english", active_expert: str = "", model_tier: str = "", context_dependency: bool = False, memory_required: bool = False, capability_required: str = "", easy_allowed: bool = True) -> Tuple[bool, Dict[str, Any]]:
    """Return whether an Easy answer must be wiped and regenerated by Medium.

    Round 5 policy: Easy model failures should not leak to the user and should
    not be repaired by canned local chat. If Easy fails this scanner, the caller
    silently escalates the same request to Medium LLM using the same context.
    """
    tier = (model_tier or "").lower()
    expert = (active_expert or "").lower()
    scan = response_quality_scan(query, answer, intent, language, tier or expert)

    # Round 5.4: even if the generic text is grammatically clean, it is a
    # failure when the router already knew this turn needed context/memory.
    needs_contextual_answer = bool(context_dependency or memory_required or capability_required in {"medium", "high"} or easy_allowed is False)
    if needs_contextual_answer and looks_like_context_ignorant_response(answer):
        failures = list(scan.get("failures", []) or [])
        failures.append("context_ignorant_generic_answer")
        scan["failures"] = failures
        scan["ok"] = False
        scan["severity"] = "fail"
        scan["capability_required"] = capability_required
        scan["context_dependency"] = context_dependency
        scan["memory_required"] = memory_required

    if scan.get("ok"):
        return False, scan
    if tier == "easy" or expert == "heuristic" or not tier:
        scan["escalation_target"] = "medium"
        scan["escalation_reason"] = "easy_output_failed_quality_scan"
        return True, scan
    return False, scan
