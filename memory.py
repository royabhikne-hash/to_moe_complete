"""
memory.py — TO-MoE Round 4 Cost Controller + Semantic Cache
=============================================================
Local memory layer with ChromaDB-first vector storage and a JSON fallback.
Round 4.3 prefers local sentence-transformers embeddings when installed.

Collections / buckets:
- long_term_memory: manual + selective episodic memory
- documents: simple RAG chunks
- semantic_cache: cache-assisted answer context reuse for repeated stable explanations
- maybe_buffer: low-confidence context candidates that may matter later

Design rule:
- Local memory retrieves/stores context.
- The selected LLM normally speaks.
- Semantic cache stores previous LLM answers as retrieved context only for stable,
  repeated prompts where similarity passes a high threshold.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Round 5.5 — semantic cache write guard. Mirrors the intent of
# intelligence.BAD_RESPONSE_PATTERNS without importing that module here
# (memory.py stays dependency-light and importable standalone). Any answer
# matching one of these is refused by semantic_cache_store() regardless of
# what the caller passes, so an error/rate-limit message can never persist
# as a false "cached answer" for a future unrelated query.
_CACHE_REJECT_PATTERNS = (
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
    "i was unable to generate a response",
)

try:  # Chroma is expected in the user's venv; fallback keeps app boot-safe.
    import chromadb  # type: ignore
    from chromadb.api.types import Documents, EmbeddingFunction, Embeddings  # type: ignore
    CHROMA_AVAILABLE = True
except Exception:  # pragma: no cover - environment fallback
    chromadb = None  # type: ignore
    Documents = List[str]  # type: ignore
    EmbeddingFunction = object  # type: ignore
    Embeddings = List[List[float]]  # type: ignore
    CHROMA_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:
    SentenceTransformer = None  # type: ignore
    SENTENCE_TRANSFORMERS_AVAILABLE = False


_WORD_RE = re.compile(r"[a-zA-Z0-9_अ-ह]+")


# ---------------------------------------------------------------------------
# Round 5.3.3 — Universal Affirmative Trigger Guard helpers
# ---------------------------------------------------------------------------
# These helpers intentionally do not key off TO-MoE, roadmap, code, or any
# single domain word. The trigger is conversational structure:
#   1) current prompt is a short affirmative micro-anchor (<=3 words), and
#   2) the last assistant message ended as an action/permission question.
# The router can then reset away from MicroAnchor Easy and continue at the
# previous parent tier (minimum Medium, Hard when the parent was Hard).

_AFFIRMATIVE_MICRO_RE = re.compile(
    r"^\s*(?:"
    r"yes+(?:\s+please)?|yeah+|yep+|yup+|sure+(?:\s+bhai)?|ok(?:ay)?(?:\s+bhai)?|alright|cool|fine|great|done|"
    r"go\s+ahead|proceed|continue|start|do\s+it|"
    r"haan+|han+|haa+|ha+|ji+|jee+|bilkul|theek(?:\s+hai)?|thik(?:\s+hai)?|"
    r"sahi(?:\s+hai)?|chalo|karo|kar\s+do|kar\s+dijiye|"
    r"हाँ|हा|जी|ठीक|बिल्कुल|करो|कर\s*दो"
    r")\s*[.!?।]*\s*$",
    re.I,
)

_PERMISSION_QUESTION_RE = re.compile(
    r"\b(?:"
    r"shall\s+i|should\s+i|do\s+you\s+want|want\s+me\s+to|"
    r"continue|proceed|start|ready|go\s+ahead|"
    r"karu(?:n)?|karein|kare\?|kar\s+doon|shuru|aage\s+badhein|"
    r"chalein|dekhein|check\s+karein|bolo|batao"
    r")\b",
    re.I,
)


def _guard_word_count(text: str) -> int:
    q = re.sub(r"[।!?,.]+$", "", (text or "").strip())
    q = re.sub(r"\s+", " ", q).strip()
    return len(q.split()) if q else 0


def is_affirmative_micro_anchor(text: str) -> bool:
    """True when the current prompt is a short affirmative/approval token.

    This is intentionally universal across common English/Hinglish/Hindi
    acknowledgements. It is only used together with the previous-answer end
    check, so normal short messages still use the Round 5.3 MicroAnchor path.
    """
    return 0 < _guard_word_count(text) <= 3 and bool(_AFFIRMATIVE_MICRO_RE.match(text or ""))


def _message_role(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("role", ""))
    return str(getattr(msg, "role", ""))


def _message_content(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("content", "") or "")
    return str(getattr(msg, "content", "") or "")


def _message_metadata(msg: Any) -> Dict[str, Any]:
    if isinstance(msg, dict):
        meta = msg.get("metadata", {}) or {}
        return dict(meta) if isinstance(meta, dict) else {}
    meta = getattr(msg, "metadata", {}) or {}
    return dict(meta) if isinstance(meta, dict) else {}


def _message_expert(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("expert_used", "") or "")
    return str(getattr(msg, "expert_used", "") or "")


def assistant_asked_action_permission(text: str) -> bool:
    """Detect whether the previous assistant answer ended as an action ask.

    Primary signal: final sentence ends with a question mark. Secondary signal:
    universal permission/continuation phrasing, not domain-specific roadmap/code
    vocabulary.
    """
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t:
        return False
    tail = t[-260:]
    if tail.rstrip().endswith(("?", "؟")):
        return True
    return bool(_PERMISSION_QUESTION_RE.search(tail))


def _tier_rank(tier: str) -> int:
    return {"easy": 1, "medium": 2, "hard": 3}.get((tier or "").lower(), 0)


def _infer_tier_from_message(msg: Any) -> str:
    meta = _message_metadata(msg)
    for key in ("affirmative_parent_tier", "parent_tier", "model_tier", "tier"):
        tier = str(meta.get(key, "") or "").lower()
        if tier in {"medium", "hard"}:
            return tier
    expert = _message_expert(msg).lower()
    if "temporal" in expert or "hard" in expert:
        return "hard"
    if "symbolic" in expert or "medium" in expert:
        return "medium"
    # Affirmative trigger is only for continuing a prior action. Never allow it
    # to stay Easy; minimum parent reset is Medium.
    return "medium"


def _find_parent_tier(history: List[Any], before_index: int) -> str:
    """Find the last substantive parent tier before a micro/permission answer."""
    best = "medium"
    for msg in reversed(history[:before_index]):
        if _message_role(msg) != "assistant":
            continue
        meta = _message_metadata(msg)
        # Skip tiny micro-anchor acknowledgements when searching the parent.
        if meta.get("micro_anchor_gate") and not meta.get("affirmative_parent_tier"):
            continue
        tier = _infer_tier_from_message(msg)
        if tier == "hard":
            return "hard"
        if tier == "medium":
            best = "medium"
            break
    return best


def _compact_parent_summary(text: str, max_chars: int = 420) -> str:
    t = re.sub(r"```.*?```", "", text or "", flags=re.S)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > max_chars:
        t = t[: max_chars - 3].rstrip() + "..."
    return t


def detect_affirmative_trigger_guard(user_text: str, conversation_history: List[Any]) -> Dict[str, Any]:
    """Return guard metadata for short affirmative answers to action questions.

    Active only when:
      - user_text is <=3 words and affirmative/approval-like; and
      - the immediately previous assistant answer ended with a question mark or
        permission/continuation ask.
    """
    if not is_affirmative_micro_anchor(user_text):
        return {"active": False}

    history = list(conversation_history or [])
    last_idx = -1
    last_msg = None
    for i in range(len(history) - 1, -1, -1):
        if _message_role(history[i]) == "assistant":
            last_idx = i
            last_msg = history[i]
            break
    if last_msg is None:
        return {"active": False}

    last_text = _message_content(last_msg)
    if not assistant_asked_action_permission(last_text):
        return {"active": False}

    meta = _message_metadata(last_msg)
    parent_tier = str(meta.get("affirmative_parent_tier", meta.get("parent_tier", "")) or "").lower()
    if parent_tier not in {"medium", "hard"}:
        parent_tier = _find_parent_tier(history, before_index=last_idx)
    if parent_tier not in {"medium", "hard"}:
        parent_tier = "medium"

    return {
        "active": True,
        "parent_tier": parent_tier,
        "parent_expert": "temporal" if parent_tier == "hard" else "symbolic",
        "trigger_reason": "short affirmative response to previous action/permission question",
        "previous_assistant_question": _compact_parent_summary(last_text),
        "parent_summary": _compact_parent_summary(str(meta.get("micro_anchor_summary", "") or last_text)),
    }


def _tokens(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text or "") if len(w) > 1}


def _lexical_score(query: str, doc: str) -> float:
    q = _tokens(query)
    d = _tokens(doc)
    if not q or not d:
        return 0.0
    overlap = len(q & d)
    if overlap == 0:
        return 0.0
    coverage = overlap / max(1, len(q))
    jaccard = overlap / max(1, len(q | d))
    phrase_bonus = 0.12 if query.lower().strip() and query.lower().strip() in (doc or "").lower() else 0.0
    return min(1.0, (0.70 * coverage) + (0.30 * jaccard) + phrase_bonus)


def _chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> List[str]:
    text = re.sub(r"\r\n?", "\n", text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks




_CACHE_STRUCTURAL_RE = re.compile(
    r"\b(architecture|system design|workflow|pipeline|router|routing|cache|semantic|chromadb|"
    r"langgraph|implementation|code|class|function|api|database|schema|scalability|fallback|"
    r"quarantine|quality guard|token|cost controller|step\s*by\s*step|deep|detail|detailed)\b|"
    r"```|\|\s*[-:]+\s*\|",
    re.I,
)

_CACHE_CASUAL_RE = re.compile(
    r"\b(hi|hello|kaisa|kaise|haal|thanks|thank you|shukriya|naam kya|who are you|what your name)\b",
    re.I,
)


def _extract_cached_answer_from_doc(doc: str, fallback: str = "") -> str:
    """Recover the full cached answer from the Chroma document body.

    Chroma metadata strings are intentionally capped by _safe_metadata, so the
    full answer must be recoverable from the document text. This keeps cache
    retrieval useful without overloading metadata.
    """
    doc = doc or ""
    marker = "Cached answer:\n"
    if marker in doc:
        return doc.split(marker, 1)[1].strip()
    return (doc or fallback).strip()


def _classify_semantic_cache_route(query: str, answer: str, metadata: Optional[Dict[str, Any]] = None) -> Tuple[str, str, str]:
    """Choose the cheapest safe LLM tier for a semantic-cache hit.

    Critical Round 4.2 rule:
    - cache hit does NOT blindly go to Easy.
    - cached medium/hard/structural answers route to Medium LLM so cheap models
      do not crash on heavy architecture/code context.
    - Easy is reserved for truly casual/simple cached memories.
    """
    meta = metadata or {}
    original_tier = str(meta.get("tier") or meta.get("original_tier") or meta.get("source_tier") or "").lower()
    expert = str(meta.get("expert") or "").lower()
    intent = str(meta.get("intent") or "").lower()
    combo = f"{query}\n{answer}"
    answer_len = len(answer or "")
    structural = bool(_CACHE_STRUCTURAL_RE.search(combo or ""))
    line_heavy = (answer or "").count("\n") >= 8
    long_answer = answer_len >= 1200

    if original_tier in {"medium", "hard"} or expert in {"symbolic", "temporal"}:
        return "medium", "source cache was produced by medium/hard expert", "source-tier"
    if structural or line_heavy or long_answer:
        return "medium", "cached context is structural/heavy; Easy LLM is unsafe", "structural-heavy"
    if intent in {"coding", "planning", "business", "explanation"} and answer_len >= 700:
        return "medium", "cached explanation/code/planning context needs Medium LLM", "intent-heavy"
    if intent in {"general_chat", "simple_question"} and answer_len <= 900 and _CACHE_CASUAL_RE.search(combo or ""):
        return "easy", "cached context is casual/simple; Easy LLM is safe", "casual-simple"
    return "medium", "quality-first default for semantic-cache hits", "quality-default"


def _make_cache_context_snippet(answer: str, route_tier: str) -> str:
    """Bound cache context before prompt injection.

    Medium can handle richer cached context than Easy, but we still do not dump
    unlimited old architecture text into the prompt.
    """
    cleaned = re.sub(r"\n{3,}", "\n\n", (answer or "").strip())
    limit = 2200 if route_tier == "medium" else 900
    if len(cleaned) <= limit:
        return cleaned
    head = cleaned[: int(limit * 0.72)].rstrip()
    tail = cleaned[-int(limit * 0.18):].lstrip()
    return f"{head}\n\n[...cached context compressed for prompt budget...]\n\n{tail}"

def _safe_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in (metadata or {}).items():
        key = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(k)).strip("_")[:60]
        if not key:
            continue
        if v is None:
            continue
        if isinstance(v, (str, int, float, bool)):
            out[key] = v if not isinstance(v, str) else v[:900]
        else:
            out[key] = json.dumps(v, ensure_ascii=False)[:900]
    return out


class LocalSentenceTransformerEmbeddingFunction(EmbeddingFunction):  # type: ignore[misc]
    """Chroma embedding function using a lightweight local sentence-transformer.

    First run may download the open-source model. After the model is cached,
    embedding generation is local and network-free. If model loading fails, the
    MemOS initializer falls back to OfflineHashEmbeddingFunction.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", cache_dir: str = "./memos_store/embedding_models") -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model: Any = None

    def name(self) -> str:
        return "sentence_transformer_" + re.sub(r"[^a-zA-Z0-9]+", "_", self.model_name).strip("_")

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        if not SENTENCE_TRANSFORMERS_AVAILABLE or SentenceTransformer is None:
            raise RuntimeError("sentence-transformers is not installed")
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
        self._model = SentenceTransformer(self.model_name, cache_folder=self.cache_dir)
        return self._model

    def __call__(self, input: Documents) -> Embeddings:  # type: ignore[override]
        model = self._load()
        vectors = model.encode(list(input), normalize_embeddings=True, show_progress_bar=False)
        if hasattr(vectors, "tolist"):
            vectors = vectors.tolist()
        return [[float(x) for x in row] for row in vectors]


class OfflineHashEmbeddingFunction(EmbeddingFunction):  # type: ignore[misc]
    """Small deterministic embedding function for local Chroma.

    This is intentionally dependency-light: no torch, no HF model download.
    It gives approximate semantic/lexical similarity good enough for a local
    prototype and combines well with a lexical guard before cache hits.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def name(self) -> str:
        return f"offline_hash_embedding_{self.dim}d_v2"

    def __call__(self, input: Documents) -> Embeddings:  # type: ignore[override]
        return [self._embed(text) for text in input]

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[\wअ-ह]+", (text or "").lower())
        if not tokens:
            return vec
        for token in tokens:
            # Word + light bi-gram style features improve paraphrase-ish overlap.
            features = [token]
            if len(token) > 5:
                features.extend([token[:4], token[-4:]])
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                value = int.from_bytes(digest, "big")
                idx = value % self.dim
                sign = 1.0 if ((value >> 8) & 1) == 0 else -1.0
                vec[idx] += sign
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec



# ---------------------------------------------------------------------------
# Round 4.2 — Cache assist routing policy
# ---------------------------------------------------------------------------

_CACHE_HEAVY_RE = re.compile(
    r"\b(architecture|system design|router|routing|langgraph|chromadb|vector|cache|rag|"
    r"algorithm|binary search|eigenvalue|matrix|traceback|debug|code|python|javascript|"
    r"class|function|def |import |api|database|schema|workflow|pipeline|module|"
    r"cost controller|semantic cache|memory core|context persistence|implementation|"
    r"step[- ]by[- ]step|deep|explain|samjhao|plan|roadmap)\b",
    re.I,
)

_CACHE_CASUAL_RE = re.compile(
    r"\b(hi|hello|kaisa|kaise|haal|how are you|thanks|thank you|ok|accha|theek|"
    r"naam kya|what your name|who am i|kon hai|kaun hai)\b",
    re.I,
)


def _cache_assist_tier(query: str, answer: str, meta: Dict[str, Any]) -> tuple[str, str]:
    """Decide which LLM tier should speak when a semantic-cache hit is injected.

    Cache never returns the final answer directly. It only provides retrieved
    context. However, a heavy cached architecture/code answer can overload a
    tiny/easy model, so Round 4.2 adaptively chooses the speaking tier:

    - easy only for casual/simple cached memories
    - medium for structural/deep/coding/architecture cached context
    - hard source memories are downgraded to medium, not easy, to save cost
      without destroying quality.
    """
    q = query or ""
    a = answer or ""
    source_tier = str(meta.get("tier", "") or "").lower()
    source_expert = str(meta.get("expert", "") or "").lower()
    source_intent = str(meta.get("intent", "") or "").lower()
    combined = f"{q}\n{a[:2500]}"

    if source_tier in {"hard", "medium"} or source_expert in {"temporal", "symbolic"}:
        return "medium", f"source cache was {source_tier or source_expert}; use Medium LLM, not Easy"

    if len(a) > 1200 or _CACHE_HEAVY_RE.search(combined):
        return "medium", "cached context is structural/deep/heavy; use Medium LLM"

    if source_intent in {"general_chat", "simple_question"} or (len(a) < 900 and _CACHE_CASUAL_RE.search(combined)):
        return "easy", "cached context is casual/simple; Easy LLM is enough"

    # Safe default: if unsure, medium preserves quality.
    return "medium", "cache complexity unclear; default to Medium for quality"

class MemOS:
    """Local memory + ChromaDB semantic cache.

    Public compatibility methods from earlier rounds are preserved:
      update, read, remember, list_memories, delete_memory, count, clear,
      ingest_file, rag_search, list_documents, clear_documents,
      add_short_term, read_short_term.

    Round 4 methods:
      semantic_cache_lookup, semantic_cache_store, semantic_cache_count,
      clear_semantic_cache, maybe_buffer_add, maybe_buffer_search,
      maybe_buffer_count, clear_maybe_buffer, cost_controller_status.
    """

    def __init__(
        self,
        persist_directory: str = "./memos_store",
        collection_name: str = "to_moe_memory",
        top_k: int = 3,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self._top_k = top_k
        self._short_term: List[str] = []
        self._json_path = self.persist_directory / "round4_memory_store.json"
        self._embedding_model_name = os.getenv("TO_MOE_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self._embedding_cache_dir = os.getenv("TO_MOE_EMBEDDING_CACHE_DIR", str(self.persist_directory / "embedding_models"))
        self._embedding_backend = "hash"
        if os.getenv("TO_MOE_USE_SENTENCE_TRANSFORMERS", "1").strip().lower() not in {"0", "false", "off", "no"} and SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self._ef = LocalSentenceTransformerEmbeddingFunction(self._embedding_model_name, self._embedding_cache_dir)
                # Do a tiny lazy-load smoke test only when Chroma is available below.
                self._embedding_backend = "sentence-transformers"
            except Exception:
                self._ef = OfflineHashEmbeddingFunction(dim=384)
                self._embedding_backend = "hash"
        else:
            self._ef = OfflineHashEmbeddingFunction(dim=384)

        # Smoke test before Chroma collection creation. If the local model is
        # not downloaded yet or cannot load, keep boot safe by falling back to
        # the deterministic hash embedding.
        if self._embedding_backend == "sentence-transformers":
            try:
                _ = self._ef(["embedding smoke test"])
            except Exception:
                self._ef = OfflineHashEmbeddingFunction(dim=384)
                self._embedding_backend = "hash"

        self._use_chroma = False
        self._json: Dict[str, List[Dict[str, Any]]] = {
            "manual": [],
            "episodic": [],
            "documents": [],
            "semantic_cache": [],
            "maybe_buffer": [],
        }

        if CHROMA_AVAILABLE:
            try:
                self._client = chromadb.PersistentClient(path=str(self.persist_directory))  # type: ignore[union-attr]
                suffix = "_sbert_v1" if self._embedding_backend == "sentence-transformers" else "_hash_v1"
                self._memory_collection_name = collection_name + suffix
                self._documents_collection_name = "to_moe_documents" + suffix
                self._semantic_cache_collection_name = "to_moe_semantic_cache" + suffix
                self._maybe_buffer_collection_name = "to_moe_maybe_important_buffer" + suffix
                self._memory = self._client.get_or_create_collection(
                    name=self._memory_collection_name,
                    embedding_function=self._ef,
                    metadata={"hnsw:space": "cosine", "embedding_backend": self._embedding_backend},
                )
                self._documents = self._client.get_or_create_collection(
                    name=self._documents_collection_name,
                    embedding_function=self._ef,
                    metadata={"hnsw:space": "cosine", "embedding_backend": self._embedding_backend},
                )
                self._semantic_cache = self._client.get_or_create_collection(
                    name=self._semantic_cache_collection_name,
                    embedding_function=self._ef,
                    metadata={"hnsw:space": "cosine", "embedding_backend": self._embedding_backend},
                )
                self._maybe_buffer = self._client.get_or_create_collection(
                    name=self._maybe_buffer_collection_name,
                    embedding_function=self._ef,
                    metadata={"hnsw:space": "cosine", "embedding_backend": self._embedding_backend},
                )
                self._use_chroma = True
            except Exception:
                self._use_chroma = False

        if not self._use_chroma:
            self._load_json()

    # ------------------------------------------------------------------
    # JSON fallback
    # ------------------------------------------------------------------

    def _load_json(self) -> None:
        if not self._json_path.exists():
            self._save_json()
            return
        try:
            raw = json.loads(self._json_path.read_text(encoding="utf-8"))
            for key in self._json:
                self._json[key] = raw.get(key, []) or []
        except Exception:
            self._save_json()

    def _save_json(self) -> None:
        tmp = self._json_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._json, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._json_path)

    def _json_add(self, bucket: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        norm = re.sub(r"\s+", " ", text.lower()).strip()
        for item in self._json.get(bucket, []):
            old = re.sub(r"\s+", " ", item.get("text", "").lower()).strip()
            if old == norm or _lexical_score(text[:220], item.get("text", "")) > 0.97:
                return str(item.get("id", ""))
        doc_id = str(uuid.uuid4())
        self._json.setdefault(bucket, []).append({
            "id": doc_id,
            "text": text,
            "metadata": _safe_metadata(metadata),
            "created_at": time.time(),
        })
        self._save_json()
        return doc_id

    def _chroma_add(self, collection: Any, document: str, metadata: Optional[Dict[str, Any]] = None, doc_id: Optional[str] = None) -> str:
        """Add a document to a Chroma collection, skipping near-duplicates.

        Round 5.5: previously only the JSON fallback path (_json_add)
        deduplicated writes. The Chroma path — which is the normal
        production path whenever the embedding model is available — had
        no such check, so repeated similar Q&A pairs silently accumulated
        as separate entries. Over many sessions this dilutes retrieval:
        read() would return several near-identical rows instead of one
        clean one, wasting the top_k budget and prompt tokens.

        This check is intentionally cheap: it only compares against the
        collection's own nearest-neighbour query result (already O(log n)
        via the vector index), not a full table scan.
        """
        text = (document or "").strip()
        if not text:
            return ""
        try:
            count = collection.count()
        except Exception:
            count = 0
        if count > 0:
            try:
                existing = self._query_collection(collection, text[:220], top_k=1)
                if existing:
                    top = existing[0]
                    if float(top.get("score", 0.0)) > 0.95:
                        return str(top.get("id", "") or "")
            except Exception:
                pass  # If the dedup check itself fails, fall through to a normal write.
        doc_id = doc_id or str(uuid.uuid4())
        collection.add(documents=[text], metadatas=[_safe_metadata(metadata)], ids=[doc_id])
        return doc_id

    def _query_collection(self, collection: Any, query: str, top_k: int) -> List[Dict[str, Any]]:
        if not query or not query.strip():
            return []
        count = collection.count()
        if count <= 0:
            return []
        results = collection.query(query_texts=[query], n_results=min(top_k, count))
        docs = (results.get("documents") or [[]])[0] or []
        ids = (results.get("ids") or [[]])[0] or []
        metas = (results.get("metadatas") or [[]])[0] or []
        distances = (results.get("distances") or [[]])[0] or []
        rows: List[Dict[str, Any]] = []
        for i, doc in enumerate(docs):
            dist = float(distances[i]) if i < len(distances) and distances[i] is not None else 1.0
            vector_similarity = max(0.0, min(1.0, 1.0 - dist))
            lex = _lexical_score(query, doc)
            # Hybrid score protects against weak hash embedding false positives.
            score = max(vector_similarity, lex) if lex > 0.18 else (0.65 * vector_similarity + 0.35 * lex)
            rows.append({
                "id": ids[i] if i < len(ids) else "",
                "document": doc,
                "metadata": metas[i] if i < len(metas) and metas[i] else {},
                "distance": dist,
                "vector_similarity": vector_similarity,
                "lexical_score": lex,
                "score": score,
            })
        rows.sort(key=lambda x: float(x.get("score", 0.0)), reverse=True)
        return rows

    # ------------------------------------------------------------------
    # Long-term memory
    # ------------------------------------------------------------------

    def update(self, text: str, important: bool = False) -> None:
        text = (text or "").strip()
        if not text:
            return
        meta = {"type": "episodic", "important": bool(important), "created_at": int(time.time())}
        if self._use_chroma:
            self._chroma_add(self._memory, text, meta)
        else:
            self._json_add("episodic", text, meta)

    def remember(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        meta = {"type": "manual", "important": True, "created_at": int(time.time())}
        if self._use_chroma:
            self._chroma_add(self._memory, text, meta)
        else:
            self._json_add("manual", text, meta)

    def read(self, query: str, top_k: Optional[int] = None) -> str:
        k = top_k or self._top_k
        if self._use_chroma:
            rows = [r for r in self._query_collection(self._memory, query, k) if float(r.get("score", 0.0)) >= 0.18]
            parts = []
            for r in rows[:k]:
                label = "Manual memory" if (r.get("metadata") or {}).get("type") == "manual" else "Memory"
                parts.append(f"{label} [score {float(r.get('score', 0.0)):.2f}]: {r.get('document', '')}")
            return "\n---\n".join(parts)
        candidates: List[Tuple[float, str, str]] = []
        for bucket in ("manual", "episodic"):
            for item in self._json.get(bucket, []):
                s = _lexical_score(query, item.get("text", ""))
                if bucket == "manual":
                    s += 0.08
                if s > 0.18:
                    candidates.append((s, "Manual memory" if bucket == "manual" else "Memory", item.get("text", "")))
        candidates.sort(key=lambda x: x[0], reverse=True)
        return "\n---\n".join(f"{label} [score {s:.2f}]: {text}" for s, label, text in candidates[:k])

    def list_memories(self) -> List[Tuple[int, str]]:
        if self._use_chroma:
            count = self._memory.count()
            if count <= 0:
                return []
            data = self._memory.get(limit=min(500, count), include=["documents", "metadatas"])
            docs = data.get("documents") or []
            metas = data.get("metadatas") or []
            rows = []
            for doc, meta in zip(docs, metas):
                if (meta or {}).get("type") == "manual":
                    rows.append(doc)
            return [(i + 1, text) for i, text in enumerate(rows)]
        return [(i + 1, item.get("text", "")) for i, item in enumerate(self._json.get("manual", []))]

    def delete_memory(self, index: int) -> bool:
        if self._use_chroma:
            count = self._memory.count()
            if count <= 0:
                return False
            data = self._memory.get(limit=min(500, count), include=["metadatas"])
            ids = data.get("ids") or []
            metas = data.get("metadatas") or []
            manual_ids = [doc_id for doc_id, meta in zip(ids, metas) if (meta or {}).get("type") == "manual"]
            if 1 <= index <= len(manual_ids):
                self._memory.delete(ids=[manual_ids[index - 1]])
                return True
            return False
        items = self._json.get("manual", [])
        if 1 <= index <= len(items):
            del items[index - 1]
            self._save_json()
            return True
        return False

    def count(self) -> int:
        if self._use_chroma:
            return self._memory.count() + self._documents.count() + self._semantic_cache.count() + self._maybe_buffer.count()
        return sum(len(self._json.get(k, [])) for k in self._json)

    def clear(self) -> None:
        self._short_term = []
        if self._use_chroma:
            names = [
                getattr(self, "_memory_collection_name", "to_moe_memory"),
                getattr(self, "_documents_collection_name", "to_moe_documents"),
                getattr(self, "_semantic_cache_collection_name", "to_moe_semantic_cache"),
                getattr(self, "_maybe_buffer_collection_name", "to_moe_maybe_important_buffer"),
            ]
            for name in names:
                try:
                    self._client.delete_collection(name=name)
                except Exception:
                    pass
            # Recreate by reinitializing in-place.
            self.__init__(persist_directory=str(self.persist_directory), top_k=self._top_k)
        else:
            for key in self._json:
                self._json[key] = []
            self._save_json()

    # ------------------------------------------------------------------
    # Short-term memory
    # ------------------------------------------------------------------

    def add_short_term(self, text: str) -> None:
        text = (text or "").strip()
        if text:
            self._short_term.append(text)
            self._short_term = self._short_term[-20:]

    def read_short_term(self, query: str, top_k: int = 3) -> str:
        scored = sorted(((_lexical_score(query, x), x) for x in self._short_term), reverse=True)
        return "\n---\n".join(x for s, x in scored[:top_k] if s > 0.18)

    # ------------------------------------------------------------------
    # RAG document store
    # ------------------------------------------------------------------

    def ingest_file(self, path: str) -> Tuple[bool, str]:
        p = Path(path.strip().strip('"'))
        if not p.exists():
            return False, f"File not found: {p}"
        if not p.is_file():
            return False, f"Not a file: {p}"
        if p.suffix.lower() not in {".txt", ".md", ".py", ".json", ".csv", ".log"}:
            return False, "Supported files: .txt, .md, .py, .json, .csv, .log"
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            return False, f"Could not read file: {e}"
        chunks = _chunk_text(text)
        if not chunks:
            return False, "File was empty."
        added = 0
        for i, chunk in enumerate(chunks, 1):
            meta = {"type": "document", "source": str(p), "chunk": i, "chunks": len(chunks), "created_at": int(time.time())}
            if self._use_chroma:
                self._chroma_add(self._documents, chunk, meta)
                added += 1
            else:
                before = len(self._json.get("documents", []))
                self._json_add("documents", chunk, meta)
                after = len(self._json.get("documents", []))
                if after > before:
                    added += 1
        return True, f"Ingested {added}/{len(chunks)} chunks from {p.name}."

    def rag_search(self, query: str, top_k: int = 4) -> str:
        if self._use_chroma:
            rows = [r for r in self._query_collection(self._documents, query, top_k) if float(r.get("score", 0.0)) > 0.12]
            parts = []
            for r in rows[:top_k]:
                meta = r.get("metadata") or {}
                source = os.path.basename(str(meta.get("source", "document")))
                chunk = meta.get("chunk", "?")
                text = str(r.get("document", ""))[:900]
                parts.append(f"[Source: {source} | chunk {chunk} | score {float(r.get('score', 0.0)):.2f}]\n{text}")
            return "\n---\n".join(parts)
        candidates = []
        for item in self._json.get("documents", []):
            s = _lexical_score(query, item.get("text", ""))
            if s > 0.12:
                candidates.append((s, item))
        candidates.sort(key=lambda x: x[0], reverse=True)
        parts = []
        for s, item in candidates[:top_k]:
            meta = item.get("metadata", {})
            source = os.path.basename(meta.get("source", "document"))
            chunk = meta.get("chunk", "?")
            parts.append(f"[Source: {source} | chunk {chunk} | score {s:.2f}]\n{item.get('text', '')[:900]}")
        return "\n---\n".join(parts)

    def list_documents(self) -> List[Tuple[str, int]]:
        counts: Dict[str, int] = {}
        if self._use_chroma:
            count = self._documents.count()
            if count <= 0:
                return []
            data = self._documents.get(limit=min(5000, count), include=["metadatas"])
            for meta in data.get("metadatas") or []:
                source = (meta or {}).get("source", "document")
                counts[str(source)] = counts.get(str(source), 0) + 1
            return sorted(counts.items())
        for item in self._json.get("documents", []):
            source = item.get("metadata", {}).get("source", "document")
            counts[source] = counts.get(source, 0) + 1
        return sorted(counts.items())

    def clear_documents(self) -> None:
        if self._use_chroma:
            try:
                self._client.delete_collection(name=getattr(self, "_documents_collection_name", "to_moe_documents"))
            except Exception:
                pass
            self._documents = self._client.get_or_create_collection(
                name=getattr(self, "_documents_collection_name", "to_moe_documents"), embedding_function=self._ef, metadata={"hnsw:space": "cosine", "embedding_backend": self._embedding_backend}
            )
        else:
            self._json["documents"] = []
            self._save_json()

    # ------------------------------------------------------------------
    # Round 4 — Semantic Cache Gateway
    # ------------------------------------------------------------------

    def semantic_cache_lookup(self, query: str, threshold: float = 0.88, top_k: int = 3) -> Optional[Dict[str, Any]]:
        """Return cache metadata/context when query similarity is high enough.

        Round 4.2 keeps the cache as context-assist only. This method now also
        returns a cache_route_tier so the router can choose Medium for heavy
        cached architecture/code explanations instead of blindly using Easy.
        """
        if not query or not query.strip():
            return None
        rows: List[Dict[str, Any]] = []
        if self._use_chroma:
            rows = self._query_collection(self._semantic_cache, query, top_k)
        else:
            scored = []
            for item in self._json.get("semantic_cache", []):
                text = item.get("text", "")
                meta = item.get("metadata", {}) or {}
                composite = f"{meta.get('query', '')}\n{text}"
                s = _lexical_score(query, composite)
                scored.append({"id": item.get("id", ""), "document": text, "metadata": meta, "score": s, "lexical_score": s, "vector_similarity": s})
            rows = sorted(scored, key=lambda x: float(x.get("score", 0)), reverse=True)[:top_k]
        if not rows:
            return None
        best = rows[0]
        score = float(best.get("score", 0.0) or 0.0)
        lex = float(best.get("lexical_score", 0.0) or 0.0)
        # High vector score alone is not enough with hash embeddings. Require
        # either threshold pass OR strong lexical overlap for near-repeat prompts.
        if score < threshold and lex < max(0.62, threshold - 0.18):
            return None
        meta = best.get("metadata") or {}
        doc = str(best.get("document") or "")
        answer = _extract_cached_answer_from_doc(doc, str(meta.get("answer") or ""))
        if not answer:
            return None

        route_tier = str(meta.get("cache_route_tier") or "").lower().strip()
        policy_reason = str(meta.get("cache_policy_reason") or "").strip()
        complexity = str(meta.get("cache_complexity") or "").strip()
        if route_tier not in {"easy", "medium"}:
            route_tier, policy_reason, complexity = _classify_semantic_cache_route(
                str(meta.get("query") or query), answer, meta
            )
        original_tier = str(meta.get("original_tier") or meta.get("source_tier") or meta.get("tier") or "").lower()
        # Always rebuild from the recovered full answer. Chroma metadata strings
        # are capped, so stored cache_context_snippet may be truncated.
        context_snippet = _make_cache_context_snippet(answer, route_tier)

        return {
            "id": best.get("id", ""),
            "score": score,
            "lexical_score": lex,
            "vector_similarity": float(best.get("vector_similarity", 0.0) or 0.0),
            "query": meta.get("query", ""),
            "answer": answer,
            "context_snippet": context_snippet,
            "intent": meta.get("intent", ""),
            "expert": meta.get("expert", ""),
            "tier": original_tier or meta.get("tier", ""),
            "original_tier": original_tier,
            "cache_route_tier": route_tier,
            "assist_tier": route_tier,
            "cache_policy_reason": policy_reason,
            "assist_reason": policy_reason,
            "cache_complexity": complexity,
            "answer_char_count": int(meta.get("answer_char_count", len(answer)) or len(answer)),
            "created_at": meta.get("created_at", 0),
            "estimated_tokens_saved": int(meta.get("estimated_tokens_saved", 0) or 0),
            "source": "semantic_cache",
        }

    def semantic_cache_store(self, query: str, answer: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        query = re.sub(r"\s+", " ", (query or "").strip())
        answer = (answer or "").strip()
        if not query or not answer:
            return False
        # Round 5.5 defense-in-depth: reject obviously broken/error-pattern
        # answers even if a future caller forgets to run should_save_to_memory
        # first. This mirrors the BAD_RESPONSE_PATTERNS check in main.py so
        # a rate-limit/error message can never be served back as a cached
        # "answer" to a future, unrelated question with a similar query shape.
        answer_low = answer.lower()
        if len(answer) < 20 or any(p in answer_low for p in _CACHE_REJECT_PATTERNS):
            return False
        meta = dict(metadata or {})
        route_tier, policy_reason, complexity = _classify_semantic_cache_route(query, answer, meta)
        original_tier = str(meta.get("tier") or meta.get("original_tier") or meta.get("source_tier") or "").lower()
        meta.update({
            "type": "semantic_cache",
            "query": query[:700],
            "answer": answer[:5000],
            "answer_char_count": len(answer),
            "original_tier": original_tier,
            "source_tier": original_tier,
            "cache_route_tier": route_tier,
            "assist_tier": route_tier,
            "cache_policy_reason": policy_reason,
            "assist_reason": policy_reason,
            "cache_complexity": complexity,
            "cache_context_snippet": _make_cache_context_snippet(answer, route_tier),
            "created_at": int(time.time()),
            "estimated_tokens_saved": max(1, int((len(query) + len(answer)) / 4)),
        })
        doc = f"Cached prompt: {query}\n\nCached answer:\n{answer[:5000]}"
        if self._use_chroma:
            self._chroma_add(self._semantic_cache, doc, meta)
        else:
            self._json_add("semantic_cache", answer[:5000], meta)
        return True

    def semantic_cache_count(self) -> int:
        if self._use_chroma:
            return self._semantic_cache.count()
        return len(self._json.get("semantic_cache", []))

    def clear_semantic_cache(self) -> None:
        if self._use_chroma:
            try:
                self._client.delete_collection(name=getattr(self, "_semantic_cache_collection_name", "to_moe_semantic_cache"))
            except Exception:
                pass
            self._semantic_cache = self._client.get_or_create_collection(
                name=getattr(self, "_semantic_cache_collection_name", "to_moe_semantic_cache"), embedding_function=self._ef, metadata={"hnsw:space": "cosine", "embedding_backend": self._embedding_backend}
            )
        else:
            self._json["semantic_cache"] = []
            self._save_json()

    # ------------------------------------------------------------------
    # Round 4 — Maybe Important Buffer
    # ------------------------------------------------------------------

    def maybe_buffer_add(self, text: str, reason: str = "candidate", confidence: float = 0.45, metadata: Optional[Dict[str, Any]] = None) -> bool:
        text = re.sub(r"\s+", " ", (text or "").strip())
        if not text:
            return False
        meta = dict(metadata or {})
        meta.update({
            "type": "maybe_important",
            "reason": reason[:180],
            "confidence": float(max(0.0, min(1.0, confidence))),
            "created_at": int(time.time()),
            "needs_confirmation": bool(meta.get("needs_confirmation", True)),
        })
        doc = f"Maybe-important context candidate: {text}\nReason: {reason}"
        if self._use_chroma:
            self._chroma_add(self._maybe_buffer, doc, meta)
        else:
            self._json_add("maybe_buffer", text, meta)
        return True

    def maybe_buffer_search(self, query: str, threshold: float = 0.60, top_k: int = 5) -> str:
        if self._use_chroma:
            rows = [r for r in self._query_collection(self._maybe_buffer, query, top_k) if float(r.get("score", 0.0)) >= threshold]
            return "\n---\n".join(
                f"[maybe score {float(r.get('score', 0.0)):.2f} | confidence {(r.get('metadata') or {}).get('confidence', '?')}]\n{r.get('document', '')}"
                for r in rows[:top_k]
            )
        scored = []
        for item in self._json.get("maybe_buffer", []):
            s = _lexical_score(query, item.get("text", ""))
            if s >= threshold:
                scored.append((s, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return "\n---\n".join(f"[maybe score {s:.2f}]\n{item.get('text', '')}" for s, item in scored[:top_k])

    def maybe_buffer_count(self) -> int:
        if self._use_chroma:
            return self._maybe_buffer.count()
        return len(self._json.get("maybe_buffer", []))

    def clear_maybe_buffer(self) -> None:
        if self._use_chroma:
            try:
                self._client.delete_collection(name=getattr(self, "_maybe_buffer_collection_name", "to_moe_maybe_important_buffer"))
            except Exception:
                pass
            self._maybe_buffer = self._client.get_or_create_collection(
                name=getattr(self, "_maybe_buffer_collection_name", "to_moe_maybe_important_buffer"), embedding_function=self._ef, metadata={"hnsw:space": "cosine", "embedding_backend": self._embedding_backend}
            )
        else:
            self._json["maybe_buffer"] = []
            self._save_json()

    def cost_controller_status(self) -> str:
        backend = "ChromaDB" if self._use_chroma else "JSON fallback"
        return "\n".join([
            "Round 4.3 Cost Controller Status",
            "=" * 50,
            f"Backend                 : {backend}",
            f"Embedding backend       : {getattr(self, '_embedding_backend', 'unknown')}",
            f"Embedding model         : {getattr(self, '_embedding_model_name', 'unknown')}",
            f"Memory records          : {self.count()}",
            f"Semantic cache entries  : {self.semantic_cache_count()}",
            f"Maybe buffer entries    : {self.maybe_buffer_count()}",
            f"Documents               : {len(self.list_documents())}",
            "Semantic threshold      : default 0.88",
            "Final local return      : OFF (cache only assists selected LLM)",
        ])
