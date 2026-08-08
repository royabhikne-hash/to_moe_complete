"""
pipeline.py — TO-MoE V2.0 Full AGI-Style Pipeline
====================================================
Missing pipeline steps:
  - Web Context Retriever  (web search simulation)
  - Goal Context Manager   (inject active goals)
  - Risk Analyzer          (safe tool check)
  - Tool Planner           (decide which tools to use)
  - Safe Tool Executor     (execute with confirmation)
  - Self-Correction        (verify + retry if weak)
  - Evaluation Score       (rate every response 1-10)
"""

from __future__ import annotations

import html
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import requests
from urllib.parse import urlparse
from urllib import robotparser
from bs4 import BeautifulSoup

from typing import Iterable
import os
from llm_factory import get_llm
from langchain_core.messages import HumanMessage, SystemMessage


# ---------------------------------------------------------------------------
# Risk Analyzer
# ---------------------------------------------------------------------------

# Risk levels:
# 0 = safe (calculator, memory read, stats)
# 1 = low  (read files, inspect code)
# 2 = medium (create/edit files) — needs confirmation
# 3 = high (web calls, API calls) — needs confirmation
# 4 = blocked (delete files, payments, emails) — never auto

BLOCKED_PATTERNS = [
    r"\b(delete all|rm -rf|format|wipe|destroy)\b",
    r"\b(send email|send money|pay|transfer fund)\b",
    r"\b(password|credit card|ssn|social security)\b",
]

MEDIUM_RISK_PATTERNS = [
    r"\b(create file|write file|edit file|modify file|save file)\b",
    r"\b(install|uninstall|pip install)\b",
    r"\b(run command|execute command|run script)\b",
]

HIGH_RISK_PATTERNS = [
    r"\b(web search|search internet|browse|visit url|open website)\b",
    r"\b(call api|send request|post to|api call)\b",
]


@dataclass
class RiskAssessment:
    level: int          # 0-4
    reason: str
    blocked: bool
    needs_confirmation: bool
    safe_to_proceed: bool


def analyze_risk(query: str) -> RiskAssessment:
    """Analyze query for potential risks."""
    q = query.lower()

    # Check blocked patterns
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, q, re.IGNORECASE):
            return RiskAssessment(
                level=4, reason=f"Blocked pattern detected: {pattern}",
                blocked=True, needs_confirmation=False, safe_to_proceed=False
            )

    # Check medium risk
    for pattern in MEDIUM_RISK_PATTERNS:
        if re.search(pattern, q, re.IGNORECASE):
            return RiskAssessment(
                level=2, reason="File operation detected — requires confirmation",
                blocked=False, needs_confirmation=True, safe_to_proceed=False
            )

    # Check high risk
    for pattern in HIGH_RISK_PATTERNS:
        if re.search(pattern, q, re.IGNORECASE):
            return RiskAssessment(
                level=3, reason="External API/web call — requires confirmation",
                blocked=False, needs_confirmation=True, safe_to_proceed=False
            )

    return RiskAssessment(
        level=0, reason="Safe query",
        blocked=False, needs_confirmation=False, safe_to_proceed=True
    )


# ---------------------------------------------------------------------------
# Tool Planner
# ---------------------------------------------------------------------------

AVAILABLE_TOOLS = {
    "calculator":    {"risk": 0, "description": "Solve math expressions locally"},
    "memory_read":   {"risk": 0, "description": "Read from MemOS memory"},
    "memory_write":  {"risk": 0, "description": "Write to MemOS memory"},
    "domain_lookup": {"risk": 0, "description": "Look up domain knowledge"},
    "goal_check":    {"risk": 0, "description": "Check active goals"},
    "cache_lookup":  {"risk": 0, "description": "Check response cache"},
    "web_search":    {"risk": 3, "description": "Search the web with DuckDuckGo Lite/HTML"},
    "file_read":     {"risk": 1, "description": "Read a local file"},
    "file_write":    {"risk": 2, "description": "Write/create a local file"},
    "code_run":      {"risk": 2, "description": "Execute Python code"},
}


@dataclass
class ToolPlan:
    tools_needed: List[str]
    tools_safe: List[str]      # tools that can auto-execute
    tools_pending: List[str]   # tools that need user confirmation
    explanation: str


def plan_tools(query: str, intent: str) -> ToolPlan:
    """Decide which tools are needed for this query."""
    q = query.lower()
    tools_needed = []

    # Always check cache
    tools_needed.append("cache_lookup")

    # Math
    if intent == "calculation" or re.search(r'\d[\+\-\*\/]\d', q):
        tools_needed.append("calculator")

    # Memory
    if intent == "memory_query" or any(w in q for w in ["remember", "recall", "what did"]):
        tools_needed.append("memory_read")

    # Domain
    if any(w in q for w in ["my shop", "my project", "my business", "my company"]):
        tools_needed.append("domain_lookup")

    # Goals
    if any(w in q for w in ["my goal", "goal", "objective", "target"]):
        tools_needed.append("goal_check")

    # Web search
    if any(w in q for w in ["latest", "current", "today", "news", "2026", "recent"]):
        tools_needed.append("web_search")

    # File operations
    if any(w in q for w in ["save to file", "write to file", "create file"]):
        tools_needed.append("file_write")

    # Separate safe vs pending confirmation
    safe = [t for t in tools_needed if AVAILABLE_TOOLS.get(t, {}).get("risk", 0) < 2]
    pending = [t for t in tools_needed if AVAILABLE_TOOLS.get(t, {}).get("risk", 0) >= 2]

    return ToolPlan(
        tools_needed=tools_needed,
        tools_safe=safe,
        tools_pending=pending,
        explanation=f"Tools planned: {', '.join(tools_needed) or 'none'}"
    )


# ---------------------------------------------------------------------------
# Lightweight web search (dependency-free)
# ---------------------------------------------------------------------------

def simple_web_search(query: str, max_results: int = 5) -> str:
    """
    Basic DuckDuckGo HTML search using urllib.
    Works only if the user's machine has internet access.
    No API key required. Returns titles + snippets + links when possible.
    """
    query = (query or "").strip()
    if not query:
        return "No query provided."
    url = "https://duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (TO-MoE local research assistant)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
    except Exception as e:
        return f"Web search failed: {e}"

    results = []
    # DuckDuckGo HTML structure changes sometimes; keep parser forgiving.
    blocks = re.findall(r'<div class="result__body">(.*?)</div>\s*</div>', raw, flags=re.S)
    if not blocks:
        blocks = re.findall(r'<a rel="nofollow" class="result__a".*?</a>.*?(?=<a rel="nofollow" class="result__a"|$)', raw, flags=re.S)

    for block in blocks:
        title_m = re.search(r'class="result__a"[^>]*>(.*?)</a>', block, flags=re.S)
        if not title_m:
            continue
        title = re.sub(r'<.*?>', '', title_m.group(1))
        title = html.unescape(re.sub(r'\s+', ' ', title)).strip()
        href_m = re.search(r'href="([^"]+)"', title_m.group(0))
        href = html.unescape(href_m.group(1)) if href_m else ""
        snippet_m = re.search(r'class="result__snippet"[^>]*>(.*?)</a>|class="result__snippet"[^>]*>(.*?)</div>', block, flags=re.S)
        snippet = ""
        if snippet_m:
            snippet = snippet_m.group(1) or snippet_m.group(2) or ""
            snippet = re.sub(r'<.*?>', '', snippet)
            snippet = html.unescape(re.sub(r'\s+', ' ', snippet)).strip()
        if title:
            results.append((title, snippet, href))
        if len(results) >= max_results:
            break

    if not results:
        return "No readable web results found. Try a more specific query or check internet access."

    lines = [f"Web results for: {query}", "=" * 50]
    for i, (title, snippet, href) in enumerate(results, 1):
        lines.append(f"{i}. {title}")
        if snippet:
            lines.append(f"   {snippet}")
        if href:
            lines.append(f"   {href}")
    return "\n".join(lines)


# ----------------------
# Web fetch & scraping
# ----------------------

def _allowed_by_robots(url: str, user_agent: str = "TO-MoE") -> bool:
    try:
        parsed = urlparse(url)
        rp = robotparser.RobotFileParser()
        rp.set_url(f"{parsed.scheme}://{parsed.netloc}/robots.txt")
        rp.read()
        return rp.can_fetch(user_agent, url)
    except Exception:
        return False


def fetch_url(url: str, timeout: int = 8) -> str:
    """Fetch raw HTML for a URL respecting robots.txt."""
    headers = {"User-Agent": "TO-MoE/1.0 (+https://to-moe.local)"}
    if not _allowed_by_robots(url):
        raise ValueError("Blocked by robots.txt")
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.text


def scrape_text_from_html(html: str) -> str:
    """Extract readable text from HTML using readability when available, else fall back to paragraph join."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "aside"]):
        tag.decompose()
    try:
        from readability import Document

        doc = Document(str(soup))
        cleaned = BeautifulSoup(doc.summary(), "html.parser").get_text(separator="\n").strip()
        return cleaned
    except Exception:
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        texts = [t for t in paragraphs if len(t) > 80]
        return "\n\n".join(texts)[:20000]


def _simple_web_search_results(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Wrap `simple_web_search` into a structured minimal result list."""
    raw = simple_web_search(query, max_results=max_results)
    return [{"title": f"Search results for: {query}", "url": "", "snippet": raw}]


def web_search_api(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Try provider-based search (API keys env) or fall back to the builtin HTML search.

    Returns list of {title, url, snippet}.
    """
    # Try DuckDuckGo structured results via `duckduckgo_search` package first
    try:
        from duckduckgo_search import DDGS

        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=max_results))
        out = []
        for it in (hits or [])[:max_results]:
            out.append({
                "title": it.get("title", ""),
                "url": it.get("href", ""),
                "snippet": it.get("body", ""),
            })
        if out:
            return out
    except Exception:
        pass

    # SerpAPI (Google) adapter
    key = os.getenv("SERPAPI_API_KEY") or os.getenv("SERPAPI_KEY")
    if key:
        try:
            from serpapi import GoogleSearch

            params = {"q": query, "engine": "google", "api_key": key, "num": max_results}
            resp = GoogleSearch(params).get_dict()
            items = resp.get("organic_results") or resp.get("results") or []
            out = []
            for it in items[:max_results]:
                out.append({
                    "title": it.get("title") or it.get("position_title") or "",
                    "url": it.get("link") or it.get("source") or it.get("url") or "",
                    "snippet": it.get("snippet") or it.get("snippet_highlighted") or it.get("description") or "",
                })
            if out:
                return out
        except Exception:
            # fall through to other providers or fallback
            pass

    # Serper.dev adapter (basic)
    serper_key = os.getenv("SERPER_API_KEY") or os.getenv("SERPER_KEY")
    if serper_key:
        try:
            headers = {"X-API-KEY": serper_key, "Content-Type": "application/json"}
            payload = {"q": query, "num": max_results}
            r = requests.post("https://google.serper.dev/search", headers=headers, json=payload, timeout=10)
            data = r.json()
            organic = data.get("organic") or []
            out = []
            for it in organic[:max_results]:
                out.append({
                    "title": it.get("title", ""),
                    "url": it.get("link", ""),
                    "snippet": it.get("snippet", ""),
                })
            if out:
                return out
        except Exception:
            pass

    # No provider key found or provider failed — use builtin HTML fallback
    return _simple_web_search_results(query, max_results=max_results)


def summarize_with_llm(text: str, query: str, tier: str = "medium") -> str:
    """Summarize long page text using configured LLM. Falls back to an extractive short snippet when no API available."""
    prompt = (
        f"Summarize the following page content for the query: {query}\n\n"
        "Provide a short title, 3 key bullets, and a concise 2-4 line summary.\n\n"
        f"Content:\n{text[:30000]}"
    )
    try:
        llm = get_llm(tier=tier, temperature=0.2)
        msg = llm.invoke([SystemMessage(content="You are a concise summarizer."), HumanMessage(content=prompt)])
        return str(getattr(msg, "content", msg) or "").strip()
    except Exception:
        # graceful extractive fallback
        cleaned = text.replace("\n\n", " \n ").strip()
        return (cleaned[:800] + "...") if len(cleaned) > 800 else cleaned


def perform_web_search_and_scrape(query: str, top_k: int = 3, tier: str = "medium") -> List[Dict[str, str]]:
    """Perform a search, fetch top pages, extract and summarize them.

    Returns list of dicts: {title,url,snippet,summary}
    """
    results = web_search_api(query, max_results=top_k)
    out: List[Dict[str, str]] = []
    for r in results[:top_k]:
        url = r.get("url") or ""
        title = r.get("title") or ""
        snippet = r.get("snippet") or ""
        summary = ""
        if url:
            try:
                html = fetch_url(url)
                text = scrape_text_from_html(html)
                summary = summarize_with_llm(text, query, tier=tier)
            except Exception as exc:
                summary = f"(fetch failed: {exc})\n{snippet[:800]}"
        else:
            # no URL (fallback search) – summarize the snippet only
            summary = summarize_with_llm(snippet, query, tier=tier)
        out.append({"title": title, "url": url, "snippet": snippet, "summary": summary})
    return out


# ---------------------------------------------------------------------------
# Safe Tool Executor
# ---------------------------------------------------------------------------

class SafeToolExecutor:
    """
    Executes tools safely.
    Level 0-1: auto-execute
    Level 2-3: require user confirmation
    Level 4: blocked
    """

    def __init__(self):
        self._confirmed_this_session: set = set()
        self._execution_log: List[Dict] = []

    def execute(self, tool: str, params: Dict,
                auto_confirm: bool = False) -> Tuple[bool, str]:
        """
        Execute a tool.
        Returns (success, result_or_error).
        """
        risk = AVAILABLE_TOOLS.get(tool, {}).get("risk", 4)

        if risk == 4:
            return False, f"Tool '{tool}' is blocked for safety."

        if risk >= 2 and not auto_confirm and tool not in self._confirmed_this_session:
            return False, f"CONFIRM_NEEDED:{tool}"

        result = self._run_tool(tool, params)
        self._execution_log.append({
            "tool": tool, "params": params,
            "result": result[:100], "time": time.time()
        })
        return True, result

    def confirm_tool(self, tool: str) -> None:
        self._confirmed_this_session.add(tool)

    def _run_tool(self, tool: str, params: Dict) -> str:
        if tool == "calculator":
            try:
                expr = params.get("expression", "")
                result = eval(expr, {"__builtins__": {}}, {})
                return str(result)
            except Exception as e:
                return f"Calculation error: {e}"

        if tool == "cache_lookup":
            return params.get("cache_result", "")

        if tool == "memory_read":
            return params.get("memory_result", "")

        if tool == "domain_lookup":
            return params.get("domain_result", "")

        if tool == "goal_check":
            return params.get("goal_result", "")

        if tool == "web_search":
            query = params.get("query", "")
            return simple_web_search(query)

        if tool == "file_read":
            path = params.get("path", "")
            try:
                with open(path, 'r') as f:
                    return f.read()[:2000]
            except Exception as e:
                return f"File read error: {e}"

        if tool == "file_write":
            path = params.get("path", "")
            content = params.get("content", "")
            try:
                with open(path, 'w') as f:
                    f.write(content)
                return f"File written: {path}"
            except Exception as e:
                return f"File write error: {e}"

        return f"Tool '{tool}' executed."

    def get_log(self) -> List[Dict]:
        return self._execution_log


# ---------------------------------------------------------------------------
# Goal Context Manager
# ---------------------------------------------------------------------------

class GoalContextManager:
    """
    Injects active goal context into queries so the AI
    always works toward user's goals.
    """

    def get_context(self, query: str, goals) -> str:
        """
        Returns goal context string to inject into prompt.
        """
        if not goals:
            return ""

        active_goals = [g for g in goals if g.status != "done"]
        if not active_goals:
            return ""

        # Check if query is related to any active goal
        q_lower = query.lower()
        relevant = []
        for goal in active_goals:
            goal_words = set(goal.description.lower().split())
            query_words = set(q_lower.split())
            overlap = goal_words & query_words
            if overlap:
                relevant.append(goal)

        if not relevant:
            return ""

        lines = ["Active Goals (context):"]
        for goal in relevant[:2]:  # Max 2 goals for context
            lines.append(f"  - {goal.description}")
            if goal.plan:
                lines.append(f"    Next step: {goal.plan[0]}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Self-Correction
# ---------------------------------------------------------------------------

@dataclass
class CorrectionResult:
    needs_correction: bool
    issues: List[str]
    corrected_answer: Optional[str] = None


def self_correct(answer: str, query: str, intent: str) -> CorrectionResult:
    """
    Check if an answer has quality issues and flag them.
    Does NOT re-call LLM (too expensive) — flags issues instead.
    """
    issues = []

    # Empty check
    if not answer or len(answer.strip()) < 5:
        issues.append("Answer is empty or too short")
        return CorrectionResult(True, issues)

    # Code formatting check
    if intent == "coding":
        # Check if code is present but not in a code block
        code_like = re.search(r'\bdef \w+\(|class \w+:|import \w+|for .+ in .+:|while .+:', answer)
        code_block = "--- Code" in answer or "```" in answer
        if code_like and not code_block:
            issues.append("Code detected but not properly formatted")

    # Length check
    if intent in ("explanation", "planning", "business") and len(answer) < 100:
        issues.append("Answer may be too brief for this type of question")

    # Hallucination risk check (simple heuristics)
    if re.search(r'\b(definitely|certainly|100%|always|never)\b', answer.lower()):
        if intent in ("web_search", "general_chat"):
            issues.append("Overconfident language detected — verify with sources")

    if not issues:
        return CorrectionResult(False, [])

    return CorrectionResult(True, issues)


# ---------------------------------------------------------------------------
# Evaluation Score
# ---------------------------------------------------------------------------

@dataclass
class EvaluationScore:
    total: int          # 0-100
    relevance: int      # 0-30
    completeness: int   # 0-30
    clarity: int        # 0-20
    correctness: int    # 0-20
    breakdown: str


def evaluate_response(
    query: str,
    answer: str,
    intent: str,
    was_fallback: bool,
    latency_ms: float,
) -> EvaluationScore:
    """
    Score a response across 4 dimensions.
    Returns score out of 100.
    """
    # Relevance (0-30): does the answer address the query?
    relevance = 25  # Base
    query_words = set(query.lower().split()) - {"what", "is", "how", "the", "a", "an"}
    answer_lower = answer.lower()
    word_hits = sum(1 for w in query_words if w in answer_lower)
    if query_words:
        hit_ratio = word_hits / len(query_words)
        relevance = int(25 + (hit_ratio * 5))

    # Completeness (0-30): is the answer thorough enough?
    completeness = 20
    if len(answer) > 500:
        completeness = 28
    elif len(answer) > 200:
        completeness = 24
    elif len(answer) > 50:
        completeness = 20
    else:
        completeness = 12

    # Clarity (0-20): is it clean and readable?
    clarity = 15
    if "--- Code" in answer:
        clarity += 3  # Code formatted
    if not re.search(r'\*{2,}|#{2,}', answer):
        clarity += 2  # No markdown noise

    # Correctness penalty
    correctness = 18
    if was_fallback:
        correctness -= 3  # Slight penalty for fallback
    if latency_ms > 10000:
        correctness -= 2  # Slow response

    total = min(100, relevance + completeness + clarity + correctness)

    grade = "A" if total >= 85 else "B" if total >= 70 else "C" if total >= 55 else "D"

    breakdown = (
        f"Grade: {grade} ({total}/100) | "
        f"Relevance: {relevance}/30 | "
        f"Completeness: {completeness}/30 | "
        f"Clarity: {clarity}/20 | "
        f"Correctness: {correctness}/20"
    )

    return EvaluationScore(
        total=total,
        relevance=relevance,
        completeness=completeness,
        clarity=clarity,
        correctness=correctness,
        breakdown=breakdown,
    )
