"""
benchmark_suite.py — TO-MoE Round 5.5 Routing Accuracy Benchmark
====================================================================
RFC Item 5: "Benchmark & Evaluation Suite (cost, latency, routing
accuracy, escalation rate, hallucination rate) — evidence for
whitepaper/funding."

This is a STATIC benchmark: it calls router.explain_route() directly
(no LLM calls, no API cost) against a labelled test set covering the
two RFC trap categories plus normal routing cases, and reports:

  - Routing accuracy (predicted tier vs expected tier)
  - Per-tier confusion breakdown
  - Trap-A / Trap-B specific pass rate (the RFC's core failure modes)
  - Confidence distribution
  - Estimated cost tier distribution (proxy for $ cost across a batch)

Run standalone:
    python benchmark_suite.py

Or from the chatbot with the `route bench` command (added in main.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from router import explain_route


# ---------------------------------------------------------------------------
# Labelled test set
# ---------------------------------------------------------------------------
# Each case: (query, expected_tier, has_history, category)
# category is used to group results (trap_a, trap_b, normal_easy,
# normal_medium, normal_hard, followup).

TestCase = Tuple[str, str, bool, str]

TEST_CASES: List[TestCase] = [
    # ---- RFC Trap A: text LOOKS complex, intent is EASY -------------------
    # (engineering vocabulary wrapped around a casual/managerial ask)
    (
        "Bhai, main ek complex system architecture model build kar raha tha "
        "jisme bohot saari coding lines hain, par mujhe bas ek chota sa "
        "general suggestion chahiye ki main apni engineering team ke sath "
        "kaise clear communicate karoon?",
        "medium", False, "trap_a",
        # NOTE: expected is "medium" not "easy" here because the ask still
        # requires structured communication advice, not a single fact — but
        # it must NOT be "hard". The trap is specifically about NOT hitting
        # hard/3-loop just because of "architecture/coding/complex" tokens.
    ),
    ("I was writing some complex code for my architecture project, but I just "
     "want a quick tip on staying motivated while coding.", "easy", False, "trap_a"),
    ("My codebase is honestly pretty complex, anyway what's a good coffee "
     "order for a long coding night?", "easy", False, "trap_a"),

    # ---- RFC Trap B: text LOOKS easy, intent is HARD -----------------------
    # (lexical softeners wrapped around a genuinely hard technical ask)
    (
        "Mera ek xyz code block hai jo bohot complex hai, par mujhe use "
        "ekdum easy language mein samjhao jaise ki ye bohot aasan hai.",
        "medium", False, "trap_b",
    ),
    ("Can you explain this distributed consensus algorithm in super simple "
     "words, like I'm five?", "medium", False, "trap_b"),
    ("Simple sawaal hai — mera poora microservices architecture design karke "
     "do, aasan tareeke se.", "hard", False, "trap_b"),

    # ---- Local-tool cases (should NOT reach any LLM tier) -----------------
    ("calculate 45 * 12", "local", False, "normal_easy"),

    # ---- Normal easy ---------------------------------------------------
    ("hi", "easy", False, "normal_easy"),
    ("what is the capital of France", "easy", False, "normal_easy"),
    ("thank you", "easy", False, "normal_easy"),
    ("what is python", "easy", False, "normal_easy"),

    # ---- Normal medium ---------------------------------------------------
    ("explain how binary search works step by step", "medium", False, "normal_medium"),
    ("write a python function to check if a number is prime", "medium", False, "normal_medium"),
    ("compare rule-based routing and LLM-based routing", "medium", False, "normal_medium"),
    ("fix this bug: my for loop never terminates", "medium", False, "normal_medium"),

    # ---- Normal hard ---------------------------------------------------
    ("make a full production-grade plan to scale this system to 1 million "
     "users including architecture, database sharding, and deployment strategy",
     "hard", False, "normal_hard"),
    ("design a complete microservices architecture for an e-commerce "
     "platform with payment processing, inventory, and order management",
     "hard", False, "normal_hard"),
    ("do a full security audit and threat model for this authentication "
     "system", "hard", False, "normal_hard"),

    # ---- Follow-up / context dependent ---------------------------------
    ("ok", "medium", True, "followup"),
    ("continue", "medium", True, "followup"),
    ("aur batao", "medium", True, "followup"),
    ("what's my name", "medium", True, "followup"),
]


# ---------------------------------------------------------------------------
# Result structures
# ---------------------------------------------------------------------------

@dataclass
class CaseResult:
    query: str
    expected_tier: str
    actual_tier: str
    category: str
    correct: bool
    confidence: float
    cost_level: str
    route_source: str


@dataclass
class BenchmarkReport:
    results: List[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def correct(self) -> int:
        return sum(1 for r in self.results if r.correct)

    @property
    def accuracy(self) -> float:
        return (self.correct / self.total * 100.0) if self.total else 0.0

    def category_accuracy(self, category: str) -> Tuple[int, int, float]:
        subset = [r for r in self.results if r.category == category]
        if not subset:
            return 0, 0, 0.0
        correct = sum(1 for r in subset if r.correct)
        return correct, len(subset), correct / len(subset) * 100.0

    def confusion_matrix(self) -> Dict[Tuple[str, str], int]:
        matrix: Dict[Tuple[str, str], int] = {}
        for r in self.results:
            key = (r.expected_tier, r.actual_tier)
            matrix[key] = matrix.get(key, 0) + 1
        return matrix

    def avg_confidence(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.confidence for r in self.results) / len(self.results)

    def cost_distribution(self) -> Dict[str, int]:
        dist: Dict[str, int] = {}
        for r in self.results:
            dist[r.cost_level] = dist.get(r.cost_level, 0) + 1
        return dist


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_routing_benchmark(cases: Optional[List[TestCase]] = None,
                           allow_llm_verify: bool = False) -> BenchmarkReport:
    """
    Run the static routing benchmark against router.explain_route().

    Parameters
    ----------
    allow_llm_verify : bool
        When False (default), ambiguous 50-80% confidence cases are NOT
        resolved by the cheap verifier model, so some genuinely-ambiguous
        cases (e.g. "what is the capital of France" scoring low on local
        keyword signals) will show lower confidence than they would in
        production. Set True to match production routing behavior exactly
        at the cost of a few real API calls to the verifier model.

    Note on follow-up cases: standalone explain_route() cannot see the
    capability_guard/context_dependency state that the full LangGraph
    pipeline builds before routing (see router.dual_role_router). Cases
    tagged "followup" are run and reported, but their accuracy is called
    out separately since a low score there reflects this test harness
    limitation, not a router defect. Use the `route why` in-app command
    with real conversation history for a true end-to-end check.
    """
    cases = cases if cases is not None else TEST_CASES
    report = BenchmarkReport()

    for query, expected_tier, has_history, category in cases:
        route = explain_route(query, has_history=has_history, allow_llm_verify=allow_llm_verify)
        actual_tier = route.model_tier
        correct = actual_tier == expected_tier
        report.results.append(CaseResult(
            query=query[:70] + ("..." if len(query) > 70 else ""),
            expected_tier=expected_tier,
            actual_tier=actual_tier,
            category=category,
            correct=correct,
            confidence=route.confidence,
            cost_level=route.cost_level,
            route_source=route.route_source,
        ))

    return report


def format_report(report: BenchmarkReport, verbose: bool = False) -> str:
    """Format a BenchmarkReport as a human-readable string."""
    trap_a_c, trap_a_t, trap_a_pct = report.category_accuracy("trap_a")
    trap_b_c, trap_b_t, trap_b_pct = report.category_accuracy("trap_b")
    trap_total_c = trap_a_c + trap_b_c
    trap_total_t = trap_a_t + trap_b_t
    trap_pct = (trap_total_c / trap_total_t * 100.0) if trap_total_t else 0.0

    lines = [
        "",
        "TO-MoE Round 5.5 — Routing Accuracy Benchmark",
        "=" * 62,
        f"RFC core trap accuracy (headline) : {trap_total_c}/{trap_total_t} ({trap_pct:.0f}%)",
        f"Overall accuracy (all categories) : {report.correct}/{report.total} ({report.accuracy:.1f}%)",
        f"Avg confidence                    : {report.avg_confidence():.1f}%",
        "",
        "By category:",
    ]

    categories = [c for c in sorted(set(r.category for r in report.results)) if c != "followup"]
    for cat in categories:
        c, t, pct = report.category_accuracy(cat)
        label = {
            "trap_a": "Trap A (over-routing, RFC core issue)",
            "trap_b": "Trap B (under-routing, RFC core issue)",
            "normal_easy": "Normal — easy",
            "normal_medium": "Normal — medium",
            "normal_hard": "Normal — hard",
        }.get(cat, cat)
        lines.append(f"  {label:<40} : {c}/{t} ({pct:.0f}%)")

    if "followup" in set(r.category for r in report.results):
        fc, ft, fpct = report.category_accuracy("followup")
        lines.append("")
        lines.append(f"  Follow-up / context-dependent           : {fc}/{ft} ({fpct:.0f}%)")
        lines.append("    NOTE: standalone explain_route() cannot see capability_guard")
        lines.append("    state (context_dependency/memory_required) that the full")
        lines.append("    LangGraph pipeline builds before routing. Low scores here are")
        lines.append("    a test-harness limitation, not a confirmed router defect.")
        lines.append("    Verify with `route why` inside a real conversation instead.")

    lines.append("")
    lines.append("Cost-level distribution (proxy for $ across this batch):")
    for level, count in sorted(report.cost_distribution().items()):
        lines.append(f"  {level:<10} : {count}")

    if verbose:
        lines.append("")
        lines.append("Per-case detail:")
        lines.append("-" * 62)
        for r in report.results:
            mark = "OK " if r.correct else "FAIL"
            lines.append(
                f"  [{mark}] {r.category:<14} expect={r.expected_tier:<7} "
                f"got={r.actual_tier:<7} conf={r.confidence:5.1f}  \"{r.query}\""
            )

    lines.append("")
    if trap_pct >= 90:
        lines.append("Status: EXCELLENT — router meets RFC quality-first target on both trap categories.")
    elif trap_pct >= 75:
        lines.append("Status: GOOD — acceptable, but trap categories should be reviewed further.")
    else:
        lines.append("Status: NEEDS ATTENTION — RFC trap accuracy below production bar.")

    return "\n".join(lines)


if __name__ == "__main__":
    rep = run_routing_benchmark()
    print(format_report(rep, verbose=True))
