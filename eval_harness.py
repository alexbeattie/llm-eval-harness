#!/usr/bin/env python3
"""
LLM Eval Harness — lightweight framework for evaluating RAG pipeline quality.

Three evaluation layers:
1. Retrieval eval: Does the vector search return the right documents?
   Metrics: recall@k, precision@k, MRR (mean reciprocal rank)

2. Response eval (LLM-as-Judge): Is the generated answer good?
   Metrics: relevance, groundedness, completeness (scored 1-5 by a judge LLM)

3. Hallucination detection: Does the answer claim things not in the sources?
   Checks each claim against retrieved context for grounding.

Usage:
  python eval_harness.py                    # Run full eval suite
  python eval_harness.py --retrieval-only   # Just retrieval metrics
  python eval_harness.py --eval-set custom_questions.json
"""

import json
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import ollama
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

# ─── Configuration ───────────────────────────────────────────────────────────

EMBED_MODEL = "nomic-embed-text"
JUDGE_MODEL = "mistral-nemo:12b"
EVAL_SET_PATH = Path(__file__).parent / "eval_set.json"


# ─── Data structures ────────────────────────────────────────────────────────


@dataclass
class EvalQuestion:
    question: str
    expected_sources: list[str] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)
    reference_answer: str = ""


@dataclass
class RetrievalMetrics:
    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    mrr: float = 0.0
    avg_top_similarity: float = 0.0


@dataclass
class ResponseMetrics:
    relevance: float = 0.0
    groundedness: float = 0.0
    completeness: float = 0.0
    avg_score: float = 0.0


@dataclass
class HallucinationResult:
    total_claims: int = 0
    grounded_claims: int = 0
    ungrounded_claims: int = 0
    grounding_rate: float = 0.0
    ungrounded_examples: list[str] = field(default_factory=list)


# ─── Retrieval Evaluation ────────────────────────────────────────────────────


def eval_retrieval(
    search_fn,
    questions: list[EvalQuestion],
    top_k: int = 5,
) -> RetrievalMetrics:
    """
    Evaluate retrieval quality against known-relevant sources.

    For each question with expected_sources, checks how many of the
    expected sources appear in the top-k results.
    """
    recalls = []
    precisions = []
    mrrs = []
    similarities = []

    for q in questions:
        if not q.expected_sources:
            continue

        results = search_fn(q.question, top_k=top_k)
        retrieved_sources = [r["source"] for r in results]

        if results:
            similarities.append(results[0]["similarity"])

        hits = sum(
            1 for src in q.expected_sources
            if any(src.lower() in r.lower() for r in retrieved_sources)
        )
        recalls.append(hits / len(q.expected_sources))
        precisions.append(hits / len(retrieved_sources) if retrieved_sources else 0)

        rr = 0.0
        for rank, src in enumerate(retrieved_sources, 1):
            if any(exp.lower() in src.lower() for exp in q.expected_sources):
                rr = 1.0 / rank
                break
        mrrs.append(rr)

    return RetrievalMetrics(
        recall_at_k=_safe_mean(recalls),
        precision_at_k=_safe_mean(precisions),
        mrr=_safe_mean(mrrs),
        avg_top_similarity=_safe_mean(similarities),
    )


# ─── Response Evaluation (LLM-as-Judge) ─────────────────────────────────────


def eval_response(
    question: str,
    answer: str,
    context: str,
    reference: str = "",
    judge_model: str = JUDGE_MODEL,
) -> ResponseMetrics:
    """
    Use an LLM to judge answer quality on three dimensions.

    The judge scores each dimension 1-5:
    - Relevance: Does the answer address the question?
    - Groundedness: Is everything in the answer supported by the context?
    - Completeness: Does the answer cover all relevant information from context?
    """
    judge_prompt = f"""You are an evaluation judge. Score the following answer on three dimensions, each from 1 (worst) to 5 (best).

**Question:** {question}

**Retrieved Context:**
{context[:3000]}

**Answer to evaluate:**
{answer}

{"**Reference answer:** " + reference if reference else ""}

Score each dimension and respond in EXACTLY this JSON format (no other text):
{{"relevance": <1-5>, "groundedness": <1-5>, "completeness": <1-5>}}

Scoring guide:
- relevance: Does the answer address the question directly?
- groundedness: Is every claim in the answer supported by the retrieved context? (5 = fully grounded, 1 = mostly fabricated)
- completeness: Does the answer cover the key information available in the context? (5 = comprehensive, 1 = barely touches the topic)"""

    response = ollama.chat(
        model=judge_model,
        messages=[{"role": "user", "content": judge_prompt}],
    )

    text = response["message"]["content"].strip()
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        scores = json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        return ResponseMetrics()

    r = float(scores.get("relevance", 0))
    g = float(scores.get("groundedness", 0))
    c = float(scores.get("completeness", 0))

    return ResponseMetrics(
        relevance=r,
        groundedness=g,
        completeness=c,
        avg_score=round((r + g + c) / 3, 2),
    )


# ─── Hallucination Detection ────────────────────────────────────────────────


def detect_hallucinations(
    answer: str,
    context: str,
    judge_model: str = JUDGE_MODEL,
) -> HallucinationResult:
    """
    Extract claims from the answer and check each against the context.

    Two-step process:
    1. Ask the LLM to decompose the answer into individual factual claims
    2. For each claim, ask whether it's supported by the context
    """
    extract_prompt = f"""Extract all factual claims from this answer as a JSON list of strings. Include only concrete, verifiable claims (not opinions or hedging). Respond with ONLY a JSON array.

Answer: {answer}"""

    response = ollama.chat(
        model=judge_model,
        messages=[{"role": "user", "content": extract_prompt}],
    )

    text = response["message"]["content"].strip()
    try:
        start = text.index("[")
        end = text.rindex("]") + 1
        claims = json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        return HallucinationResult()

    if not claims:
        return HallucinationResult()

    grounded = 0
    ungrounded_examples = []

    for claim in claims:
        check_prompt = f"""Is the following claim supported by the provided context? Answer ONLY "yes" or "no".

Claim: {claim}

Context:
{context[:3000]}"""

        resp = ollama.chat(
            model=judge_model,
            messages=[{"role": "user", "content": check_prompt}],
        )
        verdict = resp["message"]["content"].strip().lower()
        if verdict.startswith("yes"):
            grounded += 1
        else:
            ungrounded_examples.append(claim)

    total = len(claims)
    return HallucinationResult(
        total_claims=total,
        grounded_claims=grounded,
        ungrounded_claims=total - grounded,
        grounding_rate=round(grounded / total, 3) if total else 0.0,
        ungrounded_examples=ungrounded_examples[:5],
    )


# ─── Full Evaluation Suite ───────────────────────────────────────────────────


def run_eval(
    search_fn,
    ask_fn,
    eval_questions: list[EvalQuestion],
    top_k: int = 5,
    output_path: Path | None = None,
) -> dict:
    """
    Run the full evaluation suite: retrieval + response + hallucination.

    Args:
        search_fn: Function(query, top_k) -> list[dict] with 'text', 'source', 'similarity'
        ask_fn: Function(query, top_k) -> str (the generated answer)
        eval_questions: List of EvalQuestion with expected sources/answers
        top_k: Number of results for retrieval
        output_path: Optional path to write JSON results
    """
    console.print(Panel("[bold cyan]LLM Eval Harness[/bold cyan]", expand=False))

    # 1. Retrieval eval
    console.print("\n[bold]1. Retrieval Evaluation[/bold]")
    retrieval = eval_retrieval(search_fn, eval_questions, top_k=top_k)
    _print_retrieval(retrieval)

    # 2. Response eval + hallucination detection (per question)
    console.print("\n[bold]2. Response Evaluation (LLM-as-Judge)[/bold]")
    response_scores = []
    hallucination_results = []

    for i, q in enumerate(eval_questions):
        console.print(f"  Evaluating [{i + 1}/{len(eval_questions)}]: {q.question[:60]}...")

        results = search_fn(q.question, top_k=top_k)
        context = "\n".join(
            f"[SOURCE {j + 1}: {r['source']}]\n{r['text']}"
            for j, r in enumerate(results)
        )

        answer = ask_fn(q.question, top_k=top_k)

        resp_metrics = eval_response(
            q.question, answer, context, q.reference_answer
        )
        response_scores.append(resp_metrics)

        hall = detect_hallucinations(answer, context)
        hallucination_results.append(hall)

    # Aggregate response metrics
    avg_response = ResponseMetrics(
        relevance=_safe_mean([s.relevance for s in response_scores]),
        groundedness=_safe_mean([s.groundedness for s in response_scores]),
        completeness=_safe_mean([s.completeness for s in response_scores]),
        avg_score=_safe_mean([s.avg_score for s in response_scores]),
    )
    _print_response(avg_response)

    # Aggregate hallucination metrics
    console.print("\n[bold]3. Hallucination Detection[/bold]")
    total_claims = sum(h.total_claims for h in hallucination_results)
    grounded_claims = sum(h.grounded_claims for h in hallucination_results)
    all_ungrounded = [
        ex for h in hallucination_results for ex in h.ungrounded_examples
    ]
    agg_hall = HallucinationResult(
        total_claims=total_claims,
        grounded_claims=grounded_claims,
        ungrounded_claims=total_claims - grounded_claims,
        grounding_rate=round(grounded_claims / total_claims, 3) if total_claims else 0.0,
        ungrounded_examples=all_ungrounded[:10],
    )
    _print_hallucination(agg_hall)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": {
            "embed_model": EMBED_MODEL,
            "judge_model": JUDGE_MODEL,
            "top_k": top_k,
            "num_questions": len(eval_questions),
        },
        "retrieval": asdict(retrieval),
        "response": asdict(avg_response),
        "hallucination": asdict(agg_hall),
    }

    if output_path:
        output_path.write_text(json.dumps(report, indent=2))
        console.print(f"\n[dim]Results written to {output_path}[/dim]")

    return report


# ─── Display helpers ─────────────────────────────────────────────────────────


def _print_retrieval(m: RetrievalMetrics):
    table = Table(title="Retrieval Metrics", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Score", justify="right")
    table.add_row("Recall@K", f"{m.recall_at_k:.3f}")
    table.add_row("Precision@K", f"{m.precision_at_k:.3f}")
    table.add_row("MRR", f"{m.mrr:.3f}")
    table.add_row("Avg Top Similarity", f"{m.avg_top_similarity:.3f}")
    console.print(table)


def _print_response(m: ResponseMetrics):
    table = Table(title="Response Quality (LLM-as-Judge)", show_header=True)
    table.add_column("Dimension", style="cyan")
    table.add_column("Score (1-5)", justify="right")
    table.add_row("Relevance", f"{m.relevance:.1f}")
    table.add_row("Groundedness", f"{m.groundedness:.1f}")
    table.add_row("Completeness", f"{m.completeness:.1f}")
    table.add_row("[bold]Average[/bold]", f"[bold]{m.avg_score:.1f}[/bold]")
    console.print(table)


def _print_hallucination(h: HallucinationResult):
    table = Table(title="Hallucination Detection", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Total Claims", str(h.total_claims))
    table.add_row("Grounded", f"{h.grounded_claims} ({h.grounding_rate:.1%})")
    table.add_row("Ungrounded", str(h.ungrounded_claims))
    console.print(table)

    if h.ungrounded_examples:
        console.print("\n[yellow]Ungrounded claims:[/yellow]")
        for ex in h.ungrounded_examples:
            console.print(f"  [red]x[/red] {ex}")


def _safe_mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


# ─── CLI entrypoint ──────────────────────────────────────────────────────────


def load_eval_set(path: Path) -> list[EvalQuestion]:
    data = json.loads(path.read_text())
    return [EvalQuestion(**item) for item in data]


def main():
    retrieval_only = "--retrieval-only" in sys.argv

    eval_path = EVAL_SET_PATH
    for i, arg in enumerate(sys.argv):
        if arg == "--eval-set" and i + 1 < len(sys.argv):
            eval_path = Path(sys.argv[i + 1])

    if not eval_path.exists():
        console.print(f"[red]Eval set not found: {eval_path}[/red]")
        console.print("Create an eval_set.json with your test questions. See README for format.")
        sys.exit(1)

    questions = load_eval_set(eval_path)
    console.print(f"Loaded [green]{len(questions)}[/green] eval questions from {eval_path}")

    # Try to import search/ask from obsidian-rag's query module
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent / "obsidian-rag"))
        from query import search, ask

        def ask_text(question, top_k=5):
            return ask(question, top_k=top_k, show_sources=False)

    except ImportError:
        console.print("[red]Could not import from obsidian-rag/query.py[/red]")
        console.print("Make sure obsidian-rag is a sibling directory, or set PYTHONPATH.")
        sys.exit(1)

    if retrieval_only:
        retrieval = eval_retrieval(search, questions, top_k=5)
        _print_retrieval(retrieval)
    else:
        run_eval(
            search_fn=search,
            ask_fn=ask_text,
            eval_questions=questions,
            top_k=5,
            output_path=Path("eval_results.json"),
        )


if __name__ == "__main__":
    main()
