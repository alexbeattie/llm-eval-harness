# LLM Eval Harness

Lightweight Python framework for evaluating RAG pipeline quality. Measures retrieval accuracy, response quality (LLM-as-Judge), and hallucination rates.

Built to evaluate [obsidian-rag](https://github.com/alexbeattie/obsidian-rag), but works with any search/ask function pair.

## Three Evaluation Layers

### 1. Retrieval Evaluation
Does the vector search return the right documents?

| Metric | What it measures |
|--------|-----------------|
| Recall@K | % of expected sources found in top-K results |
| Precision@K | % of top-K results that are relevant |
| MRR | Mean reciprocal rank — how high the first relevant result appears |
| Avg Top Similarity | Average cosine similarity of the #1 result |

### 2. Response Evaluation (LLM-as-Judge)
Is the generated answer good? A judge LLM scores each answer 1-5 on:

| Dimension | What it measures |
|-----------|-----------------|
| Relevance | Does the answer address the question? |
| Groundedness | Is every claim supported by the retrieved context? |
| Completeness | Does the answer cover key information from the context? |

### 3. Hallucination Detection
Does the answer claim things not in the sources?

1. Extracts individual factual claims from the answer
2. Checks each claim against the retrieved context
3. Reports grounding rate and lists ungrounded claims

## Setup

```bash
pip install ollama rich
ollama pull nomic-embed-text
ollama pull mistral-nemo:12b
```

Expects [obsidian-rag](https://github.com/alexbeattie/obsidian-rag) as a sibling directory (for the `search` and `ask` functions), or set `PYTHONPATH`.

## Usage

```bash
# Full eval suite (retrieval + response + hallucination)
python eval_harness.py

# Retrieval metrics only (fast, no LLM generation)
python eval_harness.py --retrieval-only

# Custom eval set
python eval_harness.py --eval-set my_questions.json
```

## Eval Set Format

Create an `eval_set.json` with your test questions:

```json
[
  {
    "question": "How does the auth system work?",
    "expected_sources": ["auth", "login"],
    "expected_keywords": ["JWT", "token"],
    "reference_answer": "Optional reference for comparison"
  }
]
```

- `expected_sources`: Substrings to match against retrieved source filenames (for retrieval eval)
- `expected_keywords`: Expected terms in a good answer (not currently scored, for future use)
- `reference_answer`: Optional gold-standard answer for comparison

## Output

Results print to terminal and optionally write to `eval_results.json`:

```
┌──────────────────────────────┐
│ Retrieval Metrics            │
├──────────────────┬───────────┤
│ Recall@K         │     0.800 │
│ Precision@K      │     0.320 │
│ MRR              │     0.867 │
│ Avg Top Sim      │     0.742 │
├──────────────────────────────┤
│ Response Quality (1-5)       │
├──────────────────┬───────────┤
│ Relevance        │       4.2 │
│ Groundedness     │       4.6 │
│ Completeness     │       3.8 │
├──────────────────────────────┤
│ Hallucination Detection      │
├──────────────────┬───────────┤
│ Total Claims     │        23 │
│ Grounded         │  21 (91%) │
│ Ungrounded       │         2 │
└──────────────────┴───────────┘
```

## Design Decisions

**Why LLM-as-Judge?** Human evaluation doesn't scale. Using a capable model (mistral-nemo) to score responses gives reproducible, fast evaluation. The judge prompt is carefully structured to score on specific dimensions rather than vague "quality."

**Why claim-level hallucination detection?** Checking "does the answer hallucinate?" as a binary is too coarse. Decomposing into individual claims and checking each against context gives a grounding *rate* — much more actionable than yes/no.

**Why not use existing frameworks (RAGAS, DeepEval)?** Those are great for production systems. This is deliberately minimal (~300 lines, zero framework dependencies beyond `ollama` and `rich`) so you can read, modify, and understand every line. Good for learning and for small-scale evaluation where you don't need the complexity.
