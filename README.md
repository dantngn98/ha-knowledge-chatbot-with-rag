# Omega AI+ Documentation Assistant (RAG v2)

A retrieval-augmented chatbot that answers technical questions a hearing care professional would ask about Starkey Omega AI+ hearing aids (battery life, receiver matrices, output specs, accessory compatibility, feature availability by tier), using only 10 public Starkey documents and citing the page every claim comes from.

## Contents

1. [Architecture](#architecture)
2. [Setup](#setup)
3. [Running](#running)
4. [User guide](#user-guide)
5. [Python API](#python-api)
6. [Design decisions and rationale](#design-decisions-and-rationale)
7. [Configuration reference](#configuration-reference)

## Architecture

**Figure 1. Offline indexing.** The v1 pipeline (PyMuPDF pages, page-bounded chunks, local bge-small embeddings, Chroma) with variant headers added, plus a BM25 index over the same chunks and a store of full page text. It runs once per chunking configuration and is cached.

![Figure 1: Offline indexing](architecture_indexing.png)

**Figure 2. Online request.** The UI and the evaluation script both call `RAGPipeline.answer()`: input guard, hybrid retrieval, parent-page expansion with a context cap, the harness around the model call, and an output guard that checks citations and numbers against the context the model received.

![Figure 2: Online request](architecture_query.png)

```
app.py                      Streamlit chat UI
src/omega_rag/
  config.py                 Settings (.env) and RetrievalConfig
  corpus.py                 v1 titles, handbook page mapping, relevance labels; query aliases
  ingest.py                 v1 loading, chunking, embeddings and Chroma store, plus variant headers
  retrieval.py              Dense / hybrid (BM25 + RRF) search, parent-page context
  harness.py                Azure client, structured output, retries, budget
  guards.py                 Input guards, output validation
  schemas.py, prompts.py    Output schemas and prompts
  pipeline.py               RAGPipeline.answer() / baseline() / judge()
eval/rag_eval.py            v1 evaluation script, extended (hybrid, latency, cost, judge)
data/                       Question sets: v1 (9 frozen) and v2 (27)
tests/                      27 unit tests (no network or key needed)
corpus/                     The 10 source PDFs
```

## Setup

Python 3.10 or later is required (developed on 3.13).

1. **Create an environment and install dependencies.** The embedding model pulls in PyTorch, so the first install is large.

   ```bash
   python -m venv .venv
   .venv\Scripts\activate            # Windows
   source .venv/bin/activate         # macOS / Linux
   pip install -r requirements.txt
   ```

2. **Check the corpus.** The 10 PDFs listed in `corpus/README.md` should be in `corpus/`.

3. **Configure credentials.** Copy `.env.example` to `.env` and fill in at least:

   | Variable | Value |
   | --- | --- |
   | `AZURE_OPENAI_ENDPOINT` | Resource root, e.g. `https://<resource>.openai.azure.com` (`/openai/v1/` is appended) |
   | `AZURE_OPENAI_API_KEY` | Key from the deployment page in Azure AI Foundry |
   | `AZURE_CHAT_DEPLOYMENT` | Deployment name (default `gpt-6-luna`) |
   | `PRICE_INPUT_PER_1M`, `PRICE_OUTPUT_PER_1M` | Your deployment's USD price per 1M tokens, for cost tracking and the $ budget |

4. **Check the install.**

   ```bash
   pytest -q                         # 27 tests, no network or key needed
   ```

The first run downloads `BAAI/bge-small-en-v1.5` (about 130 MB) and embeds the corpus (about a minute on CPU). Indexes are cached in `chroma_db/<hash>`, one per chunking configuration.

## Running

**Chat UI**

```bash
streamlit run app.py
```

**Evaluation.** `eval/rag_eval.py` is the v1 script extended with the v2 options. Each run evaluates one configuration on all questions, runs the no-retrieval baseline alongside it, and writes one workbook to `results/`.

```bash
python eval/rag_eval.py --v1 --judge                 # v1 replica on the current model
python eval/rag_eval.py --judge                      # v2: hybrid + parent page
python eval/rag_eval.py --mode dense --skip-baseline --judge          # isolates hybrid search
python eval/rag_eval.py --no-parent-page --skip-baseline --judge      # isolates parent-page retrieval
```

| Option | Default | Description |
| --- | --- | --- |
| `--questions` | `data/omega_rag_eval_questions_v2.xlsx` | Question workbook (sheet `Questions`) |
| `--v1` | off | v1 replica: dense retrieval, chunk context, no variant headers or aliases |
| `--mode` | `hybrid` | `hybrid` or `dense` |
| `--no-parent-page` | off | Send retrieved chunks instead of their full pages |
| `--no-variant-headers`, `--no-aliases` | off | Turn off the v2 header qualifiers / query aliases |
| `--chunk-size`, `--overlap`, `--k`, `--no-prefix` | 800, 15%, 4, off | As in v1 |
| `--skip-baseline` | off | Skip the no-retrieval baseline |
| `--judge` | off | Score answers with the LLM judge (one extra call per answer) |
| `--budget` | `SESSION_BUDGET_USD` | USD cap for the run |
| `--out` | auto | Output file name |

Each workbook (`results_<mode>_<chunk|page>_k<k>.xlsx`) has four sheets, as in v1:

- **Summary** – live formulas for retrieval metrics, manual and judge correctness, latency p50/p95, tokens and cost.
- **Results** – per question: status, answer, citations, flags, baseline answer, retrieved chunks, precision@k, recall@k, precision ceiling, right file, latency, tokens, cost, judge scores.
- **Context sent** – the exact text sent to the model, with a Relevant flag.
- **Run config** – model, embeddings, retrieval settings, total spend.

## User guide

Start the app with `streamlit run app.py` and open the URL it prints, usually http://localhost:8501. Each question is answered independently, so include the product name every time ("battery life of the ITC R", not "and the ITC R?").

Each answer starts with a status line:

| Status | Meaning |
| --- | --- |
| Answered (green) | The answer is supported by the cited pages |
| Not found (orange) | The retrieved pages do not contain the answer |
| Out of scope (violet) | Patient-specific clinical advice or unrelated to Starkey products; consult a licensed audiologist |
| Ungrounded (red) | The model answered without a valid citation; treat as unverified |
| Blocked (red) | The input guard stopped the request, e.g. a prompt-injection attempt |
| budget_exceeded / error (red) | The budget is used up, or the model call failed after retries |

Below the answer, **Sources** lists the cited file and page. A yellow warning appears if the answer contains a number that does not appear in any cited source, which is the typical sign of a wrong spec value. The **Context sent to the model** expander shows the exact text the model received, and the grey footer shows latency, tokens, cost and the number of attempts.

The sidebar selects the retriever (`hybrid`, `dense` as in v1, or `none` for prompting only), toggles parent-page retrieval, sets k, shows the budget spent so far (`SESSION_BUDGET_USD`, shared by the running app), and offers example questions, including an unanswerable one and a clinical-advice one. Asking the same question with `dense` and parent page off (v1) and then with the defaults is the quickest way to see what v2 changes.

## Python API

```python
import sys; sys.path.insert(0, "src")
from omega_rag.config import RetrievalConfig, Settings, V1_CONFIG
from omega_rag.pipeline import RAGPipeline

pipe = RAGPipeline(Settings.from_env())
ans = pipe.answer("Is an UP receiver available for the Omega AI+ mRIC R?")    # hybrid + parent page
ans = pipe.answer("...", V1_CONFIG)                                            # v1 replica
ans = pipe.answer("...", RetrievalConfig(mode="dense", parent_page=True, k=6))
base = pipe.baseline("...")                                                    # prompting only
verdict = pipe.judge(question, expected_answer, ans.answer)                    # correctness 0/1/2 + rationale

ans.status        # answered | not_found | out_of_scope | ungrounded | blocked | budget_exceeded | error ...
ans.answer        # answer text, or the not-found / escalation / failure message
ans.citations     # cited Source(id, file, page, text)
ans.flags         # e.g. ["unsupported_numbers:24"]
ans.hits          # retrieved chunks, best first
ans.sources       # context sent to the model
ans.retrieval_s, ans.total_s
ans.call          # CallRecord: status, attempts, latency, input/output/reasoning tokens, cost_usd
pipe.budget.spent_usd
```

## Design decisions and rationale

The v1 pipeline (https://github.com/dantngn98/ha-rag) answered 5 of 9 questions fully correctly with zero unfaithful answers, but all four of its errors came from retrieval rather than generation. Page-level recall was 0.88, yet the answer text reached the model in only 4 of 8 answerable cases, because spec sheets split into several chunks and the deciding detail (a battery row, a variant label, a footnote) sat in a chunk that was not retrieved. I therefore kept v1's code wherever it worked.

| Decision | Alternative considered | Why |
| --- | --- | --- |
| Hybrid search: BM25 + dense, Reciprocal Rank Fusion (k = 60, 20 candidates each) | Dense retrieval only (v1) | Sibling data sheets are nearly identical in embedding space, so they crowded v1's top 4 (precision@4 0.34), and embeddings blur the exact identifiers that distinguish them ("CIC R NW" vs "IIC NW", "RIC 312", part numbers). BM25 rewards those exact terms, and RRF merges the two rankings by rank, so no score normalization between cosine distance and BM25 is needed. It adds no model calls and negligible latency (about 45 ms retrieval); on full pages it raised precision@4 from 0.344 to 0.427. |
| Parent-page retrieval, capped at 16,000 characters | Larger chunks | Targets 3 of the 4 v1 failures (right page, wrong chunk). Larger chunks would exceed bge-small's 512-token limit on number-dense spec text. |
| Variant headers (variant, matrices, battery, footnotes in each chunk header) | Hard-coded page metadata | Targets v1's two confident wrong answers (Q4 "Custom Cased", Q7 "*Omega AI Only") when chunks are sent; detected by rule, so new data sheets get them too. |
| Retries: up to 4 attempts, exponential backoff with jitter, honors Retry-After | SDK default retries | Lets the harness count attempts; auth errors, bad requests and content-filter blocks are not retried. |
| Pre-call budget check on worst-case cost and tokens | Post-hoc accounting only | Parent-page requests can send 10,000+ characters; the check refuses a call before it is sent. |
| Rule-based input guards (prompt injection, patient-specific clinical advice) plus the model's `out_of_scope` status | ML classifier | No added latency, and blocked requests cost nothing. |
| Output guard: valid citation ids, numbers present in cited sources | Trusting the model's citations | A confident wrong spec value is the most serious failure here, and the number check catches its usual signature. |
| LLM judge | manual scoring | Use LLM as a judge to speed up evaluation, with only spot-checks by a human reviewer |
| Single-turn chat | Conversational query rewriting | Spec lookups are mostly single-turn; rewriting adds a model call and a new failure mode. |

## Configuration reference

| Variable | Default | Purpose |
| --- | --- | --- |
| `AZURE_OPENAI_ENDPOINT` | – | Resource root; `/openai/v1/` is appended |
| `AZURE_OPENAI_API_KEY` | – | Deployment key |
| `AZURE_CHAT_DEPLOYMENT` | `gpt-6-luna` | Deployment name |
| `LLM_TEMPERATURE` | blank | Sent only if set (this deployment rejects it) |
| `REASONING_EFFORT` | blank | `low` / `medium` / `high` for reasoning deployments |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `PRICE_INPUT_PER_1M`, `PRICE_OUTPUT_PER_1M` | 0 | USD per 1M tokens; at 0, cost shows $0 and the $ budget never triggers |
| `SESSION_BUDGET_USD` | 1.00 | Per app run or eval run |
| `MAX_OUTPUT_TOKENS` | 2000 | Includes reasoning tokens |
| `MAX_CONTEXT_CHARS` | 16000 | Cap on retrieved text per request |
| `INDEX_DIR` | `chroma_db/` | Point outside OneDrive to avoid sync conflicts |

## Data and safety notes

- The corpus is limited to public Starkey documents, and expected answers in the question set are traceable to a page in that corpus.
- The assistant is a documentation lookup tool for professionals. It refuses patient-specific clinical advice and points to a licensed audiologist instead.
- `.env` and `chroma_db/` are excluded from version control.
