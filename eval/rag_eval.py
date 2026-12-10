"""
Evaluation script

Runs every question through the RAG pipeline and the no-retrieval baseline (same model),
scores retrieval automatically (precision@k, recall@k), records latency, tokens and cost,
optionally scores answers with an LLM judge, and writes an Excel workbook with blank
columns for manual scoring.

Usage:
    python eval/rag_eval.py                         # v2 default: hybrid + parent page
    python eval/rag_eval.py --v1                    # v1 replica: dense chunks, no variant headers/aliases
    python eval/rag_eval.py --mode dense            # isolate hybrid search
    python eval/rag_eval.py --no-parent-page        # isolate parent-page retrieval
    python eval/rag_eval.py --judge --skip-baseline
"""
import argparse
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
from openpyxl import load_workbook  # noqa: E402
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402

from omega_rag.config import V1_CONFIG, RetrievalConfig, Settings  # noqa: E402
from omega_rag.corpus import relevant_set  # noqa: E402
from omega_rag.harness import Budget  # noqa: E402
from omega_rag.pipeline import RAGPipeline  # noqa: E402


def run(args):
    settings = Settings.from_env()
    overlap = args.overlap if args.overlap is not None else int(args.chunk_size * 0.15)
    base = V1_CONFIG if args.v1 else RetrievalConfig()
    cfg = base.with_(k=args.k, chunk_size=args.chunk_size, overlap=overlap, prefix=args.prefix,
                     **({} if args.v1 else dict(mode=args.mode, parent_page=args.parent_page,
                                                variant_headers=args.variant_headers, expand_aliases=args.aliases)))

    q = pd.read_excel(args.questions, sheet_name="Questions").dropna(subset=["ID", "Question"])
    print(f"Loaded {len(q)} questions; config {cfg}")

    pipe = RAGPipeline(settings, budget=Budget(settings, limit_usd=args.budget))
    idx = pipe.index(cfg)
    # How many chunks each (file, page) produced - needed for the precision ceiling.
    page_chunks = Counter((c.metadata["file"], int(c.metadata["page"])) for c in idx.chunks)

    results, context_rows = [], []
    for _, row in q.iterrows():
        qid, question = str(row["ID"]), str(row["Question"])
        expected = "" if pd.isna(row.get("Expected answer")) else str(row["Expected answer"])
        print(f"[{qid}] {question}")
        rel = relevant_set(row.get("Source document"), row.get("Page"))

        rag = pipe.answer(question, cfg)
        base_ans = None if args.skip_baseline else pipe.baseline(question)

        hits = rag.hits
        file_hit, rel_chunks_hit, rel_pages_hit = False, 0, set()
        for doc in hits:
            f, p = doc.metadata["file"], int(doc.metadata["page"])
            file_hit |= any(f == rf for rf, _ in rel)
            if (f, p) in rel:
                rel_chunks_hit += 1
                rel_pages_hit.add((f, p))
        for s in rag.sources:
            context_rows.append({"ID": qid, "Block": s.id, "File": s.file, "PDF page": s.page,
                                 "Relevant": "Y" if (s.file, s.page) in rel else "", "Text sent to model": s.text})

        judge_rag = pipe.judge(question, expected, rag.answer) if args.judge else None
        judge_base = pipe.judge(question, expected, base_ans.answer) if args.judge and base_ans else None
        answerable, n = bool(rel), max(len(hits), 1)
        c = rag.call
        results.append({
            "ID": qid, "Question": question, "Expected answer": expected,
            "RAG status": rag.status, "RAG answer": rag.answer,
            "Citations": "\n".join(f"[{s.id}] {s.file} p.{s.page}" for s in rag.citations),
            "Flags": "\n".join(rag.flags),
            "Baseline answer": base_ans.answer if base_ans else "",
            "Retrieved (rank: file p.N)": "\n".join(f"{r}: {d.metadata['file']} p.{d.metadata['page']}"
                                                   for r, d in enumerate(hits, 1)),
            # Precision@k: share of the k retrieved chunks that come from a relevant page.
            f"Precision@{cfg.k}": round(rel_chunks_hit / n, 3) if answerable else None,
            # Recall@k: share of the relevant pages that appear anywhere in the top k.
            f"Recall@{cfg.k}": round(len(rel_pages_hit) / len(rel), 3) if answerable else None,
            # Best precision possible: a relevant page that produced only 1 chunk caps precision@4 at 0.25.
            "Precision ceiling": round(min(cfg.k, sum(page_chunks[x] for x in rel)) / cfg.k, 3) if answerable else None,
            "Right file retrieved": (1 if file_hit else 0) if answerable else None,
            "RAG latency (s)": round(rag.total_s, 2), "Retrieval (s)": round(rag.retrieval_s, 3),
            "Input tokens": c.input_tokens if c else 0, "Output tokens": c.output_tokens if c else 0,
            "RAG cost ($)": round(c.cost_usd, 6) if c else 0.0, "Attempts": c.attempts if c else 0,
            "Baseline latency (s)": round(base_ans.total_s, 2) if base_ans else None,
            "Baseline cost ($)": round(base_ans.call.cost_usd, 6) if base_ans and base_ans.call else None,
            "RAG judge (0/1/2)": judge_rag.correctness if judge_rag else None,
            "Baseline judge (0/1/2)": judge_base.correctness if judge_base else None,
            "Judge rationale (RAG)": judge_rag.rationale if judge_rag else None,
            "RAG correct (0/1/2)": None, "RAG faithful (Y/N)": None,
            "Baseline correct (0/1/2)": None, "Baseline hallucinated (Y/N)": None, "Notes": None,
        })

    config = {
        "Run time": datetime.now().strftime("%Y-%m-%d %H:%M"), "Chat deployment": settings.chat_deployment,
        "Embeddings": settings.embedding_model, "Retrieval mode": cfg.mode, "Parent page": cfg.parent_page,
        "Top k": cfg.k, "Chunk size": cfg.chunk_size, "Chunk overlap": cfg.overlap,
        "Title prefix on chunks": cfg.prefix, "Variant headers": cfg.variant_headers,
        "Alias expansion": cfg.expand_aliases, "Chunks indexed": len(idx.chunks),
        "Prices in / out per 1M ($)": f"{settings.price_input_per_1m} / {settings.price_output_per_1m}",
        "Baseline run": not args.skip_baseline, "Judge run": args.judge,
        "Total spend ($)": round(pipe.budget.spent_usd, 4), "Model calls": pipe.budget.calls,
    }
    out = Path(args.out or ROOT / "results" / f"results_{'v1_' if args.v1 else ''}{cfg.name}.xlsx")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_workbook(out, results, context_rows, config, cfg.k)
    print(f"\nSpent ${pipe.budget.spent_usd:.4f} over {pipe.budget.calls} calls. Wrote {out}")


def write_workbook(out, results, context_rows, config, k):
    clean = lambda df: df.apply(lambda c: c.map(lambda v: ILLEGAL_CHARACTERS_RE.sub("", v)[:32000] if isinstance(v, str) else v))
    res = clean(pd.DataFrame(results))
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        res.to_excel(xw, sheet_name="Results", index=False)
        clean(pd.DataFrame(context_rows)).to_excel(xw, sheet_name="Context sent", index=False)
        pd.DataFrame(list(config.items()), columns=["Setting", "Value"]).to_excel(xw, sheet_name="Run config", index=False)

    wb = load_workbook(out)
    ws = wb["Results"]
    n = ws.max_row
    col = {c.value: c.column_letter for c in ws[1]}
    manual = ["RAG correct (0/1/2)", "RAG faithful (Y/N)", "Baseline correct (0/1/2)",
              "Baseline hallucinated (Y/N)", "Notes"]
    widths = {"ID": 6, "Question": 40, "Expected answer": 40, "RAG answer": 55, "Baseline answer": 55,
              "Citations": 40, "Retrieved (rank: file p.N)": 50, "Judge rationale (RAG)": 40}
    yellow = PatternFill("solid", start_color="FFF2CC")
    for name, letter in col.items():
        ws.column_dimensions[letter].width = widths.get(name, 14)
    for r in ws.iter_rows(min_row=1, max_row=n):
        for c in r:
            c.font = Font(name="Arial", size=10, bold=(c.row == 1))
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if c.row > 1 and ws.cell(1, c.column).value in manual:
                c.fill = yellow
    ws.freeze_panes = "C2"

    rc = wb["Context sent"]
    for letter, w in zip("ABCDEF", [6, 6, 45, 9, 9, 100]):
        rc.column_dimensions[letter].width = w
    for r in rc.iter_rows():
        for c in r:
            c.font = Font(name="Arial", size=9, bold=(c.row == 1))
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wb["Run config"].column_dimensions["A"].width = 26
    wb["Run config"].column_dimensions["B"].width = 100

    s = wb.create_sheet("Summary", 0)
    rng = lambda name: f"Results!${col[name]}$2:${col[name]}${n}"
    rows = [
        ("Retrieval (answerable questions only)", None),
        (f"Mean precision@{k}", f"=IFERROR(AVERAGE({rng(f'Precision@{k}')}),\"\")"),
        ("Mean precision ceiling (best possible)", f"=IFERROR(AVERAGE({rng('Precision ceiling')}),\"\")"),
        (f"Mean recall@{k}", f"=IFERROR(AVERAGE({rng(f'Recall@{k}')}),\"\")"),
        ("Right file retrieved", f"=IFERROR(AVERAGE({rng('Right file retrieved')}),\"\")"),
        ("Answers (fill yellow columns on Results)", None),
        ("RAG mean correctness (0-2)", f"=IFERROR(AVERAGE({rng('RAG correct (0/1/2)')}),\"\")"),
        ("RAG fully correct (count of 2s)", f"=COUNTIF({rng('RAG correct (0/1/2)')},2)"),
        ("Baseline mean correctness (0-2)", f"=IFERROR(AVERAGE({rng('Baseline correct (0/1/2)')}),\"\")"),
        ("Baseline fully correct (count of 2s)", f"=COUNTIF({rng('Baseline correct (0/1/2)')},2)"),
        ("RAG unfaithful answers", f"=COUNTIF({rng('RAG faithful (Y/N)')},\"N\")"),
        ("Baseline hallucinations", f"=COUNTIF({rng('Baseline hallucinated (Y/N)')},\"Y\")"),
        ("LLM judge", None),
        ("RAG judge mean (0-2)", f"=IFERROR(AVERAGE({rng('RAG judge (0/1/2)')}),\"\")"),
        ("Baseline judge mean (0-2)", f"=IFERROR(AVERAGE({rng('Baseline judge (0/1/2)')}),\"\")"),
        ("Latency and cost", None),
        ("RAG latency p50 (s)", f"=IFERROR(MEDIAN({rng('RAG latency (s)')}),\"\")"),
        ("RAG latency p95 (s)", f"=IFERROR(PERCENTILE({rng('RAG latency (s)')},0.95),\"\")"),
        ("Mean retrieval time (s)", f"=IFERROR(AVERAGE({rng('Retrieval (s)')}),\"\")"),
        ("Mean input tokens", f"=IFERROR(AVERAGE({rng('Input tokens')}),\"\")"),
        ("Mean RAG cost per question ($)", f"=IFERROR(AVERAGE({rng('RAG cost ($)')}),\"\")"),
        ("Total RAG cost ($)", f"=SUM({rng('RAG cost ($)')})"),
        ("Baseline latency p50 (s)", f"=IFERROR(MEDIAN({rng('Baseline latency (s)')}),\"\")"),
    ]
    for i, (label, formula) in enumerate(rows, start=1):
        s.cell(i, 1, label).font = Font(name="Arial", bold=formula is None)
        if formula:
            c = s.cell(i, 2, formula)
            c.font = Font(name="Arial")
            c.number_format = "0" if "COUNTIF" in formula else ("0.0000" if "cost" in label.lower() else "0.00")
    s.column_dimensions["A"].width = 42
    s.column_dimensions["B"].width = 12
    s.cell(len(rows) + 2, 1, "Scoring: correct 2 = fully right, 1 = partially right, 0 = wrong. "
                  "Faithful = every claim supported by the context sent. "
                  "Hallucinated = a confident specific claim that is wrong.").font = Font(name="Arial", italic=True, size=9)
    wb.save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=str(ROOT / "data" / "omega_rag_eval_questions_v2.xlsx"))
    ap.add_argument("--v1", action="store_true", help="v1 replica: dense chunks, no variant headers or aliases")
    ap.add_argument("--mode", choices=["hybrid", "dense"], default="hybrid")
    ap.add_argument("--no-parent-page", dest="parent_page", action="store_false", help="Send chunks, not full pages")
    ap.add_argument("--no-variant-headers", dest="variant_headers", action="store_false")
    ap.add_argument("--no-aliases", dest="aliases", action="store_false")
    ap.add_argument("--chunk-size", type=int, default=800)
    ap.add_argument("--overlap", type=int, default=None, help="Default: 15%% of chunk size")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--no-prefix", dest="prefix", action="store_false", help="Ablation: no title header on chunks")
    ap.add_argument("--skip-baseline", action="store_true", help="Skip no-retrieval baseline")
    ap.add_argument("--judge", action="store_true", help="Score answers with the LLM judge")
    ap.add_argument("--budget", type=float, default=None, help="USD cap for the run (default SESSION_BUDGET_USD)")
    ap.add_argument("--out", default=None)
    run(ap.parse_args())
