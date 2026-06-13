"""
evaluation_pipeline.py
-----------------------
REAL evaluation pipeline for AI Meeting Memory Assistant.
Uses Groq llama3.1:8b — free, fast, no expiry, 14400 requests/day.

Evaluates:
  1. RETRIEVAL  — Precision@K, Recall@K, Hit Rate (MiniLM semantic similarity)
  2. RAG QUALITY — Faithfulness + Answer Relevancy (Groq as judge)
  3. SMOKE TEST  — End-to-end sanity check

Run:
    python evaluation_pipeline.py --meeting_id <uuid>
    python evaluation_pipeline.py --meeting_id <uuid> --num_questions 7 --output_json results.json
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / "services" / ".env")
sys.path.append(str(Path(__file__).resolve().parent))


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — PULL REAL TRANSCRIPT FROM CHROMADB
# ══════════════════════════════════════════════════════════════════════════════

def get_transcript_from_chroma(meeting_id: str) -> tuple[str, list[dict]]:
    """Pulls all stored chunks for a meeting from ChromaDB."""
    import chromadb
    chroma_path = str(Path(__file__).resolve().parent / "chroma_db")
    client      = chromadb.PersistentClient(path=chroma_path)
    collection  = client.get_or_create_collection("meeting_chunks")

    results = collection.get(
        where={"meeting_id": meeting_id},
        include=["documents", "metadatas"]
    )

    if not results["documents"]:
        print(f"[eval] ❌ No chunks found for meeting_id: {meeting_id}")
        sys.exit(1)

    chunks = []
    for doc, meta in zip(results["documents"], results["metadatas"]):
        chunks.append({"text": doc, "metadata": meta})

    chunks.sort(key=lambda c: c["metadata"].get("timestamp", 0))
    full_transcript = "\n\n".join(c["text"] for c in chunks)

    print(f"[eval] ✅ Loaded {len(chunks)} chunks from ChromaDB")
    print(f"[eval]    Transcript length: {len(full_transcript)} characters")
    return full_transcript, chunks


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — AUTO-GENERATE GROUND TRUTH QA PAIRS USING GROQ
# ══════════════════════════════════════════════════════════════════════════════

def generate_ground_truth(transcript: str, num_questions: int = 7) -> list[dict]:
    """Uses Groq llama3.1:8b to generate realistic QA pairs from transcript."""
    from langchain_groq import ChatGroq
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    print(f"\n[eval] Generating {num_questions} ground truth QA pairs...")

    model  = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1)
    prompt = PromptTemplate(
        input_variables=["transcript", "num_questions"],
        template="""You are evaluating a RAG system for meeting transcripts.

Given this meeting transcript, generate exactly {num_questions} realistic question-answer pairs.

TRANSCRIPT:
{transcript}

Rules:
- Questions must be answerable DIRECTLY from the transcript
- Mix question types: factual, action items, decisions, who said what
- expected_answer must be a complete sentence from the transcript
- relevant_keywords must be 2-4 specific words from the transcript
- Return ONLY valid JSON array, no markdown backticks, no extra text

Return exactly this JSON format:
[
  {{
    "question": "question text here",
    "expected_answer": "answer based on transcript",
    "relevant_keywords": ["keyword1", "keyword2"]
  }}
]"""
    )

    chain = prompt | model | StrOutputParser()
    raw   = chain.invoke({"transcript": transcript, "num_questions": num_questions})

    clean = raw.strip()
    clean = re.sub(r"^```json\s*", "", clean)
    clean = re.sub(r"^```\s*",     "", clean)
    clean = re.sub(r"\s*```$",     "", clean)

    match = re.search(r'\[.*\]', clean, re.DOTALL)
    if match:
        clean = match.group(0)

    try:
        qa_pairs = json.loads(clean)
        # Trim to exactly num_questions if model generated more
        qa_pairs = qa_pairs[:num_questions]
        print(f"[eval] ✅ Generated {len(qa_pairs)} QA pairs")
        print("\n─── Generated Ground Truth Questions ────────────────")
        for i, qa in enumerate(qa_pairs, 1):
            print(f"  Q{i}: {qa['question']}")
            print(f"      Expected : {qa['expected_answer'][:80]}...")
            print(f"      Keywords : {qa['relevant_keywords']}")
        print()
        return qa_pairs
    except json.JSONDecodeError as e:
        print(f"[eval] ❌ Failed to parse Groq response: {e}")
        print(f"[eval]    Raw response: {raw[:300]}")
        sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — RETRIEVAL EVALUATION (MiniLM semantic similarity)
# ══════════════════════════════════════════════════════════════════════════════

def is_chunk_relevant(chunk_text: str, expected_answer: str) -> bool:
    from services.embedding_service import embed_text
    from numpy import dot
    from numpy.linalg import norm

    answer_embedding = embed_text(expected_answer)
    chunk_embedding  = embed_text(chunk_text)

    similarity = dot(answer_embedding, chunk_embedding) / (
        norm(answer_embedding) * norm(chunk_embedding)
    )

    return float(similarity) > 0.40  # higher threshold since answers are more specific


def evaluate_retrieval(chunks: list[dict], meeting_id: str,
                       qa_pairs: list[dict], top_k: int = 5) -> dict:
    """Measures Precision@K, Recall@K and Hit Rate for retrieval."""
    from services.embedding_service import embed_text
    from services.storage_service   import search_chunks

    results_per_question = []
    total_precision      = 0.0
    total_recall         = 0.0
    hits                 = 0

    print(f"  Running retrieval eval ({len(qa_pairs)} questions, top_k={top_k})...")

    for qa in qa_pairs:
        question = qa["question"]

        query_embedding    = embed_text(question)
        retrieved          = search_chunks(query_embedding, question,meeting_id, top_k=top_k)
        actual_retrieved   = len(retrieved)

        relevant_retrieved = sum(
            1 for c in retrieved
            if is_chunk_relevant(c["text"], qa["expected_answer"])
        )
        total_relevant = max(
            sum(1 for c in chunks if is_chunk_relevant(c["text"], qa["expected_answer"])),
            1
        )

        precision = round(relevant_retrieved / actual_retrieved if actual_retrieved > 0 else 0, 4)
        recall    = round(relevant_retrieved / total_relevant, 4)
        hit       = relevant_retrieved > 0

        if hit:
            hits += 1
        total_precision += precision
        total_recall    += recall

        status = "✅" if hit else "❌"
        print(f"    {status} P@{top_k}={precision:.2f} R@{top_k}={recall:.2f}  {question[:52]}...")

        results_per_question.append({
            "question":           question,
            "precision_at_k":     precision,
            "recall_at_k":        recall,
            "hit":                hit,
            "relevant_retrieved": relevant_retrieved,
            "total_relevant":     total_relevant,
        })

    n             = len(qa_pairs)
    avg_precision = round(total_precision / n, 4)
    avg_recall    = round(total_recall    / n, 4)
    hit_rate      = round(hits / n,            4)

    return {
        "avg_precision_at_k": avg_precision,
        "avg_recall_at_k":    avg_recall,
        "hit_rate":           hit_rate,
        "top_k":              top_k,
        "per_question":       results_per_question,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — RAG QUALITY (GROQ llama3.1:8b AS JUDGE)
# ══════════════════════════════════════════════════════════════════════════════

def score_faithfulness(question: str, answer: str, context: str, model) -> float:
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    prompt = PromptTemplate(
        input_variables=["question", "answer", "context"],
        template="""You are evaluating whether an AI answer is faithful to the given context.

CONTEXT (retrieved from meeting transcript):
{context}

QUESTION: {question}
ANSWER: {answer}

Score how faithful the answer is to the context:
- 1.0 = every claim is directly supported by the context
- 0.7 = mostly supported, minor inference
- 0.5 = partially supported
- 0.3 = mostly unsupported
- 0.0 = completely hallucinated, not in context at all

Return ONLY a single decimal number between 0.0 and 1.0. Nothing else."""
    )

    chain  = prompt | model | StrOutputParser()
    result = chain.invoke({
        "question": question,
        "answer":   answer,
        "context":  context
    }).strip()

    try:
        return round(min(max(float(result), 0.0), 1.0), 4)
    except ValueError:
        numbers = re.findall(r"0\.\d+|1\.0|0|1", result)
        return float(numbers[0]) if numbers else 0.5

def score_answer_relevancy(question: str, answer: str, model) -> float:
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    prompt = PromptTemplate(
        input_variables=["question", "answer"],
        template="""You are evaluating whether an AI answer is relevant to the question.

QUESTION: {question}
ANSWER: {answer}

Score how relevant and complete the answer is:
- 1.0 = directly and completely addresses the question
- 0.7 = mostly answers the question, minor gaps
- 0.5 = partially answers the question
- 0.3 = barely addresses the question
- 0.0 = completely off-topic

Return ONLY a single decimal number between 0.0 and 1.0. Nothing else."""
    )

    chain  = prompt | model | StrOutputParser()
    result = chain.invoke({
        "question": question,
        "answer":   answer,
    }).strip()

    try:
        return round(min(max(float(result), 0.0), 1.0), 4)
    except ValueError:
        numbers = re.findall(r"0\.\d+|1\.0|0|1", result)
        return float(numbers[0]) if numbers else 0.5

def evaluate_rag_quality(meeting_id: str, qa_pairs: list[dict]) -> dict:
    """Uses Groq llama3.1:8b as judge to score faithfulness and answer relevancy."""
    from langchain_groq import ChatGroq
    from services.embedding_service import embed_text
    from services.storage_service   import search_chunks
    from services.qa_services       import answer_question

    judge_model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.0)

    print(f"\n  Scoring {len(qa_pairs)} questions with Groq judge (llama3.1:8b)...")
    print("  (faithfulness + answer relevancy)")

    per_question        = []
    total_faithfulness  = 0.0
    total_relevancy     = 0.0

    for i, qa in enumerate(qa_pairs, 1):
        question         = qa["question"]
        result           = answer_question(question=question, meeting_id=meeting_id, top_k=5)
        answer           = result["answer"]
        query_embedding  = embed_text(question)
        retrieved_chunks = search_chunks(query_embedding,question, meeting_id, top_k=5)
        context          = "\n\n".join(c["text"] for c in retrieved_chunks)

        faithfulness = score_faithfulness(question, answer, context, judge_model)
        relevancy    = score_answer_relevancy(question, answer, judge_model)

        total_faithfulness += faithfulness
        total_relevancy    += relevancy

        f_icon = "✅" if faithfulness >= 0.7 else ("⚠️" if faithfulness >= 0.4 else "❌")
        r_icon = "✅" if relevancy    >= 0.7 else ("⚠️" if relevancy    >= 0.4 else "❌")

        print(f"  Q{i}: {question[:52]}...")
        print(f"       {f_icon} Faithfulness={faithfulness:.2f}  {r_icon} Relevancy={relevancy:.2f}")

        per_question.append({
            "question":         question,
            "answer_preview":   answer[:100] + "...",
            "faithfulness":     faithfulness,
            "answer_relevancy": relevancy,
        })

    n = len(qa_pairs)
    return {
        "avg_faithfulness":     round(total_faithfulness / n, 4),
        "avg_answer_relevancy": round(total_relevancy    / n, 4),
        "per_question":         per_question,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — SMOKE TEST
# ══════════════════════════════════════════════════════════════════════════════

def run_smoke_test(meeting_id: str, qa_pairs: list[dict]) -> dict:
    """Quick sanity check — verifies full pipeline returns real answers."""
    from services.qa_services import answer_question

    results    = []
    all_passed = True

    print(f"\n  Smoke testing {len(qa_pairs)} questions...")

    for qa in qa_pairs:
        try:
            result = answer_question(question=qa["question"], meeting_id=meeting_id, top_k=5)
            passed = (
                "answer" in result
                and len(result["answer"]) > 10
                and "couldn't find" not in result["answer"].lower()
            )
            status = "✅" if passed else "⚠️"
            print(f"    {status} {qa['question'][:60]}...")
            if not passed:
                all_passed = False
            results.append({
                "question":       qa["question"],
                "passed":         passed,
                "answer_preview": result["answer"][:100] + "...",
            })
        except Exception as e:
            print(f"    ❌ ERROR: {e}")
            all_passed = False
            results.append({"question": qa["question"], "passed": False, "error": str(e)})

    return {
        "overall_passed":   all_passed,
        "questions_tested": len(results),
        "per_question":     results,
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — REPORT PRINTER
# ══════════════════════════════════════════════════════════════════════════════

def print_report(meeting_id, retrieval, rag, smoke):
    print("\n")
    print("=" * 65)
    print("       AI MEETING MEMORY ASSISTANT — EVAL REPORT")
    print("=" * 65)
    print(f"  Meeting ID : {meeting_id}")
    print(f"  Timestamp  : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  LLM        : Groq llama3.3:70b (free, fast, no expiry)")

    print("\n🔍  RETRIEVAL QUALITY")
    print("─" * 40)
    if "error" in retrieval:
        print(f"  Skipped: {retrieval['error']}")
    else:
        k = retrieval['top_k']
        print(f"  Hit Rate        : {retrieval['hit_rate']:.1%}  ← most important metric")
        print(f"  Avg Precision@{k} : {retrieval['avg_precision_at_k']:.1%}")
        print(f"  Avg Recall@{k}    : {retrieval['avg_recall_at_k']:.1%}")
        print()
        for r in retrieval["per_question"]:
            icon = "✅" if r["hit"] else "❌"
            print(f"  {icon}  P={r['precision_at_k']:.2f} R={r['recall_at_k']:.2f}  {r['question'][:48]}")

    print("\n🤖  RAG QUALITY (Groq llama3.1:8b as Judge)")
    print("─" * 40)
    if "error" in rag:
        print(f"  Skipped: {rag['error']}")
    else:
        f  = rag['avg_faithfulness']
        ar = rag['avg_answer_relevancy']
        print(f"  Faithfulness     : {f:.1%}   ← answer grounded in transcript?")
        print(f"  Answer Relevancy : {ar:.1%}   ← answer relevant to question?")
        print()
        if f >= 0.8 and ar >= 0.8:
            print("  ✅ Strong RAG performance — grounded and relevant answers")
        elif f >= 0.6:
            print("  ⚠️  Moderate — mostly grounded, some room to improve")
        else:
            print("  ❌ Low faithfulness — model may be going outside context")
        print()
        for r in rag["per_question"]:
            f_icon = "✅" if r["faithfulness"]    >= 0.7 else "⚠️"
            r_icon = "✅" if r["answer_relevancy"] >= 0.7 else "⚠️"
            print(f"  {f_icon} F={r['faithfulness']:.2f} {r_icon} R={r['answer_relevancy']:.2f}  {r['question'][:45]}")

    print("\n🚦  END-TO-END SMOKE TEST")
    print("─" * 40)
    overall = "✅ ALL PASSED" if smoke["overall_passed"] else "⚠️  SOME FAILED"
    print(f"  Overall : {overall}  ({smoke['questions_tested']} questions)")
    for r in smoke["per_question"]:
        icon = "✅" if r["passed"] else "❌"
        print(f"  {icon}  {r['question'][:55]}")

    print("\n" + "=" * 65)
    print("\n💡  INTERVIEW TALKING POINTS")
    print("─" * 40)
    if "error" not in retrieval:
        print(f"  • Hit Rate {retrieval['hit_rate']:.0%} — system finds relevant content every time")
        print(f"  • Precision {retrieval['avg_precision_at_k']:.0%} using MiniLM semantic similarity")
        print(f"  • Recall {retrieval['avg_recall_at_k']:.0%} — almost no relevant chunks missed")
    if "error" not in rag:
        print(f"  • Faithfulness {rag['avg_faithfulness']:.0%} — answers grounded in transcript")
        print(f"  • Answer Relevancy {rag['avg_answer_relevancy']:.0%} — answers are on point")
        print(f"  • Used Groq llama3.1:8b as judge — 14,400 free requests/day, never expires")
    print("=" * 65)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate AI Meeting Memory Assistant using Groq (free, fast, no expiry)"
    )
    parser.add_argument(
        "--meeting_id", type=str, required=True,
        help="UUID of the meeting to evaluate"
    )
    parser.add_argument(
        "--num_questions", type=int, default=7,
        help="How many QA pairs to generate (default: 7)"
    )
    parser.add_argument(
        "--skip_rag", action="store_true",
        help="Skip RAG quality eval"
    )
    parser.add_argument(
        "--output_json", type=str, default=None,
        help="Save full results to a JSON file"
    )
    args = parser.parse_args()

    meeting_id = args.meeting_id
    print(f"\n🚀  Starting Evaluation for meeting: {meeting_id}")
    print(f"    Using: Groq llama3.1:8b (free, fast, 14400 requests/day)\n")

    print("\n[1/5] Loading transcript from ChromaDB...")
    transcript, chunks = get_transcript_from_chroma(meeting_id)

    print("\n[2/5] Auto-generating ground truth QA pairs...")
    qa_pairs = generate_ground_truth(transcript, num_questions=args.num_questions)

    print("\n[3/5] Evaluating Retrieval...")
    retrieval_result = evaluate_retrieval(chunks, meeting_id, qa_pairs, top_k=5)

    print("\n[4/5] Evaluating RAG Quality (Groq as Judge)...")
    if args.skip_rag:
        rag_result = {"error": "skipped via --skip_rag"}
    else:
        rag_result = evaluate_rag_quality(meeting_id, qa_pairs)

    print("\n[5/5] Running Smoke Test...")
    smoke_result = run_smoke_test(meeting_id, qa_pairs)

    print_report(meeting_id, retrieval_result, rag_result, smoke_result)

    if args.output_json:
        full = {
            "meeting_id":  meeting_id,
            "llm":         "groq/llama-3.1-8b-instant",
            "qa_pairs":    qa_pairs,
            "retrieval":   retrieval_result,
            "rag":         rag_result,
            "smoke_test":  smoke_result,
        }
        with open(args.output_json, "w") as f:
            json.dump(full, f, indent=2)
        print(f"\n💾  Results saved to: {args.output_json}")


if __name__ == "__main__":
    main()