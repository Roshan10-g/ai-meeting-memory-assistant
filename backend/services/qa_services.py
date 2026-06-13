"""
qa_services.py
--------------
Answers user questions about a specific meeting using:
1. MiniLM to embed the question (dense vector)
2. Hybrid search (Dense + BM25 + Weighted RRF + Cross-encoder Rerank)
3. Groq llama3.1:8b to generate the answer

Changes from original:
  - search_chunks() receives query_text for BM25 and cross-encoder
  - Sources now include rerank_score alongside rrf_score and distance
  - Improved prompt: hallucination guard, partial answer, conflict detection,
    uncertainty instruction, quote preference
"""

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from services.embedding_service import embedding_model
from services.storage_service import search_chunks

# ─── MODEL ─────────────────────────────────────────────────────────────────────

model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5)

# ─── QA PROMPT (improved) ──────────────────────────────────────────────────────

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an AI assistant that answers questions about meeting transcripts.

Below are relevant excerpts from a meeting transcript.

MEETING EXCERPTS:
{context}

---

QUESTION: {question}

Instructions:
- Use ONLY information explicitly stated in the excerpts. Do not infer, assume, or speculate.
- Give a SHORT and DIRECT answer in 1-2 sentences maximum.
- Do NOT reference chunk numbers or timestamps in your answer.
- Give a natural flowing answer as if reading from the transcript.
- Prefer wording that closely matches the excerpts rather than paraphrasing heavily.
- If only part of the answer is available, answer using only that information and do not imply it is complete.
- If the excerpts contain conflicting information, state that the excerpts are inconsistent.
- If the excerpts do not clearly answer the question, say: "This information is not available in the meeting content."
- Do NOT make up or guess any information.

ANSWER:"""
)

chain = prompt | model | StrOutputParser()

# ─── SUMMARY PROMPT ────────────────────────────────────────────────────────────

summary_prompt = PromptTemplate(
    input_variables=["transcript"],
    template="""You are an AI assistant that summarizes meeting transcripts.

MEETING TRANSCRIPT:
{transcript}

Instructions:
- Provide a structured summary with these sections:
  1. Key Discussion Points
  2. Decisions Made
  3. Action Items
  4. Next Steps
- Be concise and clear.
- Use bullet points for each section.

SUMMARY:"""
)

summary_chain = summary_prompt | model | StrOutputParser()


# ─── MAIN FUNCTIONS ────────────────────────────────────────────────────────────

GREETINGS = {
    "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
    "howdy", "what's up", "thank you", "thanks", "thank you so much",
    "thanks a lot", "great", "awesome", "ok", "okay", "got it", "nice",
    "cool", "perfect", "bye", "goodbye", "see you", "take care"
}

def answer_question(question: str, meeting_id: str, top_k: int = 5) -> dict:

    # Step 1 — Handle greetings without any LLM or search
    if question.strip().lower() in GREETINGS:
        return {
            "question": question,
            "answer":   "Hello! Feel free to ask me anything about the meeting.",
            "sources":  [],
        }

    # Step 2 — Embed the question
    question_embedding = embedding_model.encode([question])[0].tolist()

    # Step 3 — Hybrid search (dense + BM25 + Weighted RRF + Cross-encoder rerank)
    chunks = search_chunks(
        query_embedding=question_embedding,
        query_text=question,
        meeting_id=meeting_id,
        top_k=top_k,
    )

    # Step 4 — No relevant chunks = topic not in meeting
    if not chunks:
        return {
            "question": question,
            "answer":   "This topic wasn't discussed in the meeting.",
            "sources":  [],
        }

    # Step 5 — Build context string
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(f"[Excerpt {i+1}]\n{chunk['text']}")
    context = "\n\n---\n\n".join(context_parts)

    # Step 6 — Generate answer grounded in transcript chunks
    answer = chain.invoke({"context": context, "question": question})

    # Step 7 — Collect sources
    sources = [
        {
            "chunk_id":     chunk["chunk_id"],
            "timestamp":    chunk["timestamp"],
            "distance":     chunk["distance"],
            "rrf_score":    chunk.get("rrf_score",    None),
            "rerank_score": chunk.get("rerank_score", None),
        }
        for chunk in chunks
    ]

    return {"question": question, "answer": answer, "sources": sources}


def generate_summary(transcript: str) -> str:
    """Generates a structured summary of the meeting transcript."""
    return summary_chain.invoke({"transcript": transcript})


# ─── QUICK TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    TEST_MEETING_ID = "paste-your-meeting-uuid-here"
    TEST_QUESTION   = "What was discussed in the meeting?"

    result = answer_question(question=TEST_QUESTION, meeting_id=TEST_MEETING_ID)

    print("\n─── QA Result ───────────────────────────────────────")
    print(f"Question : {result['question']}")
    print(f"Answer   : {result['answer']}")
    print(f"Sources  : {result['sources']}")