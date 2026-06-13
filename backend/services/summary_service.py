"""
summary_service.py
------------------
Generates a structured summary of a meeting transcript using Gemini.

Output includes:
  - Overview
  - Key Discussion Points
  - Action Items (with owner and deadline)
  - Key Decisions
  - Participants
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import json
import re

load_dotenv()

# ─── MODEL SETUP ───────────────────────────────────────────────────────────────

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.3
)

# ─── PROMPT ────────────────────────────────────────────────────────────────────

prompt = PromptTemplate(
    input_variables=["transcript"],
    template="""You are an expert meeting analyst. Analyze the meeting transcript below and extract structured information.

MEETING TRANSCRIPT:
{transcript}

---

Return your response as a valid JSON object with EXACTLY this structure:
{{
  "overview": "2-3 sentence summary of the overall meeting purpose and outcome",
  "key_points": [
    "point 1",
    "point 2",
    "point 3"
  ],
  "action_items": [
    {{"owner": "Person Name", "task": "what they need to do", "deadline": "by when or Unknown"}},
    {{"owner": "Person Name", "task": "what they need to do", "deadline": "by when or Unknown"}}
  ],
  "decisions": [
    "decision 1",
    "decision 2"
  ],
  "participants": ["Name1", "Name2"]
}}

Rules:
- Return ONLY the JSON object, no extra text, no markdown backticks
- If information is not available, use empty array [] or "Not mentioned"
- Keep each point concise, one sentence max
- Extract real names from transcript for participants and action item owners
"""
)

chain = prompt | model | StrOutputParser()


# ─── MAIN FUNCTION ─────────────────────────────────────────────────────────────

def generate_summary(transcript_text: str) -> dict:
    """
    Generate a structured summary from a meeting transcript.

    Args:
        transcript_text: full cleaned transcript string

    Returns:
        dict with keys: overview, key_points, action_items, decisions, participants
    """

    print("[summary_service] Generating structured summary...")

    try:
        raw = chain.invoke({"transcript": transcript_text})

        # Clean up response — remove markdown backticks if model adds them
        clean = raw.strip()
        clean = re.sub(r"^```json\s*", "", clean)
        clean = re.sub(r"^```\s*",     "", clean)
        clean = re.sub(r"\s*```$",     "", clean)

        result = json.loads(clean)

        print("[summary_service] Summary generated ✅")
        return result

    except json.JSONDecodeError as e:
        print(f"[summary_service] JSON parse error: {e}")
        print(f"[summary_service] Raw response: {raw}")
        # Return fallback structure
        return {
            "overview":     "Summary could not be generated.",
            "key_points":   [],
            "action_items": [],
            "decisions":    [],
            "participants": []
        }
    except Exception as e:
        print(f"[summary_service] Error: {e}")
        return {
            "overview":     "Summary could not be generated.",
            "key_points":   [],
            "action_items": [],
            "decisions":    [],
            "participants": []
        }


# ─── QUICK TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sample = """
    Welcome everyone to the weekly product sync.
    Aman gave an update on the backend. The transcription pipeline is working with Whisper and FFmpeg.
    The chunking service uses LangChain RecursiveCharacterTextSplitter with chunk size 800 and overlap 150.
    Embeddings are generated using all-MiniLM-L6-v2 model producing 384 dimensional vectors.
    ChromaDB was chosen as the vector database for phase one.
    Action items: Aman finishes QA service by Wednesday. Roshan sets up FastAPI routes by Thursday.
    Full pipeline test on Friday. No blockers reported.
    """

    result = generate_summary(sample)

    print("\n─── Summary Output ───────────────────────────────")
    print(f"Overview     : {result['overview']}")
    print(f"Key Points   : {result['key_points']}")
    print(f"Action Items : {result['action_items']}")
    print(f"Decisions    : {result['decisions']}")
    print(f"Participants : {result['participants']}")