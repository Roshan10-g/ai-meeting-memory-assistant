"""
main.py
-------
FastAPI backend for AI Meeting Memory Assistant.

Endpoints:
  POST /upload              — upload audio → transcribe → map names → chunk → embed → store → summarise
  GET  /meetings            — list all past meetings (from SQLite)
  GET  /meetings/{id}       — get one meeting's details + summary
  DELETE /meetings/{id}     — delete a meeting record
  POST /ask                 — ask a question about a specific meeting
  GET  /                    — serves React frontend
"""

import uuid
import shutil
import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Header, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ─── Internal services ────────────────────────────────────────────────────────
from services.transcription_service  import transcribe_audio
from services.name_mapping_service   import map_speaker_names   # NEW
from services.chunking_service       import chunk_transcript
from services.embedding_service      import embed_chunks, embed_text
from services.storage_service        import store_chunks, search_chunks
from services.summary_service        import generate_summary
from services.qa_services            import answer_question
from database                        import (
    init_db,
    save_meeting,
    get_all_meetings,
    get_meeting,
    delete_meeting,
    create_user,
    get_user_by_email,
    get_user_by_id,
)

# ─── App setup ────────────────────────────────────────────────────────────────

app = FastAPI(title="AI Meeting Memory Assistant")

# ─── CORS — allow Next.js frontend on port 3000 ───────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialise SQLite on startup
init_db()

# Folder where uploaded audio files are saved temporarily
UPLOAD_DIR = Path("../meetings/raw_audio")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ─── Auth config ──────────────────────────────────────────────────────────────

_AUTH_SECRET_DEFAULT = "dev-secret-change-me"
AUTH_SECRET = os.getenv("AUTH_SECRET", _AUTH_SECRET_DEFAULT)
if AUTH_SECRET == _AUTH_SECRET_DEFAULT:
    import warnings
    warnings.warn(
        "AUTH_SECRET is using the insecure default. Set the AUTH_SECRET "
        "environment variable before deploying to production.",
        stacklevel=1,
    )

TOKEN_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days


# ─── Request/Response models ──────────────────────────────────────────────────

class AskRequest(BaseModel):
    meeting_id: str
    question:   str


class AuthRequest(BaseModel):
    email:    str
    password: str


# ─── Auth helpers ─────────────────────────────────────────────────────────────

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def _hmac_sign(signing_input: str) -> bytes:
    return hmac.HMAC(
        AUTH_SECRET.encode("utf-8"),
        signing_input.encode("ascii"),
        hashlib.sha256,
    ).digest()


def hash_password(password: str) -> str:
    salt   = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        260_000,
    )
    return f"pbkdf2_sha256${salt}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, salt, digest_hex = stored_hash.split("$", 2)
        if algorithm != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt.encode("utf-8"),
            260_000,
        ).hex()
        return hmac.compare_digest(digest, digest_hex)
    except ValueError:
        return False


def create_access_token(user: dict) -> str:
    header  = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub":   user["user_id"],
        "email": user["email"],
        "exp":   int(time.time()) + TOKEN_TTL_SECONDS,
    }
    signing_input = ".".join([
        _b64url_encode(json.dumps(header,  separators=(",", ":")).encode("utf-8")),
        _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")),
    ])
    signature = _hmac_sign(signing_input)
    return f"{signing_input}.{_b64url_encode(signature)}"


def decode_access_token(token: str) -> dict:
    try:
        header_b64, payload_b64, signature_b64 = token.split(".", 2)
        signing_input = f"{header_b64}.{payload_b64}"
        expected      = _hmac_sign(signing_input)
        if not hmac.compare_digest(expected, _b64url_decode(signature_b64)):
            raise ValueError("Bad signature")
        payload = json.loads(_b64url_decode(payload_b64))
        if int(payload.get("exp", 0)) < int(time.time()):
            raise ValueError("Token expired")
        return payload
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


def current_user(
    authorization: str | None = Header(default=None),
    token:         str | None = Query(default=None),
) -> dict:
    """
    Resolves the current user from either:
      - Authorization: Bearer <token>  header  (preferred)
      - ?token=<token>                 query param (used for audio streaming)
    """
    raw_token = token
    if authorization and authorization.startswith("Bearer "):
        raw_token = authorization.removeprefix("Bearer ").strip()
    if not raw_token:
        raise HTTPException(status_code=401, detail="Authentication required")

    payload = decode_access_token(raw_token)
    user    = get_user_by_id(payload["sub"])
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user


def auth_response(user: dict) -> dict:
    return {
        "access_token": create_access_token(user),
        "token_type":   "bearer",
        "user": {
            "user_id": user["user_id"],
            "email":   user["email"],
        },
    }


# ─── Auth routes ──────────────────────────────────────────────────────────────

@app.post("/auth/signup")
def signup(body: AuthRequest):
    email    = body.email.strip().lower()
    password = body.password

    if not email or "@" not in email:
        raise HTTPException(status_code=400, detail="Enter a valid email address")
    if len(password) < 8:
        raise HTTPException(status_code=400, detail="Password must be at least 8 characters")
    if get_user_by_email(email):
        raise HTTPException(status_code=409, detail="Email is already registered")

    user = create_user(
        user_id=str(uuid.uuid4()),
        email=email,
        password_hash=hash_password(password),
    )
    return auth_response(user)


@app.post("/auth/login")
def login(body: AuthRequest):
    email = body.email.strip().lower()
    user  = get_user_by_email(email)

    if not user or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    return auth_response(user)


@app.get("/auth/me")
def me(user: dict = Depends(current_user)):
    return {
        "user_id": user["user_id"],
        "email":   user["email"],
    }


# ─── Meeting routes ───────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_meeting(file: UploadFile = File(...), user: dict = Depends(current_user)):
    """
    Full pipeline:
      1. Save uploaded audio to disk
      2. Transcribe with Whisper
      3. Map speaker names using Groq       ← NEW
      4. Chunk the transcript
      5. Embed chunks with MiniLM
      6. Store in ChromaDB
      7. Generate structured summary
      8. Save meeting record to SQLite      ← now saves speaker_mapping too
      9. Return summary + meeting_id + speaker_mapping to frontend
    """

    # --- 1. Save file ---
    meeting_id = str(uuid.uuid4())
    suffix     = Path(file.filename).suffix
    audio_path = UPLOAD_DIR / f"{meeting_id}{suffix}"

    with audio_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    print(f"[upload] Saved audio → {audio_path}")

    # --- 2. Transcribe ---
    transcript_text, segments = transcribe_audio(str(audio_path))
    print(f"[upload] Transcription done — {len(transcript_text)} chars")

    # --- 3. Map speaker names ------------------------------------------------
    # Groq reads context clues and returns a mapping dict only.
    # Transcript text is NOT modified — SPEAKER_XX labels are preserved.
    # Mapping is stored as metadata alongside chunks (safer than replacing).
    # If mapping is wrong, only metadata needs correction — not all chunks.
    speaker_mapping = map_speaker_names(transcript_text)
    print(f"[upload] Speaker mapping: {speaker_mapping}")
    # -------------------------------------------------------------------------

    # --- 4. Chunk ---
    # Use original transcript_text (SPEAKER_XX labels preserved).
    # speaker_mapping is passed separately and stored as chunk metadata.
    transcript_data = {
        "transcript_text": transcript_text,     # ← original labels preserved
        "segments":        segments,
    }
    chunks = chunk_transcript(
        transcript_data,
        meeting_id=meeting_id,
        speaker_mapping=speaker_mapping,        # ← stored as metadata, not baked in
    )

    # --- 5. Embed ---
    embedded_chunks = embed_chunks(chunks)

    # --- 6. Store in ChromaDB ---
    store_chunks(embedded_chunks)
    print(f"[upload] Stored {len(embedded_chunks)} chunks in ChromaDB")

    # --- 7. Summarise ---
    summary = generate_summary(transcript_text)     # ← original transcript
    print(f"[upload] Summary generated ✅")

    # --- 8. Persist to SQLite ---
    save_meeting(
        meeting_id=meeting_id,
        user_id=user["user_id"],
        filename=file.filename,
        summary=summary,
        speaker_mapping=speaker_mapping,           # ← NEW
    )

    # --- 9. Return to frontend ---
    return {
        "meeting_id":      meeting_id,
        "filename":        file.filename,
        "summary":         summary,
        "speaker_mapping": speaker_mapping,        # ← NEW — frontend can display this
    }


@app.get("/meetings")
def list_meetings(user: dict = Depends(current_user)):
    return get_all_meetings(user["user_id"])


@app.get("/meetings/{meeting_id}")
def get_meeting_detail(meeting_id: str, user: dict = Depends(current_user)):
    meeting = get_meeting(meeting_id, user["user_id"])
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")
    return meeting


@app.delete("/meetings/{meeting_id}")
def remove_meeting(meeting_id: str, user: dict = Depends(current_user)):
    meeting = get_meeting(meeting_id, user["user_id"])
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")
    delete_meeting(meeting_id)
    return {"deleted": meeting_id}


@app.get("/audio/{meeting_id}")
def get_meeting_audio(meeting_id: str, user: dict = Depends(current_user)):
    """
    Streams the original uploaded audio file for waveform playback.
    Token can be passed as ?token= query param since browsers can't set
    Authorization headers on <audio> src requests.
    """
    meeting = get_meeting(meeting_id, user["user_id"])
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")

    original_suffix = Path(meeting["filename"]).suffix
    candidates      = []
    if original_suffix:
        candidates.append(UPLOAD_DIR / f"{meeting_id}{original_suffix}")
    candidates.extend(sorted(UPLOAD_DIR.glob(f"{meeting_id}.*")))

    for audio_path in candidates:
        if audio_path.exists() and audio_path.is_file():
            return FileResponse(audio_path)

    raise HTTPException(status_code=404, detail="Audio file not found")


@app.post("/ask")
def ask_question(body: AskRequest, user: dict = Depends(current_user)):
    meeting = get_meeting(body.meeting_id, user["user_id"])
    if not meeting:
        raise HTTPException(status_code=404, detail="Meeting not found")

    result = answer_question(
        question=body.question,
        meeting_id=body.meeting_id,
    )
    return result


# ─── Serve React frontend ─────────────────────────────────────────────────────

app.mount("/static", StaticFiles(directory="static/static"), name="static")

@app.get("/{full_path:path}")
def serve_react(full_path: str):
    index = Path("static/index.html")
    if index.exists():
        return FileResponse(index)
    return {"error": "Frontend not built yet. Run: npm run build"}