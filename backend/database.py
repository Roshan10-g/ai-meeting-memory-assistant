"""
database.py
-----------
SQLite persistence for the Meeting Memory Assistant.

Tables:
  users    — registered accounts
  meetings — one row per uploaded meeting, linked to a user
"""

import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone

# ─── CONFIG ────────────────────────────────────────────────────────────────────

DB_PATH = Path(__file__).resolve().parent / "meetings.db"


# ─── SETUP ─────────────────────────────────────────────────────────────────────

def init_db():
    """
    Creates tables if they don't exist yet.
    Safe to call every time the app starts.
    """
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id       TEXT PRIMARY KEY,
                email         TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at    TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS meetings (
                meeting_id      TEXT PRIMARY KEY,
                user_id         TEXT,
                filename        TEXT NOT NULL,
                uploaded_at     TEXT NOT NULL,
                summary_json    TEXT,
                speaker_mapping TEXT,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        """)
        # ── Migration guards — add columns to existing DBs ──────────────────
        columns = [row[1] for row in conn.execute("PRAGMA table_info(meetings)").fetchall()]

        if "user_id" not in columns:
            conn.execute("ALTER TABLE meetings ADD COLUMN user_id TEXT")

        # NEW: add speaker_mapping column for existing DBs that predate name mapping
        if "speaker_mapping" not in columns:
            conn.execute("ALTER TABLE meetings ADD COLUMN speaker_mapping TEXT")

        conn.commit()
    print(f"[database] DB ready at {DB_PATH}")


# ─── USERS ─────────────────────────────────────────────────────────────────────

def create_user(user_id: str, email: str, password_hash: str) -> dict:
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO users (user_id, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (user_id, email.lower(), password_hash, created_at)
        )
        remaining_orphans = conn.execute(
            "SELECT COUNT(*) FROM meetings WHERE user_id IS NULL"
        ).fetchone()[0]
        if remaining_orphans > 0:
            user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if user_count == 1:
                conn.execute(
                    "UPDATE meetings SET user_id = ? WHERE user_id IS NULL",
                    (user_id,)
                )
        conn.commit()

    return {
        "user_id":    user_id,
        "email":      email.lower(),
        "created_at": created_at,
    }


def get_user_by_email(email: str) -> dict | None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email.lower(),)
        ).fetchone()

    if row is None:
        return None

    return {
        "user_id":       row["user_id"],
        "email":         row["email"],
        "password_hash": row["password_hash"],
        "created_at":    row["created_at"],
    }


def get_user_by_id(user_id: str) -> dict | None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT user_id, email, created_at FROM users WHERE user_id = ?",
            (user_id,)
        ).fetchone()

    if row is None:
        return None

    return {
        "user_id":    row["user_id"],
        "email":      row["email"],
        "created_at": row["created_at"],
    }


# ─── MEETINGS ──────────────────────────────────────────────────────────────────

def save_meeting(
    meeting_id: str,
    user_id: str,
    filename: str,
    summary: dict,
    speaker_mapping: dict | None = None,   # NEW — optional, defaults to None
):
    uploaded_at      = datetime.now(timezone.utc).isoformat()
    summary_json     = json.dumps(summary)
    # Store mapping as JSON string, or NULL if not provided
    speaker_map_json = json.dumps(speaker_mapping) if speaker_mapping else None

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO meetings
                (meeting_id, user_id, filename, uploaded_at, summary_json, speaker_mapping)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (meeting_id, user_id, filename, uploaded_at, summary_json, speaker_map_json)
        )
        conn.commit()

    print(f"[database] Saved meeting {meeting_id} ({filename})")


def get_all_meetings(user_id: str) -> list[dict]:
    """Returns all meetings for a user, newest first."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM meetings WHERE user_id = ? ORDER BY uploaded_at DESC",
            (user_id,)
        ).fetchall()

    return [
        {
            "meeting_id":      row["meeting_id"],
            "filename":        row["filename"],
            "uploaded_at":     row["uploaded_at"],
            "summary":         json.loads(row["summary_json"]) if row["summary_json"] else {},
            # NEW — return speaker mapping, empty dict if not available
            "speaker_mapping": json.loads(row["speaker_mapping"]) if row["speaker_mapping"] else {},
        }
        for row in rows
    ]


def get_meeting(meeting_id: str, user_id: str | None = None) -> dict | None:
    """Returns a single meeting. Pass user_id to enforce ownership."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        if user_id is None:
            row = conn.execute(
                "SELECT * FROM meetings WHERE meeting_id = ?",
                (meeting_id,)
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM meetings WHERE meeting_id = ? AND user_id = ?",
                (meeting_id, user_id)
            ).fetchone()

    if row is None:
        return None

    return {
        "meeting_id":      row["meeting_id"],
        "user_id":         row["user_id"],
        "filename":        row["filename"],
        "uploaded_at":     row["uploaded_at"],
        "summary":         json.loads(row["summary_json"]) if row["summary_json"] else {},
        # NEW — return speaker mapping, empty dict if not available
        "speaker_mapping": json.loads(row["speaker_mapping"]) if row["speaker_mapping"] else {},
    }


def delete_meeting(meeting_id: str, user_id: str | None = None):
    """
    Deletes a meeting record from SQLite.
    Note: does NOT delete ChromaDB chunks — handle separately if needed.
    """
    with sqlite3.connect(DB_PATH) as conn:
        if user_id:
            conn.execute(
                "DELETE FROM meetings WHERE meeting_id = ? AND user_id = ?",
                (meeting_id, user_id)
            )
        else:
            conn.execute(
                "DELETE FROM meetings WHERE meeting_id = ?",
                (meeting_id,)
            )
        conn.commit()
    print(f"[database] Deleted meeting {meeting_id}")