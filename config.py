"""All tunable constants for SmartDoc AI in one place."""

from __future__ import annotations

import os
from pathlib import Path

APP_NAME: str = "SmartDoc AI"
BASE_DIR: Path = Path(__file__).resolve().parent

# --- PDF intake ---------------------------------------------------------------------------------
MAX_PDF_MB: float = 20.0
MAX_PDF_PAGES: int = 300
MIN_TEXT_CHARS: int = 50  # fewer extracted characters in the whole file means "no text layer"

# --- Chunking and retrieval ---------------------------------------------------------------------
CHUNK_CHARS: int = 1000
CHUNK_OVERLAP: int = 150
MIN_CHUNK_CHARS: int = 40
TOP_K: int = 5
# Cosine similarity below this is treated as "not in the document". TF-IDF cosine scores of genuinely
# related passages are usually well above it; unrelated ones are near zero.
MIN_RELEVANCE: float = 0.08

# --- Language model -----------------------------------------------------------------------------
DEFAULT_MODEL: str = os.environ.get("SMARTDOC_MODEL", "claude-sonnet-5-5")
API_KEY_ENV: str = "ANTHROPIC_API_KEY"
PASSWORD_ENV: str = "SMARTDOC_PASSWORD"  # optional access password; also unlocks the owner's key on a public host
ANSWER_MAX_TOKENS: int = 900
SUMMARY_MAX_TOKENS: int = 1200
NOTES_MAX_TOKENS: int = 1800
ENTITY_MAX_TOKENS: int = 1200
REQUEST_TIMEOUT_S: float = 60.0
MAX_RETRIES: int = 2

# --- Long-document handling ---------------------------------------------------------------------
BATCH_CHARS: int = 12_000  # characters of document text per model call when summarising
MAX_MODEL_CALLS_PER_TASK: int = 12  # batches grow instead of the call count when a document is huge

# --- Question box -------------------------------------------------------------------------------
MAX_QUESTION_CHARS: int = 1000
NOT_FOUND_MESSAGE: str = "I could not find this in the uploaded document."

# --- Storage ------------------------------------------------------------------------------------
DB_ENV: str = "SMARTDOC_DB_PATH"
DEFAULT_AUTH_PATH: Path = BASE_DIR / "data" / "auth.db"
# Ask for a password before showing the app. Override with the SMARTDOC_LOGIN environment variable (0 or 1).
REQUIRE_LOGIN: bool = True
DEFAULT_DB_PATH: Path = BASE_DIR / "data" / "smartdoc.db"
PUBLIC_HOST_SUFFIXES: tuple[str, ...] = (".streamlit.app",)
