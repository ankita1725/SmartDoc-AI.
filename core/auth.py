"""A single app password with a one-time recovery code. Nothing is stored in plain text.

* The password and the recovery code are stored only as salted scrypt hashes.
* Five wrong guesses in a row (password or recovery code) lock the app for a minute, across all sessions.
* Resetting the password with the recovery code issues a new recovery code; the old one stops working.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import sqlite3
import threading
import time
from typing import Callable

import config

MIN_PASSWORD_CHARS = 8
MAX_PASSWORD_CHARS = 128
MAX_FAILURES = 5
LOCK_SECONDS = 60


class AuthError(ValueError):
    """A password or recovery attempt failed. The message is safe to show."""


def _hash(secret: str, salt: bytes) -> bytes:
    return hashlib.scrypt(secret.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)


def new_recovery_code() -> str:
    """80 random bits shown as ABCD-EFGH-IJKL-MNOP."""
    raw = base64.b32encode(secrets.token_bytes(10)).decode("ascii")
    return "-".join(raw[i:i + 4] for i in range(0, 16, 4))


def normalise_code(code: str) -> str:
    return "".join(ch for ch in (code or "").upper() if ch.isalnum())


def check_password_rules(password: str) -> None:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_CHARS:
        raise AuthError(f"The password must have at least {MIN_PASSWORD_CHARS} characters.")
    if len(password) > MAX_PASSWORD_CHARS:
        raise AuthError(f"The password can have at most {MAX_PASSWORD_CHARS} characters.")


class AuthStore:
    def __init__(self, path: str | os.PathLike[str] | None = None, now_fn: Callable[[], float] = time.time) -> None:
        raw = path if path is not None else os.environ.get("SMARTDOC_AUTH_PATH") or config.DEFAULT_AUTH_PATH
        self.path = str(raw) if str(raw) == ":memory:" else str(Path(raw) if Path(raw).is_absolute()
                                                                  else config.BASE_DIR / raw)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._now = now_fn
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS auth (id INTEGER PRIMARY KEY CHECK (id = 1), pw_salt BLOB NOT NULL, "
            "pw_hash BLOB NOT NULL, rc_salt BLOB NOT NULL, rc_hash BLOB NOT NULL, "
            "failed INTEGER NOT NULL DEFAULT 0, locked_until REAL NOT NULL DEFAULT 0)")
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __del__(self) -> None:
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def is_set(self) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM auth WHERE id = 1").fetchone() is not None

    def seconds_locked(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT locked_until FROM auth WHERE id = 1").fetchone()
        return max(0, int(round(row[0] - self._now()))) if row else 0

    def _store(self, password: str) -> str:
        code = new_recovery_code()
        pw_salt, rc_salt = os.urandom(16), os.urandom(16)
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO auth (id, pw_salt, pw_hash, rc_salt, rc_hash, failed, locked_until) "
                "VALUES (1, ?, ?, ?, ?, 0, 0)",
                (pw_salt, _hash(password, pw_salt), rc_salt, _hash(normalise_code(code), rc_salt)))
        return code

    def set_password(self, password: str) -> str:
        """First-time setup. Returns the recovery code, which is not stored and cannot be shown again."""
        check_password_rules(password)
        with self._lock:
            if self.is_set():
                raise AuthError("A password is already set.")
            return self._store(password)

    def _fail(self) -> None:
        with self._conn:
            self._conn.execute("UPDATE auth SET failed = failed + 1 WHERE id = 1")
            failed = self._conn.execute("SELECT failed FROM auth WHERE id = 1").fetchone()[0]
            if failed >= MAX_FAILURES:
                self._conn.execute("UPDATE auth SET failed = 0, locked_until = ? WHERE id = 1",
                                   (self._now() + LOCK_SECONDS,))

    def _check(self, which: str, secret: str) -> bool:
        """Constant-time check of the password or recovery code; counts failures and enforces the lock."""
        with self._lock:
            row = self._conn.execute("SELECT pw_salt, pw_hash, rc_salt, rc_hash FROM auth WHERE id = 1").fetchone()
            if row is None:
                raise AuthError("No password has been set yet.")
            wait = self.seconds_locked()
            if wait > 0:
                raise AuthError(f"Too many wrong attempts. Try again in {wait} seconds.")
            salt, expected = (row[0], row[1]) if which == "password" else (row[2], row[3])
            ok = hmac.compare_digest(_hash(secret if which == "password" else normalise_code(secret), salt), expected)
            if ok:
                with self._conn:
                    self._conn.execute("UPDATE auth SET failed = 0 WHERE id = 1")
            else:
                self._fail()
            return ok

    def verify(self, password: str) -> bool:
        """True for the right password. Raises :class:`AuthError` while locked out."""
        return self._check("password", password or "")

    def reset_with_recovery(self, code: str, new_password: str) -> str:
        """Set a new password using the recovery code. Returns a NEW recovery code (the old one is void)."""
        check_password_rules(new_password)
        with self._lock:
            if not self._check("recovery", code or ""):
                raise AuthError("That recovery code is not correct.")
            return self._store(new_password)
