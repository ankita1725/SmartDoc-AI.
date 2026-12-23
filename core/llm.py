"""The language-model client. Claude is the only provider; the key is never stored or logged."""

from __future__ import annotations

import os
from typing import Any, Protocol

import anthropic

import config


class LLMError(RuntimeError):
    """A model call failed. The message is safe to show to the person using the app."""


class LLM(Protocol):
    def complete(self, system: str, user: str, max_tokens: int) -> str: ...


class ClaudeLLM:
    def __init__(self, api_key: str | None, model: str = config.DEFAULT_MODEL, client: Any | None = None) -> None:
        if client is None:
            if not api_key or not api_key.strip():
                raise LLMError("No Anthropic API key. Paste one in the sidebar or set ANTHROPIC_API_KEY.")
            client = anthropic.Anthropic(api_key=api_key.strip(), timeout=config.REQUEST_TIMEOUT_S,
                                         max_retries=config.MAX_RETRIES)
        self.model = model
        self._client = client
        self._key = (api_key or "").strip()

    def _reason(self, exc: Exception) -> str:
        """The API's own explanation, shortened, with the key removed in case it was ever echoed back."""
        text = str(getattr(exc, "message", "") or "").strip()
        if self._key:
            text = text.replace(self._key, "[key]")
        return text[:200]

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        try:
            msg = self._client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                               messages=[{"role": "user", "content": user}])
        except anthropic.AuthenticationError as exc:
            raise LLMError("Anthropic rejected the API key. Use a Developer API key created at "
                           "platform.claude.com (it starts with sk-ant-). Keys for the Claude chat apps, Claude Code "
                           "sign-in tokens and keys from other companies do not work. Copy the whole key again and "
                           f"check it has not been deleted. Reason given: {self._reason(exc) or 'none'}") from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMError("This API key is not allowed to use that model.") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"The model '{self.model}' was not found. Set SMARTDOC_MODEL to a model you can use.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("The API rate limit was reached. Wait a moment and try again.") from exc
        except anthropic.APITimeoutError as exc:
            raise LLMError("The request to the API timed out. Try again.") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API. Check the internet connection.") from exc
        except anthropic.APIStatusError as exc:
            reason = self._reason(exc)
            if "credit balance" in reason.lower():
                raise LLMError("The key is valid but the account has no API credits. Add credits in the Claude "
                               "Console under Billing. A Claude chat subscription does not include API credits.") from exc
            raise LLMError(f"The API returned an error (status {exc.status_code}): {reason or 'no details'}") from exc
        text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text").strip()
        if not text:
            raise LLMError("The model returned an empty reply. Try again.")
        if getattr(msg, "stop_reason", None) == "max_tokens":
            text += "\n\n[The reply was cut off at the length limit.]"
        return text


def looks_like_anthropic_key(key: str) -> bool:
    """Cheap local check, before any network call: Anthropic keys start with ``sk-ant-``."""
    return key.strip().startswith("sk-ant-")


def check_key(llm: LLM) -> None:
    """Make one tiny request. Raises :class:`LLMError` with the reason when the key or account does not work."""
    llm.complete("Reply with the single word OK.", "ping", 5)


def make_llm(api_key: str | None = None, model: str | None = None) -> ClaudeLLM:
    """Build a client from an explicit key or the ``ANTHROPIC_API_KEY`` environment variable."""
    return ClaudeLLM(api_key or os.environ.get(config.API_KEY_ENV), model or config.DEFAULT_MODEL)
