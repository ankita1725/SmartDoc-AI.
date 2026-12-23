from types import SimpleNamespace

import anthropic
import pytest

try:  # newer SDKs ship their own HTTP client package
    import httpx2 as httpx
except ImportError:
    import httpx

import config
from core.llm import ClaudeLLM, LLMError, make_llm

REQ = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def _resp(status: int) -> httpx.Response:
    return httpx.Response(status, request=REQ)


class FakeClient:
    def __init__(self, result=None, error=None) -> None:
        self.calls = []
        self._result, self._error = result, error
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        if self._error:
            raise self._error
        return self._result


def _msg(*blocks, stop="end_turn"):
    return SimpleNamespace(content=[SimpleNamespace(type=t, text=x) for t, x in blocks], stop_reason=stop)


def test_request_shape_and_text_extraction() -> None:
    c = FakeClient(_msg(("text", "Hello "), ("tool_use", "ignored"), ("text", "world")))
    out = ClaudeLLM(None, "m-1", client=c).complete("SYS", "USER", 123)
    assert out == "Hello world"
    assert c.calls == [{"model": "m-1", "max_tokens": 123, "system": "SYS",
                        "messages": [{"role": "user", "content": "USER"}]}]


def test_truncated_reply_is_flagged() -> None:
    out = ClaudeLLM(None, client=FakeClient(_msg(("text", "partial"), stop="max_tokens"))).complete("s", "u", 5)
    assert out.startswith("partial") and "cut off" in out


def test_empty_reply_is_an_error() -> None:
    with pytest.raises(LLMError, match="empty"):
        ClaudeLLM(None, client=FakeClient(_msg(("text", "  ")))).complete("s", "u", 5)


@pytest.mark.parametrize("error,fragment", [
    (anthropic.AuthenticationError("invalid x-api-key", response=_resp(401), body=None), "rejected the API key.*invalid x-api-key"),
    (anthropic.PermissionDeniedError("x", response=_resp(403), body=None), "not allowed"),
    (anthropic.NotFoundError("x", response=_resp(404), body=None), "was not found"),
    (anthropic.RateLimitError("x", response=_resp(429), body=None), "rate limit"),
    (anthropic.APITimeoutError(request=REQ), "timed out"),
    (anthropic.APIConnectionError(request=REQ), "Could not reach"),
    (anthropic.InternalServerError("overloaded", response=_resp(500), body=None), "status 500.*overloaded"),
])
def test_api_errors_become_readable_messages(error, fragment) -> None:
    with pytest.raises(LLMError, match=fragment):
        ClaudeLLM(None, client=FakeClient(error=error)).complete("s", "u", 5)


@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_key_is_reported_without_a_network_call(key, monkeypatch) -> None:
    monkeypatch.delenv(config.API_KEY_ENV, raising=False)
    with pytest.raises(LLMError, match="API key"):
        make_llm(key)


def test_key_comes_from_the_environment_and_is_never_in_errors(monkeypatch) -> None:
    monkeypatch.setenv(config.API_KEY_ENV, "sk-secret-123")
    llm = make_llm()
    assert llm.model == config.DEFAULT_MODEL
    err = anthropic.AuthenticationError("bad sk-secret-123", response=_resp(401), body=None)
    llm._client = FakeClient(error=err)
    with pytest.raises(LLMError) as ei:
        llm.complete("s", "u", 5)
    assert "sk-secret-123" not in str(ei.value)


def test_no_credits_is_explained_plainly() -> None:
    err = anthropic.BadRequestError("Your credit balance is too low to access the Anthropic API.",
                                    response=_resp(400), body=None)
    with pytest.raises(LLMError, match="no API credits"):
        ClaudeLLM("sk-ant-x", client=FakeClient(error=err)).complete("s", "u", 5)


def test_other_400_errors_show_the_apis_reason_with_the_key_removed() -> None:
    err = anthropic.BadRequestError("bad request for key sk-ant-SECRET", response=_resp(400), body=None)
    with pytest.raises(LLMError) as ei:
        ClaudeLLM("sk-ant-SECRET", client=FakeClient(error=err)).complete("s", "u", 5)
    assert "status 400" in str(ei.value) and "sk-ant-SECRET" not in str(ei.value) and "[key]" in str(ei.value)


def test_key_shape_check_and_check_key() -> None:
    from core.llm import check_key, looks_like_anthropic_key

    assert looks_like_anthropic_key("  sk-ant-api03-abc ") and not looks_like_anthropic_key("sk-proj-abc")
    c = FakeClient(_msg(("text", "OK")))
    check_key(ClaudeLLM(None, client=c))
    assert c.calls[0]["max_tokens"] == 5
    with pytest.raises(LLMError):
        check_key(ClaudeLLM(None, client=FakeClient(error=anthropic.AuthenticationError("x", response=_resp(401), body=None))))
