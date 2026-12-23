"""Interface tests with Streamlit's scripted runner. Model calls use a fake client."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import config
from core.history import History
from core.llm import LLMError
from core.service import ingest_pdf
from tests.conftest import FakeLLM, make_pdf

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(autouse=True)
def _no_login_by_default(tmp_path, monkeypatch) -> None:
    """Most tests are about the app itself; the login tests switch it on."""
    monkeypatch.setenv("SMARTDOC_LOGIN", "0")
    monkeypatch.setenv("SMARTDOC_AUTH_PATH", str(tmp_path / "auth.db"))
    monkeypatch.delenv("SMARTDOC_PASSWORD", raising=False)


@pytest.fixture()
def db_path(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "app.db"
    monkeypatch.setenv("SMARTDOC_DB_PATH", str(path))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return path


@pytest.fixture()
def stored(db_path, sample_pdf) -> int:
    with History(db_path) as h:
        return ingest_pdf(h, sample_pdf, "report.pdf")[0]


@pytest.fixture()
def fake(monkeypatch) -> FakeLLM:
    llm = FakeLLM("Revenue was $48.2 million, and profit was $5.1 million [1].")
    monkeypatch.setattr("core.llm.make_llm", lambda key=None, model=None: llm)
    return llm


def run(db_path) -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def ok(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def md(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_empty_start_shows_the_welcome_and_no_errors(db_path) -> None:
    at = run(db_path)
    ok(at)
    assert at.title[0].value == "Ask your PDF anything" and not at.error
    assert at.sidebar.text_input(key="api_key").label == "Anthropic API key"


def test_uploading_a_pdf_stores_it_and_opens_it(db_path, sample_pdf) -> None:
    at = run(db_path)
    at.sidebar.file_uploader[0].upload("annual.pdf", sample_pdf, "application/pdf").run()
    ok(at)
    assert at.title[0].value == "annual.pdf"
    with History(db_path) as h:
        assert [d["name"] for d in h.list_documents()] == ["annual.pdf"]


def test_a_bad_upload_shows_a_plain_error_and_stores_nothing(db_path) -> None:
    at = run(db_path)
    at.sidebar.file_uploader[0].upload("broken.pdf", b"not a pdf", "application/pdf").run()
    ok(at)
    assert any("readable PDF" in e.value for e in at.sidebar.error)
    with History(db_path) as h:
        assert h.list_documents() == []


def test_existing_documents_open_and_the_selector_lists_them(stored) -> None:
    at = run(None)
    ok(at)
    assert at.title[0].value == "report.pdf" and at.sidebar.selectbox(key="doc_choice").format_func(stored) == "report.pdf"
    assert [t.label for t in at.tabs] == ["Ask", "Summary", "Key information", "Study notes"]


def test_without_a_key_ai_features_are_disabled_but_search_and_facts_work(stored) -> None:
    at = run(None)
    assert at.button(key=f"gen_summary_brief_{stored}").disabled and at.button(key=f"gen_notes_{stored}").disabled
    assert any("API key" in i.value for i in at.info)
    at.chat_input(key="question_input").set_value("What was the revenue in fiscal 2024?").run()
    ok(at)
    assert any("closest passages" in i.value for i in at.info) and "Page 2" in md(at)
    rows = at.dataframe[0].value
    assert {"date", "amount", "percentage", "email"} <= set(rows["Type"])
    at.chat_input(key="question_input").set_value("Explain quantum chromodynamics").run()
    ok(at)
    assert config.NOT_FOUND_MESSAGE in md(at) and not any("closest passages" in i.value for i in at.info)


def test_asking_a_question_saves_and_shows_a_grounded_answer(stored, db_path, fake) -> None:
    at = run(None)
    at.sidebar.text_input(key="api_key").set_value("sk-test").run()
    at.chat_input(key="question_input").set_value("What was the revenue in fiscal 2024?").run()
    ok(at)
    assert not at.error and not at.exception
    shown = md(at)
    assert "\\$48.2 million" in shown and "$48.2 million" not in shown.replace("\\$", "")  # dollars escaped
    assert any("Source pages: 2" in c.value for c in at.caption)
    with History(db_path) as h:
        q = h.list_questions(stored)[0]
        assert q["found"] and q["pages"] == [2] and q["question"] == "What was the revenue in fiscal 2024?"
    assert "Excerpts" in fake.calls[0]["user"]
    # the saved conversation is still there after a fresh run (a new session)
    again = AppTest.from_file(APP, default_timeout=60).run()
    assert any("What was the revenue" in m.value for m in again.chat_message[0].markdown)


def test_an_unrelated_question_is_not_found_and_never_calls_the_model(stored, fake) -> None:
    at = run(None)
    at.sidebar.text_input(key="api_key").set_value("sk-test").run()
    at.chat_input(key="question_input").set_value("Explain quantum chromodynamics").run()
    ok(at)
    assert fake.calls == [] and config.NOT_FOUND_MESSAGE in md(at)


def test_model_errors_are_shown_not_raised(stored, monkeypatch) -> None:
    class Boom(FakeLLM):
        def complete(self, system, user, max_tokens):
            raise LLMError("The API rate limit was reached. Wait a moment and try again.")

    monkeypatch.setattr("core.llm.make_llm", lambda key=None, model=None: Boom())
    at = run(None)
    at.sidebar.text_input(key="api_key").set_value("sk-test").run()
    at.chat_input(key="question_input").set_value("Who founded Acme Robotics?").run()
    ok(at)
    assert any("rate limit" in e.value for e in at.error)


def test_summary_is_generated_saved_and_switchable(stored, db_path, fake) -> None:
    fake.reply = "A tidy summary costing $5."
    at = run(None)
    at.sidebar.text_input(key="api_key").set_value("sk-test").run()
    at.button(key=f"gen_summary_brief_{stored}").click().run()
    ok(at)
    assert "A tidy summary costing \\$5." in md(at)
    with History(db_path) as h:
        assert h.get_document(stored)["summary_brief"] == "A tidy summary costing $5."
    at.radio(key=f"summary_length_{stored}").set_value("detailed").run()
    assert "A tidy summary" not in md(at)  # the other length has not been generated


def test_notes_and_names_with_the_fake_model(stored, db_path, fake) -> None:
    fake.reply = lambda s, u: ('{"people": ["Kenji Sato", "Nobody Real"], "places": ["Tokyo"]}'
                               if "JSON" in s else "- study note")
    at = run(None)
    at.sidebar.text_input(key="api_key").set_value("sk-test").run()
    at.button(key=f"gen_notes_{stored}").click().run()
    assert "- study note" in md(at)
    at.button(key=f"find_names_{stored}").click().run()
    ok(at)
    table = at.dataframe[0].value
    assert {"Kenji Sato", "Tokyo"} <= set(table["Value"]) and "Nobody Real" not in set(table["Value"])
    assert any("dropped" in c.value for c in at.caption)


def test_clear_conversation_and_delete_document(stored, db_path, fake) -> None:
    at = run(None)
    at.sidebar.text_input(key="api_key").set_value("sk-test").run()
    at.chat_input(key="question_input").set_value("Who founded Acme Robotics?").run()
    at.button(key=f"clear_{stored}").click().run()
    with History(db_path) as h:
        assert h.list_questions(stored) == []
    assert at.sidebar.button(key=f"del_{stored}").disabled
    at.sidebar.checkbox(key=f"del_ok_{stored}").check().run()
    at.sidebar.button(key=f"del_{stored}").click().run()
    ok(at)
    assert at.title[0].value == "Ask your PDF anything"
    with History(db_path) as h:
        assert h.list_documents() == []


def test_env_key_enables_ai_features_locally(stored, fake, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
    assert not run(None).button(key=f"gen_notes_{stored}").disabled


def _hosted(monkeypatch, tmp_path):
    monkeypatch.delenv("SMARTDOC_DB_PATH", raising=False)
    monkeypatch.setattr("config.DEFAULT_DB_PATH", tmp_path / "shared.db")
    monkeypatch.setattr("core.hosting.host_is_public", lambda host: True)


def test_public_host_isolates_visitors_and_ignores_the_owners_key(tmp_path, monkeypatch, sample_pdf) -> None:
    """Simulated public host: documents are per session, the owner's env key is not used, no shared file."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-owner")
    _hosted(monkeypatch, tmp_path)
    first = AppTest.from_file(APP, default_timeout=60).run()
    first.sidebar.file_uploader[0].upload("mine.pdf", sample_pdf, "application/pdf").run()
    ok(first)
    assert first.title[0].value == "mine.pdf"
    assert first.button(key="gen_notes_1").disabled  # the owner's key is not used for visitors
    assert any("Public demo" in c.value for c in first.sidebar.caption)
    second = AppTest.from_file(APP, default_timeout=60).run()  # another visitor
    assert second.title[0].value == "Ask your PDF anything"
    assert not (tmp_path / "shared.db").exists()


def test_wrong_looking_key_is_flagged_and_check_key_reports_the_reason(stored, monkeypatch) -> None:
    class Rejecting(FakeLLM):
        def complete(self, system, user, max_tokens):
            raise LLMError("Anthropic rejected the API key. Reason given: invalid x-api-key")

    monkeypatch.setattr("core.llm.make_llm", lambda key=None, model=None: Rejecting())
    at = run(None)
    at.sidebar.text_input(key="api_key").set_value("sk-proj-not-anthropic").run()
    assert any("does not look like an Anthropic API key" in w.value for w in at.sidebar.warning)
    at.sidebar.button(key="check_key").click().run()
    ok(at)
    assert any("invalid x-api-key" in e.value for e in at.sidebar.error)


def test_check_key_success_message(stored, fake) -> None:
    fake.reply = "OK"
    at = run(None)
    at.sidebar.text_input(key="api_key").set_value("sk-ant-test").run()
    assert not at.sidebar.warning
    at.sidebar.button(key="check_key").click().run()
    assert any("key works" in s.value for s in at.sidebar.success)


# ---------------------------------------------------------------------------
# Optional access password
# ---------------------------------------------------------------------------
def _unlock(at: AppTest, password: str) -> AppTest:
    at.text_input(key="unlock_password").set_value(password)
    at.button(key="unlock_submit").click().run()
    return at


def test_without_a_password_setting_nothing_is_gated(stored) -> None:
    at = run(None)
    assert at.title[0].value == "report.pdf" and "unlocked" not in at.session_state


def test_password_gate_hides_everything_until_the_right_password(stored, monkeypatch) -> None:
    monkeypatch.setenv("SMARTDOC_PASSWORD", "open-sesame")
    monkeypatch.setattr("time.sleep", lambda s: None)
    at = run(None)
    ok(at)
    assert at.title[0].value == "SmartDoc AI" and not at.tabs and not at.sidebar.text_input
    assert any("Forgot password?" in e.label and "Secrets" in "".join(m.value for m in e.markdown) for e in at.expander)
    _unlock(at, "wrong")
    assert any("not correct" in e.value for e in at.error) and not at.tabs
    _unlock(at, "open-sesame")
    ok(at)
    assert at.title[0].value == "report.pdf" and [t.label for t in at.tabs][0] == "Ask"
    assert at.session_state["unlocked"] is True


def test_public_host_uses_the_owner_key_only_after_the_password(tmp_path, monkeypatch, sample_pdf) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-owner")
    monkeypatch.setenv("SMARTDOC_PASSWORD", "pw")
    monkeypatch.setattr("time.sleep", lambda s: None)
    _hosted(monkeypatch, tmp_path)
    made = []
    monkeypatch.setattr("core.llm.make_llm", lambda key=None, model=None: made.append(key) or FakeLLM("ok [1]"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert made == []  # locked: no model client, no key use
    _unlock(at, "pw")
    at.sidebar.file_uploader[0].upload("mine.pdf", sample_pdf, "application/pdf").run()
    ok(at)
    assert not at.button(key="gen_notes_1").disabled and made == ["sk-ant-owner"]
    assert any("built-in key" in c.value for c in at.sidebar.caption)
    at.sidebar.text_input(key="api_key").set_value("sk-ant-visitor").run()
    assert made[-1] == "sk-ant-visitor"  # a pasted key overrides the built-in one


def test_public_host_with_a_key_but_no_password_never_uses_the_owner_key(tmp_path, monkeypatch, sample_pdf) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-owner")
    monkeypatch.delenv("SMARTDOC_PASSWORD", raising=False)
    _hosted(monkeypatch, tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.file_uploader[0].upload("mine.pdf", sample_pdf, "application/pdf").run()
    assert at.button(key="gen_notes_1").disabled


# ---------------------------------------------------------------------------
# In-app login: create a password, recovery code, log in, forgot password, log out
# ---------------------------------------------------------------------------
def _form(at: AppTest, **fields) -> None:
    for key, value in fields.items():
        at.text_input(key=key).set_value(value)


def _create(at: AppTest, pw: str = "my password 1") -> str:
    _form(at, create_password=pw, create_password2=pw)
    at.button(key="create_submit").click().run()
    return at.code[0].value


def test_login_flow_create_password_recovery_code_then_app(stored, monkeypatch) -> None:
    monkeypatch.setenv("SMARTDOC_LOGIN", "1")
    at = run(None)
    ok(at)
    assert at.subheader[0].value == "Create a password" and not at.tabs
    _form(at, create_password="my password 1", create_password2="different one")
    at.button(key="create_submit").click().run()
    assert any("not the same" in e.value for e in at.error)
    _form(at, create_password="short", create_password2="short")
    at.button(key="create_submit").click().run()
    assert any("at least 8" in e.value for e in at.error)
    code = _create(at)
    assert len(code) == 19 and at.subheader[0].value == "Save your recovery code" and not at.tabs
    assert at.button(key="recovery_continue").disabled
    at.checkbox(key="recovery_saved").check().run()
    at.button(key="recovery_continue").click().run()
    ok(at)
    assert at.title[0].value == "report.pdf" and at.session_state["unlocked"] is True


def _set_up(monkeypatch) -> tuple[str, str]:
    from core.auth import AuthStore
    import os
    s = AuthStore(os.environ["SMARTDOC_AUTH_PATH"])
    code = s.set_password("my password 1")
    s.close()
    monkeypatch.setenv("SMARTDOC_LOGIN", "1")
    return "my password 1", code


def test_returning_visitor_must_log_in_wrong_password_is_refused(stored, monkeypatch) -> None:
    pw, _ = _set_up(monkeypatch)
    at = run(None)
    assert at.subheader[0].value == "Log in" and not at.tabs
    _form(at, login_password="not it at all")
    at.button(key="login_submit").click().run()
    assert any("not correct" in e.value for e in at.error) and not at.tabs
    _form(at, login_password=pw)
    at.button(key="login_submit").click().run()
    ok(at)
    assert at.title[0].value == "report.pdf"


def test_five_wrong_logins_lock_the_screen(stored, monkeypatch) -> None:
    pw, _ = _set_up(monkeypatch)
    at = run(None)
    for _ in range(5):
        _form(at, login_password="wrong wrong")
        at.button(key="login_submit").click().run()
    _form(at, login_password=pw)
    at.button(key="login_submit").click().run()
    assert any("Too many wrong attempts" in e.value for e in at.error) and not at.tabs


def test_forgot_password_with_recovery_code(stored, monkeypatch) -> None:
    _, code = _set_up(monkeypatch)
    at = run(None)
    _form(at, reset_code="AAAA-BBBB-CCCC-DDDD", reset_password="brand new pw 2", reset_password2="brand new pw 2")
    at.button(key="reset_submit").click().run()
    assert any("recovery code is not correct" in e.value for e in at.error)
    _form(at, reset_code=code, reset_password="brand new pw 2", reset_password2="brand new pw 2")
    at.button(key="reset_submit").click().run()
    new_code = at.code[0].value
    assert new_code != code and at.subheader[0].value == "Save your recovery code"
    at.checkbox(key="recovery_saved").check().run()
    at.button(key="recovery_continue").click().run()
    assert at.title[0].value == "report.pdf"
    # log out, then the old password is dead and the new one works
    at.sidebar.button(key="logout").click().run()
    assert at.subheader[0].value == "Log in"
    _form(at, login_password="my password 1")
    at.button(key="login_submit").click().run()
    assert not at.tabs
    _form(at, login_password="brand new pw 2")
    at.button(key="login_submit").click().run()
    assert at.title[0].value == "report.pdf"


def test_the_in_app_password_never_unlocks_the_owners_key_on_a_public_host(tmp_path, monkeypatch, sample_pdf) -> None:
    """Anyone could claim an in-app password after a restart, so only the SMARTDOC_PASSWORD secret unlocks the key."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-owner")
    monkeypatch.setenv("SMARTDOC_LOGIN", "1")
    _hosted(monkeypatch, tmp_path)
    at = AppTest.from_file(APP, default_timeout=60).run()
    _create(at)
    at.checkbox(key="recovery_saved").check().run()
    at.button(key="recovery_continue").click().run()
    at.sidebar.file_uploader[0].upload("mine.pdf", sample_pdf, "application/pdf").run()
    ok(at)
    assert at.button(key="gen_notes_1").disabled


def test_login_can_be_switched_off(stored) -> None:
    assert run(None).title[0].value == "report.pdf"  # SMARTDOC_LOGIN=0 from the autouse fixture
