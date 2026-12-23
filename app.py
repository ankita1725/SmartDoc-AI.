"""SmartDoc AI: ask questions about a PDF. Answers come only from the document and show their pages."""

from __future__ import annotations

import hmac
import os
import time

import pandas as pd
import streamlit as st

import config
from core import llm as llm_mod
from core.auth import AuthError, AuthStore
from core.history import History, resolve_db_path
from core.hosting import host_is_public
from core.llm import LLMError
from core.pdf_loader import PDFError
from core.rag import answer_question, extract_entities, extract_facts, study_notes, summarize
from core.service import OpenDocument, ingest_pdf, open_document

st.set_page_config(page_title="SmartDoc AI: ask your PDFs", layout="wide")

NEEDS_KEY = "Add your Anthropic API key in the sidebar to use this."


def safe_md(text: str) -> str:
    """Escape dollar signs so amounts like "$5 and $6" are not drawn as maths."""
    return text.replace("$", "\\$")


# --------------------------------------------------------------------------------------------------
# Storage and model access
# --------------------------------------------------------------------------------------------------
def _request_host() -> str:
    try:
        return str(st.context.headers.get("Host", "") or "")
    except Exception:  # no request context (tests, bare mode)
        return ""


def is_hosted() -> bool:
    """True on a shared public host. An explicit SMARTDOC_DB_PATH always means "use that file"."""
    return not os.environ.get(config.DB_ENV) and host_is_public(_request_host())


@st.cache_resource(show_spinner=False)
def _shared_history(path: str) -> History:
    return History(path)


def get_history() -> History:
    if is_hosted():  # public demo: each visitor's documents live only in their own session
        if "_history" not in st.session_state:
            st.session_state["_history"] = History(":memory:")
        return st.session_state["_history"]
    return _shared_history(resolve_db_path())


def _secret(name: str) -> str:
    """A setting from the environment or Streamlit's secrets (empty when unset)."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, "") or "").strip()
    except Exception:  # no secrets file
        return ""


def password_required() -> bool:
    return bool(_secret(config.PASSWORD_ENV))


def owner_key_allowed() -> bool:
    """The host owner's key may be used locally, or on a public host only behind the access password."""
    if not is_hosted():
        return True
    return password_required() and bool(st.session_state.get("unlocked"))


def login_enabled() -> bool:
    """Whether the app asks for a password first. SMARTDOC_LOGIN=0 or 1 overrides config.REQUIRE_LOGIN."""
    value = _secret("SMARTDOC_LOGIN").lower()
    return value in {"1", "true", "yes", "on"} if value else config.REQUIRE_LOGIN


@st.cache_resource(show_spinner=False)
def _auth_store(path: str) -> AuthStore:
    return AuthStore(path)


def get_auth() -> AuthStore:
    return _auth_store(str(os.environ.get("SMARTDOC_AUTH_PATH") or config.DEFAULT_AUTH_PATH))


def _env_password_gate(required: str) -> bool:
    st.title("SmartDoc AI")
    st.write("Enter the access password to continue.")
    with st.form("unlock_form"):
        entered = st.text_input("Password", type="password", key="unlock_password")
        submitted = st.form_submit_button("Unlock", key="unlock_submit")
    if submitted:
        if hmac.compare_digest(entered.encode(), required.encode()):
            st.session_state["unlocked"] = True
            st.rerun()
        time.sleep(1)  # slow down guessing
        st.error("That password is not correct.")
    with st.expander("Forgot password?"):
        st.write("This app's password is stored in its settings, not in the app. The owner can look it up or "
                 "change it: open the app on Streamlit, click **Manage app**, then **⋮ > Settings > Secrets**, "
                 "and edit the line `SMARTDOC_PASSWORD`. If you are not the owner, ask them for it.")
    return False


def _show_recovery_code(code: str) -> None:
    st.subheader("Save your recovery code")
    st.write("This code is the only way to reset your password if you forget it. It is shown once and "
             "is not stored, so copy it somewhere safe now.")
    st.code(code, language=None)
    saved = st.checkbox("I have saved this code", key="recovery_saved")
    if st.button("Continue", key="recovery_continue", disabled=not saved):
        st.session_state.pop("new_recovery_code", None)
        st.session_state["unlocked"] = True
        st.rerun()


def _app_login() -> bool:
    """First visit: create a password and get a recovery code. After that: log in, or reset with the code."""
    auth = get_auth()
    st.title("SmartDoc AI")
    pending = st.session_state.get("new_recovery_code")
    if pending:
        _show_recovery_code(pending)
        return False
    if not auth.is_set():
        st.subheader("Create a password")
        st.caption(f"At least {auth_min_chars()} characters. You will be asked for it every time you open the app.")
        with st.form("create_form"):
            pw = st.text_input("New password", type="password", key="create_password")
            again = st.text_input("Repeat the password", type="password", key="create_password2")
            submitted = st.form_submit_button("Create password", key="create_submit")
        if submitted:
            if pw != again:
                st.error("The two passwords are not the same.")
            else:
                try:
                    st.session_state["new_recovery_code"] = auth.set_password(pw)
                except AuthError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
        return False
    st.subheader("Log in")
    with st.form("login_form"):
        pw = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Log in", key="login_submit")
    if submitted:
        try:
            ok = auth.verify(pw)
        except AuthError as exc:
            st.error(str(exc))
        else:
            if ok:
                st.session_state["unlocked"] = True
                st.rerun()
            st.error("That password is not correct.")
    with st.expander("Forgot password?"):
        st.caption("Enter the recovery code you saved when you created the password, then choose a new password.")
        with st.form("reset_form"):
            code = st.text_input("Recovery code", key="reset_code")
            new = st.text_input("New password", type="password", key="reset_password")
            again = st.text_input("Repeat the new password", type="password", key="reset_password2")
            reset = st.form_submit_button("Reset password", key="reset_submit")
        if reset:
            if new != again:
                st.error("The two passwords are not the same.")
            else:
                try:
                    st.session_state["new_recovery_code"] = auth.reset_with_recovery(code, new)
                except AuthError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
    return False


def auth_min_chars() -> int:
    from core.auth import MIN_PASSWORD_CHARS
    return MIN_PASSWORD_CHARS


def password_gate() -> bool:
    """True when the app may be shown. A SMARTDOC_PASSWORD secret wins over the in-app password."""
    if st.session_state.get("unlocked"):
        return True
    required = _secret(config.PASSWORD_ENV)
    if required:
        return _env_password_gate(required)
    if login_enabled():
        return _app_login()
    return True


def get_llm():
    """A Claude client when a key is available, else None. A pasted key lives only in this session."""
    key = (st.session_state.get("api_key") or "").strip()
    if not key and owner_key_allowed():
        key = _secret(config.API_KEY_ENV)
    if not key:
        return None
    cached = st.session_state.get("_llm")
    if cached and cached[0] == key:
        return cached[1]
    client = llm_mod.make_llm(key)
    st.session_state["_llm"] = (key, client)
    return client


def get_open_document(history: History, doc_id: int) -> OpenDocument:
    cache = st.session_state.setdefault("_open_docs", {})
    if doc_id not in cache:
        cache[doc_id] = open_document(history, doc_id)
    return cache[doc_id]


# --------------------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------------------
def render_sidebar(history: History) -> None:
    st.sidebar.title("SmartDoc AI")
    st.sidebar.caption("Ask questions about a PDF. Answers come only from the document.")
    if st.session_state.get("unlocked") and st.sidebar.button("Log out", key="logout"):
        st.session_state.pop("unlocked", None)
        st.rerun()

    upload = st.sidebar.file_uploader("Upload a PDF", type=["pdf"], key="uploader")
    if upload is not None and st.session_state.get("_last_upload") != upload.file_id:
        st.session_state["_last_upload"] = upload.file_id
        try:
            doc_id, created = ingest_pdf(history, upload.getvalue(), upload.name)
        except PDFError as exc:
            st.sidebar.error(str(exc))
        else:
            st.session_state["doc_choice"] = doc_id
            st.sidebar.success("Document added." if created else "This file was already in your history.")

    docs = history.list_documents()
    if docs:
        ids = [d["id"] for d in docs]
        if st.session_state.get("doc_choice") not in ids:
            st.session_state["doc_choice"] = ids[0]
        labels = {d["id"]: d["name"] for d in docs}
        st.sidebar.selectbox("Your documents", ids, format_func=labels.get, key="doc_choice")

    st.sidebar.text_input("Anthropic API key", type="password", key="api_key",
                          help="Used only in this browser session to call Claude. It is never saved.")
    typed = (st.session_state.get("api_key") or "").strip()
    if typed and not llm_mod.looks_like_anthropic_key(typed):
        st.sidebar.warning("This does not look like an Anthropic API key. Anthropic keys start with sk-ant-.")
    llm = get_llm()
    if llm is None:
        st.sidebar.caption("Without a key you can still search the document and see its dates and amounts.")
    else:
        using_builtin = not typed
        st.sidebar.caption(f"Model: {config.DEFAULT_MODEL}" + (". Using the app's built-in key; paste your own to override."
                                                                if using_builtin else ""))
        if st.sidebar.button("Check key", key="check_key", help="Sends one tiny request to confirm the key works."):
            try:
                llm_mod.check_key(llm)
            except LLMError as exc:
                st.sidebar.error(str(exc))
            else:
                st.sidebar.success("The key works.")
    if is_hosted():
        st.sidebar.caption("Public demo: your documents stay in this session only and vanish when you close the tab.")


# --------------------------------------------------------------------------------------------------
# Main page
# --------------------------------------------------------------------------------------------------
def render_welcome() -> None:
    st.title("Ask your PDF anything")
    st.write("Upload a document and SmartDoc AI answers from its text only, with page numbers, "
             "and says so when the answer is not there.")
    cols = st.columns(3)
    steps = [("1. Upload", "Add a PDF in the sidebar. Text-based PDFs up to "
                           f"{config.MAX_PDF_MB:g} MB and {config.MAX_PDF_PAGES} pages work; scans do not."),
             ("2. Add your key", "Paste an Anthropic API key in the sidebar to get AI answers, summaries and notes."),
             ("3. Ask", "Ask questions, get a summary, pull out dates and names, or make study notes.")]
    for col, (head, body) in zip(cols, steps):
        with col, st.container(border=True):
            st.markdown(f"**{head}**")
            st.caption(body)


def _generated_text(doc: OpenDocument, history: History, llm, field: str, button: str, make, filename: str) -> None:
    row = history.get_document(doc.id) or {}
    text = row.get(field)
    if llm is None:
        st.info(NEEDS_KEY)
    if st.button("Regenerate" if text else button, key=f"gen_{field}_{doc.id}", disabled=llm is None):
        try:
            with st.spinner("Reading the document..."):
                result = make()
        except LLMError as exc:
            st.error(str(exc))
        else:
            history.save_text(doc.id, field, result)
            st.rerun()
    if text:
        st.markdown(safe_md(text))
        st.download_button("Download as Markdown", text, file_name=filename, mime="text/markdown",
                           key=f"dl_{field}_{doc.id}")


def render_ask(doc: OpenDocument, history: History, llm) -> None:
    rows = history.list_questions(doc.id)
    last = st.session_state.get("last_answer") or {}
    if not rows:
        st.caption("Ask a question about the document. The answer shows the pages it came from.")
    for r in rows:
        with st.chat_message("user"):
            st.write(r["question"])
        with st.chat_message("assistant"):
            if r["found"]:
                st.markdown(safe_md(r["answer"]))
                if r["pages"]:
                    st.caption("Source pages: " + ", ".join(str(p) for p in r["pages"]))
            else:
                st.markdown(safe_md(r["answer"]))
            if last.get("qid") == r["id"] and last.get("doc_id") == doc.id:
                if last.get("warning"):
                    st.warning(last["warning"])
                if last.get("sources"):
                    with st.expander("Passages the answer was based on"):
                        for i, (page, text, score) in enumerate(last["sources"], start=1):
                            st.markdown(f"**[{i}] page {page}**")
                            st.caption(safe_md(text))

    question = st.chat_input("Ask a question about this document", max_chars=config.MAX_QUESTION_CHARS,
                             key="question_input")
    if rows and st.button("Clear this conversation", key=f"clear_{doc.id}"):
        history.clear_questions(doc.id)
        st.session_state.pop("last_answer", None)
        st.rerun()
    if not question:
        return
    if llm is None:
        hits = doc.store.search(question)
        st.info(NEEDS_KEY + (" Here are the closest passages instead." if hits else ""))
        if not hits:
            st.write(config.NOT_FOUND_MESSAGE)
        for h in hits:
            st.markdown(f"**Page {h.chunk.page}**")
            st.caption(safe_md(h.chunk.text))
        return
    try:
        with st.spinner("Reading the document..."):
            ans = answer_question(doc.store, llm, question)
    except (ValueError, LLMError) as exc:
        st.error(str(exc))
        return
    qid = history.add_question(doc.id, question.strip(), ans.text, ans.found, ans.cited_pages)
    st.session_state["last_answer"] = {
        "doc_id": doc.id, "qid": qid, "warning": ans.warning,
        "sources": [(h.chunk.page, h.chunk.text, h.score) for h in ans.sources]}
    st.rerun()


def render_summary(doc: OpenDocument, history: History, llm) -> None:
    detail = st.radio("Length", ["brief", "detailed"], horizontal=True, format_func=str.capitalize,
                      key=f"summary_length_{doc.id}")
    _generated_text(doc, history, llm, f"summary_{detail}", "Generate summary",
                    lambda: summarize(doc.pages, llm, detail), f"{doc.name}-summary-{detail}.md")


def render_key_info(doc: OpenDocument, llm) -> None:
    st.subheader("Dates, amounts and contacts")
    st.caption("Found with fixed text patterns, so this works without an API key. Every item shows its page.")
    facts = extract_facts(doc.pages)
    extra_key = f"entities_{doc.id}"
    warnings: list[str] = []
    if extra_key in st.session_state:
        more, warnings = st.session_state[extra_key]
        facts = facts + more
    if llm is None:
        st.caption("People, organisations and places need an API key.")
    elif st.button("Also find people, organisations and places", key=f"find_names_{doc.id}"):
        try:
            with st.spinner("Reading the document..."):
                st.session_state[extra_key] = extract_entities(doc.pages, llm)
        except LLMError as exc:
            st.error(str(exc))
        else:
            st.rerun()
    for w in warnings:
        st.caption(w)
    if not facts:
        st.info("No dates, amounts, percentages or e-mail addresses were found.")
        return
    kinds = sorted({f.kind for f in facts})
    # The key includes the available kinds so that newly found kinds (people, places) start out selected.
    chosen = st.multiselect("Show", kinds, default=kinds, key=f"fact_kinds_{doc.id}_{'_'.join(kinds)}")
    df = pd.DataFrame([{"Type": f.kind, "Value": f.value, "Page": f.page} for f in facts if f.kind in chosen],
                      columns=["Type", "Value", "Page"])
    st.dataframe(df, hide_index=True)


def render_document(doc: OpenDocument, history: History) -> None:
    llm = get_llm()
    st.title(doc.name)
    st.caption(f"{doc.n_pages} pages, {len(doc.store.chunks)} searchable passages")
    t_ask, t_sum, t_info, t_notes = st.tabs(["Ask", "Summary", "Key information", "Study notes"])
    with t_ask:
        render_ask(doc, history, llm)
    with t_sum:
        render_summary(doc, history, llm)
    with t_info:
        render_key_info(doc, llm)
    with t_notes:
        _generated_text(doc, history, llm, "notes", "Make study notes", lambda: study_notes(doc.pages, llm),
                        f"{doc.name}-notes.md")
    with st.sidebar.expander("Delete this document"):
        ok = st.checkbox("I understand this removes the document and its questions", key=f"del_ok_{doc.id}")
        if st.button("Delete document", key=f"del_{doc.id}", disabled=not ok):
            history.delete_document(doc.id)
            st.session_state.get("_open_docs", {}).pop(doc.id, None)
            st.session_state.pop("last_answer", None)
            st.rerun()
    st.caption("SmartDoc AI can make mistakes. Check important answers against the source pages. "
               "Document text is sent to Anthropic's API when you use AI features.")


def main() -> None:
    if not password_gate():
        return
    history = get_history()
    render_sidebar(history)
    doc_id = st.session_state.get("doc_choice")
    if doc_id is None:
        render_welcome()
        return
    try:
        doc = get_open_document(history, doc_id)
    except KeyError:
        render_welcome()
        return
    render_document(doc, history)


main()
