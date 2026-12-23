import pytest

from core import auth
from core.auth import AuthError, AuthStore, new_recovery_code, normalise_code


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture()
def clock() -> Clock:
    return Clock()


@pytest.fixture()
def store(clock) -> AuthStore:
    return AuthStore(":memory:", now_fn=clock)


def test_first_setup_then_login(store) -> None:
    assert not store.is_set()
    code = store.set_password("correct horse")
    assert store.is_set() and len(normalise_code(code)) == 16
    assert store.verify("correct horse") is True and store.verify("wrong password") is False


def test_setup_rules(store) -> None:
    for bad in ("short", "", None, "x" * 200):
        with pytest.raises(AuthError):
            store.set_password(bad)
    store.set_password("long enough pw")
    with pytest.raises(AuthError, match="already set"):
        store.set_password("another long pw")
    with pytest.raises(AuthError, match="No password"):
        AuthStore(":memory:").verify("x")


def test_nothing_is_stored_in_plain_text(tmp_path) -> None:
    path = tmp_path / "a.db"
    s = AuthStore(path)
    code = s.set_password("super secret pw")
    s.close()
    raw = path.read_bytes()
    assert b"super secret pw" not in raw and normalise_code(code).encode() not in raw


def test_five_wrong_guesses_lock_everyone_out_for_a_minute(store, clock) -> None:
    store.set_password("correct horse")
    for _ in range(auth.MAX_FAILURES):
        assert store.verify("nope nope nope") is False
    assert store.seconds_locked() == auth.LOCK_SECONDS
    with pytest.raises(AuthError, match="Too many"):
        store.verify("correct horse")  # even the right password is refused while locked
    clock.t += auth.LOCK_SECONDS + 1
    assert store.seconds_locked() == 0 and store.verify("correct horse") is True


def test_a_correct_login_resets_the_failure_count(store) -> None:
    store.set_password("correct horse")
    for _ in range(auth.MAX_FAILURES - 1):
        store.verify("bad bad bad")
    assert store.verify("correct horse") is True
    for _ in range(auth.MAX_FAILURES - 1):
        store.verify("bad bad bad")
    assert store.seconds_locked() == 0  # the earlier near-miss did not carry over


def test_recovery_code_resets_the_password_and_is_single_use(store) -> None:
    old_code = store.set_password("old password 1")
    new_code = store.reset_with_recovery(old_code.lower().replace("-", " "), "new password 2")  # forgiving input
    assert new_code != old_code
    assert store.verify("new password 2") is True and store.verify("old password 1") is False
    with pytest.raises(AuthError, match="not correct"):
        store.reset_with_recovery(old_code, "third password 3")  # the old code is void
    assert store.reset_with_recovery(new_code, "third password 3")
    assert store.verify("third password 3") is True


def test_wrong_recovery_codes_count_towards_the_lock_and_enforce_password_rules(store, clock) -> None:
    code = store.set_password("old password 1")
    with pytest.raises(AuthError, match="at least"):
        store.reset_with_recovery(code, "short")
    for _ in range(auth.MAX_FAILURES):
        with pytest.raises(AuthError, match="not correct"):
            store.reset_with_recovery("AAAA-BBBB-CCCC-DDDD", "new password 2")
    with pytest.raises(AuthError, match="Too many"):
        store.reset_with_recovery(code, "new password 2")


def test_persists_across_reopen(tmp_path) -> None:
    path = tmp_path / "x" / "a.db"
    s1 = AuthStore(path)
    s1.set_password("persisted pw 1")
    s1.close()
    s2 = AuthStore(path)
    assert s2.is_set() and s2.verify("persisted pw 1") is True


def test_recovery_codes_are_unique_and_well_formed() -> None:
    codes = {new_recovery_code() for _ in range(50)}
    assert len(codes) == 50 and all(len(c) == 19 and c.count("-") == 3 for c in codes)
