"""``cache_salt`` (upstream TensorFold #3222, #4504, #4601) without a GPU: the server hands an engine a keyed digest of
the salt and never the salt, an engine that cannot keep states apart refuses it, and the kept-state stores of Hy4 and
Flash Next resume a state only for the salt it was kept under, writing no salted state to disk."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tests.test_cuda_admission import http_server
from tests.test_cuda_server_errors import EOS, HI, Engine, app_for, request


class SaltEngine(Engine):
    keeps_salts = True

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, cache_salt=None):
        self.calls.append({"prompt": list(prompt), "cache_salt": cache_salt})
        on_tokens([ord("k"), EOS])
        return {"cached": 0}


def salted_app(tmp_path):
    app = app_for(tmp_path)
    app.engine = SaltEngine()
    return app


@pytest.mark.parametrize("chat", [True, False])
def test_the_engine_gets_one_keyed_digest_per_salt_and_never_the_salt(tmp_path, chat, capsys):
    app = salted_app(tmp_path)
    secret = "tenant-7f3a-very-private"
    body = {"messages": HI} if chat else {"prompt": "Hi"}
    with http_server(app) as port:
        for salt in (secret, secret, "other", None):
            status, _, text = request(port, {**body, "max_tokens": 2, **({"cache_salt": salt} if salt else {})},
                                      chat=chat)
            assert status == 200, text
            assert secret not in text
    a, b, other, unsalted = [call["cache_salt"] for call in app.engine.calls]
    assert a == b and a != other and unsalted is None
    assert len(a) == 64 and int(a, 16) >= 0 and secret not in a           # an HMAC-SHA-256 in hex
    assert secret not in capsys.readouterr().out


def test_an_engine_that_cannot_keep_salts_apart_refuses_a_salted_request(tmp_path):
    app = app_for(tmp_path)                                  # the stand-in engine keeps no salts
    with http_server(app) as port:
        status, _, text = request(port, {"messages": HI, "cache_salt": "x"})
        plain, _, _ = request(port, {"messages": HI})
    assert status == 400 and "cache_salt" in json.loads(text)["error"]["message"]
    assert plain == 200 and len(app.engine.calls) == 1


@pytest.mark.parametrize("salt", ["", 7, True, ["a"], "x" * 1025, "é" * 513])
def test_a_malformed_salt_is_refused_before_generation(tmp_path, salt):
    app = salted_app(tmp_path)
    with http_server(app) as port:
        status, _, text = request(port, {"messages": HI, "cache_salt": salt})
    assert status == 400 and "cache_salt" in json.loads(text)["error"]["message"]
    assert app.engine.calls == []


def test_a_salt_of_1024_bytes_is_taken(tmp_path):
    app = salted_app(tmp_path)
    with http_server(app) as port:
        status, _, text = request(port, {"messages": HI, "cache_salt": "x" * 1024})
    assert status == 200, text


# -- Hy4's store (``kept_states.Store``, which Bolt and LFM2-MoE share) -------------------------------------------
def test_the_store_resumes_a_state_only_under_its_salt():
    torch = pytest.importorskip("torch")
    from tensorfold.cuda.kept_states import Store

    s = Store(8, 1 << 20)
    prompt = list(range(40))
    s.add(prompt[:20], {"x": torch.zeros(4)}, None, "A")
    assert s.longest(prompt, False, "A").ids == tuple(prompt[:20])
    assert s.longest(prompt, False, "B") is None and s.longest(prompt, False) is None
    s.add(prompt[:10], {"x": torch.zeros(4)}, None)                     # unsalted, a shorter prefix
    assert len(s.longest(prompt, False).ids) == 10 and len(s.longest(prompt, False, "A").ids) == 20
    s.add(prompt[:20], {"x": torch.ones(4)}, None, "B")                 # the same ids under another salt: both stay
    assert {k.salt for k in s.kept if len(k.ids) == 20} == {"A", "B"}
    assert float(s.longest(prompt, False, "B").state["x"].sum()) == 4.0


# -- Flash Next's concurrent store (``prefixes``) -------------------------------------------------------------------
def _owner(keep=8):
    return SimpleNamespace(kept=[], keep=keep, free=[], depth=3, _busy=lambda: set(),
                           _grow=lambda *a, **k: True, _shrink=lambda *a, **k: None, _drop_kept=lambda st: None)


def test_flash_next_slots_resume_only_their_salt():
    from tensorfold.families.qwen4_exp.cuda import prefixes

    owner = _owner()
    salted, plain, spare = object(), object(), object()
    owner.free = [spare]
    prompt = list(range(100))
    prefixes.remember(owner, prompt[:50], salted, {"mtp_len": 0}, None, "A")
    prefixes.remember(owner, prompt[:40], plain, {"mtp_len": 0}, None)
    assert prefixes.longest(owner.kept, prompt, salt="A")[1] is salted
    assert prefixes.longest(owner.kept, prompt)[1] is plain               # the unsalted state, though shorter
    assert prefixes.longest(owner.kept, prompt, salt="B") is None
    st, resume, cached = prefixes.slot_for(owner, prompt, True, "B")      # a new salt: a free slot, nothing cached
    assert (st, resume, cached) == (spare, None, 0)
    st, resume, cached = prefixes.slot_for(owner, prompt, True, "A")
    assert st is salted and cached == 50 and prefixes.salt_of(resume["state"]) == "A"
    assert [k[1] for k in prefixes.unsalted(owner.kept)] == [plain]      # what a disk store may write


def test_the_same_ids_under_two_salts_are_two_entries():
    from tensorfold.families.qwen4_exp.cuda import prefixes

    owner = _owner()
    a, b = object(), object()
    ids = list(range(30))
    prefixes.remember(owner, ids, a, {"mtp_len": 0}, None, "A")
    prefixes.remember(owner, ids, b, {"mtp_len": 0}, None)
    assert [k[1] for k in owner.kept] == [a, b] and owner.free == []
    prefixes.remember(owner, ids, a, {"mtp_len": 0}, None, "A")          # the same salt again replaces its entry
    assert [k[1] for k in owner.kept] == [b, a]


def test_a_snapshot_carrying_another_salt_is_copied_not_changed():
    from tensorfold.families.qwen4_exp.cuda.prefixes import SALT, marked

    snap = {"mtp_len": 3}
    assert marked(snap, None) is snap and SALT not in snap
    assert marked(snap, "A") is snap and snap[SALT] == "A"
    other = marked(snap, "B")
    assert other is not snap and other[SALT] == "B" and snap[SALT] == "A"
    assert SALT not in marked(snap, None) and snap[SALT] == "A"


# -- Flash Next's one-stream engine (its kept states share the live cache) ----------------------------------------
def test_the_one_stream_engine_resumes_only_its_salt_and_persists_only_unsalted_states(monkeypatch):
    pytest.importorskip("torch")
    from tensorfold.families.qwen4_exp.cuda import disk
    from tensorfold.families.qwen4_exp.cuda.engine import FlashNextEngine

    eng = FlashNextEngine.__new__(FlashNextEngine)
    eng.cache, eng.e = [], SimpleNamespace(st=object())
    prompt = list(range(60))
    eng._remember(prompt[:30], {"state": {}, "tail": None}, "A")
    assert eng._resume(prompt, "A")[0] == prompt[:30]
    assert eng._resume(prompt) is None and eng._resume(prompt, "B") is None
    eng._remember(prompt[:20], {"state": {}, "tail": None})
    written = []
    monkeypatch.setattr(disk, "persist", lambda store, kept, stop: written.extend(k[0] for k in kept) or len(kept))
    eng.disk = object()
    assert eng._persist(lambda: False) == 1 and written == [prompt[:20]]
