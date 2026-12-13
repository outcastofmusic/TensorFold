"""Qwen4's DFlash2 port on CPU: the checkpoint binds to the target, taps land in the rows the forward fills, the
per-stream tap ring and how a drafter follows streams under --parallel."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.torch

torch = pytest.importorskip("torch")

from tensorfold.families.qwen4_exp.cuda import dflash2

CONFIG = json.loads((Path(__file__).parent / "fixtures" / "qwen4_exp" / "dflash2_config.json").read_text())


def test_radixark_drafter_taps_layers_20_to_36_of_40():
    assert dflash2.check_config(CONFIG, layers=40, hidden=2048, vocab=248320) == (20, 24, 28, 32, 36)


@pytest.mark.parametrize(("change", "words"), [
    ({"hidden": 4096}, "hidden size"),
    ({"vocab": 151936}, "vocabulary"),
    ({"layers": 36}, "taps"),
])
def test_a_drafter_for_another_target_is_refused(change, words):
    target = {"layers": 40, "hidden": 2048, "vocab": 248320} | change
    with pytest.raises(ValueError, match=words):
        dflash2.check_config(CONFIG, **target)


def test_a_tap_on_the_last_layer_is_refused():
    cfg = json.loads(json.dumps(CONFIG))
    cfg["dflash_config"]["target_layer_ids"] = [19, 39]
    with pytest.raises(ValueError, match="layers 0 to 38"):
        dflash2.check_config(cfg, layers=40, hidden=2048, vocab=248320)


def test_an_mtp_checkpoint_is_not_a_drafter():
    with pytest.raises(ValueError, match="not a DFlash2"):
        dflash2.check_config({"architectures": ["Qwen4ForCausalLM"], "hidden_size": 2048}, layers=40, hidden=2048,
                             vocab=248320)


def test_settings_default_to_the_block_and_a_30_percent_chain(monkeypatch):
    monkeypatch.delenv(dflash2.DEPTH_ENV, raising=False)
    monkeypatch.delenv(dflash2.CONFIDENCE_ENV, raising=False)
    assert dflash2.settings() == (0, 0.3)
    monkeypatch.setenv(dflash2.DEPTH_ENV, "5")
    monkeypatch.setenv(dflash2.CONFIDENCE_ENV, "0.5")
    assert dflash2.settings() == (5, 0.5)
    monkeypatch.setenv(dflash2.CONFIDENCE_ENV, "1.5")
    with pytest.raises(ValueError):
        dflash2.settings()


def test_the_forward_writes_each_tapped_layer_into_its_own_columns():
    from tensorfold.families.qwen4_exp.cuda.forward import _tap

    b = SimpleNamespace(rows=4, ids=torch.zeros(4))
    assert _tap(b, 20) is None                                    # an untapped buffer set
    dflash2.set_taps(b, (20, 24), 3)
    assert b.taps.shape == (4, 6) and _tap(b, 21) is None
    _tap(b, 24).fill_(2)
    _tap(b, 20).fill_(1)
    assert b.taps[0].tolist() == [1, 1, 1, 2, 2, 2]


def _rows(lo: int, hi: int) -> torch.Tensor:
    return torch.arange(lo, hi, dtype=torch.float32).repeat_interleave(2).reshape(-1, 2).to(torch.bfloat16)


def test_the_ring_keeps_the_last_rows_in_commit_order():
    ring = dflash2.TapRing(5, 2, "cpu")
    ring.append(_rows(0, 3))
    assert ring.last(9)[:, 0].tolist() == [0, 1, 2]
    ring.append(_rows(3, 7))
    assert ring.total == 7 and ring.last(5)[:, 0].tolist() == [2, 3, 4, 5, 6]
    ring.append(_rows(7, 20))                                    # more than it holds at once
    assert ring.total == 20 and ring.last(3)[:, 0].tolist() == [17, 18, 19]


class _Drafter:
    window = 4

    def __init__(self) -> None:
        self.owner, self.context = None, []

    def add_taps(self, taps):
        self.context += taps[:, 0].tolist()

    def rebuild(self, taps):
        self.context = taps[:, 0].tolist()


def test_a_drafter_follows_one_stream_by_its_new_rows_and_rebuilds_on_a_switch():
    d, a, b = _Drafter(), dflash2.TapRing(6, 2, "cpu"), dflash2.TapRing(6, 2, "cpu")
    a.append(_rows(0, 5))
    b.append(_rows(100, 103))
    dflash2.follow(d, 1, a)
    assert d.context == [1, 2, 3, 4]                             # the last window of a's rows
    a.append(_rows(5, 7))
    dflash2.follow(d, 1, a)
    assert d.context == [1, 2, 3, 4, 5, 6]                       # only the new rows
    dflash2.follow(d, 2, b)
    assert d.context == [100, 101, 102]
    a.append(_rows(7, 20))                                       # a ran on without the drafter past its ring
    dflash2.follow(d, 1, a)
    assert d.context == [16, 17, 18, 19] and d.owner == (1, 20)
