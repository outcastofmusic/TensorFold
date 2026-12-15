"""Per-call routed k on qwen4_exp (TENSORFOLD_MTP_MOE_TOPK, TENSORFOLD_MOE_TOPK_DECODE), the gate-mass rule
(TENSORFOLD_MOE_TOPK_MASS) under Triton's interpreter, the narrowed MoE buffers, and the lone graph slot's parked
graphs. tests/cuda/test_moe_call_topk.py checks the GPU's bits."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.qwen4_exp.cuda import weight_types as wt

FLAGS = (wt.TOPK_ENV, wt.TOPK_SCALE_ENV, wt.MTP_TOPK_ENV, wt.DECODE_TOPK_ENV, wt.MASS_ENV)


@pytest.fixture
def env(monkeypatch):
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_unset_overrides_are_off(env):
    assert wt.call_overrides(16) == (0, 0, 0.0)


@pytest.mark.parametrize("name", [wt.MTP_TOPK_ENV, wt.DECODE_TOPK_ENV])
@pytest.mark.parametrize("value", ["0", "17", "-1", "8.0", "eight"])
def test_a_call_k_outside_the_served_slots_raises(env, name, value):
    env.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        wt.call_overrides(16)


@pytest.mark.parametrize("value", ["0", "1.5", "-0.2", "half"])
def test_a_mass_outside_0_to_1_raises(env, value):
    env.setenv(wt.MASS_ENV, value)
    with pytest.raises(ValueError, match=wt.MASS_ENV):
        wt.call_overrides(16)


def test_the_overrides_parse(env):
    env.setenv(wt.MTP_TOPK_ENV, " 8 ")
    env.setenv(wt.DECODE_TOPK_ENV, "12")
    env.setenv(wt.MASS_ENV, "0.9")
    assert wt.call_overrides(16) == (8, 12, 0.9)


def _cfg(top_k=16, scale="token_alpha", mtp=0, decode=0):
    return SimpleNamespace(top_k=top_k, trained_top_k=8, norm_k=8 if scale == "token_alpha" else top_k,
                           topk_scale=scale, mtp_top_k=mtp, decode_top_k=decode)


@pytest.mark.parametrize("mtp,prompt", [(False, False), (True, False), (False, True), (True, True)])
def test_unset_every_call_routes_the_served_k(mtp, prompt):
    assert wt.call_topk(_cfg(), mtp=mtp, prompt=prompt) == (16, 8)
    assert wt.call_topk(_cfg(scale="renorm"), mtp=mtp, prompt=prompt) == (16, 16)


def test_the_mtp_k_touches_the_mtp_layer_alone():
    c = _cfg(mtp=8)
    assert wt.call_topk(c, mtp=True, prompt=False) == (8, 8)
    assert wt.call_topk(c, mtp=True, prompt=True) == (8, 8)          # the head's step at a prompt's end too
    assert wt.call_topk(c, mtp=False, prompt=False) == (16, 8)
    assert wt.call_topk(c, mtp=False, prompt=True) == (16, 8)


def test_the_decode_k_touches_decode_windows_and_their_mtp_steps():
    c = _cfg(decode=8)
    assert wt.call_topk(c, mtp=False, prompt=False) == (8, 8)
    assert wt.call_topk(c, mtp=True, prompt=False) == (8, 8)
    assert wt.call_topk(c, mtp=False, prompt=True) == (16, 8)
    assert wt.call_topk(_cfg(decode=8, mtp=12), mtp=True, prompt=False) == (12, 8)    # its own flag wins


def test_renorm_divides_by_the_calls_own_picks():
    assert wt.call_topk(_cfg(scale="renorm", decode=12), mtp=False, prompt=False) == (12, 12)
    assert wt.call_topk(_cfg(scale="token_alpha", decode=12), mtp=False, prompt=False) == (12, 8)


def _config(tmp_path: Path) -> Path:
    t = {"hidden_size": 2048, "num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
         "vocab_size": 1000, "rms_norm_eps": 1e-6, "num_attention_heads": 16, "num_key_value_heads": 2,
         "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
         "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_experts": 256, "num_experts_per_tok": 8,
         "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "eos_token_id": 2}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": t, "eos_token_id": 2}))
    return tmp_path


def test_config_reads_the_overrides_against_the_served_k(env, tmp_path):
    d = _config(tmp_path)
    c = wt.Config.read(d)
    assert (c.mtp_top_k, c.decode_top_k, c.topk_mass, c.topk_scale) == (0, 0, 0.0, "renorm")
    env.setenv(wt.MTP_TOPK_ENV, "12")
    with pytest.raises(ValueError, match="1 to 8"):                  # above the checkpoint's 8 with TOPK unset
        wt.Config.read(d)
    env.setenv(wt.TOPK_ENV, "16")
    env.setenv(wt.TOPK_SCALE_ENV, "token_alpha")
    env.setenv(wt.MASS_ENV, "0.95")
    c = wt.Config.read(d)
    assert (c.top_k, c.mtp_top_k, c.topk_mass, c.topk_scale) == (16, 12, 0.95, "token_alpha")
    assert wt.call_topk(c, mtp=True, prompt=False) == (12, 8)


def test_the_disk_states_fingerprint_names_the_new_flags():
    from tensorfold.families.qwen4_exp.cuda import disk

    assert {wt.MTP_TOPK_ENV, wt.DECODE_TOPK_ENV, wt.MASS_ENV} <= set(disk.KERNEL_FLAGS)


# -- narrowed buffers ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows,prefill", [(8, False), (56, False), (4096, True)])
def test_narrow_buffers_are_contiguous_views_of_the_same_memory(rows, prefill):
    from tensorfold.cuda import experts as grouped
    from tensorfold.cuda import moe as moe_mod
    from tensorfold.families.qwen4_exp.cuda.state import narrow_moe

    cfg = SimpleNamespace(num_experts_per_tok=16, num_experts=256, moe_intermediate_size=512, hidden_size=2048)
    buf = moe_mod.MoEBuffers(rows, cfg, "cpu", prefill=prefill)
    assert narrow_moe(buf, 16) is buf
    n = narrow_moe(buf, 8)
    assert n is narrow_moe(buf, 8) and n.slots == 9 and n.rows == rows and n.logits is buf.logits
    assert n.pick.shape == (rows, 9) and n.wts.shape == (rows, 9)
    assert n.act.shape == (rows, 9, 512) and n.y.shape == (rows, 9, 2048) and n.y.dtype == buf.y.dtype
    for a, b in ((n.pick, buf.pick), (n.wts, buf.wts), (n.act, buf.act), (n.y, buf.y)):
        assert a.is_contiguous() and a.data_ptr() == b.data_ptr()
    fresh = grouped.Plan(rows, 9, 257, "cpu", prefill=prefill)
    p = n.plan
    assert (p.rows, p.slots, p.experts, p.prefill) == (rows, 9, 257, prefill)
    for name in ("members", "items", "counts", "rank", "hist"):      # a fresh 9-slot plan's sizes, the same memory
        assert getattr(p, name).shape == getattr(fresh, name).shape, name
        assert getattr(p, name).data_ptr() == getattr(buf.plan, name).data_ptr(), name
    with pytest.raises(ValueError, match="does not fit"):
        narrow_moe(n, 12)


# -- the gate-mass rule, interpreted ---------------------------------------------------------------------------
KERNEL = r"""
from types import SimpleNamespace
import torch
from tensorfold.cuda import moe

E, R, K = 256, 41, 16
g = torch.Generator().manual_seed(7)
logits = torch.randn(R, E + 1, generator=g) * 2.5
logits[5, :] = 0.0                              # flat: the mass grows 1/256 a pick, never reaching 0.5

def run(mass):
    buf = SimpleNamespace(pick=torch.zeros(R, K + 1, dtype=torch.int32), wts=torch.zeros(R, K + 1))
    moe.select_rows(logits, buf, K, E, 8, mass)
    return buf.pick, buf.wts

p0, w0 = run(0.0)
for mass in (0.5, 0.8, 1.0):
    p, w = run(mass)
    probs = torch.softmax(logits[:, :E].double(), -1).gather(1, p0[:, :K].long())
    before = probs.cumsum(1) - probs
    keep = (before < mass) | (torch.arange(K) == 0)
    edge = ((before - mass).abs() < 1e-5).any(1, keepdim=True)
    keep_ok = bool(((keep == (w[:, :K] != 0)) | edge).all())
    kept_bits = bool(torch.equal(p[:, :K][keep], p0[:, :K][keep]) and torch.equal(w[:, :K][keep], w0[:, :K][keep]))
    drop = ~keep
    first = bool(torch.equal(p[:, :K][drop], p0[:, :1].expand(-1, K)[drop]))
    shared = bool(torch.equal(p[:, K], p0[:, K]) and torch.equal(w[:, K], w0[:, K]))
    print(f"{mass} keep: {keep_ok}")
    print(f"{mass} kept bits: {kept_bits}")
    print(f"{mass} dropped first: {first}")
    print(f"{mass} shared: {shared}")
    print(f"{mass} mean kept: {float(keep.sum(1).double().mean()):.2f}")
    print(f"{mass} flat row: {int((w[5, :K] != 0).sum())}")
"""


@pytest.fixture(scope="module")
def interpreted(tmp_path_factory) -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)])}
    run = subprocess.run([sys.executable, "-c", KERNEL], check=False, env=env, capture_output=True, text=True,
                         timeout=600, cwd=tmp_path_factory.mktemp("mass"))
    assert run.returncode == 0, (run.stdout[-2000:], run.stderr[-2000:])
    return dict(line.split(": ", 1) for line in run.stdout.splitlines() if ": " in line)


@pytest.mark.parametrize("mass", ["0.5", "0.8", "1.0"])
def test_the_mass_rule_keeps_the_fewest_top_picks(interpreted, mass):
    assert interpreted[f"{mass} keep"] == "True"
    assert interpreted[f"{mass} kept bits"] == "True"              # the kept picks keep the unmasked launch's bits
    assert interpreted[f"{mass} dropped first"] == "True"
    assert interpreted[f"{mass} shared"] == "True"
    assert interpreted[f"{mass} flat row"] == "16"                 # 16 picks of a flat row hold 1/16 of its mass


def test_a_higher_mass_keeps_more_picks(interpreted):
    kept = [float(interpreted[f"{m} mean kept"]) for m in ("0.5", "0.8", "1.0")]
    assert kept[0] < kept[1] < kept[2] == 16.0


# -- the lone graph slot's parked graphs -----------------------------------------------------------------------
class _Graphs(SimpleNamespace):
    pass


def _slot_owner(capsys=None):
    from tensorfold.families.qwen4_exp.cuda import multi_solo

    a, b = SimpleNamespace(name="a"), SimpleNamespace(name="b")
    owner = object.__new__(multi_solo.Alone)
    pool = object()
    first = _Graphs(main={(1, 0, 8192): "g"}, mtp={(1, 8192): "m"}, pool=pool)
    owner.planning = False
    owner.solo = SimpleNamespace(st=a, graphs=first, graph_rows=7)
    return owner, a, b, first, pool


def test_a_repoint_parks_the_graphs_and_a_return_takes_them_back(capsys):
    owner, a, b, first, pool = _slot_owner()
    owner._repoint(b)
    assert owner.solo.st is b and owner.solo.graphs is not first and owner.solo.graphs.pool is pool
    assert not owner.solo.graphs.main and owner.parked == {id(a): first}
    owner.solo.graphs.main[(2, 1, 8192)] = "h"
    second = owner.solo.graphs
    owner._repoint(a)
    assert owner.solo.graphs is first and owner.parked == {id(b): second}
    assert "2 graphs ready, 1 slots parked" in capsys.readouterr().out


def test_a_resize_drops_the_slots_own_graphs(capsys):
    owner, a, b, first, pool = _slot_owner()
    owner._repoint(b)
    owner._state_changed(a)                            # the parked slot resized: its pointers are stale
    assert owner.parked == {}
    owner._state_changed(b)                            # the graph slot itself, empty: nothing to report
    assert owner.solo.graphs.pool is pool
    out = capsys.readouterr().out
    assert "2 graphs dropped, a parked slot's caches resized" in out and out.count("dropped") == 1


def test_planning_ranks_leave_the_graphs_alone():
    owner, a, b, first, _ = _slot_owner()
    owner.planning = True
    owner._state_changed(a)
    assert owner.solo.graphs is first


def test_a_lone_stream_takes_the_graphs_only_where_they_are_recorded():
    owner, a, b, first, _ = _slot_owner()
    c = SimpleNamespace(name="c")
    on = lambda st: owner._solo_ready(SimpleNamespace(st=st))
    owner.kept, owner.free = [], []
    assert on(a) and on(b)                             # the graph slot itself; a slot it can copy into the graph slot
    owner.kept = [([1, 2], a, None, None)]             # the graph slot holds a kept prompt state
    assert on(a) and not on(b)                         # no spare: b would re-point to an empty set
    owner.free = [c]
    assert on(b)                                       # a spare takes the kept state
    owner.free = []
    owner._repoint(b)
    owner.solo.graphs.main[(1, 0, 8192)] = "g"
    owner._repoint(a)                                  # b's set parked
    assert on(b)
