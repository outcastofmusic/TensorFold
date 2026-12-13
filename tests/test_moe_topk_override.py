"""TENSORFOLD_MOE_TOPK and TENSORFOLD_MOE_TOPK_SCALE on qwen4_exp: the parsing, the served config, the EXL3 routed
window, and ``_topk_rows`` under Triton's interpreter. On the CPU the interpreter's arithmetic is numpy's, so the bit
checks here prove the kernel's order of operations. tests/cuda/test_moe_topk_override.py checks the GPU's bits."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tensorfold.families.qwen4_exp.cuda import weight_types as wt


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(wt.TOPK_ENV, raising=False)
    monkeypatch.delenv(wt.TOPK_SCALE_ENV, raising=False)
    return monkeypatch


def test_unset_keeps_the_checkpoints_routing(env):
    assert wt.routed_topk(8, 256) == (8, 8)
    env.setenv(wt.TOPK_SCALE_ENV, "token_alpha")            # the rule alone changes nothing at the trained k
    assert wt.routed_topk(8, 256) == (8, 8)


@pytest.mark.parametrize("k,rule,want", [("16", "", (16, 16)), ("16", "renorm", (16, 16)),
                                         ("16", "token_alpha", (16, 8)), ("4", "token_alpha", (4, 8)),
                                         ("8", "token_alpha", (8, 8)), (" 12 ", "", (12, 12))])
def test_the_override_and_its_rule(env, k, rule, want):
    env.setenv(wt.TOPK_ENV, k)
    env.setenv(wt.TOPK_SCALE_ENV, rule)
    assert wt.routed_topk(8, 256) == want


@pytest.mark.parametrize("k", ["0", "32", "-1", "8.5", "sixteen"])
def test_a_k_outside_the_slots_raises(env, k):
    env.setenv(wt.TOPK_ENV, k)
    with pytest.raises(ValueError, match=wt.TOPK_ENV):
        wt.routed_topk(8, 256)


def test_a_k_above_the_experts_raises(env):
    env.setenv(wt.TOPK_ENV, "17")
    with pytest.raises(ValueError, match="1 to 16"):
        wt.routed_topk(8, 16)


def test_an_unknown_rule_raises(env):
    env.setenv(wt.TOPK_ENV, "16")
    env.setenv(wt.TOPK_SCALE_ENV, "mass")
    with pytest.raises(ValueError, match=wt.TOPK_SCALE_ENV):
        wt.routed_topk(8, 256)


def _config(tmp_path: Path) -> Path:
    """A Qwen4-35B-A3B-shaped config.json (text_config only; Config.read needs nothing else)."""

    t = {"hidden_size": 2048, "num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"],
         "vocab_size": 1000, "rms_norm_eps": 1e-6, "num_attention_heads": 16, "num_key_value_heads": 2,
         "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
         "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_experts": 256, "num_experts_per_tok": 8,
         "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512, "eos_token_id": 2}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": t, "eos_token_id": 2}))
    return tmp_path


def test_config_reads_the_override(env, tmp_path):
    d = _config(tmp_path)
    c = wt.Config.read(d)
    assert (c.top_k, wt.weight_k(c), c.trained_top_k) == (8, 8, 8)
    env.setenv(wt.TOPK_ENV, "16")
    c = wt.Config.read(d)
    assert (c.top_k, wt.weight_k(c), c.trained_top_k) == (16, 16, 8)
    env.setenv(wt.TOPK_SCALE_ENV, "token_alpha")
    c = wt.Config.read(d)
    assert (c.top_k, wt.weight_k(c), c.trained_top_k) == (16, 8, 8)


def test_the_moe_buffers_take_the_served_slots(env, tmp_path):
    from tensorfold.cuda import moe as moe_mod
    from tensorfold.families.qwen4_exp.cuda.state import _MoECfg

    env.setenv(wt.TOPK_ENV, "16")
    env.setenv(wt.TOPK_SCALE_ENV, "token_alpha")
    cfg = _MoECfg(wt.Config.read(_config(tmp_path)))
    assert (cfg.num_experts_per_tok, cfg.norm_k) == (16, 8)
    buf = moe_mod.MoEBuffers(4, cfg, "cpu")
    assert buf.slots == 17 and buf.pick.shape == (4, 17) and buf.y.shape == (4, 17, 2048)


def test_served_text_feeds_the_memory_estimates(env):
    text = {"num_experts_per_tok": 8, "num_experts": 256, "hidden_size": 2048}
    assert wt.served_text(text) is text
    env.setenv(wt.TOPK_ENV, "16")
    assert wt.served_text(text) == {**text, "num_experts_per_tok": 16}
    assert text["num_experts_per_tok"] == 8                  # the caller's dict stays as read


def test_the_admission_sizes_the_routed_scratch_for_the_served_k(env):
    from tensorfold.cuda.geometry import exl3_indexed_scratch

    t = {"hidden_size": 2048, "num_attention_heads": 16, "head_dim": 256, "linear_num_key_heads": 16,
         "linear_key_head_dim": 128, "linear_num_value_heads": 32, "linear_value_head_dim": 128, "hc_count": 4,
         "num_experts_per_tok": 8, "num_experts": 256, "moe_intermediate_size": 512}
    eight = exl3_indexed_scratch(t, 1024, 2048)
    env.setenv(wt.TOPK_ENV, "16")
    assert exl3_indexed_scratch(wt.served_text(t), 1024, 2048) > eight


@pytest.mark.parametrize("slots,want", [(0, 4096), (9, 4096), (11, 4096), (17, 3840), (32, 1984)])
def test_the_exl3_routed_window_fits_the_scan_grouping(slots, want):
    from tensorfold.cuda.exl3 import experts
    from tensorfold.families.qwen4_exp.cuda import exl3_mm

    exl3_mm.use(exl3_mm.Switches())
    assert exl3_mm.moe_window(slots) == want
    if slots:
        assert experts.scan_fits(256, want * slots) and experts.scan_fits(512, want * slots)


def test_the_disk_states_fingerprint_names_the_flags():
    from tensorfold.families.qwen4_exp.cuda import disk

    assert {wt.TOPK_ENV, wt.TOPK_SCALE_ENV} <= set(disk.KERNEL_FLAGS)


# -- the kernel, interpreted ------------------------------------------------------------------------------------
KERNEL = r"""
import sys
from types import SimpleNamespace
import torch
from tensorfold.cuda import moe

E, R = 256, 37
g = torch.Generator().manual_seed(11)
logits = torch.randn(R, E + 1, generator=g) * 2.0
logits[3, 10:14] = logits[3].max() + 1.0       # four tied maxima: the lower id first
logits[5, :] = 0.0                              # a row of equal logits

def run(k, norm=None, default=False):
    buf = SimpleNamespace(pick=torch.zeros(R, k + 1, dtype=torch.int32), wts=torch.zeros(R, k + 1))
    if default:
        moe.select_rows(logits, buf, k, E)
    else:
        moe.select_rows(logits, buf, k, E, norm)
    return buf.pick, buf.wts

def same(a, b):
    return bool(torch.equal(a, b))

p8, w8 = run(8, default=True)
q8, v8 = run(8, 8)
print("explicit 8 == default:", same(p8, q8) and same(w8, v8))
p16, w16 = run(16, 8)
print("first 8 picks:", same(p16[:, :8], p8[:, :8]))
print("first 8 weights:", same(w16[:, :8], w8[:, :8]))
print("shared slot:", same(p16[:, 16], p8[:, 8]) and same(w16[:, 16], w8[:, 8]))

p = torch.softmax(logits[:, :E].double(), -1)
top = p.sort(-1, descending=True).values
ids = p16[:, :16].long()
want = p.gather(1, ids) / top[:, :8].sum(-1, keepdim=True)          # the rule: p_i / sum of the top 8
print("token_alpha err:", float(((w16[:, :16].double() - want).abs() / want).max()))
print("token_alpha sums above 1:", bool((w16[:, :16].sum(-1) > 1.0).all()))
# SGLang PR 57197: the renormalized top 16 times alpha = mass16 / mass8
r16, x16 = run(16)
pr = x16[:, :16].double() * (top[:, :16].sum(-1, keepdim=True) / top[:, :8].sum(-1, keepdim=True))
print("PR err:", float(((w16[:, :16].double() - pr).abs() / pr).max()))
want = p.gather(1, r16[:, :16].long()) / top[:, :16].sum(-1, keepdim=True)
print("renorm err:", float(((x16[:, :16].double() - want).abs() / want).max()))
p4, w4 = run(4, 8)
want = p.gather(1, p4[:, :4].long()) / top[:, :8].sum(-1, keepdim=True)   # the paper's case, k below the trained 8
print("k4 err:", float(((w4[:, :4].double() - want).abs() / want).max()))
print("ties:", p16[3, :4].tolist(), p16[5, :16].tolist() == list(range(16)))
"""


@pytest.fixture(scope="module")
def interpreted(tmp_path_factory) -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": os.pathsep.join([str(root / "src"), str(root)])}
    run = subprocess.run([sys.executable, "-c", KERNEL], check=False, env=env, capture_output=True, text=True,
                         timeout=600, cwd=tmp_path_factory.mktemp("topk"))
    assert run.returncode == 0, (run.stdout[-2000:], run.stderr[-2000:])
    return dict(line.split(": ", 1) for line in run.stdout.splitlines() if ": " in line)


def test_the_default_launch_and_an_explicit_norm_of_k_agree(interpreted):
    assert interpreted["explicit 8 == default"] == "True"


def test_token_alpha_keeps_the_top_8_bits_and_the_shared_slot(interpreted):
    assert interpreted["first 8 picks"] == "True"
    assert interpreted["first 8 weights"] == "True"
    assert interpreted["shared slot"] == "True"


def test_token_alpha_weights_follow_the_rule(interpreted):
    """Against p_i / sum of the top 8 and the PR's two-step form, both in fp64. The interpreter truncates fp32 to bf16
    (0.063467 became 0.062988, one bf16 step low), so the bound is 2^-7 here; the GPU rounds to nearest, 2^-8."""

    for key in ("token_alpha err", "PR err", "renorm err", "k4 err"):
        assert float(interpreted[key]) < 2 ** -7, key
    assert interpreted["token_alpha sums above 1"] == "True"


def test_ties_keep_the_lower_id_first(interpreted):
    assert interpreted["ties"] == "[10, 11, 12, 13] True"
