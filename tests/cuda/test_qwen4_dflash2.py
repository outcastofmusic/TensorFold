"""DFlash2 drafts on Qwen4 (qwen4_exp): drafted replies equal serial ones token for token, greedy and sampled, with
graphs, a draft vocabulary and copy drafts; streams decoded together equal each alone; a resumed prompt drafts the
reply a fresh one does. The synthetic target taps its one inner layer, the drafter's window is 48 rows, so prompts
run past it. ``QWEN4_C1`` and ``QWEN4_DFLASH2`` (the C1 checkpoint and RadixArk's drafter) add the real pair, and
``QWEN4_DFLASH2_REPORT`` names a JSON file for its acceptance per draft position."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)
if torch.cuda.get_device_capability()[0] != 12:
    pytest.skip("Flash Next CUDA kernels run on sm_12x (GB10, RTX 50, RTX PRO 6000) only", allow_module_level=True)

from test_flashnext_forward import D, V, _model

from tensorfold.cuda.streams import Stream
from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.qwen4_exp.cuda import qmm
from tensorfold.families.qwen4_exp.cuda.copy_drafts import CopyIndex
from tensorfold.families.qwen4_exp.cuda.decode import Engine, mtp_decode, prefill, serial_decode
from tensorfold.families.qwen4_exp.cuda.dflash2 import Drafter
from tensorfold.families.qwen4_exp.cuda.multi import MultiDecoder

FIXTURE = Path(__file__).parents[1] / "fixtures" / "qwen4_exp" / "dflash2_config.json"
HEADS, KV, INTER, RANK = 8, 2, 2048, 64
SAMPLINGS = [None, Sampling(seed=1234, top_k=20, top_p=0.95)]
PROMPT = [(37 * i + 11) % V for i in range(150)]


def write_drafter(folder: Path, seed: int = 5, window: int = 48) -> Path:
    """A random drafter under RadixArk's config.json, cut to the synthetic target: it taps layer 0 of 2."""

    from safetensors.torch import save_file

    cfg = json.loads(FIXTURE.read_text())
    cfg |= {"hidden_size": D, "intermediate_size": INTER, "num_attention_heads": HEADS, "num_key_value_heads": KV,
            "num_hidden_layers": 2, "layer_types": ["sliding_attention"] * 2, "vocab_size": V,
            "num_target_layers": 2, "sliding_window": window}
    cfg["dflash_config"] = {**cfg["dflash_config"], "target_layer_ids": [0], "mask_token_id": V - 1,
                            "selector_rank": RANK}
    g = torch.Generator().manual_seed(seed)

    def r(*shape, s=0.02):
        return (torch.randn(*shape, generator=g) * s).bfloat16()

    def ones(n):
        return torch.ones(n).bfloat16()

    t = {"candidate_selector.hidden_projection.weight": r(RANK, D),
         "candidate_selector.predecessor_codebook": r(V, RANK, s=0.1),
         "candidate_selector.successor_codebook": r(V, RANK, s=0.1),
         "fc.weight": r(D, D), "hidden_norm.weight": ones(D), "norm.weight": ones(D)}
    for i in range(2):
        p = f"layers.{i}."
        t |= {p + "self_attn.q_proj.weight": r(HEADS * 128, D), p + "self_attn.k_proj.weight": r(KV * 128, D),
              p + "self_attn.v_proj.weight": r(KV * 128, D), p + "self_attn.o_proj.weight": r(D, HEADS * 128),
              p + "self_attn.q_norm.weight": ones(128), p + "self_attn.k_norm.weight": ones(128),
              p + "input_layernorm.weight": ones(D), p + "post_attention_layernorm.weight": ones(D),
              p + "mlp.gate_proj.weight": r(INTER, D), p + "mlp.up_proj.weight": r(INTER, D),
              p + "mlp.down_proj.weight": r(D, INTER)}
        for conv in ("attention_conv", "mlp_conv"):
            t[p + conv + ".base_kernel"] = r(2, 2, D, s=0.5)
            t[p + conv + ".kernel_projection.weight"] = r(4 * D // 16, D)
    folder.mkdir(parents=True, exist_ok=True)
    save_file(t, str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(cfg))
    return folder


@pytest.fixture(scope="module")
def drafter_dir(tmp_path_factory):
    return write_drafter(tmp_path_factory.mktemp("dflash2"))


def _vocab(w) -> None:
    words, scales, biases = qmm.to_mlx(w.head)
    ids = torch.arange(1, V, 3, device="cuda")
    w.draft_ids = ids
    w.draft_head = qmm.make_q4(words[ids], scales[ids], biases[ids])


@pytest.mark.parametrize("vocab", [False, True])
@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_dflash2_replies_equal_serial(drafter_dir, sampling, graphs, vocab):
    w = _model()
    if vocab:                                            # the real model's draft head: a token subset, 4-bit
        _vocab(w)
    ref_e = Engine(w, capacity=1024, max_rows=8, prefill_rows=64)
    first = prefill(ref_e, PROMPT, sampling)
    ref = serial_decode(ref_e, first, 40, sampling).tokens
    d = Drafter(drafter_dir, w, capacity=1024)
    assert d.tapped == (1,) and d.window == 47
    d.warm(graphs)
    e = Engine(w, capacity=1024, max_rows=8, prefill_rows=64, graphs=graphs, taps=d.tapped)
    for confidence in (0.0, 0.3):
        d.confidence = confidence
        assert prefill(e, PROMPT, sampling, drafter=d) == first
        assert d.context_end == d.window                 # the prompt's last window of taps
        got = mtp_decode(e, first, 40, sampling, drafter=d)
        assert got.tokens == ref, confidence
        assert got.drafters["dflash2"][0] > 0 and min(got.widths) >= 2
        assert d.context_end == d.window + sum(got.keeps)            # each round's kept rows


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_copy_drafts_and_dflash2_take_turns_and_stay_serial(drafter_dir, sampling):
    w = _model()
    prompt = PROMPT[:40] * 3                             # a repeating prompt: copies have chains to offer
    ref_e = Engine(w, capacity=1024, max_rows=16, prefill_rows=64)
    first = prefill(ref_e, prompt, sampling)
    ref = serial_decode(ref_e, first, 40, sampling).tokens
    d = Drafter(drafter_dir, w, capacity=1024)
    d.warm(True)
    e = Engine(w, capacity=1024, max_rows=16, prefill_rows=64, graphs=True, taps=d.tapped)
    prefill(e, prompt, sampling, drafter=d)
    copies = CopyIndex(list(prompt) + [first], rows=7, most=15)
    got = mtp_decode(e, first, 40, sampling, drafter=d, copies=copies)
    assert got.tokens == ref
    assert got.drafters.get("copy", [0])[0] + got.drafters.get("dflash2", [0])[0] == got.drafted


@pytest.mark.parametrize("sampling", SAMPLINGS)
def test_a_resumed_prompt_drafts_the_fresh_reply(drafter_dir, sampling):
    w = _model()
    ref_e = Engine(w, capacity=1024, max_rows=8, prefill_rows=64)
    first = prefill(ref_e, PROMPT, sampling)
    ref = serial_decode(ref_e, first, 30, sampling).tokens
    d = Drafter(drafter_dir, w, capacity=1024)
    d.warm(True)
    e = Engine(w, capacity=1024, max_rows=8, prefill_rows=64, graphs=True, taps=d.tapped)
    prefill(e, PROMPT[:131], sampling, drafter=d)
    kept = {"state": e.st.snapshot(), "tail": e.last_streams.clone()}
    mtp_decode(e, 5, 9, sampling, drafter=d)             # a reply decodes past the kept prompt
    assert prefill(e, PROMPT, sampling, resume=kept, drafter=d) == first
    assert d.context_end == len(PROMPT) - 131            # the drafter sees the rows after the kept state only
    assert mtp_decode(e, first, 30, sampling, drafter=d).tokens == ref


@pytest.mark.parametrize("graphs", [False, True])
def test_streams_with_dflash2_equal_each_alone(drafter_dir, graphs):
    w = _model()
    _vocab(w)
    prompts = [PROMPT[:60], [5, 17, 99, 250], PROMPT[30:130], [13, 8, 8, 9]]
    counts = [40, 12, 30, 6]                             # streams end apart: the last runs alone and drafts DFlash2
    samplings = [None, Sampling(seed=7, top_k=20, top_p=0.95), Sampling(seed=1234, top_k=20, top_p=0.95), None]
    refs = []
    for prompt, count, sampling in zip(prompts, counts, samplings):
        e = Engine(w, capacity=1024, max_rows=8, prefill_rows=16)
        refs.append(serial_decode(e, prefill(e, prompt, sampling), count, sampling).tokens)
    d = Drafter(drafter_dir, w, capacity=1024)
    d.warm(graphs)
    dec = MultiDecoder(w, slots=4, capacity=1024, depth=3, confidence=0.3, graphs=graphs, count_drafters=True,
                       drafter=d)
    if graphs:
        dec.warm()
    streams = []
    for prompt, count, sampling in zip(prompts, counts, samplings):
        got: list[int] = []
        s = Stream(list(prompt), count, sampling, emit=lambda new, got=got: got.extend(new))
        dec.admit(s)
        streams.append((s, got))
    while dec.live():
        dec.finish(dec.round())
    for i, (s, got) in enumerate(streams):
        assert got == refs[i] and s.out == refs[i], i
    assert streams[0][0].drafters.get("dflash2", [0])[0] > 0
    assert not dec.rings and len(dec.ring_pool) >= 4      # every ring back in the pool
    lone = Stream(list(PROMPT), 30, SAMPLINGS[1])         # then one alone, after the drafter followed others
    dec.admit(lone)
    while dec.live():
        dec.finish(dec.round())
    e = Engine(w, capacity=1024, max_rows=8, prefill_rows=16)
    assert lone.out == serial_decode(e, prefill(e, PROMPT, SAMPLINGS[1]), 30, SAMPLINGS[1]).tokens


def test_the_real_pair_drafts_serial_tokens():
    """C1 with RadixArk's drafter: greedy code drafts equal serial decoding, and acceptance per draft position."""

    root, drafter = os.environ.get("QWEN4_C1"), os.environ.get("QWEN4_DFLASH2")
    if not root or not drafter:
        pytest.skip("QWEN4_C1 and QWEN4_DFLASH2: the target checkpoint and the drafter's folders")
    from transformers import AutoTokenizer

    from tensorfold.families.qwen4_exp.cuda.weights import load

    w = load(root, mtp=True, draft_vocab="default")
    tok = AutoTokenizer.from_pretrained(root)
    report = {}
    tasks = {"code": "Write a Python function that merges overlapping intervals, with type hints and a docstring.",
             "prose": "Explain in three paragraphs why the sky is blue.",
             "json": 'Return a JSON object listing five European capitals as {"cities": [{"name", "country"}]}.'}
    d = Drafter(drafter, w, capacity=8192)
    d.warm(True)
    e = Engine(w, capacity=8192, max_rows=8, prefill_rows=1024, graphs=True, taps=d.tapped)
    for name, text in tasks.items():
        prompt = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                         enable_thinking=False)
        first = prefill(e, prompt, None)
        ref = serial_decode(e, first, 256, None)
        prefill(e, prompt, None, drafter=d)
        got = mtp_decode(e, first, 256, None, drafter=d)
        assert got.tokens == ref.tokens, name
        drafted = [0] * d.depth
        kept = [0] * d.depth
        for width, keep in zip(got.widths, got.keeps):
            for k in range(width - 1):
                drafted[k] += 1
                kept[k] += k < keep - 1
        report[name] = {"tokens": len(got.tokens), "rounds": got.rounds, "drafted": got.drafted,
                        "accepted": got.accepted, "per_position": [[a, n] for a, n in zip(kept, drafted)],
                        "tokens_per_round": round(len(got.committed) / max(got.rounds, 1), 2),
                        "serial_s": round(ref.seconds, 3), "dflash2_s": round(got.seconds, 3)}
    report["drafter_gib"] = round(d.nbytes() / 2 ** 30, 3)
    report["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    out = os.environ.get("QWEN4_DFLASH2_REPORT")
    if out:
        Path(out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    assert all(r["accepted"] > 0 for k, r in report.items() if isinstance(r, dict))
