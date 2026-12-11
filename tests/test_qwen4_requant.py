"""tools/qwen4_requant.py (recipe C1, and C2 with ``--hc``) on a tiny checkpoint in RadixArk's layout, CPU only.

The chosen BF16 linears come back as e4m3 with a scale a row and 64 inputs (amax/448, round to nearest), every other
tensor stays the source's bytes through a link, and the real loader reads the folder: FP8 faces for the dense layers,
the shared expert and the head, the hyper-connections as the FP8 values in C2."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")          # the CUDA weights import their triton kernels (importable without a GPU)

import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests" / "cuda"))
import qwen4_requant  # noqa: E402
from nvfp4_tiny import write  # noqa: E402

LM = "model.language_model."


def tensor(folder: Path, name: str) -> torch.Tensor:
    where = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(folder / where[name]), framework="pt") as f:
        return f.get_tensor(name)


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    root = tmp_path_factory.mktemp("requant")
    src = write(root / "src", nk=16, nv=32, prefix=LM, ple_fp8=True, model_type="qwen4_moe")
    (src / "tokenizer-compat").mkdir()
    (src / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    codes = {arm: qwen4_requant.main([str(src), str(root / arm)] + (["--hc"] if arm == "c1hc" else []))
             for arm in ("c1", "c1hc")}
    return src, root, codes


def test_the_chosen_linears_become_1x64_fp8_by_mias_rule(converted):
    src, root, codes = converted
    assert codes == {"c1": 0, "c1hc": 0}
    out = root / "c1"
    report = json.loads((out / "requant.json").read_text())
    names = set(report["tensors"])
    assert {"lm_head.weight", f"{LM}layers.0.linear_attn.in_proj_qkv.weight", f"{LM}layers.0.linear_attn.out_proj.weight",
            f"{LM}layers.1.self_attn.o_proj.weight", f"{LM}layers.1.self_attn.indexer.index_qk_proj.weight",
            f"{LM}layers.0.mlp.shared_expert.down_proj.weight"} <= names
    assert not any(n.startswith("mtp.") or "in_proj_a" in n or "in_proj_b" in n or "mlp.gate." in n
                   or "hyper_connection" in n or "ple." in n for n in names)
    for name in names:
        w = tensor(src, name).float()
        q, s = tensor(out, name), tensor(out, name.removesuffix(".weight") + ".weight_scale_inv")
        n, k = w.shape
        assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32 and s.shape == (n, k // 64)
        g = w.view(n, k // 64, 64)
        assert torch.equal(s, g.abs().amax(-1) / 448.0)                          # every group non-zero here
        assert torch.equal(q, (g / s[..., None]).view(n, k).to(torch.float8_e4m3fn))
        assert q.float().view(n, k // 64, 64).abs().amax(-1).eq(448.0).all()    # each group's largest maps to 448
        back = (q.float().view(n, k // 64, 64) * s[..., None]).view(n, k)
        assert ((back - w) ** 2).sum() / (w ** 2).sum() < 3e-3
    assert max(report["worst_by_class"].values()) < 3e-3


def test_everything_else_is_the_source_through_links(converted):
    src, root, _ = converted
    out = root / "c1"
    src_map = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    out_map = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    changed = set(json.loads((out / "requant.json").read_text())["tensors"])
    for name, file in src_map.items():
        if name not in changed:
            assert out_map[name] == file and (out / file).is_symlink() and (out / file).resolve() == src / file
    assert (out / "config.json").resolve() == src / "config.json"
    assert (out / "tokenizer-compat").resolve() == src / "tokenizer-compat"
    for name in (f"{LM}layers.0.linear_attn.in_proj_a.weight", f"{LM}layers.0.mlp.gate.weight", "mtp.fc_hidden.weight",
                 f"{LM}layers.0.attn_hyper_connection.input_mix_weight_down.weight"):
        assert torch.equal(tensor(out, name), tensor(src, name))


def test_c2_adds_the_hyper_connections_only(converted):
    _, root, _ = converted
    c1 = set(json.loads((root / "c1" / "requant.json").read_text())["tensors"])
    c2 = set(json.loads((root / "c1hc" / "requant.json").read_text())["tensors"])
    extra = c2 - c1
    assert c1 < c2 and extra and all("hyper_connection" in n and not n.startswith("mtp.") for n in extra)
    assert any(n.endswith("hyper_connection_mixer.input_mix_weight_up.weight") for n in extra)


class _Event:
    def synchronize(self) -> None:
        pass


@pytest.fixture
def cpu_loader(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: type("S", (), {"record_event": _Event})())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    from tensorfold.families.qwen4_exp.cuda.weights import load

    return lambda d: load(d, device="cpu", mtp=True, draft_vocab=None)


def test_the_loader_reads_both_arms(converted, cpu_loader):
    from tensorfold.cuda.nvfp4.linear import Concat, Fp8BlockLinear

    _, root, _ = converted
    for arm in ("c1", "c1hc"):
        out = root / arm
        w = cpu_loader(out)
        g, a = w.layers[0].gdn, w.layers[1].attn
        assert isinstance(g.proj, Concat) and isinstance(g.proj.parts[0], Fp8BlockLinear)    # qkv + z; b, a bf16
        assert getattr(g.proj.parts[1], "kernel", "") == "b16"
        assert isinstance(g.out, Fp8BlockLinear) and isinstance(a.o, Fp8BlockLinear)
        assert isinstance(a.proj, Fp8BlockLinear)                                              # q, k, v, indexer
        assert isinstance(w.layers[0].moe.experts.shared.gu, Fp8BlockLinear)
        assert isinstance(w.head, Fp8BlockLinear) and w.head.lane
        name = f"{LM}layers.0.attn_hyper_connection.input_mix_weight_up"
        want = tensor(out, name + ".weight")
        if arm == "c1hc":                                          # the FP8 values, read as bf16 rows
            s = tensor(out, name + ".weight_scale_inv")
            want = (want.float().view(want.shape[0], -1, 64) * s[..., None]).view(want.shape).to(torch.bfloat16)
        assert torch.equal(w.layers[0].attn_hc.up.weight, want)


def _counts_once(folder: Path) -> None:
    from tensorfold.cuda.capacity import headers

    where = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    seen = headers(folder)                              # raises on a tensor two files both claim
    assert set(seen) == set(where)


def test_the_startup_estimate_counts_each_tensor_once(converted):
    """W1 2026-12-11: the -c1 boot died on "duplicate checkpoint tensor", because the estimate read every tensor of
    the linked source shards beside the FP8 files that replace some of them."""

    _, root, _ = converted
    for arm in ("c1", "c1hc"):
        _counts_once(root / arm)


@pytest.mark.parametrize("arm", ["c1", "c1hc"])
def test_the_real_requant_folders_hold_each_tensor_once(arm):
    folder = Path(os.environ.get("QWEN4_MODELS", Path.home() / "models")) / f"Qwen4-35B-A3B-NVFP4-radixark-{arm}"
    if not (folder / "model.safetensors.index.json").is_file():
        pytest.skip(f"no {folder}")
    _counts_once(folder)
