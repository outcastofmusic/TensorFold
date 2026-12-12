"""Routed experts from an EXL3 pack in place of the checkpoint's (``TF_HY4_EXL3_EXPERTS``), on the tiny checkpoint,
CPU: the loader reads each expert's trellis, suh and svh by ExLlamaV3's names and decodes them by the numpy reference,
the checkpoint's own experts are never read, and the start-up estimate swaps their bytes. tests/cuda checks the
grouped kernels against the same weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests import hy4_flash_tiny as tiny

pytestmark = pytest.mark.torch

BITS = 3.5          # the 0xBakeer pack's expert rate: 56 int16 words a 16 x 16 tile, mul1 codebook


def write_exl3_experts(folder: Path, seed: int = 0, bits: float = BITS) -> Path:
    """An EXL3 pack holding only the tiny checkpoint's routed experts, as ExLlamaV3 names them."""

    import torch
    from safetensors.torch import save_file

    from tensorfold.families.hy4_flash.config import Config

    c = Config.parse(tiny.config())
    g = torch.Generator().manual_seed(seed)
    out = {}

    def sign(m: int):
        return torch.where(torch.rand(m, generator=g) < 0.5, -1.0, 1.0)

    for i in range(c.layers):
        if not c.moe(i):
            continue
        for e in range(c.experts):
            for proj, (k, n) in (("gate_proj", (c.latent, c.moe_width)), ("up_proj", (c.latent, c.moe_width)),
                                 ("down_proj", (c.moe_width, c.latent))):
                name = f"model.layers.{i}.mlp.experts.{e}.{proj}"
                out[name + ".trellis"] = torch.randint(-32768, 32768, (k // 16, n // 16, int(16 * bits)),
                                                       dtype=torch.int16, generator=g)
                out[name + ".suh"] = (sign(k) * 0.05).to(torch.float16)
                out[name + ".svh"] = (sign(n) * (0.5 + torch.rand(n, generator=g)) * 0.02).to(torch.float16)
                out[name + ".mul1"] = torch.tensor(np.int32(np.uint32(0x83DCD12D).view(np.int32)))
    folder.mkdir(parents=True, exist_ok=True)
    save_file(out, str(folder / "model-00001-of-00001.safetensors"))
    return folder


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return tiny.write(tmp_path_factory.mktemp("hy4") / "tiny")


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    return write_exl3_experts(tmp_path_factory.mktemp("hy4x3") / "pack")


def test_cpu_experts_are_the_reference_decode(checkpoint, pack):
    import torch
    from safetensors import safe_open

    from tensorfold.cuda.exl3 import format as fmt
    from tensorfold.families.hy4_flash.cuda.weights import load

    w = load(checkpoint, "cpu", exl3_experts=str(pack))
    base = load(checkpoint, "cpu")
    with safe_open(str(pack / "model-00001-of-00001.safetensors"), "np") as f:
        for i, e, j, proj in ((1, 0, 0, "gate_proj"), (3, 7, 1, "up_proj"), (5, 15, 2, "down_proj")):
            name = f"model.layers.{i}.mlp.experts.{e}.{proj}"
            want = fmt.dequantize(f.get_tensor(name + ".trellis"), f.get_tensor(name + ".suh"),
                                  f.get_tensor(name + ".svh"), BITS, "mul1").T.astype(np.float32)
            assert torch.equal(w.layers[i].mlp.experts[j][e], torch.from_numpy(want))
    assert torch.equal(w.layers[2].mlp.s_up.w, base.layers[2].mlp.s_up.w)      # the rest is the checkpoint's
    assert not torch.equal(w.layers[2].mlp.experts[0], base.layers[2].mlp.experts[0].float())


def test_engine_runs_on_exl3_experts(checkpoint, pack):
    """Prompt chunks then one-row steps on the EXL3 experts: finite logits, and the rows of one pass."""

    import torch

    from tensorfold.families.hy4_flash.cuda.model import Engine
    from tensorfold.families.hy4_flash.cuda.weights import load

    w = load(checkpoint, "cpu", exl3_experts=str(pack))
    ids = np.random.default_rng(3).integers(3, 400, 40).tolist()
    whole = Engine(w, max_len=64, prefill_rows=64).forward(ids, prompt=True, every=True)
    e = Engine(w, max_len=64, prefill_rows=8)
    rows = [e.forward(ids[s:s + 8], prompt=True, every=True) for s in range(0, 24, 8)]
    rows += [e.forward([t], prompt=False) for t in ids[24:]]
    parts = torch.cat(rows)
    assert torch.isfinite(whole).all()
    err = (parts.float() - whole.float()).abs().max() / whole.float().abs().max()
    assert err < 0.02


def test_weight_estimate_swaps_the_experts(checkpoint, pack, monkeypatch):
    from tensorfold.cuda.capacity import headers
    from tensorfold.cuda.geometry import size
    from tensorfold.families.hy4_flash.cuda.app import weight_bytes

    for name in ("TF_HY4_TRUNK", "TF_HY4_EXL3_EXPERTS", "TF_HY4_ENGRAM_HOT_GIB"):
        monkeypatch.delenv(name, raising=False)
    own = sum(size(i, n) for n, i in headers(checkpoint).items() if ".mlp.experts." in n)
    theirs = sum(size(i, n) for n, i in headers(pack, files=sorted(pack.glob("*.safetensors"))).items())
    assert own and theirs
    assert weight_bytes(checkpoint, exl3_experts=str(pack)) == weight_bytes(checkpoint) - own + theirs
