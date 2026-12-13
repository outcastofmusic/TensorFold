"""Dataclasses and token-id helpers for the Flash Next CUDA weights."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tensorfold.cuda import experts as grouped

from ..host_table import BF16Table, HostTable
from ..ssd_table import SSDTable
from .ngram import NGram
from .qmm import Q4


def stop_ids(configured: Any, generation: Path) -> tuple[int, ...]:
    """config.json's end-of-reply ids, then generation_config.json's it lacks (EXL3 packs keep <|im_end|> there)."""

    def ids(value: Any) -> list[int]:
        return [] if value is None else [int(e) for e in value] if isinstance(value, list) else [int(value)]

    found = ids(configured)
    if generation.exists():
        found += ids(json.loads(generation.read_text()).get("eos_token_id"))
    out = tuple(dict.fromkeys(found))
    if not out:
        raise ValueError("no eos_token_id in config.json or generation_config.json")
    return out


def indexer_shape(text_config: dict[str, Any]) -> tuple[int, int]:
    """The prompt indexer's (heads, head dim) from the text config (unset: 4 and 128, both shipped checkpoints')."""

    return int(text_config.get("indexer_n_heads", 4)), int(text_config.get("indexer_head_dim", 128))


TOPK_ENV, TOPK_SCALE_ENV = "TENSORFOLD_MOE_TOPK", "TENSORFOLD_MOE_TOPK_SCALE"
TOPK_SCALES = ("renorm", "token_alpha")
MOST_SLOTS = 32          # the EXL3 kernels pack a pick's slot into 5 bits and down_combine holds 32 slots a row


def routed_topk(trained: int, experts: int) -> tuple[int, int]:
    """(experts a token routes to, experts whose gate mass its weights divide by) under TENSORFOLD_MOE_TOPK and
    TENSORFOLD_MOE_TOPK_SCALE; both unset: (``trained``, ``trained``), the checkpoint's routing.

    TENSORFOLD_MOE_TOPK overrides num_experts_per_tok: 1 to ``experts``, at most MOST_SLOTS - 1 (the shared expert
    takes a slot). TENSORFOLD_MOE_TOPK_SCALE picks the weights of the k picks, p the router's softmax:
      renorm       (default) p_i / sum of the k picks' p, the checkpoint's own rule at any k
      token_alpha  p_i / sum of the top ``trained`` experts' p: the renormalized weight times Eq. 4's alpha of "Watch
                   Your Norms" (arXiv:2612.13386; SGLang PR 57197, --moe-topk-norm-calibration token_alpha). With
                   k > ``trained`` the top ``trained`` keep their k = ``trained`` weights bit for bit and the picks
                   past them add on the same scale, so the k weights sum to more than 1. With k < ``trained`` the
                   divisor still spans the top ``trained``, the paper's own case.
    A value outside these raises before any weight is read."""

    import os

    from tensorfold.env_flags import choice

    rule = choice(TOPK_SCALE_ENV, TOPK_SCALES, "renorm")
    value = os.environ.get(TOPK_ENV, "").strip()
    if not value:
        return trained, trained
    most = min(experts, MOST_SLOTS - 1)
    if not value.isdecimal() or not 1 <= int(value) <= most:
        raise ValueError(f"{TOPK_ENV}: experts a token, 1 to {most}, not {value!r}")
    k = int(value)
    return k, k if rule == "renorm" else trained


MTP_TOPK_ENV, DECODE_TOPK_ENV = "TENSORFOLD_MTP_MOE_TOPK", "TENSORFOLD_MOE_TOPK_DECODE"
MASS_ENV = "TENSORFOLD_MOE_TOPK_MASS"


def call_overrides(top_k: int) -> tuple[int, int, float]:
    """(MTP layer's k, decode windows' k, gate mass) from the environment; 0, 0, 0.0 while unset.

    TENSORFOLD_MTP_MOE_TOPK=<k> routes the MTP head's own layer to k experts while the trunk keeps ``top_k``: drafts
    only, which the trunk verifies, so greedy replies stay the same. TENSORFOLD_MOE_TOPK_DECODE=<k> routes decode
    windows (verify rows, serial steps and the MTP layer unless its own flag says otherwise) to k experts and leaves
    prompt passes at ``top_k``. Both take 1 to ``top_k``, since the buffers hold ``top_k`` + 1 slots.

    TENSORFOLD_MOE_TOPK_MASS=<p> (0 < p <= 1) keeps a row's fewest top picks whose softmax mass over all experts
    reaches p, at most the call's k. The picks past them route to the row's first expert with weight 0, so they read
    no expert weights and add nothing."""

    import os

    def k_of(name: str) -> int:
        value = os.environ.get(name, "").strip()
        if not value:
            return 0
        if not value.isdecimal() or not 1 <= int(value) <= top_k:
            raise ValueError(f"{name}: experts a token, 1 to {top_k} (the served k), not {value!r}")
        return int(value)

    value = os.environ.get(MASS_ENV, "").strip()
    try:
        mass = float(value) if value else 0.0
    except ValueError:
        mass = -1.0
    if value and not 0.0 < mass <= 1.0:
        raise ValueError(f"{MASS_ENV}: a softmax mass above 0 and at most 1, not {value!r}")
    return k_of(MTP_TOPK_ENV), k_of(DECODE_TOPK_ENV), mass


def call_topk(cfg: Any, *, mtp: bool, prompt: bool) -> tuple[int, int]:
    """(experts a row routes to, experts whose gate mass the weights divide by) for one MoE call: the MTP layer's,
    a decode window's or a prompt pass's (``call_overrides``). Unset, ``(cfg.top_k, weight_k(cfg))``."""

    k = cfg.top_k
    decode, own = getattr(cfg, "decode_top_k", 0), getattr(cfg, "mtp_top_k", 0)
    if not prompt and decode:
        k = decode
    if mtp and own:
        k = own
    if k == cfg.top_k:
        return k, weight_k(cfg)
    # renorm divides by the call's own picks; token_alpha keeps the checkpoint's top k_train
    return k, (cfg.trained_top_k or cfg.top_k) if getattr(cfg, "topk_scale", "renorm") == "token_alpha" else k


def weight_k(cfg: Any) -> int:
    """The top experts whose gate mass the routed weights divide by: ``cfg.norm_k``, or ``cfg.top_k`` when unset (0)
    or absent (the tests' stand-in configs)."""

    return getattr(cfg, "norm_k", 0) or cfg.top_k


def served_text(text: dict[str, Any]) -> dict[str, Any]:
    """A config.json text config with num_experts_per_tok as served (``routed_topk``), for the memory estimates; the
    text itself while TENSORFOLD_MOE_TOPK is unset."""

    import os

    if not os.environ.get(TOPK_ENV, "").strip():
        return text
    trained = int(text["num_experts_per_tok"])
    k, _ = routed_topk(trained, int(text["num_experts"]))
    return text if k == trained else {**text, "num_experts_per_tok": k}


@dataclass
class Config:
    hidden: int
    layers: int
    layer_types: list[str]
    vocab: int
    eps: float
    heads: int
    kv_heads: int
    head_dim: int
    rope_theta: float
    rotary_dim: int
    nk: int
    nv: int
    dk: int
    dv: int
    conv_kernel: int
    experts: int
    top_k: int
    moe_width: int
    shared_width: int
    streams: int
    low: int
    index_heads: int
    index_dim: int
    index_budget: int
    index_ratio: int
    ple_layers: list[int]              # zero-indexed decoder layers with the n-gram embedding
    ple_dim: int
    ple_kernel: int
    ngram_size: int
    heads_per_ngram: int
    ngram_base: int
    ngram_divisor: int
    ngram_shards: int
    seed: int
    ple_eos: int
    eos: tuple[int, ...]
    group_size: int
    bits: int
    quant: str = "mlx"                 # "mlx" (affine 4-bit everywhere) or "modelopt" (NVFP4 routed experts)
    mrope_section: tuple[int, int, int] = (11, 11, 10)   # interleaved t/h/w rotary pairs
    nvfp4_group: int = 16              # the NVFP4 block size (the checkpoint's config_groups weights.group_size)
    # the picks whose gate mass the routed weights divide by (``routed_topk``); 0: all ``top_k`` of them
    norm_k: int = 0
    trained_top_k: int = 0             # the checkpoint's num_experts_per_tok (0: ``top_k``)
    topk_scale: str = "renorm"         # TENSORFOLD_MOE_TOPK_SCALE
    # ``call_overrides``: the MTP layer's and decode windows' k (0: ``top_k``), the gate mass (0: off)
    mtp_top_k: int = 0
    decode_top_k: int = 0
    topk_mass: float = 0.0

    @classmethod
    def read(cls, model_dir: str | Path) -> "Config":
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        t = dict(raw.get("text_config") or raw)
        rope = dict(t.get("rope_parameters") or {})
        head_dim = int(t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"])
        partial = float(rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 0.25)))
        teos = t.get("eos_token_id")
        eos = stop_ids(raw.get("eos_token_id", teos), Path(model_dir) / "generation_config.json")
        quant = raw.get("quantization") or raw.get("quantization_config") or {}
        method = str(quant.get("quant_method") or "mlx").lower()
        groups = quant.get("config_groups") or {}
        group = int(((groups.get("group_0") or {}).get("weights") or {}).get("group_size", 16))
        index_heads, index_dim = indexer_shape(t)
        top_k, norm_k = routed_topk(int(t["num_experts_per_tok"]), int(t["num_experts"]))
        mtp_top_k, decode_top_k, topk_mass = call_overrides(top_k)
        from tensorfold.env_flags import choice

        return cls(
            topk_scale=choice(TOPK_SCALE_ENV, TOPK_SCALES, "renorm"), mtp_top_k=mtp_top_k,
            decode_top_k=decode_top_k, topk_mass=topk_mass,
            hidden=int(t["hidden_size"]), layers=int(t["num_hidden_layers"]),
            layer_types=["linear" if k == "linear_attention" else "attention" for k in t["layer_types"]],
            vocab=int(t["vocab_size"]), eps=float(t["rms_norm_eps"]), heads=int(t["num_attention_heads"]),
            kv_heads=int(t["num_key_value_heads"]), head_dim=head_dim,
            rope_theta=float(rope.get("rope_theta", 10_000_000)), rotary_dim=int(head_dim * partial),
            nk=int(t["linear_num_key_heads"]), nv=int(t["linear_num_value_heads"]),
            dk=int(t["linear_key_head_dim"]), dv=int(t["linear_value_head_dim"]),
            conv_kernel=int(t["linear_conv_kernel_dim"]), experts=int(t["num_experts"]),
            top_k=top_k, norm_k=norm_k, trained_top_k=int(t["num_experts_per_tok"]),
            moe_width=int(t["moe_intermediate_size"]),
            shared_width=int(t["shared_expert_intermediate_size"]), streams=int(t.get("hc_count", 4)),
            low=int(t.get("hc_lowrank", 320)), index_heads=index_heads,
            index_dim=index_dim, index_budget=int(t.get("indexer_budget", 2048)),
            index_ratio=int(t.get("indexer_compress_ratio", 4)),
            ple_layers=sorted({int(i) - 1 for i in t.get("ple_layer_ids") or []}),
            ple_dim=int(t.get("ple_embed_dim") or t["hidden_size"]),
            ple_kernel=int(t.get("ple_conv_kernel_size", 4)), ngram_size=int(t.get("ngram_size", 3)),
            heads_per_ngram=int(t.get("heads_per_ngram", 8)),
            ngram_base=int(t.get("ngram_vocab_size_base", 20_000_000)),
            ngram_divisor=int(t.get("make_ngram_vocab_size_divisible_by", 128)),
            ngram_shards=int(t.get("split_ngram_parts", 128)), seed=int(t.get("seed", 1234)),
            ple_eos=int(teos[0] if isinstance(teos, list) else teos) if teos is not None else 0,
            eos=eos, group_size=int(quant.get("group_size", 32)), bits=int(quant.get("bits", 4)),
            quant=method, nvfp4_group=group,
            mrope_section=tuple(int(x) for x in rope.get("mrope_section", (11, 11, 10))),
        )

    @property
    def conv_dim(self) -> int:
        return 2 * self.nk * self.dk + self.nv * self.dv

    @property
    def top_blocks(self) -> int:
        return self.index_budget // self.index_ratio

    def ngram(self, ple_index: int = 0) -> NGram:
        return NGram(vocab=self.vocab, ngram_size=self.ngram_size, heads_per_ngram=self.heads_per_ngram,
                     vocab_base=self.ngram_base, divisor=self.ngram_divisor, shards=self.ngram_shards,
                     seed=self.seed, eos=self.ple_eos, embed_dim=self.ple_dim, ple_index=ple_index)


@dataclass
class HC:
    down: Q4                  # [low (+ streams), S*D]: input_mix_weight_down (then block_inject_weight)
    up: Q4                    # [S*D, low]
    scale: torch.Tensor       # [S*D] fp32 (hc_norm gamma)
    inject: bool
    prefill_down: Q4 | None = None      # the same matrices packed for the shared prefill matmul
    prefill_up: Q4 | None = None


@dataclass
class GDNW:
    proj: Q4                  # [qkv | z | b | a] x D
    conv: torch.Tensor        # [conv_dim, taps] bf16
    a_log: torch.Tensor       # [nv] fp32
    dt_bias: torch.Tensor     # [nv] fp32
    norm: torch.Tensor        # [dv] bf16 (the gated RMSNorm's weight, used as stored)
    out: Q4

    @property
    def kernel(self) -> str:
        return getattr(self.proj, "kernel", "qmm")


@dataclass
class AttnW:
    proj: Q4                  # [q|gate pairs | k | v | indexer q | indexer key] x D
    q_scale: torch.Tensor     # [head_dim] fp32
    k_scale: torch.Tensor
    iq_scale: torch.Tensor    # [index_dim] fp32
    ik_scale: torch.Tensor    # the pooled indexer keys' norm
    o: Q4

    @property
    def kernel(self) -> str:
        return getattr(self.proj, "kernel", "qmm")


@dataclass
class MoEW:
    router: torch.Tensor      # [E + 1, D] bf16: router rows, then the shared expert's gate row
    experts: grouped.Experts  # E + 1 experts (the shared expert last); a nvfp4 MoE4 on NVFP4 checkpoints


@dataclass
class PLEW:
    table: HostTable | SSDTable | BF16Table   # the 128 shards: host memory map, SSD at each lookup, or bf16 rows
    key: Q4                   # [S*D, ple_dim]
    value: Q4                 # [D, ple_dim]
    norm_key: torch.Tensor    # [S*D] fp32
    norm_query: torch.Tensor
    norm_conv: torch.Tensor
    conv: torch.Tensor        # [S*D, taps] bf16
    ngram: NGram


@dataclass
class LayerW:
    index: int
    linear: bool
    attn_hc: HC
    mlp_hc: HC
    gdn: GDNW | None
    attn: AttnW | None
    moe: MoEW
    ple: PLEW | None = None


@dataclass
class MTPW:
    norm_e: torch.Tensor      # [D] fp32
    norm_h: torch.Tensor      # [S*D] fp32
    fc_e: Q4
    fc_h: Q4
    layer: LayerW
    mixer: HC


@dataclass
class Weights:
    cfg: Config
    embed: Any                      # the MLX 4-bit trilogue (words, scales, biases), or a 1-tuple of bf16
                                    # (a checkpoint whose embedding is not quantized: an NVFP4 one, an EXL3 pack)
    layers: list[LayerW]
    mixer: HC
    head: Q4
    inv_freq: torch.Tensor
    mtp: MTPW | None = None
    around_one: bool = True
    meta: dict[str, Any] = field(default_factory=dict)
    comm: Any = None          # tensor parallel: a ``comm.NCCL`` (None on one GPU)
    draft_head: Q4 | None = None   # the MTP drafts' head over a token subset (None: the full head)
    draft_ids: torch.Tensor | None = None   # the subset's token ids (this rank's share), in draft-head row order
    x3: Any = None            # an EXL3 checkpoint's shared scratch (``exl3.Scratch``); None for the MLX checkpoint

    @property
    def device(self) -> torch.device:
        return self.inv_freq.device

    @property
    def fast_prefill(self) -> bool:
        """Whether a DeltaNet or attention linear has an FP8 prompt kernel (MXFP8, block FP8; --prefill-fp8)."""

        faces = [f for layer in self.layers for f in (layer.gdn and layer.gdn.proj, layer.gdn and layer.gdn.out,
                                                       layer.attn and layer.attn.proj, layer.attn and layer.attn.o)]
        return any(hasattr(f, "prefill8") or any(hasattr(p, "prefill8") for p in getattr(f, "parts", ()))
                   for f in faces if f is not None)

    def nbytes(self) -> int:
        """Device bytes the weights hold, each storage once (an EXL3 layer's expert views share one buffer)."""

        seen: dict[int, int] = {}

        def add(x: Any) -> None:
            if isinstance(x, torch.Tensor):
                if x.device.type != "cpu":
                    storage = x.untyped_storage()
                    seen[storage.data_ptr()] = storage.nbytes()
            elif hasattr(x, "__dataclass_fields__"):
                for f in x.__dataclass_fields__:
                    add(getattr(x, f))
            elif isinstance(x, (list, tuple)):
                for y in x:
                    add(y)

        for part in (self.embed, self.layers, self.mixer, self.head, self.mtp, self.draft_head, self.draft_ids):
            add(part)
        return sum(seen.values()) + (self.x3.nbytes() if self.x3 is not None else 0)


def draft_token_ids(draft_vocab: int | str | None) -> np.ndarray | None:
    """The MTP drafts' scored ids, sorted: "default" (draft_vocab.txt), a file of ids, N (ids below N) or None (all)."""

    if not draft_vocab:
        return None
    if isinstance(draft_vocab, int):
        return np.arange(draft_vocab, dtype=np.int64)
    source = Path(__file__).with_name("draft_vocab.txt") if draft_vocab == "default" else Path(draft_vocab)
    return np.unique(np.loadtxt(source, dtype=np.int64).reshape(-1))
