"""Qwen3.8 Flash Next forward pass and fused decode with exact MTP drafting on Metal or one or two CUDA GPUs."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

# the second: the name newer exports (Mia-AiLab's NVFP4) carry; the third: Qwen4-35B-A3B, Flash Next's architecture
# at smaller widths (2048 hidden, 40 layers, 32 DeltaNet value heads, 256 experts top-8), every width read from config
MODEL_TYPES = ("qwen4_exp", "qwen3_8_flash_next", "qwen4_moe")
TITLE = "Qwen3.8 Flash Next"
LANES = True
# with their MTP head: MLX affine (4-bit the default; oQ4e, oQ5e, 6- and 8-bit read too), EXL3 and NVFP4
MODELS = ("TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP", "turboderp/Qwen3.8-Flash-Next-exl3",
          "local-inference-lab/Qwen3.8-Flash-Next-NVFP4", "RadixArk/Qwen3.8-Flash-Next-NVFP4",
          "RadixArk/Qwen4-35B-A3B-NVFP4")
NVFP4_MODELS = MODELS[2:]
QUANT_METHODS = {"cuda": ("mlx", "exl3", "modelopt")}  # MLX affine 4-bit, EXL3 packs and NVFP4 (ModelOpt)
EXL3_VARIANT = "any"                           # every EXL3 codebook and width (tensorfold.families.EXL3_VARIANT_ANY)
KERNEL_PACKAGE = "tensorfold.kernels.qwen.flash_next.v1"
KERNEL_VERSION = "v1"
# The CLI sets defaults before MLX starts so expert bindings do not end each command buffer.
MLX_ENV = {"MLX_MAX_OPS_PER_BUFFER": "200", "MLX_MAX_MB_PER_BUFFER": "100000"}


def text_dir(model_dir: Path) -> Path:
    """The folder the server reads tokenizer.json, tokenizer_config.json and chat_template.jinja from (with config.json
    and generation_config.json beside them): the checkpoint's own, or, where only ``tokenizer-compat/`` has them
    (Qwen4-35B-A3B, whose main tokenizer is tiktoken with remote code), a folder of links to those files and the
    checkpoint's configs. The view sits under the user's cache, since the checkpoint mounts read-only.

    A checkpoint with a tokenizer.json but no chat template and no tokenizer-compat/ (Mia-AiLab's EXL3 v2 Qwen4
    packs) borrows a sibling checkpoint's tokenizer-compat/ whose tokenizer.json has the same bytes as its own: the
    same tokenizer, so the same template and special tokens."""

    import hashlib
    import os

    model_dir = Path(model_dir)
    compat = model_dir / "tokenizer-compat"
    if (model_dir / "tokenizer.json").is_file() and not _has_template(model_dir) and not compat.is_dir():
        compat = _sibling_compat(model_dir) or compat
    elif (model_dir / "tokenizer.json").is_file():
        return model_dir
    if not (compat / "tokenizer.json").is_file():
        return model_dir
    key = hashlib.sha256(str(model_dir.resolve()).encode()).hexdigest()[:16]
    view = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tensorfold" / "qwen4-text" / key
    view.mkdir(parents=True, exist_ok=True)
    links = {name: compat / name for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")}
    links.update({name: model_dir / name for name in ("config.json", "generation_config.json")})
    for name, source in links.items():
        target = view / name
        if target.is_symlink() or target.exists():
            target.unlink()
        if source.is_file():
            target.symlink_to(source.resolve())
    return view


def _has_template(model_dir: Path) -> bool:
    import json

    config = model_dir / "tokenizer_config.json"
    return ((model_dir / "chat_template.jinja").is_file()
            or (config.is_file() and "chat_template" in json.loads(config.read_text())))


def _sibling_compat(model_dir: Path) -> Path | None:
    """The first sibling folder's tokenizer-compat/ whose tokenizer.json matches ``model_dir``'s byte for byte."""

    own = (model_dir / "tokenizer.json").read_bytes()
    for sibling in sorted(model_dir.resolve().parent.iterdir()):
        compat = sibling / "tokenizer-compat"
        if (sibling != model_dir.resolve() and (compat / "tokenizer.json").is_file()
                and (compat / "chat_template.jinja").is_file() and (compat / "tokenizer.json").read_bytes() == own):
            return compat
    return None


def __getattr__(name: str) -> Any:
    if name == "CUDA_APP":             # imported on first use, so discovery never loads the CUDA server
        from .cuda.app import FlashNextApp

        return FlashNextApp
    raise AttributeError(name)


def has_mtp(model_dir: Path) -> bool:
    """Whether the checkpoint kept the MTP head's weights (``mtp.*``)."""

    index = Path(model_dir) / "model.safetensors.index.json"
    if not index.is_file():
        return False
    return _index_has_mtp(index, index.stat().st_mtime_ns)


@lru_cache(maxsize=1)
def _index_has_mtp(index: Path, mtime: int) -> bool:
    """``has_mtp`` for one index file as last written: a start-up asks twice, and an EXL3 index names 300,000 tensors."""

    import json

    return any(".mtp." in name or name.startswith("mtp.") for name in json.loads(index.read_text())["weight_map"])


def check_quantization(config: dict[str, Any], backend: str) -> None:
    """Refuse from config.json alone an MLX format the kernels do not read: affine 2-8 bits in groups of 32-128."""

    from tensorfold.quantization import checkpoint_specs

    specs = [spec for spec in checkpoint_specs(config).values() if spec is not None]
    if not specs:
        raise ValueError(f"{TITLE} reads MLX affine-quantized weights; this checkpoint has none. Use {MODELS[0]}.")
    formats = {(spec.bits, spec.group_size) for spec in specs}
    if backend == "cuda" and formats != {CUDA_QUANTIZATION}:
        bits, group = CUDA_QUANTIZATION
        raise ValueError(f"{TITLE}'s CUDA kernels read {bits}-bit weights in groups of {group}; this checkpoint has "
                         f"{', '.join(f'{b}-bit g{g}' for b, g in sorted(formats))}. Use {MODELS[0]}.")


def check(model_dir: Path) -> None:
    from tensorfold.families import EXL3_QUANT, OWN_MODEL_HELP, describe_quantization, quant_method, read_config

    config = read_config(model_dir)
    if quant_method(config) == EXL3_QUANT:
        # an EXL3 pack (the CUDA engine, any codebook and per-tensor width): only the MTP head to report
        if (Path(model_dir) / "model.safetensors.index.json").is_file() and not has_mtp(model_dir):
            print("[tensorfold] this EXL3 checkpoint has no MTP head: decoding without MTP drafts", flush=True)
        return
    if quant_method(config) == "modelopt":
        from tensorfold.vision.qwen_checkpoint import vision_key

        # NVFP4 experts and n-gram tables; other linears are bf16, MXFP8 or block FP8
        found = config.get("quantization") or config.get("quantization_config") or {}
        algo = str(found.get("quant_algo") or "NVFP4").upper()
        # FP8 is read in the MTP drafter's experts (dequantized and re-quantized at load: they only draft) and in the
        # n-gram tables (their own FP8 reader, host_table.FP8Table); FP8 elsewhere stays refused
        def fp8_read(name: str) -> bool:
            return {"mtp", "experts"} <= set(name.split(".")) or ".ple.ple_embedding.ngram_embedding." in name + "."

        layers = {str(v.get("quant_algo", "")).upper() for k, v in (found.get("quantized_layers") or {}).items()
                  if not (str(v.get("quant_algo", "")).upper() == "FP8" and fp8_read(k))}
        algos = layers if algo == "MIXED_PRECISION" else {algo}
        weights = [g.get("weights") or {} for g in (found.get("config_groups") or {}).values()]
        fp4 = {int(w.get("group_size", 16)) for w in weights if int(w.get("num_bits", 4)) == 4}
        if not algos <= {"NVFP4", "W4A16_NVFP4", "MXFP8", "FP8_PB_WO"} or fp4 - {16}:
            raise ValueError(f"TensorFold's Flash Next kernels read NVFP4 (ModelOpt FP4) weights in blocks of 16, the "
                             f"other linears bf16, MXFP8 or 128x128-block FP8 ({', '.join(NVFP4_MODELS)}); "
                             "this checkpoint has "
                             + describe_quantization(config) + f". {OWN_MODEL_HELP}")
        # N-gram tables have their own NVFP4 reader; other non-expert layers would cast packed bytes to bf16.
        outside = sorted(name for name, layer in (found.get("quantized_layers") or {}).items()
                         if "NVFP4" in str(layer.get("quant_algo", "")).upper() and "experts" not in name.split(".")
                         and ".ple.ple_embedding.ngram_embedding." not in name + "."
                         and vision_key(name) is None)
        if outside:
            raise ValueError("TensorFold's Flash Next kernels read NVFP4 in routed experts and n-gram tables only; "
                             f"this checkpoint has it on {len(outside)} other layer(s), e.g. {outside[0]}. "
                             f"{OWN_MODEL_HELP}")
        if (Path(model_dir) / "model.safetensors.index.json").is_file() and not has_mtp(model_dir):
            print("[tensorfold] this NVFP4 checkpoint has no MTP head: decoding without MTP drafts", flush=True)
        return
    check_quantization(config, "mlx")
    # Config-only preflight cannot establish whether the MTP head is missing; wait for weights or their index.
    if ((Path(model_dir) / "model.safetensors.index.json").is_file()
            or any(Path(model_dir).glob("model*.safetensors"))) and not has_mtp(model_dir):
        print(f"[tensorfold] this checkpoint has no MTP head: decoding without MTP drafts ({MODELS[0]} has one)",
              flush=True)


# a table's tensors in the checkpoint: weights, scales and biases of each shard, the only bytes read on the host
_TABLE = r"language_model\.model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.(weight|scales|biases)"


def ple_bytes(model_dir: Path) -> int:
    """Bytes of the checkpoint's n-gram (PLE) tables, which stay on the host (mapped, or on SSD with --ple-on-ssd)."""

    import re

    from tensorfold.families.qwen4_exp.host_table import read_header

    return sum(entry["data_offsets"][1] - entry["data_offsets"][0]
               for path in Path(model_dir).glob("model*.safetensors")
               for name, entry in read_header(path).items() if re.fullmatch(_TABLE, name))


def expert_bytes(model_dir: Path) -> int:
    """Bytes of the decoder layers' routed expert stacks, which --ssd-experts leaves on disk."""

    from tensorfold.streaming.checkpoint import tensor_bytes

    return tensor_bytes(Path(model_dir), lambda name: name.startswith("language_model.model.layers.")
                        and ".mlp.switch_mlp." in name)


def weight_bytes(model_dir: Path, ple_on_ssd: bool = False) -> int:
    """The bytes MLX loads: the checkpoint, less its n-gram tables where the loader keeps them on the host."""

    from tensorfold.families.qwen4_exp.host_table import ngrams_on_host

    size = sum(p.stat().st_size for p in Path(model_dir).glob("*.safetensors"))
    return size - ple_bytes(model_dir) if ngrams_on_host(model_dir, ple_on_ssd) else size


def load(model_dir: Path, *, mtp_drafts: int | None = None, ple_on_ssd: bool = False,
         ssd_experts: float | None = None, **_: Any) -> tuple[Any, Any]:
    from tensorfold.families.qwen4_exp.runtime import load as load_runtime

    drafts = mtp_drafts if has_mtp(Path(model_dir)) else 0
    return load_runtime(Path(model_dir), drafts=drafts, ple_on_ssd=ple_on_ssd, ssd_experts=ssd_experts)


def engine_settings(model: Any) -> dict[str, Any]:
    """The widest exact window, prompt chunks the memory allows (8,192 where tensor units run MLX's gathers)."""

    from tensorfold.families.qwen3_5 import tensor_units

    width = int(getattr(model, "exact_width", 1) or 1)
    steps = (8192, 4096, 2048) if tensor_units() else (4096, 2048)
    return {"max_rows": width, "max_draft": max(0, width - 1), "prefill_steps": steps}


def kernel_version(model: Any) -> str:
    """Include the loaded model's prompt-attention selection modes in its kernel fingerprint."""

    from tensorfold.families import families, kernel_source_version

    modes = [str(int(bool(getattr(layer.self_attn, "kernel_select", False))))
             for layer in getattr(model, "layers", ()) if hasattr(layer, "self_attn")]
    source = kernel_source_version(families()["qwen4_exp"])
    prefill = getattr(model, "prefill_key", None)                     # the prefill path, matmul route and GPU
    return f"{source}|prompt_attention={','.join(modes)}" + (f"|{prefill}" if prefill else "")


# the CUDA engine reads MLX affine weights of this (bits, group size), or NVFP4 (ModelOpt) routed experts
CUDA_QUANTIZATION = (4, 32)
# the KV cache dtypes the CUDA engine can allocate (``--kv-dtype``)
CUDA_KV_DTYPES = ("bf16", "int8", "int4")
CUDA_DECODE_SHARE = True           # --parallel rounds size their prompt pass by --decode-share (0: whole passes)
CUDA_PREFILL_FP8 = True            # --prefill-fp8: an NVFP4 checkpoint's MXFP8 linears have an FP8 prompt kernel

def cuda_engine(model_dir: str | Path, *, drafter: str = "", tp: int = 1, rank: int = 0, master: str = "",
                master_port: int = 29551, no_drafts: bool = False, mtp_drafts: int | None = None,
                mtp_confidence: float | None = None, context: int | None = None, ple_on_ssd: bool = False,
                kv_dtype: str = "bf16", decode_share: float | None = None, **options: Any):
    """Verify MTP on one or two CUDA GPUs; start rank 1 first for ``tp=2``, with bf16, int8 or int4 KV storage.
    ``drafter``: a DFlash2 checkpoint trained on this target (``cuda/dflash2.py``), one GPU, beside the MTP head."""

    from tensorfold.cuda import build
    from tensorfold.cuda.exl3.format import is_exl3

    build.refuse_small_gpu()               # a card under sm_120 refuses this family by name, before anything is read

    if is_exl3(Path(model_dir)):
        print("[tensorfold] EXL3 packs are experimental: replies are exact; see "
              "docs/recipes/qwen3.8-flash-next.md#exl3-checkpoints-experimental for how they compare", flush=True)
    from .cuda import CONFIDENCE, DEPTH
    from .cuda.engine import FlashNextEngine

    if kv_dtype not in CUDA_KV_DTYPES:       # refuse an unknown cache before any weight is read (no torch import)
        raise ValueError(f"kv-dtype {kv_dtype!r}: this engine serves {' or '.join(CUDA_KV_DTYPES)}")
    depth = 0 if no_drafts else DEPTH if mtp_drafts is None else int(mtp_drafts)
    from .cuda import draft_depths

    streams = max(1, int(options.get("parallel") or 1))
    depths = draft_depths.read() if depth else ()      # TENSORFOLD_DRAFT_DEPTHS: depth by live streams
    if depths:
        # one stream takes the table's first depth; --parallel sizes its windows for the deepest and cuts by round
        deepest = draft_depths.most(depths) if streams > 1 else draft_depths.depth_for(depths, 1)
        if mtp_drafts is not None and int(mtp_drafts) < deepest:
            raise ValueError(f"{draft_depths.ENV} drafts up to {deepest} a round, past --mtp-drafts {mtp_drafts}: "
                             "raise --mtp-drafts or drop it")
        depth = deepest
    if depth and not has_mtp(Path(model_dir)):
        raise ValueError(f"this checkpoint has no MTP head, which {TITLE}'s CUDA engine drafts with ({MODELS[0]} "
                         "has one): without it every round would decode one token. Serve a checkpoint with the "
                         "head, or pass --no-drafts for the serial reference")
    confidence = CONFIDENCE if mtp_confidence is None else float(mtp_confidence)
    return FlashNextEngine(Path(model_dir), depth=depth, confidence=confidence, max_len=context,
                           context_explicit=options.get("context_explicit"), tp=int(tp), rank=int(rank),
                           master=master, port=int(master_port), streams=streams, depths=depths,
                           ple_on_ssd=ple_on_ssd, kv_dtype=kv_dtype,
                           share=0.0 if decode_share is None else float(decode_share),
                           vision=bool(options.get("vision", False)),
                           vision_urls=bool(options.get("vision_urls", False)), drafter=drafter or None)
