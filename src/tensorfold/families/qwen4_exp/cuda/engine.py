"""The Flash Next CUDA engine: MTP chains verified exactly on one GPU or two ranks in lockstep."""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable

from tensorfold.cuda import prompt_precision
from . import CONFIDENCE, DEPTH

MAX_DEPTH = 15           # a verify window of at most 16 rows
KEEP_SERIAL = 4          # prompt states the serial engine keeps (they share its attention rows)
KEEP = 8                 # the fewest prompt states (one token before each end) a concurrent decoder keeps
KEEP_PER_STREAM = 4      # a turn keeps its message start, prompt end and reply end, and the chain's shortest stays


def kept_states(streams: int) -> int:
    """TENSORFOLD_KEPT_STATES (unset or empty: 4 a stream, at least ``KEEP``): the prompt states a concurrent decoder
    keeps to resume from, 115 MB each on Flash Next. With 8 a turn of one agent session pushed out another's prompt
    end: eight 6-turn sessions on 8 streams reused 50% of their prompts and put out 46 tok/s; at 24, 81% and 75 tok/s,
    and 64 did no better (tf-runs/agents-1026, EXL3, 2026-10-26). 4 a stream keeps every session's latest prompt end
    in test_flash_next_kept_chain, where 3 loses one in eight. A value that is not a whole number above 0 stops the
    start."""

    import os

    value = os.environ.get("TENSORFOLD_KEPT_STATES", "").strip()
    if not value:
        return max(KEEP, KEEP_PER_STREAM * streams)
    if not value.isdecimal() or int(value) < 1:
        raise ValueError(f"TENSORFOLD_KEPT_STATES: a whole number above 0, not {value!r}")
    return int(value)
# Reserve bounded tower workspace separately from its weights; override for measured deployments.
VISION_WORKSPACE = 4 * 2**30


def vision_workspace() -> int:
    import os

    value = os.environ.get("TENSORFOLD_VISION_WORKSPACE_MIB")
    if value is None or value == "":
        return VISION_WORKSPACE
    if not value.isdecimal() or int(value) > 16384:
        raise ValueError(f"TENSORFOLD_VISION_WORKSPACE_MIB: 0 to 16,384 MiB, not {value!r}")
    return int(value) * 2**20


def lone_graphs() -> bool:
    """TENSORFOLD_LONE_GRAPHS=1 gives a request decoding alone under --parallel its graph slot (multi_solo.py).

    Off by default on one GPU: the slot is re-pointed whenever it holds the last request's kept prompt end, and each
    re-point records its graphs again, about 0.155 s a window size (EXL3 3.05bpw, --parallel 4, 2026-10-11: one stream
    69 tok/s with the slot, 90 without; a 24k prompt's first 128 tokens 33 against 64)."""

    import os

    return os.environ.get("TENSORFOLD_LONE_GRAPHS", "0").strip().lower() in ("1", "on", "true", "yes")


def build_kernels(*, exl3: bool = False, nvfp4: bool = False, solo: bool = True, indexer: tuple[int, int]) -> None:
    """Load each applicable extension after admission and before resident weights consume the pool. ``indexer``: the
    checkpoint's (index heads, index head dim); qsa_scores.cu builds only for a shape it covers (``qsa.fits``)."""

    from tensorfold.cuda import experts
    from tensorfold.cuda.kernels import gdn as shared_gdn
    from tensorfold.cuda.kernels import qmm

    from . import gdn, gdn_io, qsa

    loaders = [experts._ext, shared_gdn._ext, qmm._ext, gdn_io._ext]
    if qsa.fits(*indexer):
        loaders.append(qsa._ext)
    if solo:                                     # serial windows, including a concurrent decoder's lone graph slot
        loaders.append(gdn._ext)
    if nvfp4:
        from tensorfold.cuda.nvfp4 import checkpoint, linear

        loaders += [linear._ext, linear._prompt_ext, checkpoint._ext]
    if exl3:
        from tensorfold.cuda.exl3 import experts as x3experts
        from tensorfold.cuda.exl3 import linear as x3linear

        loaders += [x3experts._ext, x3linear._ext]
    for load in loaders:
        load()


class FlashNextEngine:
    """``eos``, ``generate`` (rank 0 or one GPU) and ``follow`` (rank 1), as ``tensorfold.cuda.server`` expects."""

    def __init__(self, model_dir: Path, *, depth: int = DEPTH, confidence: float = CONFIDENCE,
                 draft_vocab: str | int | None = "default", max_len: int | None = None,
                 context_explicit: bool | None = None, tp: int = 1, rank: int = 0, master: str = "", port: int = 29551,
                 prefetch: bool = True, graphs: bool = True, streams: int = 1, ple_on_ssd: bool = False,
                 kv_dtype: str = "bf16", share: float = 0.0, vision: bool = False, vision_urls: bool = False,
                 copy_drafts: bool | None = None, drafter: str | Path | None = None,
                 depths: tuple[tuple[int, int], ...] = ()) -> None:
        import torch

        from .copy_drafts import enabled as copy_enabled, most_rows
        from . import exl3_mm
        from tensorfold.cuda.exl3 import switches as exl3_switches

        from .exl3_pack import admission, extra_files, is_exl3

        from tensorfold.families import quant_method, read_config

        # the kernel flags, read once here: an unknown value stops the start before any read
        # TF_EXL3_PDL, the EXL3 kernels' one switch (exl3.switches.ENVS)
        exl3_switches.use(exl3_switches.read())
        # TENSORFOLD_PROMPT_EXPERTS_W4A4 and its row and layer settings: NVFP4 x NVFP4 routed experts on long prompts
        from tensorfold.cuda.nvfp4 import experts_ck

        w4a4 = experts_ck.read()
        experts_ck.use(w4a4)
        # TENSORFOLD_PREFILL_ROWS (before admission: the rows size the scratch)
        switches = exl3_mm.read()
        from .prompt_plan import piece_schedule

        # TENSORFOLD_PIECE_SCHEDULE: idle piece widths by the rows left; its widest sizes the buffers on either storage
        schedule = piece_schedule()
        if schedule:
            from dataclasses import replace

            from tensorfold.cuda.geometry import indexed_prefill_rows

            set_rows = indexed_prefill_rows()
            if set_rows is not None and set_rows != schedule[0][0]:
                raise ValueError(f"TENSORFOLD_PREFILL_ROWS {set_rows} and TENSORFOLD_PIECE_SCHEDULE's widest piece "
                                 f"{schedule[0][0]} disagree: set one, or make them equal")
            switches = replace(switches, prompt_rows=schedule[0][0])
        exl3_mm.use(switches)
        exl3 = is_exl3(model_dir)
        if (exl3 or quant_method(read_config(model_dir)) == "modelopt") and tp != 1:
            raise ValueError(f"{'EXL3 packs' if exl3 else 'NVFP4 checkpoints'} of Flash Next run on one GPU: drop --tp "
                             "2, or serve the MLX checkpoint (TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP) on two")
        if exl3 and ple_on_ssd:
            raise ValueError("--ple-on-ssd reads the MLX checkpoint's n-gram tables; an EXL3 pack maps its own table "
                             "from its file, so drop --ple-on-ssd")
        from .decode import Engine
        from .prompt_plan import (choose as prompt_plan, fill_gather_s, long_piece_tokens, prompt_tail, schedule_text,
                                  storage, use as use_long_pieces, use_schedule, use_tail)
        from .kvcache import BITS_OF, check as check_kv
        from .weights import draft_token_ids, load
        from tensorfold.cuda.capacity import admit, config, gather_ints
        from tensorfold.cuda.geometry import (PREFILL_ROWS, gdn_geometry, indexed_prefill_rows,
                                              indexed_stream_geometry, indexed_weights)

        # TENSORFOLD_PREFILL_ROWS: prompt pieces of that many rows, admitted with the window (not the idle plan); an
        # EXL3 pack's pieces and scratch take exl3_mm.Switches.prompt_rows (installed above), set or not
        chunk = exl3_mm.current().prompt_rows if exl3 else (schedule[0][0] if schedule else indexed_prefill_rows())
        # TENSORFOLD_LONG_PIECE_TOKENS: an NVFP4 checkpoint's 4,096-row idle pieces, while that many rows remain
        long_from = long_piece_tokens()
        # TENSORFOLD_PROMPT_TAIL=1: a prompt's last two idle pieces split evenly instead of ending in a short one
        even_tail = prompt_tail()
        # TENSORFOLD_FILL_GATHER_MS: an idle --parallel server holds a request that long for others arriving with it
        gather_s = fill_gather_s()

        if tp not in (1, 2) or rank not in range(tp):
            raise ValueError(f"rank {rank} of {tp}: Flash Next runs on one GPU or two")
        from tensorfold.cuda import disk_states

        if tp == 2 and disk_states.configured("QWEN"):
            raise ValueError("TENSORFOLD_QWEN_STATES: Flash Next keeps prompt states on disk on one GPU only; unset it "
                             "to serve on two ranks (their kept states then stay in memory)")
        if not 0 <= int(depth) <= MAX_DEPTH:
            raise ValueError(f"MTP drafts a round: 0 to {MAX_DEPTH}, not {depth}")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError(f"MTP draft confidence: a probability from 0 to 1, not {confidence}")
        torch.cuda.set_device(0)
        self.tp, self.rank, self.depth, self.confidence = tp, rank, int(depth), float(confidence)
        # copy drafts (copy_drafts.py): on unless TENSORFOLD_COPY_DRAFTS=0, and never without MTP drafts
        self.copy_drafts = bool(self.depth > 0 and copy_enabled(True if copy_drafts is None else bool(copy_drafts)))
        # TENSORFOLD_COPY_ROWS: a copy's window widens up to this many rows while copies land whole
        self.copy_rows = most_rows(self.depth) if self.copy_drafts else self.depth + 1
        self.streams, self.master, self.graphs_enabled = int(streams), master, bool(graphs)
        self.kv_dtype = check_kv(kv_dtype)
        self.comm = None
        self.vision = None                   # the image tower (``QwenCudaVision``) with --vision
        ids = draft_token_ids(draft_vocab) if self.depth > 0 else None
        if tp == 2:
            from tensorfold.cuda.comm import open_comm

            if not master:
                raise ValueError("two ranks need rank 0's address (master)")
            self.comm = open_comm(rank, 2, master, port)
            self.comm.barrier()
        gather = (lambda values: gather_ints(torch, self.comm.all_gather, values)) if tp == 2 else None
        each, mtp, bits = self.copy_rows, self.depth > 0, BITS_OF[self.kv_dtype]
        keep = kept_states(streams)
        # one admission for one stream or many (every slot, the shared rows and kept snapshots), before any load
        rows0 = chunk or PREFILL_ROWS
        lone = bool(graphs and mtp and (tp == 2 or lone_graphs()))     # two ranks plan their lone rounds: left as is
        geometry = ((lambda text: indexed_stream_geometry(text, streams + int(lone), each, keep, mtp=mtp,
                                                          kv_bits=bits, world=tp, prefill_rows=rows0))
                    if streams > 1 else
                    (lambda text: gdn_geometry(text, tp, each, indexed=True, mtp=mtp, kv_bits=bits,
                                               kept=KEEP_SERIAL + 1, prefill_rows=rows0)))
        if exl3:
            geometry = admission(geometry)
        elif w4a4.on:                                  # the W4A4 pass's temporaries at the widest piece
            from tensorfold.cuda.geometry import with_fixed

            geometry = (lambda plain: lambda text: with_fixed(plain(text), experts_ck.scratch_bytes(
                rows0, int(text["num_experts_per_tok"]) + 1, int(text["moe_intermediate_size"]),
                int(text["hidden_size"]))))(geometry)
        from .weight_types import served_text, weight_k

        # TENSORFOLD_MOE_TOPK: the routed scratch the admission sizes holds the served experts a token
        geometry = (lambda inner: lambda text: inner(served_text(text)))(geometry)
        from tensorfold.vision.qwen_cuda import capacity_geometry, weight_transform as vision_weights

        workspace = vision_workspace() if vision else 0
        self.capacity_plan = admit(model_dir, max_len, context_explicit, torch,
                                   capacity_geometry(geometry, model_dir, vision, rank, workspace),
                                   vision_weights(experts_ck.admission(indexed_weights(
                                       tp, mtp, mapped_tables=not ple_on_ssd)), vision, rank),
                                   rank=rank, world=tp,
                                   gather=gather, extra_files=extra_files(model_dir) if exl3 else ())
        text = served_text(config(model_dir))
        self.prefill_rows, prompt_workspace = (chunk, 0) if exl3 or chunk else prompt_plan(
            self.capacity_plan, text, torch.cuda.get_device_capability(), world=tp, vision=vision,
            fp8=prompt_precision.fp8(), mtp=mtp, long_from=long_from)
        # the MLX checkpoint's wide pieces and a set TENSORFOLD_PREFILL_ROWS keep one width
        self.long_from = long_from if prompt_workspace and storage(text.get("_quantization") or {}) == "nvfp4" else 0
        use_long_pieces(self.long_from)
        self.schedule, self.gather_s = schedule, gather_s
        use_schedule(schedule)
        self.even_tail = even_tail
        use_tail(even_tail)
        if prompt_workspace:
            peak = self.capacity_plan["total_bytes_estimate"] / 2**30
            print(f"[tensorfold] {self.prefill_rows}-row idle prompt workspace {prompt_workspace / 2**30:.2f} GiB; "
                  f"planned peak {peak:.2f} GiB at the admitted window", flush=True)
        self.max_len = self.capacity_plan["cache_slots"]
        if tp == 2:
            self._same_settings(torch, ids, vision)
        from .weight_types import indexer_shape

        raw = read_config(model_dir)
        build_kernels(exl3=exl3, nvfp4=not exl3 and quant_method(raw) == "modelopt", solo=streams == 1 or lone,
                      indexer=indexer_shape(raw.get("text_config") or raw))
        from concurrent.futures import wait

        from tensorfold.cuda.direct_read import wait_all

        reads: list = []                              # the n-gram tables' pages, read while the weights load
        try:
            w = load(model_dir, mtp=self.depth > 0, tp=(rank, 2) if tp == 2 else None,
                     draft_vocab=draft_vocab if self.depth > 0 else None, ple_on_ssd=ple_on_ssd,
                     table_reads=reads if prefetch and not ple_on_ssd else None)
        except BaseException:
            wait(reads)                               # a failed load leaves no table read behind it
            raise
        tables_read = bool(reads)
        try:                                          # until wait_all below, a failure still waits the reads out
            w.comm = self.comm
            if self.comm is not None:
                self.comm.ready("loading")               # a peer stuck loading is named, not waited on in NCCL
            if self.depth > 0 and w.mtp is None:
                raise ValueError("this checkpoint has no MTP head, which Flash Next's CUDA engine drafts with: use one "
                                 "that has it, or --no-drafts for the serial reference (one token a round)")
            self.w = w
            c = w.cfg
            if (c.top_k, weight_k(c)) != (c.trained_top_k, c.trained_top_k):
                print(f"[tensorfold] routed experts: {c.top_k} a token (checkpoint {c.trained_top_k}), weights over "
                      f"the top {weight_k(c)}'s gate mass", flush=True)
            copy = sum(layer.moe.experts.ck.nbytes() for layer in w.layers
                       if getattr(layer.moe.experts, "ck", None) is not None)
            if copy:
                print(f"[tensorfold] W4A4 prompt experts from {w4a4.min_rows} rows: a {copy / 2**30:.2f} GiB copy in "
                      f"{sum(getattr(layer.moe.experts, 'ck', None) is not None for layer in w.layers)} layers"
                      f"{f', layers {sorted(w4a4.keep)} kept W4A16' if w4a4.keep else ''}", flush=True)
            if c.mtp_top_k or c.decode_top_k or c.topk_mass:
                mtp_kernel = getattr(getattr(getattr(w.mtp, "layer", None), "moe", None), "experts", None)
                if w.x3 is not None and (c.decode_top_k or c.mtp_top_k
                                         and getattr(mtp_kernel, "kernel", "qmm") != "nvfp4"):
                    raise ValueError("TENSORFOLD_MTP_MOE_TOPK and TENSORFOLD_MOE_TOPK_DECODE need NVFP4 or 4-bit "
                                     "experts: an EXL3 pack's routed scratch holds the served k's slots only")
                print(f"[tensorfold] routed experts by call: prompts {c.top_k}, decode {c.decode_top_k or c.top_k}, "
                      f"MTP layer {c.mtp_top_k or c.decode_top_k or c.top_k}"
                      + (f", fewest picks reaching softmax mass {c.topk_mass:g}" if c.topk_mass else ""), flush=True)
            from tensorfold.cuda.markers import resume_points

            from .. import text_dir

            # a prompt's message starts to keep states at, or None (Qwen4: its tokenizer-compat files)
            self.points = resume_points(text_dir(model_dir))
            from tensorfold.cuda.markers import grid_env, with_grid

            grid = grid_env()                               # TENSORFOLD_GRID_ANCHORS: states at every grid line too
            if grid and self.depth > 0:
                self.points = with_grid(self.points, grid)
            from tensorfold.env_flags import flag

            # TENSORFOLD_END_ANCHOR=1: a reply's end state is kept, so a next turn sending it back resumes after it
            self.end_anchor = flag("TENSORFOLD_END_ANCHOR")
            if vision and rank == 0:
                from tensorfold.vision.qwen_cuda import QwenCudaVision

                self.vision = QwenCudaVision(model_dir, torch.device("cuda", 0),
                                             allow_urls=vision_urls)
                torch.cuda.empty_cache()
                ranks = "; rank 1 receives each request's image features from this rank" if tp == 2 else ""
                print(f"[tensorfold] vision: image{' and video' if self.vision.videos else ''} input, a "
                      f"{self.vision.weight_bytes / 2**30:.2f} GiB tower with {vision_workspace() / 2**30:.2f} GiB of "
                      f"workspace reserved{'; https URLs allowed' if vision_urls else ''}"
                      f"{ranks}",
                      flush=True)
            elif vision:                               # rank 1: no tower; rank 0's features arrive with each admission
                print("[tensorfold] vision: image input on two ranks; this rank attaches the features rank 0 encodes",
                      flush=True)
            # ``streams`` > 1: up to that many requests decoded together, every stream's chain in one forward
            self.concurrent = streams > 1
            self.refuses_structured_output = (
                "structured output is not served by Flash Next on two ranks with --parallel yet: "
                "send text without response_format or guided output, or start without --parallel"
                if self.concurrent and tp == 2 else None)
            self.multi = self.scheduler = None
            from .staircut import Speculation

            # TENSORFOLD_STAIRCUT / TENSORFOLD_PLAIN_GATE: each round's chain depth by tokens a ms (off: the 0.7 cut)
            self.spec = Speculation.from_env(confidence=self.confidence, depth=self.depth, world=tp)
            # TENSORFOLD_DRAFT_DEPTHS (draft_depths.py, read by cuda_engine): each round's MTP depth by its streams
            self.depths = tuple(depths) if self.concurrent and self.depth > 0 else ()
            if self.depths and self.spec is not None:
                raise ValueError("TENSORFOLD_DRAFT_DEPTHS: TENSORFOLD_STAIRCUT and TENSORFOLD_PLAIN_GATE set each "
                                 "chain's depth themselves; unset one or the other")
            from .prompt_plan import decode_gap_s

            # TENSORFOLD_DECODE_GAP_MS: prompt passes beside live streams sized to a gap budget, not LIVE_ROWS
            self.gap_s = decode_gap_s() if self.concurrent else 0.0
            self.drafter = None
            if drafter:                                       # --drafter: DFlash2 blocks (dflash2.py)
                if self.depth < 1:
                    raise ValueError("--drafter: DFlash2 drafts beside the MTP head, which absorbs every row and drafts "
                                     "shared rounds; drop --no-drafts and --mtp-drafts 0")
                if self.spec is not None:
                    raise ValueError("--drafter: TENSORFOLD_STAIRCUT and TENSORFOLD_PLAIN_GATE price MTP chains; "
                                     "unset them to draft with DFlash2")
                from .dflash2 import Drafter

                self.drafter = Drafter(drafter, w, capacity=self.max_len)
                self.drafter.warm(graphs)                     # before the scheduler's thread starts: captures
            from tensorfold.server.metrics import drafters_enabled

            self.count_drafters = drafters_enabled()          # TENSORFOLD_DRAFTER_METRICS: copy and MTP apart
            self.drafts_ok = True                             # TENSORFOLD_SELF_CHECK's verdict: False serves serially
            if self.concurrent:
                from tensorfold.cuda.scheduler import Scheduler

                from .multi import MultiDecoder

                self.e = None
                self.multi = MultiDecoder(w, slots=streams, capacity=self.max_len, depth=self.depth,
                                          confidence=self.confidence, keep=keep, points=self.points,
                                          copy=getattr(self, "copy_drafts", False),
                                          kv_dtype=self.kv_dtype, share=share, vision=self.vision,
                                          prefill_rows=self.prefill_rows, workspace_bytes=prompt_workspace, graphs=lone,
                                          spec=self.spec, count_drafters=self.count_drafters,
                                          end_anchor=self.end_anchor, copy_rows=self.copy_rows,
                                          drafter=self.drafter, depths=self.depths, gap_s=self.gap_s)
                self.scheduler = Scheduler(self.multi, max_streams=streams, gather_s=gather_s)
            else:
                self.e = Engine(w, capacity=self.max_len, max_rows=max(8, self.copy_rows), graphs=graphs,
                                graph_rows=max(8, self.depth + 1, self.drafter.depth + 1 if self.drafter else 0),
                                kv_dtype=self.kv_dtype, prefill_rows=self.prefill_rows,
                                taps=self.drafter.tapped if self.drafter is not None else (),
                                tap_mean=self.drafter is not None and self.drafter.mean_taps)
        except BaseException:
            wait(reads)
            raise
        # waited for here, the tables' reads finish while the image tower loads
        waited = time.perf_counter()
        wait_all(reads)                               # raises a table read's error
        waited = time.perf_counter() - waited
        started = time.perf_counter()
        locked = False
        pinned, locks = 0, {}
        if prefetch and not ple_on_ssd:               # the n-gram tables' pages, read now rather than by requests
            from tensorfold.cuda.ngram_pages import lock_bytes

            tables = {id(layer.ple.table): layer.ple.table for layer in w.layers if layer.ple is not None}
            size = sum(lock_bytes(t) for t in tables.values())
            # pinned pages are no longer reclaimable: lock only what the startup budget leaves room for
            room = self.capacity_plan["budget_bytes"] - self.capacity_plan["total_bytes_estimate"]
            for table in tables.values():
                if not tables_read:
                    table.prefetch()                  # sixteen readers first: mlock alone faults the pages in one by one
                got = room >= size and table.lock()
                locks[id(table)] = got
                pinned += getattr(table, "pinned_bytes", lock_bytes(table) if got else 0)
            locked = all(locks.values())
        read_s = time.perf_counter() - started
        captured = (self.e.graphs.warm(max(self.depth, self.drafter.depth if self.drafter else 0) + 1)
                    if self.e is not None and self.e.graphs is not None else 0)
        started = time.perf_counter()
        if self.concurrent:
            self.multi.warm()
        else:
            from .decode import warm

            warm(self.e)
            if self.spec is not None:
                self._price_windows()
        if self.vision is not None:
            self.vision.warm()
            torch.cuda.empty_cache()
        warm_s = time.perf_counter() - started
        self._self_check()
        from .disk import open_states

        # TENSORFOLD_QWEN_STATES: kept states also go to disk, written while no request runs
        self.disk = open_states(model_dir, self.multi.free[0] if self.concurrent else self.e.st,
                                engine="concurrent" if self.concurrent else "serial",
                                prefill_rows=self.prefill_rows) if self.depth > 0 else None
        if self.concurrent:
            self.multi.disk = self.disk
            if self.disk is not None:
                self.scheduler.idle = self.multi.persist
        self.idle = self._idle_work()
        reread_s = 0.0
        if prefetch and not ple_on_ssd and not locked:
            started = time.perf_counter()
            for table in tables.values():
                if locks[id(table)]:
                    continue
                table.prefetch()
                if hasattr(table, "lock_runs"):
                    pinned += table.lock_runs(max(0, room - pinned))
            reread_s = time.perf_counter() - started
        if self.concurrent and tp == 2 and rank == 0:
            from .multi import Link

            self.multi.link = Link(self.comm.store, rank=0, host=master)
        self.eos = tuple(w.cfg.eos)
        self.model_dir = Path(model_dir)
        self.served = 0
        self.cache: list[tuple[list[int], dict]] = []    # (committed ids, what resuming from them needs)
        self.serial = None                                # the serial requests' engine, made on first use
        rule = (f"1 to {self.depth} MTP drafts a round, a chain stops before a later draft under "
                f"{self.confidence:.0%}" if self.depth else "no drafts: the serial reference, one token a round")
        if self.spec is not None:
            prior = self.spec.prices.prior.get(0, {})
            rule = (f"1 to {self.depth} MTP drafts a round, "
                    + ("StairCut's cut by tokens a ms" if self.spec.cut is not None else
                       f"a chain stops before a later draft under {self.confidence:.0%}")
                    + (", plain rounds where drafting loses" if self.spec.gate is not None else "")
                    + (f" (verify ms by rows at warm-up: {prior})" if prior else ""))
        if getattr(self, "depths", ()):
            from .draft_depths import text as depths_text

            rule += f" (by streams decoding: {depths_text(self.depths)})"
        if getattr(self, "drafter", None) is not None:
            d = self.drafter
            rule += (f"; DFlash2 block drafts in their place for a stream drafting alone ({d.depth} at most, a chain "
                     f"stops before a draft once its selector product is under {d.confidence:.0%}; taps after layers "
                     f"{', '.join(str(i - 1) for i in d.tapped)}{' (stream mean)' if d.mean_taps else ''}; "
                     f"{d.nbytes() / 2**30:.2f} GiB)")
        if self.copy_drafts:
            rule += (f", or up to {self.copy_rows - 1} copy drafts where the reply repeats earlier text"
                     + (f" (from {self.depth}, doubling while copies land whole)"
                        if self.copy_rows > self.depth + 1 else ""))
        where = (f"up to {streams} streams, each growing to {self.context_window} prompt/reply tokens while memory "
                 f"lasts ({self.multi.memory_gate.room / 2**30:.1f} GiB free for their caches, "
                 f"{self.multi.window_bytes / 2**30:.2f} GiB for one at the full window), eager" if self.concurrent else
                 f"{self.context_window}-token prompt/reply window; {self.max_len}-token cache")
        if getattr(self, "gap_s", 0.0):
            where += f", prompt passes beside them sized to a {self.gap_s * 1e3:.0f} ms gap between tokens"
        if ple_on_ssd:
            how = "read from SSD at each lookup"
        elif tables_read:                             # read during the load: the wait after it, then any lock
            how = f"read alongside the weights ({waited:.1f}s after them)" + (
                f", locked in memory in {read_s:.1f}s" if locked else "")
        else:
            how = f"{'locked in memory' if locked else 'read'} in {read_s:.1f}s"
        if reread_s:
            how += f", read again after warm-up in {reread_s:.1f}s ({pinned / 2**30:.2f} GiB of pages locked)"
        kv = "" if self.kv_dtype == "bf16" else f"; {self.kv_dtype} KV cache (fp16 scale per 32 values)"
        print(f"[tensorfold] Flash Next on CUDA: {rule}; {where}{kv}; n-gram tables {how}; {captured} "
              f"decode graphs captured; idle prompt pieces "
              f"{schedule_text(self.schedule) if self.schedule else f'{self.prefill_rows} rows'}"
              f"{f' while {self.long_from}+ prompt rows remain, else {PREFILL_ROWS}' if self.long_from else ''}"
              f"{f', a request held {self.gather_s * 1e3:.0f} ms for others arriving with it' if self.gather_s else ''}"
              f"; "
              f"prompt kernels warmed in {warm_s:.1f}s", flush=True)

    def _idle_work(self):
        """The one-stream engine's work between requests, a second after each: its kept states' disk write
        (``TENSORFOLD_QWEN_STATES``), and with TENSORFOLD_IDLE_GRAPHS=1 (one GPU, graphs on) the decode graphs of
        the context bucket the request ended in and the next one, a capture at a time, so a reply that grows into a
        new bucket does not stop to capture them; a request waits for at most the step under way."""

        from tensorfold.env_flags import flag

        graphs = flag("TENSORFOLD_IDLE_GRAPHS")
        if graphs and (self.e is None or self.e.graphs is None or self.tp != 1):
            print("[tensorfold] TENSORFOLD_IDLE_GRAPHS ignored: idle captures need one GPU, one stream and graphs",
                  flush=True)
            graphs = False
        keeps = self.e is not None and self.disk is not None
        if not graphs and not keeps:
            return None
        import torch

        from tensorfold.cuda.idle_work import IdleWork

        e = self.e

        def plan():
            steps = list(e.graphs.idle_steps(e.st.pos + self.depth + 1)) if graphs else []
            # the write stops between blocks for a request (``IdleWork.waiting``); its next try writes only the rest
            return steps + ([lambda: self._persist(lambda: bool(work.waiting))] if keeps else [])

        work = IdleWork(plan, delay=1.0, setup=lambda: torch.cuda.set_device(0))
        return work

    def _self_check(self) -> None:
        """TENSORFOLD_SELF_CHECK=1: replay greedy one-row steps through every verify width (self_check.py); any bit
        that differs turns drafting off, so every request takes the serial path."""

        from . import self_check

        if not self_check.enabled() or self.depth < 1:
            return
        if self.tp != 1:
            print("[tensorfold] self-check skipped: two ranks decode in lockstep from requests", flush=True)
            return
        started = time.perf_counter()
        # every window a round verifies: an MTP chain's up to depth + 1 rows, a copy's up to copy_rows (upstream
        # 3e3f895e: a path picked by row count changed bits once verify windows grew past 16 rows)
        most = max(self.depth + 1, getattr(self, "copy_rows", 0))
        prompt, longer = self_check.overrides()
        widths, steps = range(2, most + 1), max(32, 2 * most, longer)
        if self.multi is not None:
            start, window, release = self_check.multi_windows(self.multi, prompt, steps=steps)
            try:
                got = self_check.check_widths(start, window, widths=widths, steps=steps)
            finally:
                release()
        else:
            try:
                got = self_check.check_widths(*self_check.engine_windows(self.e, prompt), widths=widths, steps=steps)
            finally:
                self.e.reset()
        self.drafts_ok = got["ok"]
        self.self_check = got
        verdict = "passed" if got["ok"] else f"FAILED at {got['first_diff']}: drafting is off, every reply is serial"
        print(f"[tensorfold] self-check: {got['rows_checked']} rows over widths 2-{most} {verdict} "
              f"({time.perf_counter() - started:.1f}s)", flush=True)
        if self.multi is not None:                   # report only: a resumed prompt that differs keeps drafting on
            started = time.perf_counter()
            resumed = self_check.check_resume(self.multi, prompt, steps=steps)
            self.self_check = {**got, "resume": resumed}
            print(f"[tensorfold] self-check resume: {'passed' if resumed['ok'] else 'FAILED'} {resumed} "
                  f"({time.perf_counter() - started:.1f}s)", flush=True)

    def _price_windows(self) -> None:
        """StairCut's prior on one stream: each verify window's forward, timed on an empty state."""

        from .decode import time_windows

        e = self.e
        e.reset()
        try:
            self.spec.prices.prior = {0: time_windows(lambda rows: e.forward([0] * rows), range(1, self.depth + 2))}
        finally:
            e.reset()

    def _same_settings(self, torch, ids, vision: bool = False) -> None:
        """Both ranks must decode with the same rule, context, draft vocabulary and KV cache, or they would fall out of step: refuse to start otherwise."""

        from .kvcache import BITS_OF

        total = int(ids.sum()) if ids is not None else -1
        mine = torch.tensor([self.depth, round(self.confidence * 1e6), self.max_len, self.streams,
                             int(self.graphs_enabled),
                             len(ids) if ids is not None else -1, total, BITS_OF[self.kv_dtype],
                             self.prefill_rows, int(self.even_tail), int(bool(vision)), int(prompt_precision.fp8())],
                            dtype=torch.int64, device="cuda")
        both = torch.empty((2 * mine.numel(),), dtype=torch.int64, device="cuda")
        self.comm.all_gather(mine, both)
        both = both.view(2, -1).cpu()
        prompt_precision.same_on_ranks(int(both[0, -1]), int(both[1, -1]))
        if not torch.equal(both[0], both[1]):
            raise RuntimeError(f"the two ranks were started with different settings (drafts, confidence, context, "
                               f"parallel streams, graphs, draft vocabulary, KV cache, prompt rows, prompt tail, "
                               f"--vision): "
                               f"rank 0 {both[0].tolist()}, rank 1 {both[1].tolist()}")

    def _key(self, n: int) -> str:
        return f"tensorfold/flashnext/request/{n}"

    def shutdown(self) -> None:
        """Rank 0: tell rank 1 to leave ``follow``."""

        if self.tp == 2 and self.rank == 0:
            if self.multi is not None:
                self.multi.link.send(["stop"])
                return
            self.comm.store.set(self._key(self.served), json.dumps({"stop": True}))

    def _share(self, prompt: list[int], max_tokens: int, sampling, draft: bool, cached: int, constraint=None,
               stop_eos: bool = True, images: dict | None = None) -> tuple:
        from tensorfold.engine.grammar import pack

        points = getattr(self, "points", None)
        body = {"prompt": prompt, "max_tokens": max_tokens, "draft": bool(draft), "cached": int(cached),
                "points": list(points(prompt)) if draft and points is not None and images is None else [],
                "stop_eos": bool(stop_eos), "images": images,       # an image prompt's rows, offset and feature shape
                "sampling": None if sampling is None else [int(sampling.seed), float(sampling.temperature),
                                                           int(sampling.top_k), float(sampling.top_p),
                                                           float(sampling.min_p)],
                "grammar": pack(constraint)}                 # rank 1 walks and masks the same rows
        text = json.dumps(body)
        self.comm.store.set(self._key(self.served), text)
        return self._unpack(text)

    def _receive(self) -> tuple | None:
        from torch.distributed import DistNetworkError

        key = self._key(self.served)
        while True:
            try:
                self.comm.store.wait([key], timedelta(hours=1))
                break
            except DistNetworkError:                        # rank 0 is gone: leave ``follow``
                print("[tensorfold] rank 0 closed the connection; rank 1 stops", flush=True)
                return None
            except Exception:                               # noqa: BLE001  (no request within the hour: wait on)
                continue
        text = self.comm.store.get(key).decode()
        self.comm.store.delete_key(key)
        return self._unpack(text)

    @staticmethod
    def _unpack(text: str) -> tuple | None:
        from tensorfold.engine.exact_sampling import Sampling

        body = json.loads(text)
        if body.get("stop"):
            return None
        s = body["sampling"]
        return (body["prompt"], body["max_tokens"], None if s is None else Sampling(*s),
                body["draft"], body["cached"], body.get("grammar") or [], body.get("stop_eos", True),
                body.get("images"), body.get("points", []))      # the points stay last (older followers)

    @property
    def context_window(self) -> int:
        """Prompt and reply capacity after reserving speculative scratch positions."""

        return max(0, self.max_len - self.depth - 1)

    def _limit(self, prompt: list[int], max_tokens: int) -> int:
        room = self.max_len - len(prompt) - self.depth - 1
        if room < 1:
            raise ValueError(f"a prompt of {len(prompt)} tokens leaves no room in the {self.max_len}-token context")
        return max(1, min(max_tokens, room))

    def _resume(self, prompt: list[int], salt: str | None = None):
        """The longest kept state with ``salt`` the prompt extends (with at least one new token), or None."""

        from .prefixes import salt_of

        best = None
        for ids, snap in self.cache:
            if len(ids) < len(prompt) and salt_of(snap) == salt and prompt[:len(ids)] == ids \
                    and (best is None or len(ids) > len(best[0])):
                best = (ids, snap)
        return best

    def _start_from(self, hit) -> None:
        """Before a prefill: resuming overwrites the cache rows past the kept prefix, so the states that extend it go; a fresh prompt overwrites them all."""

        if hit is None:
            self.cache = []
        else:
            n = len(hit[0])
            self.cache = [c for c in self.cache if len(c[0]) < n and hit[0][:len(c[0])] == c[0]] + [hit]

    def _remember(self, ids: list[int], snap: dict, salt: str | None = None) -> None:
        """Keep a state of the live rows. Each is a prefix of the rows a prefill extends (``_start_from``), so the
        kept states share the salt of the request that started the rows."""

        from .prefixes import marked

        self.cache = [c for c in self.cache if c[0] != ids][-(KEEP_SERIAL - 1):] + [(ids, marked(snap, salt))]

    def persist(self, stop: Callable[[], bool]) -> int:
        """Write the kept states not on disk yet, once no request runs; the states written (0 without
        ``TENSORFOLD_QWEN_STATES``). ``stop()`` between blocks leaves the rest for the next try."""

        if getattr(self, "disk", None) is None:
            return 0
        if self.scheduler is not None:               # the worker writes, between rounds with no stream live
            return self.scheduler.call(lambda: self.multi.persist(stop))
        idle = getattr(self, "idle", None)
        with idle.busy() if idle is not None else nullcontext():
            return self._persist(stop)

    def _persist(self, stop: Callable[[], bool]) -> int:
        """The one-stream engine's write: every kept state's rows are the live state's first rows (``_start_from``)."""

        from .disk import persist

        from .prefixes import salt_of

        return persist(self.disk, [(ids, self.e.st, kept["state"], kept["tail"]) for ids, kept in self.cache
                                   if salt_of(kept) is None], stop)

    def _load_disk(self, entry):
        """Read a state from disk into the live state and keep it as the only one (the read overwrites the rows every
        other kept state resumes from); None, with the prompt prefilling, when a piece fails its hash."""

        from .disk import load

        self.cache = []
        resume = load(self.disk, entry, self.e.st)
        if resume is None:
            return None
        hit = (list(entry.ids), resume)
        self.cache = [hit]
        return hit

    @property
    def supports_logprobs(self) -> bool:
        return self.tp == 1

    @property
    def scores_prompts(self) -> bool:
        """Whether a fresh prefill can head every prompt row (``PromptProbabilities``): one GPU, as logprobs."""

        return self.tp == 1

    @property
    def keeps_salts(self) -> bool:
        """Whether kept prompt states stay apart by ``cache_salt``: one GPU (two ranks mirror rank 0's states by
        their lengths alone)."""

        return self.tp == 1

    def _serial(self, prompt: list[int], max_tokens: int, sampling, on_tokens, constraint=None,
                stop_eos: bool = True, probabilities=None, vision=None) -> dict[str, Any]:
        """One token a round from a fresh prefill in the serial engine's own state (no drafts, no kept states)."""

        import torch

        from .decode import prefill, serial_decode

        if self.serial is None:
            self.serial = self.e.twin()
        t0 = time.perf_counter()
        first = prefill(self.serial, prompt, sampling, mtp=False, constraint=constraint, probabilities=probabilities,
                        vision=vision)
        torch.cuda.synchronize()
        stats: dict[str, Any] = {"prefill_s": round(time.perf_counter() - t0, 4), "cached": 0, "drafts": False}
        if (on_tokens is not None and on_tokens([first])) or (stop_eos and first in self.eos) or max_tokens <= 1:
            return stats
        res = serial_decode(self.serial, first, max_tokens, sampling, stop_eos=stop_eos, on_tokens=on_tokens,
                            constraint=constraint, probabilities=probabilities)
        stats.update(decode_s=round(res.seconds, 4), rounds=res.rounds, decode_tps=round(res.tokens_per_second, 2))
        return stats

    def _decode(self, prompt: list[int], max_tokens: int, sampling, on_tokens, hit, constraint=None,
                stop_eos: bool = True, probabilities=None, points=None, vision=None,
                salt: str | None = None) -> dict[str, Any]:
        import torch

        from .decode import entry_end, mtp_decode, prefill, serial_decode

        t0 = time.perf_counter()
        if vision is not None:
            hit = None                                  # an image prompt prefills from its start
        self._start_from(hit)
        from tensorfold.cuda.markers import MIN_GAP

        end, cached = entry_end(prompt), len(hit[0]) if hit else 0
        markers = getattr(self, "points", None)
        if points is None:
            points = markers(prompt) if markers is not None else []
        stops = [p for p in points if cached + MIN_GAP <= p < end]
        def keep(p, snap, tail):
            self._remember(list(prompt[:p]), {"state": snap, "tail": tail}, salt)
        if vision is not None:
            # image prompts prefill eagerly with no kept snapshot: the captured graphs know no image positions
            first = prefill(self.e, prompt, sampling, constraint=constraint, probabilities=probabilities, vision=vision,
                            drafter=getattr(self, "drafter", None))
        else:
            first = prefill(self.e, prompt, sampling, resume=hit[1] if hit else None, constraint=constraint,
                            probabilities=probabilities, keep_at=end, stops=stops, keep=keep,
                            drafter=getattr(self, "drafter", None))
            # the state one token before the prompt's end, so the same prompt or a next turn resumes from it
            self._remember(list(prompt[:end]), self.e.kept, salt)
        torch.cuda.synchronize()
        stats: dict[str, Any] = {"prefill_s": round(time.perf_counter() - t0, 4), "cached": len(hit[0]) if hit else 0,
                                 "drafts": True}
        if (on_tokens is not None and on_tokens([first])) or (stop_eos and first in self.eos) or max_tokens <= 1:
            return stats
        if self.depth > 0:
            from .copy_drafts import CopyIndex

            copies = (CopyIndex(list(prompt) + [first], rows=self.depth + 1, most=getattr(self, "copy_rows", None))
                      if getattr(self, "copy_drafts", False) and constraint is None else None)
            res = mtp_decode(self.e, first, max_tokens, sampling, depth=self.depth, confidence=self.confidence,
                             stop_eos=stop_eos, on_tokens=on_tokens, constraint=constraint, probabilities=probabilities,
                             copies=copies, spec=getattr(self, "spec", None),
                             keep_end=getattr(self, "end_anchor", False) and vision is None,
                             drafter=getattr(self, "drafter", None))
            if getattr(res, "end", None) is not None:     # the reply's end: a next turn that sends it back resumes
                self._remember(list(prompt) + list(res.committed), res.end, salt)
            stats.update(drafted=res.drafted, accepted=res.accepted, min_rows=min(res.widths, default=0))
            if getattr(self, "count_drafters", False):
                stats["drafters"] = getattr(res, "drafters", {})
        else:
            res = serial_decode(self.e, first, max_tokens, sampling, stop_eos=stop_eos, on_tokens=on_tokens,
                                constraint=constraint, probabilities=probabilities)
        stats.update(decode_s=round(res.seconds, 4), rounds=res.rounds, decode_tps=round(res.tokens_per_second, 2))
        return stats

    def close(self) -> None:
        """Stop the concurrent scheduler's worker, so the engine's GPU memory can go (tests start several engines)."""

        if self.scheduler is not None:
            self.scheduler.close()
            self.scheduler = None

    @property
    def splices(self) -> bool:
        """Whether a drafted text request's gates may cut inside its live stream (one GPU, shared rounds, MTP drafts)."""

        return (self.scheduler is not None and bool(getattr(self.multi, "splices", False))
                and getattr(self, "drafts_ok", True))       # a cut rides as drafts: none after a failed self-check

    def generate(self, prompt: list[int], max_tokens: int, sampling,
                 on_tokens: Callable[[list[int]], bool | None], draft: bool = True, constraint=None,
                 stop_eos: bool = True, background: bool = False, probabilities=None, *, vision=None,
                 splice=None, transient: bool = False, cache_salt: str | None = None) -> dict[str, Any]:
        """``draft=False``: one token a round, no MTP drafts; ``background``: last, yielding lanes to waiting ones;
        ``cache_salt``: the request resumes and keeps prompt states only under its salt, none of them on disk;
        ``splice`` (only with ``splices``): a gate's cut, applied inside the live stream (``Stream.splice``);
        ``transient``: a one-off that keeps no prompt state, so it pushes no other conversation's state out (the
        concurrent engine only: the one-stream engine's kept states share its one cache, which any prompt overwrites)."""

        max_tokens = self._limit(prompt, max_tokens)
        if probabilities is not None and not self.supports_logprobs:
            raise ValueError("logprobs are supported on one GPU only")
        if probabilities is not None and constraint is not None:
            raise ValueError("logprobs do not support structured output")
        if vision is not None and self.vision is None:
            raise ValueError("image inputs require starting this server with --vision")
        if vision is not None and background:
            raise ValueError("image requests cannot yield a background lane")
        if splice is not None and not self.splices:
            raise ValueError("this engine applies a gate's cut in a new run, not inside the stream")
        if cache_salt is not None and not self.keeps_salts:
            raise ValueError("cache_salt: two ranks keep prompt states by their tokens alone")
        if not getattr(self, "drafts_ok", True):         # the load-time self-check found a verify width's bits differ
            draft = False
        if self.scheduler is not None:
            grammar = {} if constraint is None else {"constraint": constraint}
            grammar.update({} if splice is None else {"splice": splice})
            return self.scheduler.submit(list(prompt), max_tokens, sampling, draft, on_tokens, stop_eos=stop_eos,
                                         **grammar, **({"background": True} if background else {}),
                                         **({"transient": True} if transient else {}),
                                         **({"cache_salt": cache_salt} if cache_salt is not None else {}),
                                         probabilities=probabilities,
                                         **({"vision": vision} if vision is not None else {}))
        idle = getattr(self, "idle", None)
        with idle.busy() if idle is not None else nullcontext():     # idle graph captures wait for the GPU's requests
            return self._generate_one(prompt, max_tokens, sampling, on_tokens, draft, constraint, stop_eos,
                                      probabilities, vision, cache_salt)

    def _generate_one(self, prompt, max_tokens, sampling, on_tokens, draft, constraint, stop_eos, probabilities,
                      vision, salt=None) -> dict[str, Any]:
        """One request on the one-stream engine (or the two ranks' leader); a salted one reads no disk state."""

        hit = self._resume(prompt, salt) if draft and vision is None else None
        read = None
        if draft and vision is None and salt is None and getattr(self, "disk", None) is not None:
            entry = self.disk.find(prompt, len(hit[0]) if hit else 0, lambda e: True)
            if entry is not None:            # a longer prefix on disk than any kept in memory
                started = time.perf_counter()
                hit = self._load_disk(entry)
                read = (len(entry.ids), time.perf_counter() - started) if hit is not None else None
        points = None
        # rank 0 encodes before sharing (a refused image fails here alone), then sends rank 1 the same features
        encoded = self.vision.encode(vision, prompt) if vision is not None else None
        if self.tp == 2:                     # rank 0 decodes exactly what it hands rank 1
            from .vision_ranks import describe, exchange

            prompt, max_tokens, sampling, draft, _, _, stop_eos, images, points = self._share(
                prompt, max_tokens, sampling, draft, len(hit[0]) if hit else 0, constraint, stop_eos,
                images=describe(encoded))
            self.served += 1
            if images is not None:
                encoded = exchange(self.comm, 0, len(prompt), images, encoded, hidden=int(self.w.cfg.hidden))
            emit = on_tokens
            on_tokens = lambda new: (emit(new), False)[1]       # noqa: E731  both ranks decode to the end
        if not draft:
            return self._serial(prompt, max_tokens, sampling, on_tokens, constraint, stop_eos,
                                probabilities=probabilities, vision=encoded)
        stats = self._decode(prompt, max_tokens, sampling, on_tokens, hit, constraint, stop_eos,
                             probabilities=probabilities, points=points, vision=encoded, salt=salt)
        if read is not None:
            stats.update(disk_tokens=read[0], disk_s=round(read[1], 3))
        return stats

    def score_labels(self, prompt_ids, label_ids) -> tuple[list[float], float]:
        """Score the prompt's final row in a fresh state without adding a kept decision prefix."""

        return self.score_labels_many([(prompt_ids, label_ids)])[0]

    def score_labels_many(self, items) -> list[tuple[list[float], float]]:
        """``score_labels`` for several prompts at once: under ``--parallel`` they fill together."""

        import math

        from tensorfold.engine.exact_sampling import Sampling
        from tensorfold.engine.probabilities import LabelProbabilities

        if not self.supports_logprobs:
            raise ValueError("decision labels are scored on one GPU only")
        work = []
        for prompt_ids, label_ids in items:
            prompt, labels = [int(t) for t in prompt_ids], [int(t) for t in label_ids]
            if not prompt:
                raise ValueError("empty prompt")
            if not labels:
                raise ValueError("empty labels")
            if any(token < 0 or token >= self.w.cfg.vocab for token in labels):
                raise ValueError("decision label is outside the vocabulary")
            self._limit(prompt, 1)
            work.append((prompt, LabelProbabilities(labels, start=len(prompt))))

        def one(job):
            prompt, probe = job
            self.generate(prompt, 1, Sampling(seed=0, temperature=0.0), lambda new: None, draft=False,
                          probabilities=probe)
            if probe.label_logits is None or probe.logsumexp is None:
                raise ValueError("the prompt's last position was not scored")
            if not math.isfinite(probe.logsumexp) or not all(math.isfinite(v) for v in probe.label_logits):
                raise ValueError("label scoring produced a non-finite logit")
            return probe.label_logits, probe.logsumexp

        if self.scheduler is None or len(work) == 1:
            return [one(job) for job in work]
        greedy = Sampling(seed=0, temperature=0.0)
        self.scheduler.submit_many([{"prompt": prompt, "count": 1, "sampling": greedy, "draft": False,
                                     "probabilities": probe} for prompt, probe in work])
        out = []
        for _, probe in work:
            if probe.label_logits is None or probe.logsumexp is None:
                raise ValueError("the prompt's last position was not scored")
            if not math.isfinite(probe.logsumexp) or not all(math.isfinite(v) for v in probe.label_logits):
                raise ValueError("label scoring produced a non-finite logit")
            out.append((probe.label_logits, probe.logsumexp))
        return out

    def follow(self) -> None:
        """Rank 1: decode every request rank 0 serves, until rank 0 stops."""

        if self.multi is not None:
            from .multi import Link

            self.multi.follow(Link(self.comm.store, rank=1, host=self.master))
            return
        while True:
            request = self._receive()
            if request is None:
                return
            prompt, max_tokens, sampling, draft, cached, packed, stop_eos = request[:7]
            # eight fields from a leader without image support, nine with the image description before the points
            images, points = (None, request[7]) if len(request) == 8 else request[7:9]
            constraint = None
            if packed:                                      # the request's grammar, compiled here as on rank 0
                from tensorfold.engine import grammar

                constraint = grammar.compiler(self, self.model_dir, self.eos).follow(packed)
            self.served += 1
            hit = None
            if draft and cached:
                hit = next(((ids, snap) for ids, snap in self.cache if len(ids) == cached and prompt[:cached] == ids),
                           None)
                if hit is None:
                    raise RuntimeError(f"rank 1 has no kept state for the {cached} tokens rank 0 resumes from")
            try:
                encoded = None
                if images is not None:                      # rank 0's image features, attached as it attaches them
                    from .vision_ranks import exchange

                    encoded = exchange(self.comm, 1, len(prompt), images, hidden=int(self.w.cfg.hidden))
                if draft:
                    self._decode(prompt, max_tokens, sampling, None, hit, constraint, stop_eos, points=points,
                                 vision=encoded)
                else:
                    self._serial(prompt, max_tokens, sampling, None, constraint, stop_eos, vision=encoded)
            except ValueError as exc:                       # rank 0 raised at the same point on the same input
                print(f"[tensorfold] request {self.served} failed on both ranks: {exc}", flush=True)
