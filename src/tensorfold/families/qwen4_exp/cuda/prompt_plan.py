"""Reuse expert weights in wider idle prompt pieces only when the admitted window leaves enough room."""

import os
from contextlib import contextmanager

from tensorfold.cuda.geometry import PREFILL_ROWS, indexed_prompt_bytes

IDLE_ROWS = 4096
# The most rows a prompt pass holds while other streams decode (upstream #3726, e172bcc29: 1,536 to 3,072, cold first
# token 12-17% sooner beside 3 decoders on GB10). It narrows only a wider workspace (the EXL3 pack's 4,096 rows, a
# widened MLX or NVFP4 plan), so no buffer grows. A row's bits do not depend on its pass.
LIVE_ROWS = 3072
GAP_ENV = "TENSORFOLD_DECODE_GAP_MS"
GAP_MS = (100, 30000)   # the budget's bounds
LONG_PIECE_ENV = "TENSORFOLD_LONG_PIECE_TOKENS"
LONG_PIECE_TOKENS = 8192   # the threshold the 25 Oct sweep picked
_long_from = 0          # the installed threshold (use): 0 keeps every idle piece at its buffers' rows
TAIL_ENV = "TENSORFOLD_PROMPT_TAIL"
TAIL_ROWS = 512         # a last piece shorter than this splits the last two evenly (MiaAI-Lab's recipe 0013)
TAIL_ALIGN = 16
_even_tail = False      # the installed rule (use_tail)
SCHEDULE_ENV = "TENSORFOLD_PIECE_SCHEDULE"
SCHEDULE_ROWS = (256, 16384)    # a scheduled width's bounds, TENSORFOLD_PREFILL_ROWS's
_schedule: tuple[tuple[int, int], ...] = ()     # the installed schedule (use_schedule): (width, from), widest first


def long_piece_tokens() -> int:
    """TENSORFOLD_LONG_PIECE_TOKENS (unset or empty: ``LONG_PIECE_TOKENS``): an NVFP4 checkpoint's idle pieces take
    4,096 rows while at least this many prompt rows remain to fill, else 2,048. 0 keeps 2,048 rows, the width before
    the sweep. On 25 Oct 2026 8,192 ran cold prefill 1.05-1.13x as fast at 32k-131k tokens and 0.99x at 4k; 16,384
    and 32,768 gained less (tf-runs/nvfp4-long-pieces). A value that is not a whole number stops the start."""

    value = os.environ.get(LONG_PIECE_ENV, "").strip()
    if not value:
        return LONG_PIECE_TOKENS
    if not value.isdecimal():
        raise ValueError(f"{LONG_PIECE_ENV}: a token count of 0 or more, not {value!r}")
    return int(value)


def piece_schedule() -> tuple[tuple[int, int], ...]:
    """TENSORFOLD_PIECE_SCHEDULE (unset or empty: none, the engine's own plan): idle prompt pieces by the rows left to
    fill, as ``WIDTH@FROM`` pairs, widest first, ending in a bare width. "16384@32768,8192@16384,4096" takes 16,384-row
    pieces while at least 32,768 rows remain, 8,192 while 16,384 remain, then 4,096. The widest sizes the prompt
    buffers on an NVFP4 checkpoint and on an EXL3 pack alike, admitted with the window. Widths run 256 to 16,384
    rows and fall strictly, as their thresholds do. Flux 1.3.3 serves Qwen4 with 16K chunks; Flash Next's 25 Oct sweep
    found 8,192-row pieces 1.05-1.13x faster at 32k-131k. A row's bits do not depend on its piece. A malformed value
    stops the start."""

    value = os.environ.get(SCHEDULE_ENV, "").strip()
    if not value:
        return ()
    return parse_schedule(value)


def parse_schedule(value: str) -> tuple[tuple[int, int], ...]:
    """``WIDTH@FROM,...,WIDTH`` -> ((width, from), ..., (width, 0)); anything else raises ValueError naming the rule."""

    def bad(why: str) -> ValueError:
        return ValueError(f"{SCHEDULE_ENV}: {why}, as in 16384@32768,8192@16384,4096; not {value!r}")

    pairs = []
    parts = [part.strip() for part in value.split(",")]
    for i, part in enumerate(parts):
        width, at, start = part.partition("@")
        last = i == len(parts) - 1
        if last == bool(at) or not width.isdecimal() or (at and not start.isdecimal()):
            raise bad("WIDTH@FROM pairs ending in a bare WIDTH")
        pairs.append((int(width), int(start) if at else 0))
    low, high = SCHEDULE_ROWS
    if any(not low <= w <= high for w, _ in pairs):
        raise bad(f"widths of {low:,} to {high:,} rows")
    if any(w1 >= w0 or f1 >= f0 for (w0, f0), (w1, f1) in zip(pairs, pairs[1:])):
        raise bad("widths and thresholds that fall strictly")
    return tuple(pairs)


def use_schedule(schedule) -> tuple[tuple[int, int], ...]:
    """Install ``schedule`` (``piece_schedule``'s pairs; empty: none) for ``piece_rows``; returns the previous one."""

    global _schedule
    previous, _schedule = _schedule, tuple(schedule)
    return previous


@contextmanager
def scheduled(schedule):
    """``use_schedule(schedule)`` for the block, then the previous schedule again."""

    previous = use_schedule(schedule)
    try:
        yield
    finally:
        use_schedule(previous)


def schedule_text(schedule) -> str:
    """A schedule as the boot line names it: "16384 rows while 32768+ prompt rows remain, 8192 while ..., else 4096"."""

    *wide, (last, _) = schedule
    return ", ".join(f"{w} rows while {f}+ prompt rows remain" for w, f in wide) + (f", else {last}" if wide else
                                                                                       f"{last} rows")


GATHER_ENV = "TENSORFOLD_FILL_GATHER_MS"
GATHER_MOST_MS = 100


def fill_gather_s() -> float:
    """TENSORFOLD_FILL_GATHER_MS (unset, empty or 0: off): with --parallel, an idle server holds a request this many
    milliseconds (at most GATHER_MOST_MS) for others arriving with it, so a burst of short prompts fills in one prompt
    pass instead of the first alone and the rest after it. Each lone request's first token comes that much later. A
    pass already packs every prompt waiting when it starts (``PromptPasses._pieces``, up to ENDS ending prompts), so
    this only closes the gap a burst's first arrival opens. Replies do not change. Anything else stops the start."""

    value = os.environ.get(GATHER_ENV, "").strip()
    if not value:
        return 0.0
    if not value.isdecimal() or int(value) > GATHER_MOST_MS:
        raise ValueError(f"{GATHER_ENV}: 0 to {GATHER_MOST_MS} milliseconds, not {value!r}")
    return int(value) / 1000


def decode_gap_s() -> float:
    """TENSORFOLD_DECODE_GAP_MS (unset, empty or 0: off, the fixed LIVE_ROWS cap): with --parallel, the longest a
    decoding stream should wait between tokens while prompts fill, in milliseconds (100 to 30,000). A pass beside live
    streams then takes the rows that the last rounds' timing says fit the budget, from PASS_MIN up to the prompt
    buffers' rows. SparkModelBench's C4 lane scores 3 x min(1, 2 s / gap); vLLM-ernie caps such passes at 2,048 rows
    and Flux at a 1,400 ms target. Replies do not change. Anything else stops the start."""

    value = os.environ.get(GAP_ENV, "").strip()
    if not value or value == "0":
        return 0.0
    low, high = GAP_MS
    if not value.isdecimal() or not low <= int(value) <= high:
        raise ValueError(f"{GAP_ENV}: 0 (off) or {low:,} to {high:,} milliseconds, not {value!r}")
    return int(value) / 1000


def prompt_tail() -> bool:
    """TENSORFOLD_PROMPT_TAIL=1 evens out a prompt's last two idle pieces (``even_tail``); unset, empty or 0 keeps
    the plain cut. Off until the prefill-gap-1028 M3 A/B measures it. Any other value stops the start."""

    value = os.environ.get(TAIL_ENV, "").strip()
    if value not in ("", "0", "1"):
        raise ValueError(f"{TAIL_ENV}: 0 or 1, not {value!r}")
    return value == "1"


def use_tail(on: bool) -> bool:
    """Install the even-tail rule ``piece_rows`` applies; returns the previous setting."""

    global _even_tail
    previous, _even_tail = _even_tail, bool(on)
    return previous


@contextmanager
def even_tails(on: bool):
    """``use_tail(on)`` for the block, then the previous setting again."""

    previous = use_tail(on)
    try:
        yield
    finally:
        use_tail(previous)


def even_tail(width: int, left: int) -> int:
    """The next piece's rows when ``left`` rows remain and pieces take ``width``: once a full piece would leave fewer
    than TAIL_ROWS, the last two pieces split ``left`` evenly, the first rounded down to a multiple of TAIL_ALIGN.
    sparkDash prompts end 39-57 rows past a multiple of 2,048, and that short pass reads almost every expert's
    weights for a few rows (about 150 ms a prompt on EXL3, tf-runs/prefill-gap-1028). 4,135 rows at 2,048 a piece:
    2,048, then 1,040 and 1,047."""

    if not 0 < left - width < TAIL_ROWS:
        return width
    half = left // 2 // TAIL_ALIGN * TAIL_ALIGN
    return half if half and left - half <= width else width


def use(tokens: int) -> int:
    """Install ``tokens`` as the threshold ``piece_rows`` reads; returns the previous one."""

    global _long_from
    previous, _long_from = _long_from, int(tokens)
    return previous


@contextmanager
def long_pieces(tokens: int):
    """``use(tokens)`` for the block, then the previous threshold again."""

    previous = use(tokens)
    try:
        yield
    finally:
        use(previous)


def piece_rows(rows: int, left: int) -> int:
    """An idle piece's rows when ``left`` prompt rows remain to fill: the installed schedule's width for ``left``
    (never past the buffers' ``rows``); else the buffers' ``rows``, or PREFILL_ROWS while fewer than the installed
    threshold remain; then evened by ``even_tail`` near the end while TENSORFOLD_PROMPT_TAIL is installed. A row's bits
    do not depend on its piece, so no switch changes them."""

    if _schedule:
        width = min(rows, next(w for w, start in _schedule if left >= start))
    else:
        width = rows if not _long_from or rows <= PREFILL_ROWS or left >= _long_from else PREFILL_ROWS
    return even_tail(width, left) if _even_tail else width


def warm_widths(rows: int) -> list[int]:
    """The piece widths a warm-up prefills so no request compiles a prompt kernel: each width the installed schedule
    takes (``rows`` at most), else ``rows``, and PREFILL_ROWS too while a threshold switches between them."""

    if _schedule:
        return sorted({min(rows, w) for w, _ in _schedule}, reverse=True)
    return [rows, PREFILL_ROWS] if _long_from and rows > PREFILL_ROWS else [rows]


@contextmanager
def pieces_of(width: int, rows: int):
    """Every idle piece ``width`` rows for the block (``rows``: the buffers', at least ``width``): a warm-up's fixed
    widths, its tail left uneven so the warm prompt still runs one full piece."""

    with scheduled(((width, 0),)), even_tails(False):
        yield


def storage(quant: dict) -> str | None:
    """The checkpoint storage wide idle pieces serve: "mlx" (affine 4-bit), "nvfp4" (ModelOpt with NVFP4 routed
    experts and every other quantized language-model linear MXFP8, as FP4-Local), or None."""

    if (quant.get("bits"), quant.get("group_size"), quant.get("mode")) == (4, 32, "affine"):
        return "mlx"
    if str(quant.get("quant_method") or "").lower() != "modelopt":
        return None
    experts, dense = set(), set()
    for name, layer in (quant.get("quantized_layers") or {}).items():
        if not name.startswith(("model.language_model.layers.", "model.layers.")) or ".ngram_embedding" in name:
            continue                                  # the vision tower, the MTP head and the n-gram tables
        algo = str(layer.get("quant_algo") or "").upper()
        (experts if name.endswith(".mlp.experts") or ".mlp.experts." in name else dense).add(algo)
    return "nvfp4" if experts == {"NVFP4"} and dense == {"MXFP8"} else None


def nvfp4_temporary_row(text: dict, mtp: bool) -> int:
    """Bytes a prompt row adds to the NVFP4 path's widest temporary: the fp32 K-slice partials of its bf16 linears
    (``bf16.split_k``; FP4 tables: ``nvfp4.split_for``). One matmul's partials are freed before the next allocates.
    The MLX path has none: its prompt matmuls take K whole. The MTP head's fc_hidden reads each row's streams, so
    with drafts it is the widest: 4 slices x 4 streams x 2,560 x 4 bytes = 160 KiB a row."""

    from .bf16 import split_k
    from .nvfp4 import split_for

    d, s, low = int(text["hidden_size"]), int(text["hc_count"]), int(text["hc_lowrank"])
    ple, shared = int(text.get("ple_embed_dim") or d), int(text["shared_expert_intermediate_size"])
    attn = int(text["num_attention_heads"]) * int(text.get("head_dim") or d // int(text["num_attention_heads"]))
    # a hyper-connection's down and inject: their K slices and the fp32 sums the activation reads
    widest = (low + s) * 4 * (split_k(low + s, s * d) + 1)
    faces = [(1, s * d, ple, split_k), (1, d, ple, split_k)]           # (rows a prompt row feeds, N, K): n-gram
    if mtp:      # the head's fc_embedding, fc_hidden, attention output and bf16 shared expert (on FP4 tables)
        faces += [(1, d, d, split_k), (s, d, d, split_k), (1, d, attn, split_k),
                  (1, 2 * shared, d, split_for), (1, d, shared, split_for)]
    for rows, n, k, split in faces:
        slices = split(n, k)
        widest = max(widest, rows * slices * n * 4 if slices > 1 else 0)
    return widest


def choose(receipt: dict, text: dict, capability: tuple[int, int], *, world: int = 1,
           vision: bool = False, fp8: bool = False, mtp: bool = False, long_from: int = 0) -> tuple[int, int]:
    """Keep the baseline window; spend spare budget on the measured GB10 shape's prompt workspace (``mtp``: the
    engine loads the MTP head, whose prompt rows an NVFP4 checkpoint runs on bf16 linears). An NVFP4 checkpoint
    widens only with ``long_from`` (TENSORFOLD_LONG_PIECE_TOKENS) above 0, and then budgets the 4,096-row piece at
    any threshold: a prompt long enough to take one must fit the window admitted at the start."""

    shape = tuple(text.get(k) for k in ("hidden_size", "num_experts", "num_experts_per_tok",
                                       "moe_intermediate_size", "hc_count", "hc_lowrank"))
    kind = storage(text.get("_quantization") or {})
    if (capability != (12, 1) or world != 1 or vision or fp8 or shape != (2560, 512, 10, 640, 4, 320) or not kind
            or (kind == "nvfp4" and not long_from)):
        return PREFILL_ROWS, 0
    temporary = nvfp4_temporary_row(text, mtp) if kind == "nvfp4" else 0
    extra = indexed_prompt_bytes(text, IDLE_ROWS - PREFILL_ROWS) + (IDLE_ROWS - PREFILL_ROWS) * temporary
    serving = receipt["serving_peak_bytes_estimate"] + extra
    total = max(receipt["startup_peak_bytes_estimate"], serving)
    if total > receipt["budget_bytes"]:
        return PREFILL_ROWS, 0
    workspace = indexed_prompt_bytes(text, IDLE_ROWS) + IDLE_ROWS * temporary
    receipt.update(prefill_rows=IDLE_ROWS, prompt_workspace_bytes_estimate=workspace,
                   cache_workspace_bytes_estimate=receipt["cache_workspace_bytes_estimate"] + extra,
                   serving_peak_bytes_estimate=serving, total_bytes_estimate=total,
                   full_mapped_working_set_bytes_estimate=total + receipt["mapped_table_bytes"])
    return IDLE_ROWS, workspace


def pass_limit(rows: int, live: bool, share: float, round_s: float | None, row_s: float | None,
               minimum: int = 128, gap_s: float = 0.0) -> int:
    """A pass beside live replies holds at most LIVE_ROWS; an idle decoder can use its full prompt workspace.

    ``gap_s`` (TENSORFOLD_DECODE_GAP_MS) replaces LIVE_ROWS once a round alone (``round_s``) and a pass row (``row_s``)
    are timed: the rows whose time, added to a round's, fits the gap, from ``minimum`` to ``rows``. ``row_s`` is a
    pass's time over its rows, so it carries the pass's fixed cost: a narrower pass prices each row higher, and the
    width settles where a whole pass fits the gap."""

    limit = min(rows, LIVE_ROWS) if live else rows
    if live and gap_s > 0 and round_s and row_s:
        fits = int(max(0.0, gap_s - round_s) / row_s) // 64 * 64
        limit = min(rows, max(minimum, fits))
    if not live or share <= 0 or not round_s or not row_s:
        return limit
    chosen = int(round_s / (share * row_s)) // 64 * 64
    return min(limit, max(minimum, chosen))
