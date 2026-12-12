# What's new in TensorFold

`tensorfold update` prints the sections below that are newer than the version you had. Each release's page on
GitHub has the full notes and the measurements behind them.

## Unreleased

- **KnowLine-4B's chat replies end at `<|im_end|>` instead of writing it into the content (CUDA).** The checkpoint
  names that token only as its tokenizer's `eos_token`, and the Qwen3.5 family read only `config.json` and
  `generation_config.json`. A reply came back as `"OK<|im_end|>\n"`.
- **`run.sh` serves the thinking guard's decision model under its folder's name.** KnowLine-4B had answered as `clef`
  since it took Clef-Flash's place; it is now `knowline-4b-gen5.5`, and Clef-Flash is `clef-flash`.
- **`run.sh` names the thinking guard neutrally.** `GUARD_MODEL` and `GUARD_PORT` set the decision model and its port,
  and its container is `guard-serve`. `CLEF_MODEL` and `CLEF_PORT` still work when the new names are unset, and
  `./run.sh stop` and `status` still find a `clef-serve` container an older checkout started.
- **A chat request's `thinking_prefill` starts the think block with its text (CUDA).** On Qwen3.8 Flash Next a
  Pólya prompt with `"## 1. Understand the problem\n"` prefilled followed all four steps in 66 of 80 replies,
  against 21 of 91 without it, with 43% fewer thinking tokens (5 Nov 2026).
- **An end token sampled inside the think block closes the block instead of ending the reply (CUDA).** The reply then
  writes its answer. 5 of 80 prefilled replies had ended with the answer left in the reasoning and empty content.
- **A `</think>` sampled straight after a `thinking_prefill` becomes a blank line, and the model thinks on (CUDA).**
  A prefill ending in a finished sentence and one newline had closed the thinking at once: 24 of 24 first tokens were
  `</think>` on Qwen3.8 Flash Next, and 0 of 72 were after a blank line in their place (6 Nov 2026). `docs/api.md`
  says how to end a prefill.
- **A tool call opened inside the think block moves to the answer, where the parser reads it (CUDA).** After a
  thinking prefill, 13 of 63 agent replies wrote their call inside the thinking, and 2 of those calls never ran.
- **A tool call left in `content` as text is named in the reply's `tensorfold.unparsed_tool_calls` (CUDA).** A call
  to an undeclared tool, such as `memory` when the request declared `remember`, came back as plain text with
  `finish_reason` `stop`, so a client could not tell it from an answer.
- **`run.sh` serving images include xgrammar, so `response_format` and `guided_*` work there.** The image installed
  only the vision extra, and every structured request got HTTP 400 asking for `pip install 'tensorfold[grammar]'`.
- **`GET /v1/models` gives each model's window as `max_model_len`, as vLLM does.** A client that leaves its context
  size unset can read it at startup. It is the window `--context` and memory admit, the same number `/tokenize`
  reports. The swap endpoint (`./run.sh swap`) reports the window each model served on its last load, unloaded
  models included, and keeps the numbers in `~/.local/state/tensorfold-run/windows.json` across restarts. A model
  never loaded since that file was made has no window yet, and Nemotron 3.5 Super on upstream's native server
  reports none.
- **Dense Llama checkpoints serve on CUDA, written for Nanbeige4.3-33B.** The new `llama_dense` family takes
  model_type `llama` on one GPU and one stream, from bf16 as released, an EXL3 pack or a ModelOpt or compressed-tensors
  NVFP4 / FP8 export. Decode drafts copies from the context and verifies each as a chain of up to 128 rows; every
  drafted token is the serial decode's. Prompts resume from message starts and from each prompt's end less one token.
  config.json refusals come before any load: rope_scaling, biases, a non-SiLU MLP, a tied head, head_dim other than
  128 or 256, and more than 16 query heads a KV head. `--tp 2` and `--parallel` are refused too. Nanbeige4.3-33B NVFP4
  scored 89.0 on TrueScore 76x2 (2026-10-28), level with Qwen3.8-27B.
- **`--drafter` on a Llama checkpoint runs DFlash2 trees (ProCreations/Nanbeige4.3-33B-DFlash2).** A round without a
  copy verifies a 16-row tree drafted from the target's residuals at layers 1, 25 and 49. On Nanbeige NVFP4, one
  stream (2026-11-04, 12 cells of kind and temperature): 1.55x copies alone by geometric mean, 17.2 -> 29.2 tok/s over
  the batch, code 2.1x, prose 1.2x, and all 72 replies identical to copies alone.
- **The bf16 linear shares weight loads across rows on weights of 2,048+ outputs.** Below 64 rows it ran one row a
  block, so a 16-row verify read Nanbeige's 2.4 GB bf16 head 16 times: 296 ms where one row costs 18. Rows now share
  each load, 21-42 ms at 16 rows, with the same bits. A Nanbeige tree round fell from 400 to 124 ms.
- **Qwen3.8 Flash Next on CUDA keeps 4 prompt states a stream, where it kept 8 in all, and `run.sh` serves the EXL3
  pack with 8 streams.** Each turn of a conversation keeps its message start, its prompt end and its reply end, so 8
  states held about two conversations' latest turns: with eight agent sessions on 8 streams, a turn pushed out
  another session's prompt end and the next turn of that session prefilled its whole history again. In the Flare
  recipe's agent benchmark (eight 6-turn code-review sessions, 26 Oct 2026), 24 states lifted the reused share of
  prompt tokens from 50% to 81% and the total output from 46 to 75 tok/s; 64 did no better. Each state is 115 MB, so
  8 streams keep 32 for 2.8 GiB more than before, and the window stays 262,144 tokens. `TENSORFOLD_KEPT_STATES=N`
  sets the count. On the EXL3 pack, 8 streams put out 51.6 tok/s against 31.6 at 4 in the same benchmark with one
  session unchanged; FP4-Local stays at 4 streams, where 8 left 1.5 GiB spare.
- **Qwen3.8 Flash Next FP4-Local fills long prompts in 4,096-row pieces while 8,192 or more prompt rows remain.**
  Pieces narrow to 2,048 rows once fewer remain. In the 25 Oct 2026 sweep, a threshold of 8,192 ran cold prefill
  1.08-1.13x as fast at 32k tokens, 1.05-1.06x at 131k and 0.99x at 4k (geometric mean 1.060); thresholds of 16,384
  and 32,768 reached 1.038 and 1.000. `TENSORFOLD_LONG_PIECE_TOKENS=N` moves the threshold, 0 keeps every piece at
  2,048 rows, and any other value than a whole number stops the start. The start budgets the 4,096-row piece from
  the memory left after the window: the wider buffers plus the fp32 K-slice partials of the bf16 linears, 2.50 GiB
  of workspace with MTP drafts and 2.04 GiB without. The window stays 262,144 tokens on one Spark, and a window that
  leaves no room keeps 2,048 rows. Each expert then gets 80 routed rows a weight read instead of 40. Pieces beside
  live replies stay at 2,048 rows or fewer, and one GPU on the GB10 is required, with NVFP4 experts and MXFP8 for
  every other quantized linear. A row's bits do not depend on its piece, so replies and kept states stay the same.
  The MLX checkpoint keeps its 4,096-row idle pieces, and a set `TENSORFOLD_PREFILL_ROWS` keeps its one width.
- **A typo in seven more switches stops the start.** `TF_GLM_DRAFT_RING`, `TF_GLM_CALIBRATE`, `TF_GLM_TREE_PROBE`,
  `TF_GLM_PROFILE`, `TF_GLM_SKIP_RENORM`, `TF_LFM2_GRAPHS` and `TF_FLASH_STAGE_AHEAD` compared the raw string to `0` or
  `1`, so `TF_GLM_DRAFT_RING=off` kept the ring on and `TF_GLM_PROFILE=on` left profiling off. They now take 0, off,
  false or no and 1, on, true or yes in any case, and any other value fails at start. 0 and 1 keep their meaning.
  Flash Next reads `TF_FLASH_STAGE_AHEAD` once per buffer set, where it read it on every prompt pass and decode step.
- **A direct `tensorfold serve` of GLM-5.3 on CUDA runs what `run.sh` serves.** `TF_GLM_LAZY_SPARSE`,
  `TF_GLM_DFLASH_COPIES` and `TF_GLM_COPY_BACK` now default to 1, 1 and 8, the values `run.sh` passed, and `run.sh`
  no longer passes them. Before, a direct serve, the tests and the tools captured every long-context graph at start
  (7 s at 98,304 tokens) and verified no copies in DFlash2 rounds. `TF_GLM_LAZY_SPARSE=0`, `TF_GLM_DFLASH_COPIES=0`
  (`COPIES=0` in `run.sh`) and `TF_GLM_COPY_BACK=0` restore the old behaviour. `TF_GLM_DENSE_PROMPT` and
  `TF_GLM_CALIBRATE` keep their defaults of 0 and 1, and `run.sh` still sets 1 and 0.
- **GLM-5.3 on CUDA drops five switches whose other branch production never ran.** `TF_GLM_LATENT=0` (per-head
  keys and values, 0.3.6's attention), `TF_GLM_PLAIN_NARROW=0`, `TF_GLM_HC_SPLIT=0`, `TF_GLM_MOE_IN_PLACE=0` and
  `TF_GLM_TOKEN_LIST=0` (the decode kernels before the 1.078x serial speed-up of tf-runs/gpu-glmdec and gpu-glm2) are
  gone with the per-head attention and sparse-attention kernels. The engine no longer reads the five names, so
  setting one does nothing. Served replies and speed stay the same: production ran the remaining branch of each.
- **Qwen3.8 Flash Next FP4-Local prompt chunks run the bf16 hyper-connections in fewer kernels, with the same bytes.**
  In a 32,768-token prefill on 18 Oct 2026, the 98 HC read-outs of a 2,048-row chunk took 102 ms for the down projection
  and its split-K reduce, 72 ms for the up projection and the stream mix, and 105 ms for the write-back and the norm.
  Chunks of more than 16 rows now sum the down projection's 32 K slices inside each program (no fp32 partials and no
  reduce launch from 129 rows, when each slice has at least two 64-wide K blocks: at one block Triton folds the slice
  add into the tensor-core dot and the bits change), run the up projection and the mix as one kernel, and take the
  checked write-back + norm kernel that the 4-bit HC already used. Each kernel makes the old kernels' roundings and adds
  in the same order. MiaAI-Lab's engine ran the same three steps in 31, 39 and 89 ms in that profile.
  Decode windows and the final read-out keep the separate kernels. The down-projection and up-mix kernels are ported
  from MiaAI-Lab's Qwen3.8 Flash Next recipe, patch 0008 (MIT licence), which builds on the TensorFold contributors'
  `bf16._b16mm` and `glue._hc_mix`.
- **GLM-5.3 on CUDA reads a `swiglu_limit` of 0 or null as no clamp.** The reference skips the clamp at 0, but the
  CUDA config passed 0 to kernels that clamp every gate and up to it, so each MLP's output was 0, and a null failed
  the load. Both now reach the kernels as inf, which keeps every value that is not NaN. A positive limit reaches
  them unchanged, and both served checkpoints set 10.0, so served replies keep their bits.
- **A reply full of unclosed tool-call openers parses in milliseconds.** The lazy envelope regexes searched the rest
  of the reply again from every opener without a closer, holding the GIL: 2,000 unclosed openers in 1 MB took 7.5-10 s
  in each of the four formats (`<tool_call>`, `<NAME:tool_call>`, Gemma's `<|tool_call>` and DSML). A forward scan
  now finds each closer once, under 5 ms on the same replies, and returns the same calls and text on 30,000 random
  replies. Ports upstream TensorFold e6cd4d94 (#913), which fixed the namespaced form.
- **Nemotron 3.5 Bolt accepts `response_format` and guided requests.** Its `nemotron_h_omni` config keeps
  `vocab_size` under `llm_config`, and the grammar read only `text_config` and the top level, so every structured
  request got a 400. The grammar now reads `text_config`, `llm_config`, then the top level, and skips a value that
  is a bool, not positive, or past 2^31 - 1. Ports upstream TensorFold 80559ad2 and 022344e9 (#951, #953).
- **Qwen3.8 Flash Next FP4-Local decodes 1.059x faster with the same replies.** Decode rows of the shared expert ran
  the prompt GEMM on 128x128 blocks, 3.9 ms a serial token. They now take a 16x64 tile with six stages, whose bits
  equal the other tiles'. On 18 Oct 2026 at `--parallel 4 --kv-dtype int8`, decode ran 1.042-1.071x faster on code
  and 1.048-1.074x on chat, and greedy replies stayed byte-equal.
- **Under `--parallel`, Qwen3.8 Flash Next sends a prompt's first token before its first drafts.** The copy index
  and up to six MTP draft steps ran first. Median time to first token at `--parallel 5` went from 2.32 to 2.09 s at
  4k, 19.01 to 18.09 s at 32k and 82.47 to 82.53 s at 131k on 18 Oct 2026, with the same tokens. The done line's
  prefill now includes the prompt's last pass.
- **GLM-5.3 Flash runs 40% fewer device operations a decode window.** Packed projections read and write rows in
  place, and decode skips group sums no kernel reads: 2,712 operations fell to 1,613 a one-row window. Decode ran
  0.6-1.2% faster in 4 of 4 cells on 18 Oct 2026, and served replies stayed identical. `TF_GLM_PACKED_COPIES=1`
  restores the copies.
- **Qwen3.8 Flash Next prompt chunks score sparse-attention blocks in a row-tiled CUDA kernel.** The Triton indexer
  read every pooled block key once per row, so its cost grew 1.6 ms a 2,048-row chunk per 1k tokens of context: 50 ms
  at 30k and an estimated 215 ms at 131k. `qsa_scores.cu` stages 64 blocks' keys and 32 rows' queries in shared
  memory once and repeats the Triton kernel's fp32 instruction order, so each score is the same fp32 word. Rows of
  8,192 blocks (32k keys) or more then select their blocks in tiles, with the same lists. Decode windows keep the
  Triton kernels. The kernel and the 8,192-block threshold are ported from MiaAI-Lab's Qwen3.8 Flash Next recipe,
  patches 0002 and 0005 (MIT licence), which build on the TensorFold contributors' indexer kernels.
- **Qwen3.8 Flash Next FP4-Local prompt chunks of 1,024+ rows run the routed experts in a shared-memory tile.** A
  CTA's four warps share an item's input rows through shared memory, and each decoded weight fragment serves up to
  four 16-row tiles on 64-pair items. The output bits equal the 16-pair kernel's, which decode and shorter chunks
  keep. MiaAI-Lab measured +13-15% cold prefill from this kernel in their Zig engine. The kernel is ported from
  MiaAI-Lab's Qwen3.8 Flash Next recipe, patch 0014 (MIT licence), which builds on the TensorFold contributors' expert
  kernels.
- **`run.sh` and the swap endpoint serve three more models.** `qwen3.8-flash-next-fp4` loads NVIDIA's Qwen3.8 Flash Next
  FP4-Local and `nemotron-3.5-bolt` loads Nemotron 3.5 Bolt with LiLiCorr drafts; `prepare.sh` fetches both at pinned
  revisions. The default stays Qwen3.8 Flash Next's EXL3 pack. `lfm2.5-24b-a2b` loads Liquid's LFM2.5-24B-A2B in block FP8.
- **`run.sh` and the swap endpoint serve Nemotron 3.5 Super VL.** `nemotron-3.5-super` runs upstream TensorFold's
  native 1.0.12 server on NVIDIA's NVFP4 checkpoint with `--precision checkpoint` at 131,072 tokens. It scored
  TrueScore 94.1 and planning 62.6 with thinking off, was ready in 44 s and left 40 GiB available (2026-10-18).
  `prepare.sh` fetches the checkpoint and the sha256-pinned release archive. `swap.py` takes a 404 from
  `/internal/persist` as a model without disk states. The default stays Qwen3.8 Flash Next's EXL3 pack.
- **A direct `run.sh <target>` under the swap endpoint no longer stalls the swap.** It held `run.lock` for the whole
  swap, while the swap's own `run.sh`, the process that loads the model, waited on that lock for up to 4,620 s and
  requests queued. Only the process that loads a model now takes the lock.
- **A reply that names another model's tool-call opener keeps its text and its calls.** Streamed text hid every
  family's opener, so a Qwen reply that wrote `<|tool_call>`, `<｜DSML｜tool_calls>` or `<|tool_call_start|>` in prose
  lost all text after it. The stream now hides the serving template's own opener, and Gemma 4's and DeepSeek-V4's
  only when their call payload follows. A Qwen or GLM reply that named `<|tool_call_start|>` also lost its real
  `<tool_call>` calls on the CUDA server.
- **`parallel_tool_calls: false` hides LFM2's, Gemma 4's and DeepSeek-V4's call markup.** The filter knew only
  XML-like envelopes, so these families streamed their calls as content after the first one.
- **A tool whose `parameters` is not an object no longer fails an LFM2 request.** The Pythonic parser raised after
  generation and the client got a 500. Keyword calls to such a tool now parse.
- **The CLI warns at startup on each `generation_config.json` sampling key it drops.** It reads `temperature`,
  `top_k`, `top_p`, `min_p` and `do_sample`. LFM2.5-24B-A2B sets `repetition_penalty` 1.05, which no sampler applies.
  Sampling is unchanged.
- **Non-streamed replies on kept connections no longer wait 40 ms.** Every app now sets TCP_NODELAY, which only the
  d1 app set before, so a reply's body no longer waits out the client's delayed ACK.
- **`TENSORFOLD_REQUEST_LOG` is 0600 even when the file already exists.** A log an older build created stayed 0644,
  so other users could read the prompts in it. A log the server cannot chmod is still written, with one warning.
- **d1-3B decision sidecar.** Liquid's d1-3B answers `/v1/systemone` and `/v1/decisions` (yes/no, choice, score) in 25.9 ms a question on the GB10; `D1=1` starts it beside every model but GLM on :30003.
- **Qwen writes only the kept states a restart resumes from.** Each slot's shortest state (its system block's end)
  and its longest go to disk, and the states between them stay in memory only. Each state skipped saves its 115.7 MB
  DeltaNet piece: at two such states a turn, a 30-turn conversation writes 6.9 GB less. After a restart, a
  regenerated or edited earlier turn resumes from the longest state on disk it extends and prefills the rest.
  `TENSORFOLD_QWEN_STATES_ALL=1` (`STATES_ALL=1` in `run.sh`) writes every kept state as before.
- **A turn's disk write copies and hashes only its new rows.** Qwen and GLM copied every block of a state off the GPU
  and hashed it before finding it on disk, so each turn hashed the whole conversation again. A state now names the
  full 256-row blocks that an earlier state of the same rows (its slot's on Qwen, the live caches' on GLM) wrote or
  read back. At Qwen's 18,304 bytes a token, a 30,000-token turn after a 29,000-token one copies and hashes 529 MB
  less. The files on disk are the same bytes.
- **Kept states on disk are pruned.** A state unused for 72 hours (`TENSORFOLD_<GLM|QWEN>_STATES_TTL_H`) is deleted, and so is
  an older build's or checkpoint's folder whose newest state is that old. `_STATES_GIB` now caps the whole folder:
  past it, older builds' folders go least recently used first, then the current build's oldest states. A folder
  used within the last hour is never deleted for size.
- **GLM-5.3 Flash writes a gate's cut into its live stream.** When a thinking budget or a loop gate cuts a reply,
  the cut's tokens join the running decode as forced drafts, so the reply is not prefilled again. Each cut's prefill
  fell from 6.5 to 6.9 s to 0.18 to 0.47 s on one DGX Spark on 17 Oct 2026. Replies with no cut keep their tokens.
  A single rank only; two ranks keep the old path.
- **Qwen3.8 Flash Next keeps prompt states on disk.** With `TENSORFOLD_QWEN_STATES`, a folder that `run.sh` mounts
  from the `tensorfold-states` volume (`STATES=0` turns it off), kept states of 1,024 tokens or more are written
  while no request runs, under `--parallel` and on one stream. A prompt whose disk state is a longer prefix than any
  kept in memory reads it back instead of prefilling it. At `--kv-dtype int8` a state takes 115.7 MB plus 18,304
  bytes a token: 298.7 MB at 10,000 tokens and 1,030.9 MB at 50,000. GLM's store now serves both models
  (`tensorfold.cuda.disk_states`), and `TENSORFOLD_QWEN_STATES_GIB` (64) caps Qwen's folder. Two ranks refuse to
  start with it set. Not yet measured on the GPU.
- **A swap writes the outgoing model's kept states to disk first.** `POST /internal/persist` writes every kept state
  not on disk yet and answers once they are there, at once when states stay in memory. `swap.py` sends it after the
  running requests finish and before `run.sh` stops the model, and waits up to `SWAP_PERSIST` seconds (120).
- **GLM-5.3 Flash resumes a shared history where its last user message starts.** A prompt now keeps a state at
  that point, so a request that sends the same history with another question resumes there. On 17 Oct 2026, five
  questions after one 6,059-token history each prefilled the whole prompt. A kept point is now a cut inside its
  prefill pass, so neither this state nor the system block's adds a pass. Replies keep their tokens.

## 0.8.0 (16 Oct 2026)

Measured on one DGX Spark on 16 Oct 2026.

- **GLM-5.3 Flash stops decoding when a reply is cut.** Its decode loops ignored a stop, so a thinking budget's cut
  and a client that left both decoded on to the model's own end token. A budget-cut reply that took 1,208.9 s now
  takes 111.5 s with the same tokens, and a client that leaves frees the GPU 2 s later instead of about 13 minutes.
  Two ranks still decode to the end, because rank 1 cannot hear the stop.
- **GLM keeps prompt states on disk.** With `TENSORFOLD_GLM_STATES`, a folder that `run.sh` mounts as the
  `tensorfold-states` volume (`STATES=0` turns it off), kept states of 1,024 tokens or more are written while no
  request runs. A conversation's next turn after a swap or restart reads its state back. A turn of 11,735 tokens
  resumed 7,445 of them from disk in 0.31 s, and its prefill took 13.9 s instead of 38.0 s, with the cold reply's
  tokens. Every piece is checked against its SHA-256, blocks two states share are stored once, and
  `TENSORFOLD_GLM_STATES_GIB` (64) caps the folder.
- **GLM prefills each reply in the background for the next turn.** After a chat reply, the next turn's shared
  prompt is prefilled once the engine has idled for 0.15 s, and a request that arrives stops the pass within a
  256-row chunk. Over an 8-turn agent session, prefill fell from 5.51 s to 4.77 s with the same replies.
  `TENSORFOLD_WARM_REPLIES=0` turns it off.
- **GLM tool calls the model wrote slightly wrong are calls.** A lost `<arg_key>` is put back. A call that the end
  token cut off before `</tool_call>` is closed when the closed call parses strictly.
- **A later turn encodes only its new text.** On a 58,418-token Qwen3.8 Flash Next prompt, encoding fell from
  52.8 ms to 2.5 ms, and on a 38,030-token GLM prompt from 42.2 ms to 2.5 ms.
- **`GET /v1/models` lists each model's reasoning efforts:** `xhigh, medium, low, none` for Qwen3.8 Flash Next and
  `max, high, low` for GLM-5.3 Flash.
- **The think-loop detector is on.** It closes a think block that repeats itself (`TENSORFOLD_THINK_LOOP=0` turns
  it off). On 183 saved reasoning blocks it closed the 4 true loops and nothing else.
- `/v1/responses` accepts OpenAI's `include` values. A streamed `/v1/messages` reply on the CUDA server opens with
  the prompt's size.
- A bare `./run.sh` starts the swap endpoint with Qwen loaded first, and GLM serves with an 8,000-token thinking
  budget.
- The CPU suite passes on Linux: 4,413 passed and 0 failed, where 129 failed and 11 errored before. Tests that need
  Apple's MLX now skip where it is not installed.

## 0.7.0 (14 Oct 2026)

The fork's first release: 90 commits on upstream's frozen `python-0.6` branch.

- **Two scripts from a clone to a server.** `prepare.sh` downloads Qwen3.8 Flash Next, Clef-Flash and GLM-5.3 Flash at
  pinned revisions. `run.sh` serves either model with the measured defaults, and `run.sh swap` starts `swap.py`, one
  endpoint that loads the model a request names. A switch takes 21 to 24 s.
- **A thinking guard on the CUDA server.** `--thinking-guard URL` asks a decision model (Clef) whether the reasoning so
  far holds a complete derivation, at most once every 128 reasoning tokens, and its yes closes the think block. A
  reply's checks share one decision session, which the reply frees when it ends.
- **Clef decision models on CUDA.** `/v1/decisions` and `/v1/systemone` answer from a decision model's joint schema
  head, from bf16 or quantized EXL3 packs.
- **GLM-5.3 Flash serves the Sushi-experts hybrid**, which `prepare.sh` assembles: stacked routed experts at 2.25 and
  2.5 bits beside 6-bit group-128 dense weights, with copy drafts and a DFlash2 draft model.
- **`continue_final_message`** continues the last assistant turn.
- The serving image installs its dependencies at pinned versions (`run-constraints.txt`).

## 0.6.6 (6 Oct 2026)

- **`--name-priority ID=background` on the CUDA server.** A request that names that served id (`--name` or an
  `--alias`) and sends no `priority` of its own is served as `priority: "background"`, so it yields to foreground
  requests. A request's own `priority` always wins. This suits clients that can choose a model id but cannot add a
  field to the request, such as batch extractors. On one DGX Spark, a foreground request behind four background ones
  got its first token in 0.2 s instead of 21 s, with replies unchanged (#445). Thanks to @philip-pentatonic.

## 0.6.5 (3 Oct 2026)

- **Qwen3.6-35B-A3B drafts with its own MTP layer on Macs,** as on CUDA. Chains of up to four drafts are verified in
  the lane rounds, alone or with other streams, and each round's depth comes from the Mac's measured costs, with plain
  rounds where drafts do not pay. Replies equal `"draft": false`. On an M3 Ultra it decodes 1.5-2.1x `--no-drafts` on
  short prompts, thinking on or off, and 1.3x at a 28,400-token prompt with the same time to first token: 1.5-1.7x
  mlx-vlm 0.7.4 with its MTP drafter. DFlash v1 stays available with `--drafter z-lab/Qwen3.6-35B-A3B-DFlash`.
- **Nemotron on CUDA drafts as deep as its rows pay for.** The MTP head drafts up to 15 levels, one CUDA graph each,
  and a chain stops where the next verify row would cost more time than its draft is expected to save. Window and
  level costs are measured at startup on each GPU. Against 0.6.4's default this decodes about 6% faster on one DGX
  Spark and on two, and 7% faster on an RTX PRO 6000, with replies equal to `"draft": false`. `--mtp-confidence` sets
  a fixed floor instead.
- **Nemotron verify windows on M5 Macs read each routed expert once from two rows** (eight before). One stream decodes
  1-3% faster at three to five lanes, with the same tokens.
- **API keys on both servers:** `--api-key` (repeatable), `--api-key-file` (one key, or `label: key`, a line; reread on
  `SIGHUP`) or `TENSORFOLD_API_KEY`. Requests send `Authorization: Bearer` or `x-api-key`. `/health` stays open;
  `/metrics` needs a key unless `--metrics-open`.
- **Thinking stays the chat template's default, and the server says so:** one startup line names `--no-thinking`, and
  a reply that reaches `max_tokens` before it leaves its think block (empty `content`, all `reasoning_content`) gets a
  warning line.
- The test suite collects on Macs that have PyTorch but not Triton.

## 0.6.4 (3 Oct 2026)

- **Flash Next on two DGX Sparks serves concurrent requests.** `--parallel N` with two CUDA ranks runs every stream
  in shared lane rounds, and drafted replies still equal one-token decoding (#141, #180, #219, closes #123). The two
  ranks now share one communicator interface, so a faster transport can plug in without touching the engines.
  Thanks to @BHCC2025, @jschmied, @plotarmordev and @jayleaton.
- **Startup memory on Macs:** prompt chunks are probed smallest first, and a larger probe runs only when its worst
  case fits the memory budget (#271). Thanks to @boxabirds for the report.
- **`tensorfold plan`** prints the model and context budget before any weights load (#281), and both `/metrics`
  routes report the process memory footprint (#277). Thanks to @akol1.
- Flash Next on CUDA builds its extensions before loading weights (#202) and gathers prompt n-gram rows before
  waiting on earlier copies (#201). Thanks to @mcclanahanaman.
- Flash Next on CUDA rereads EXL3 n-gram tables after warm-up and pins their page runs (#254). Thanks to
  @grearjake-star.
- `--decode-share` takes effect on Flash Next CUDA: shared prompt rows are sized from completed stand-alone passes
  (#248, closes #230). Thanks to @simon-lin88.
- CUDA tree attention folds its partial sums in fp32 groups. Precision is unchanged, but long replies can differ
  from 0.6.3 in the last bits (#268). Thanks to @Arminova.
- Flash Next on CUDA refuses cards below sm_120 at startup, before loading weights, and its CUDA tests skip there
  (#261). Thanks to @mcclanahanaman for the report.
- `docs/recipes/README.md` lists the minimum card and Mac memory for each family (#139). Thanks to @tomByrer for
  asking.
- Benchmark helpers fail early on Python below 3.11 (#276). Thanks to @akol1.
- Tests collect without the optional MLX or terminal-interface dependencies (#288), and the docs say `--alias`
  works on the CUDA server too (#289). Thanks to @plotarmordev.

## 0.6.3 (2 Oct 2026)

- **Nemotron on M5 Macs: copied text verifies up to 64 tokens a round.** A lone stream's copy window grows from 16 to
  64 rows while each lands whole, a window attends in one call, and wide windows keep their Mamba states every 8th
  row. On an M5 Max, one stream editing code decodes about 1.4x faster (550 to 760 tok/s, and up to 1,000 on a cool
  machine), prose and code writing gain 1.6-3.3%, and drafted replies still equal one-token decoding.
- **Anthropic Messages API.** `/v1/messages` and `count_tokens` on the Mac and CUDA servers, with streaming, tools,
  thinking and cache usage (#223, closes #168). Thanks to @kky42.
- **Control Room.** `tensorfold service` runs a model as a launchd service, and `tensorfold tui` shows its decode and
  prefill speed and its connections live.
- **Flash Next on Macs before M5:** `TF_FLASH_DENSE=matrix` runs every dense projection on the matrix units, and the
  fused DeltaNet stack uses the matrix kernel by default (#149). Thanks to @gilby.
- **Vision:** `--vision-offload` keeps the CUDA image tower in host RAM between images (#187, closes #185); image
  parts are accepted inside tool results (#235); `--vision-image-tokens` lets many images share a larger budget
  (#239); Flash Next on CUDA takes video (#240). Thanks to @barelyworkingcode and @MiaAI-Lab.
- **CUDA:** `/v1/decisions` on Flash Next scores labels from the prompt's last logits, the questions filling in one
  pass (#232); `TENSORFOLD_PREFILL_ROWS` sets the prompt piece rows (#238); NVFP4 and FP8 prompt rows add a tile's K
  slices in one block, with the same bits (#242); `TENSORFOLD_MEMORY_RESERVE_GIB` moves the memory floor the startup
  keeps free, by default a tenth of the pool and at least 4 GiB as before (#165); Flash Next's chain kernel takes
  5-17% less time at 2 to 8 rows, with the same bits. Thanks to @Mirrdhyn, @MiaAI-Lab, @jschmied and @eleqtrizit.
- **Server:** chunked request bodies are decoded before JSON parsing (#244); `/tokenize` and `/detokenize` carry
  vLLM's fields (#237); `chat_template_kwargs.thinking` is heard as `enable_thinking`, and GLM-5.3 keeps earlier
  turns' reasoning (#236); streaming usage gets its own chunk when `stream_options.include_usage` asks for it (#216);
  malformed tool-call history renders safely (#233); `/metrics` times each request's decode (#269); `/health` carries
  the live decode and prefill speed. Thanks to @JordiPosthumus, @MiaAI-Lab, @salmanarshad321 and @sxuff.
- **Fixes:** an EXL3 layer with no bias no longer faults in the split-K reduction (#186); an 8-bit `lm_head` keeps its
  format in Qwen3.6's MTP draft head on CUDA (#270); a lone Flash Next stream's cache growth on CUDA stays inside the
  explicit memory budget; two ranks refuse to start with different prompt rows. Thanks to @barelyworkingcode and
  @BHCC2025.
- **Models moved to the TensorFold Hugging Face org.** `Vontra/<name>` ids redirect, and the tree now names
  `TensorFold/<name>`.
- **Contributing.** `CONTRIBUTING.md` says what a pull request needs to land and how it lands, and new pull requests
  open with a receipt template.

## 0.6.2 (2 Oct 2026)

- **Flash Next on Macs at 64k-128k.** On an M3 Ultra, one stream runs 1.2-3.4% faster at 64k and 3.9-5.5% at 128k,
  with the same tokens: a window's n-gram ids are hashed on the GPU, and the chain's first step is built while the
  GPU verifies.
- **27B with several streams on CUDA.** The GDN tree kernel takes 8-35% less time with the same bits. On an RTX PRO
  6000 at its 250 W limit, 4 and 8 streams of the NVFP4 27B decode 1.1-4.2% faster.
- **Fixes:** the config check accepts the FP8 n-gram table in NVIDIA's MIXED_PRECISION Flash Next export; GLM-5.3
  on CUDA counts its drafts in `/health`, `/metrics` and replies, and names a mixed-bit EXL3 checkpoint when it
  refuses one; a client that leaves is noticed past file descriptor 1023; the CUDA server prints a line a request, as
  the Mac server does; a failed snapshot write no longer leaves its partial file; Gemma 4's QKV kernel reserves its
  1024 threads for M1, M2 and macOS VMs, and a VM's GPU is no longer taken for an M5.

## 0.6.1 (1 Oct 2026)

- **NVFP4 checkpoints in their own math.** `nvidia/Qwen3.8-27B-NVFP4` runs the 4-bit activations its checkpoint
  names, as vLLM does; `--precision full` runs 16-bit activations against the same weights. On an RTX PRO 6000 at its
  250 W limit, one stream decodes 1.4-2.0x vLLM and prompts fill at 0.95-0.97x its speed.
- **Waiting prompts fill together on CUDA.** With `--parallel`, prompts that arrive together now share one prefill
  forward instead of filling one a round: on an RTX PRO 6000 at its 250 W limit, 8 streams of the 27B run 1.14-1.36x
  faster and the slowest first token comes in 0.05-0.10 s instead of 0.4-0.8 s (1.6 s to 0.15 s on a DGX Spark), with
  the same replies.
- **More 27B tokens with several streams on CUDA.** Streams plan on their measured round cost, and wider lane blocks
  on RTX PRO and RTX 50 cards add 4-8% at 8 streams, with the same tokens.
- **Flash Next on Macs at long context.** One stream runs up to 9.6% faster on code at 64k and 10.2% on chat at 128k
  on an M3 Ultra, with the same tokens.
- **`/v1/decisions`** scores a choice, a score or a yes/no from the next-token logits, on the shared prompt lanes.
- **Flash Next on CUDA:** image input, forks that resume from their shared prefix, shared system prompts copied
  instead of filled again, and short prompts admitted while a long one fills.
- **RTX cards without Docker:** pip alone installs and builds the CUDA kernels. Native Windows is in as an
  experimental host layer, not yet run on Windows hardware.
- **Fixes:** a refused request no longer breaks the next one on its connection; Gemma 4 thought blocks stay out of
  replies with thinking off; an unnamed reasoning effort goes to the nearest named level; mlx-lm 0.32 support.

## 0.6.0 (30 Sep 2026)

- **RTX 40 cards.** CUDA now runs on compute capability 8.9 (Ada). On one RTX 4090 the 27B serves with DFlash2 in a
  40,182-token window, exact: drafted replies equal serial ones, and a resume or resend gives a fresh run's reply.
  Prompts fill at 2.4-2.6k tok/s from 2k to 32k tokens, and replies decode at 64-86 tok/s. On one GPU the 27B's kept
  prompt states give way, oldest first, when a live reply needs the room, so admission counts one live window.
- **Prompts fill inside the decode rounds.** With `--parallel` on CUDA, Flash Next prefills a queued prompt in the
  same forward as the live replies instead of stopping them: on one DGX Spark, first tokens came 2.8-3.1x sooner than
  on 0.5.0. On Macs several prompts fill side by side, the fewest tokens left first: on an M3 Ultra, short requests
  queued behind a long prompt got their first token in a median 9.9 s instead of 113 s (the slowest 11.7 s, not 130).
- **Conversations resume on more engines.** An identical resend or the next thinking turn now resumes from the kept
  prompt state on Flash Next, Qwen3.6, Nemotron and GLM-5.3 on CUDA, as the 27B did, with a fresh run's reply: an
  18.7k-token Flash Next resend went from 8.3 s to 0.08 s. On Macs the prompt cache keeps each conversation's newest
  checkpoint and grows into memory the model leaves idle.
- **CUDA prompts run at bf16 by default.** Against an fp32 reference the 27B's prompt rows are 20x closer than with
  FP8 (KL 0.0031 against 0.0624). `--prefill-fp8` keeps 0.5.0's faster FP8 prompts for those who want them.
- **Tool calls for agents.** The CUDA server streams tool-call arguments as the model writes them (the longest
  silence in a long call fell from about 30 s to half a second), Python-spelled values like `False` and `None`
  decode to their schema types, Gemma 4's bare tool calls parse (#121), and a prompt past the context window gets
  OpenAI's `context_length_exceeded`, so clients compact instead of retrying.
- **More checkpoints.** GLM-5.3 on Macs reads 8-bit and Q8_0 GGUF checkpoints and takes images, and has an opt-in
  float32 activation mode (bf16 stays the default). On Macs, Flash Next loads oMLX's oQ checkpoints with scaled
  n-gram tables; on CUDA it reads consolidated EXL3 tables and block-scaled FP8 linears.
- **Faster.** Flash Next NVFP4 decodes 4.9-7.1% faster and fills prompts 15-16% faster at 2k-16k, bit-identical. On an
  M5 Ultra the 27B with DFlash2 on an oQ4e checkpoint went from 33 to 131-160 tok/s. Before M5, a lone stream's copy
  windows widen to 128 rows (an M3 Ultra edit ran 190 -> 233 tok/s), and Flash Next's concurrent rounds use the matrix
  units. GLM-5.3's DFlash2 reads only its sliding window: 8% faster at 52k, and 3.8 GiB lighter a rank on two Sparks.
- **Operations.** Prometheus `/metrics` on both servers, `TENSORFOLD_MEMORY_RESERVE_GIB` for the CUDA startup
  reserve, `--checkpoint-slots` for the 27B's concurrent decoder on CUDA, and an idle GLM rank no longer spins.
- **Apache-2.0.** TensorFold is licensed under the Apache License 2.0 from this release, which adds an explicit patent
  grant from contributors. Releases up to 0.5.0 stay MIT, and code written before 0.6.0 keeps its MIT notice in
  `LICENSES/MIT.txt`.
- **Community pull requests.**
  - Resumed resends and thinking turns on Flash Next (#124). Thanks to @benthecarman, and to @Arminova for the
    GB10 measurements and the third-resend test.
  - Streamed tool-call arguments on CUDA (#114), `--alias` on CUDA (#111) and Python-spelled tool parameters
    (#135). Thanks to @olexale, @philip-pentatonic and @outcastofmusic.
  - GLM-5.3 on Macs: image input (#101), 8-bit and Q8_0 GGUF checkpoints (#119), float32 activations (#118) and
    the backbone wiring notes (#120). Thanks to @mgoldwasser and @feni6.
  - GLM-5.3 on two Sparks: lighter prompt buffers, the EXL3 estimate, the MTP setting, the idle rank and DFlash2's
    ring (#128, #129, #131, #132, #134), visible-pool selection (#140), and the CUDA startup reserve setting (#133).
    Thanks to @MiaAI-Lab and @mikolaj92.
  - Flash Next: scaled n-gram tables (#148, reported in #142) and the M5 draft head fix (#147), consolidated EXL3
    tables (#145), block-scaled FP8 (#126) and the NVFP4 expert speedups (#102, #105). Thanks to @gilby,
    @cwschroeder, @shantanugoel, @jschmied and @tournierjc.
  - On M5 Macs the 27B fuses the projections of 4-bit group-32 checkpoints such as oQ4e too (#164): four streams went
    from 315-320 to 332-334 tok/s on an M5 Ultra, with the same bits. Thanks to @gilby.
  - `--checkpoint-slots` (#125), and the DFlash2 drafter's admitted size (#112, from @jkuepker's ROCm work). Thanks
    to @nood-co1 and @jkuepker.

## 0.5.0 (29 Sep 2026)

- **OpenAI's Responses API on both servers.** `/v1/responses` runs as a chat completion: every response has its chat
  completion's token SHA and prompt tokens, and a tool round trip gives the same reply through `previous_response_id`,
  the turn resent whole, or chat. A second turn resumes from the cache.
- **Long context on Sparks, the same bits as 0.3.6.3.** The 27B's attention reads each key chunk once for a round's
  rows, with 16-byte loads, and prompt attention runs in its own CUDA kernel. On one Spark (MLX 4-bit + DFlash2):
  decode at 128k 18.4 -> 38.9 tok/s, at 96k 23.6 -> 45.9; cold prefill at 128k 860 -> 1,173 tok/s and at 255k
  545 -> 809. On the same NVFP4 weights, prefill runs 1.16-1.27x vLLM at every depth from 32k to 255k.
- **The CUDA server reads requests as the Mac server does.** `reasoning_effort` and `thinking_budget`, usage with the
  cached prompt tokens in every reply (streamed ones too), typed tool arguments, `min_p` on both backends,
  `ignore_eos` on Flash Next and Nemotron, and `top_k` 0 drawing the whole nucleus on two GPUs as on one. Thinking
  uses the template's own default effort on both servers.
- **`priority: background` on CUDA.** A background request yields to foreground ones and replays from its prompt,
  so its reply still equals its solo run. Under `--parallel`, the 27B and Qwen3.6 prefill a background prompt 1,024
  rows a step (measured waits in docs/api.md).
- **Community pull requests.**
  - Faster CUDA startup and model loading (#82). Thanks to @pmeenan.
  - Qwen3.6-35B-A3B serves `--parallel N` on CUDA, each reply equal to its solo run (#84), and `response_format`
    JSON schemas on the 27B, exact under drafts (#80). Thanks to @philip-pentatonic.
  - `/health` publishes live token totals (#79). Thanks to @MiaAI-Lab.
  - The 27B's concurrent drafter keeps no stale context after a prefill step (#92). Thanks to @nood-co1.
  - Flash Next lists its sparse-attention blocks past 131,072 keys in tiles, the same lists (#93). Thanks to
    @MovieMaker93.

## 0.4.0 (29 Sep 2026)

- **oQ formats and MLX 8-bit at 4-bit speed on M1-M4.** 5-, 6- and 8-bit linears now run on the matrix units with the
  same exactness. Qwen3.8-27B at oQ4e has half the KL against bf16 of MLX's 4-bit for 6% more bytes. On an M3 Ultra
  it now verifies 8-row windows in 31.9 ms instead of 40.8, within 1-5% of the 4-bit at every width. Served with
  DFlash2 drafts, sampled code runs 14% faster, chat 5-7%, and greedy code is level. The 5- and 6-bit layers use the
  matrix chain's arithmetic now, so replies can differ from 0.3.x's by a token here and there, and still equal their
  own `"draft": false` replies.
- **More streams on Macs.** A stream holds memory for its next 2,048 tokens, not its whole reply. A shared round's
  working memory is charged to the streams that share it. On a 64 GB Mac the 27B serves 16 streams at 32k contexts,
  where 0.3.x served 4-9. When memory runs short, kept prompts go first, then the newest streams wait, then the
  newest ends with an error that names `--parallel`.
- **Prompts inside the promised window are admitted and kept (#95).**
  - A finished request's rollback rows are released before the next prompt is sized.
  - The startup line counts the probe round once: "0 streams of 8,192 tokens fit" became 13 with the reporter's
    flags.
  - The same flags give the same window on every start.

  Thanks to @benwilson.
- **Bonsai on Macs short of memory for the full widening** now widens as many layers as fit (60 of 64 at 25.2 GiB).
  Code runs 55 -> 78 tok/s on an M3 Ultra at the #94 reporter's budget. Thanks to @MESevenJourney.
- **Flash Next on M1-M4** runs 2-7% faster, drafted and serial, on an M3 Ultra.
  - The attention gate runs in the merge kernel, the PLE layer and router are fused, and chained drafts queue as
    they're built.
  - From two rows, the 4-bit dots skip the int-to-float convert (on M3 and M4 through half-precision nibbles), so
    windows of 3-16 rows cost 3-4% less with the same bits.
- **Flash Next's 2-8-bit and mixed checkpoints on Macs.** oQ4, oQ4e and oQ5e, and MLX 6- and 8-bit checkpoints,
  load and serve, each module in its checkpoint's own format. Before, a mixed checkpoint with a 4-bit base passed
  `tensorfold info` and then failed to load. 4-bit weights in groups of 32 keep their kernels. Other widths run new
  kernels whose rows keep their bits at any row count, so drafted replies still equal `"draft": false`.
- **GLM-5.3 oQ4 loads as downloaded.** Its config lists 46 `mlp_layer_types` for 45 layers (the MTP layer too), and
  transformers refused it, so the tokenizer didn't load. TensorFold now reads it as is.
- **A live line under `tensorfold serve` on Macs.** In a terminal, one line under the log shows open connections and
  decode and prefill tok/s, redrawn in place. Log files see nothing new, and `TENSORFOLD_NO_LIVE=1` turns it off.
- **MLX 0.32.3 (#88).**
  - TensorFold runs on MLX 0.32.2 and 0.32.3, and a fresh install gets 0.32.3. Output is the same bit for bit on
    both.
  - SSD expert streaming builds its extension with the nanobind each MLX was built with (the `ssd` extra brings it).
  - A prompt kernel that doesn't build prints a warning naming the MLX version and the fix, and
    `TF_REQUIRE_KERNELS=1` stops at startup instead.
- **DeepSeek-V4-Flash draft heads on Hugging Face.** `Vontra/DeepSeek-V4-Flash-DSpark-MLX` (the default once pulled)
  and `Vontra/DeepSeek-V4-Flash-MTP-MLX`, converted from DeepSeek's MIT releases. A head is a folder holding
  `model.safetensors` and a `config.json` that names it.
- **Fixes.**
  - Object and array tool arguments that the model leaves one closing bracket short are closed, and kept if they
    then match the schema (#87).
  - Qwen3.5 and Qwen3.6 chat templates get the same resume points as Qwen3.8, so a second turn reuses the first
    (#83). Thanks to @philip-pentatonic.
  - A prompt or image that can't fit even alone no longer evicts kept prompts first.
- **Correction to 0.3.6.3's notes.** Nemotron's chat decode on the M3 Ultra wasn't 2% slower. It spreads about
  ±2.5% between server starts, even at a fixed draft depth.

## 0.3.7 (29 Sep 2026)

- **Nemotron on Macs serves concurrent requests again.** 0.3.6.3 kept one draft slot for all of a server's streams,
  so several Nemotron requests at once could fail with HTTP 500 (5 of 6 in our test on an M3 Ultra). Each stream now
  keeps its own: six requests at once all finish, and each reply equals the same request sent alone.
- **Qwen3.8-27B on M1-M4 serves 9, 17 or 25 streams at once.** A round whose last group of recurrent streams held
  one stream built a kernel Metal refused, and every stream in that round failed. That group now builds like the
  others; rounds of 2-8 streams run the same kernels as before.
- Versions have three parts from here on.

## 0.3.6.3 (29 Sep 2026)

- **Images in, on Macs and Sparks.** `--vision` lets Qwen3.8-27B read up to four images a request, as data URLs or,
  with `--vision-urls`, HTTPS links. Image replies keep drafting and equal `"draft": false` ones (77.6 against 37.3
  tok/s serial on an M3 Ultra), and the first token comes as fast as mlx-vlm's. Thanks to @di37 for HTTPS-only
  fetching, bounded image preparation and redacted request logs (#64).
- **DeepSeek-V4-Flash on a 256 GB Mac.** The new `deepseek_v4` family serves `mlx-community/DeepSeek-V4-Flash-4bit`
  on the lane engine with DSpark or MTP drafts converted from DeepSeek's releases, and replies equal `"draft": false`
  ones. On an M3 Ultra it decodes 1.7-3.1x and reads prompts 1.8-2.0x as fast as mlx-lm PR #1797's server. Thanks to
  @jeffpeng3 (#14).
- **NVFP4 checkpoints on CUDA, as published.** Flash Next's NVFP4 exports (local-inference-lab's and RadixArk's)
  and NVIDIA's Qwen3.8-27B NVFP4 load through `tensorfold serve` and stay exact: drafted replies equal `"draft": false`
  ones, resumed prompts equal fresh ones, and 84 of 84 concurrent streams equal their solo runs. The experts read
  their routing on the GPU, so CUDA graphs replay any routing. On one Spark, Flash Next NVFP4 decodes 1.13-1.52x vLLM
  on the same checkpoint. Two ranks, `--ple-on-ssd` and images on NVFP4 checkpoints stop at startup with a message
  until they're qualified. Thanks to @tournierjc for the reader (#67).
- **Ternary Bonsai 2 27B** (prism-ml's 2-bit pack) serves on the lane engine with Qwen3.8-27B's DFlash2 drafts,
  exact. Against mlx_lm running the pack's own runtime on an M5 Max: decode 3.7-5.8x on code and 1.7-2.2x on chat,
  prompts 1.4-1.7x. Thanks to @gprot42 (#18).
- **CUDA server work from @nood-co1:** stop strings on every CUDA engine and `ignore_eos` on the 27B (#63);
  malformed requests get a 400, and failed ones a 500 or a stream error event (#61); a silent start explains itself
  with extension-build progress and stale-lock notes, and `kill -USR1 <pid>` prints every thread's stack, at start or
  while serving (#62); the 27B keeps its prompt cache entry one token before the prompt's end, so the next chat turn
  resumes from it (#65).
- **Replies keep decoding while long prompts prefill on Macs.** A prompt now fills one planned chunk at a time and
  running replies take rounds between its chunks, for `--decode-share` of each chunk's time (default 0.25, about a
  fifth of the time; 0 prefills whole prompts first, as before); every reply still equals its solo run. On an M3
  Ultra, a reply's longest pause while three 17K-token prompts arrive fell from 164 s to 7 s, and a request alone is
  unchanged. Thanks to @benwilson (#72).
- **Long conversations stay warm on Macs.** A checkpoint that can't fit no longer evicts the others first, a resumed
  turn no longer holds the stored prefix it copied, and the 27B's DFlash2 prompt taps take 64 KB a token instead of
  114. On a 64 GB budget (emulated on an M3 Ultra), one conversation grew to 143K tokens and each turn resumed in
  38-46 s, where 0.3.6.2 prefilled every turn past about 100K from the start. Startup names the longest request
  whose prompt is kept. Thanks to @sanjaibalajee (#74), and to @benwilson for the report and his
  64 GB measurements, now in the README labelled 0.3.5.1 (#71, #70).
- **Qwen3.6 on CUDA keeps serving past 8,192 rows** with expandable allocator segments: its graphs now capture into a
  new pool after the buffers grow, where every later request failed. Thanks to @philip-pentatonic (#78).
- **Typed tool arguments on CUDA:** a Qwen tool call's array, object, number and boolean parameters arrive as JSON
  values, as on the Mac. Thanks to @MiaAI-Lab (#75).
- **Flash Next reads a prompt chunk's n-gram rows on 16 threads,** same bytes, so prompt times vary less when the
  tables are not all in the page cache. Thanks to @MovieMaker93 (#73).
- **On M1-M4, the MoE prompt matmuls give each GPU tile one expert's rows,** the scheduling idea of MLX's gather_mm
  change (ml-explore/mlx#4567), written for 4-bit gathers. Same bits. On an M3 Ultra, Flash Next's prompts run 2-4%
  faster (1.02-1.20x oMLX's) and GLM-5.3's 3.4-3.8% faster (1.08-1.11x mlx-vlm's at 8k-32k).
- **Flash Next prompts on M1-M4:** the block scores run as one batched matmul, the GQA kernel scores two query heads
  a simdgroup and the top-512 selection finds its cuts with a simdgroup scan. Same bits, about 1% faster at 16k-64k;
  on an M3 Ultra it is level with oMLX at 32k and 64k.
- **MLX stays at 0.32.2 for now.** MLX 0.32.3 changed a kernel our prompt kernels build on, so fresh installs fell
  back to slower prompts with one log line; the next release follows the new kernel. Thanks to @ecohash-co (#88).

## 0.3.6.2 (28 Sep 2026)

- **EXL3 replies stop at the end of the turn.** Flash Next and 27B EXL3 packs list `<|im_end|>` only in
  `generation_config.json`, so replies ran past their turn and leaked tool calls and think tags. The CUDA engine now
  reads that file too. Thanks to @vcruz305 (#69).
- **pip installs serve 27B EXL3 packs.** The package was missing the 27B's CUDA sources; a test now checks that every
  CUDA source ships. Thanks to @taussoe (#66).
- **A quantized KV cache for Flash Next on CUDA.** `--kv-dtype int8` or `int4` holds about 1.7x or 2.6x the default
  window in the same memory, and drafted replies still equal serial ones. `--mtp-confidence` sets where MTP chains
  stop. Thanks to @vcruz305 (#47).
- **Flash Next on CUDA reaches the first token sooner.** The head runs on a prompt's final chunk only, and the prompt
  kernels load at startup, so the first 2k prompt takes 1.26 s instead of 1.79 s. Thanks to @MovieMaker93 (#40).
- **GLM on two Sparks holds 256k tokens** with a latent attention cache; its next-token loss is within 0.001 nats of
  the per-head cache. Thanks to @taussoe (#54).
- **Mixed-bit Qwen checkpoints** (4-bit with some 5- and 6-bit layers, such as oQ4) load on every lane backend,
  exact, with new row kernels for 2- to 8-bit weights. On an M3 Ultra, oQ4 27B decodes 114-120 tok/s on code and
  59-61 on chat, against mlx_lm's 34-36.
- **Concurrent 27B on CUDA:** `--parallel 16` serves 161.7 tok/s on one Spark in 25.4 GiB, each reply equal to its
  solo run (#38). **Qwen3.6-35B-A3B on CUDA,** exact: decode 1.36-1.49x vLLM with MTP, prompts 1.21-1.37x (#45).
- **Gemma 4 drafts (opt-in):** `--drafter z-lab/gemma-4-26B-A4B-it-DFlash` decodes 1.3-2.1x mlx_lm on an M3 Ultra,
  exact.
- **Tool calls:** `tool_choice: "required"` and a named tool are enforced on both servers (#52), and a complete tool
  call inside an unclosed think block comes back as a tool call (#60).
- **Conversations come back warm on Macs.** `--spill-gib N` writes a conversation pushed out of the prompt cache
  to disk, up to N GiB, and reads it back when the conversation returns. On a 48 GB budget a 35k-token
  conversation came back in 0.27 s on an M5 Max instead of 75 s, with the same reply. Off by default;
  `--checkpoint-slots` sets how many conversations stay in memory. Thanks to @gilby (#68, #55).
- **Memory:** `TENSORFOLD_MEMORY_LIMIT_GB` raises the budget above the default share, and Flash Next's memory check
  counts its host-mapped n-gram tables, so it starts on a 128 GB Mac. Thanks to @Chedrian07 (#49, #50).
- **CUDA server fixes from @nood-co1:** an abandoned request stops within a round (#57), keys and values stay within
  the admitted window (#58), and a failed admission no longer stops the scheduler (#59).
- **M1-M4:** a prompt split into parts attends exactly as it does in one piece at every length; two 8,192-key cases
  rounded differently in 0.3.6.

## 0.3.6.1 (28 Sep 2026)

- **CUDA builds inside NVIDIA's containers again.** Their `TORCH_CUDA_ARCH_LIST` names every architecture back to
  sm_80, so the kernels' thread-block clusters and FP8 MMA failed to compile for GPUs that lack them. Every extension
  now builds for the GPU that is present, and a GPU older than compute capability 9.0 gets a clear message. Thanks to
  @ss-cong for the report and the exact errors (#56).

## 0.3.6 (28 Sep 2026)

- **GLM-5.3-Flash on Macs** with 256 GB, drafted replies equal to serial ones. Prompts process at or above mlx-vlm
  from 2k to 32k tokens on an M3 Ultra, and tool calls parse in both servers. Thanks to @chadhurley25075-png (#9,
  #39) and @jeidbugs404 (#35).
- **Gemma 4 26B-A4B on the lanes,** exact at every width, with prompts at or above mlx_lm from 2k to 64k tokens on
  an M3 Ultra. Thanks to @cshintov (#10).
- **Bigger models on smaller Macs.** `--ple-on-ssd` reads Flash Next's n-gram tables from disk, so a 128 GB Mac holds
  it (#16). `--ssd-experts GIB` streams routed experts from the checkpoint into a GPU pool of that size, so Flash Next
  fits a 64 GB Mac and GLM a 128 GB one. Replies are the resident model's tokens; decode runs at 0.31-0.39x resident
  speed for Flash Next and 0.13-0.17x for GLM (measured on an M3 Ultra; `pip install "tensorfold[ssd]"` first) (#17).
- **EXL3 checkpoints on CUDA (experimental):** Qwen3.8-27B and Flash Next packs from turboderp, exact on the lanes.
  Decode runs 1.6-3.6x vLLM with MTP; prompt processing is about half the MLX checkpoints' speed for now, and the
  fix is next. Thanks to @vcruz305 (#42).
- **Faster prompts.** Flash Next sizes its prompt chunks to the memory it has, Nemotron takes up to 8,192 tokens a
  chunk on M5 GPUs, and the weights stay wired while a server runs.
- **Fixes:** GLM on two Sparks answered "!" past about 2,000 prompt tokens, and EXL3 GLM prompts past 128 tokens
  failed (#53). A reply that isn't a tool call comes back as content, not an HTTP 500 (#51). The server hands MLX's
  freed buffers back when it goes idle (@kingjamez, #44).
- **MLX 0.32.2 or newer** is required on Macs.
- **What's new after an update:** `tensorfold update` prints these notes when it finishes.
- **Known:** replies to prompts longer than one prompt chunk can differ between machines with different memory,
  because the chunk size follows the memory budget. Within one server, drafted replies always equal serial ones and
  resumed prompts equal fresh ones.

## 0.3.5.1 (28 Sep 2026)

- Qwen3.8-27B loads on M1 and M2 Macs again. Kernels there fit Metal's per-kernel thread limit, with the same sums in
  the same order, so drafted output still equals serial output.
- M3, M4 and M5 run 0.3.5's machine code unchanged.
- Thanks to @hichaiuse, @simonmd, @gcarusso, @tonydehnke, @Cyb3r-Monk and @tinyapps for the reports and the repro.

## 0.3.5 (27 Sep 2026)

- **Concurrent requests share each verification round.** `--parallel auto` is on by default, and every stream's reply
  equals the same request served alone, on Metal and on CUDA.
- **Follow-up turns resume at the start of their newest messages,** with output identical to a fresh prompt. A 12-turn
  agent session with the 27B spent 14.9 s on first tokens instead of 31.9 s.
- **Memory that fits.** The whole process stays inside 70% of RAM, an omitted `--context` defaults to the window the
  machine can hold, and a prompt past it gets a clear 400.
- **Flash Next prefill** with sparse prompt attention, 1.1-1.4x faster than 0.3.4.1 on an M3 Ultra (@quigles1977, #29).
- **2- to 8-bit weights** on the lanes, so mixed-precision 27B checkpoints decode fully (@jasontitus, #34).
- **CUDA:** FP8 prefill and shared expert kernels, concurrent streams for the 27B and Flash Next, and admission from
  available memory before loading.
- **API:** raw `/v1/completions` prompts, `ignore_eos` and `stop`, request `reasoning_effort` and typed tool arguments
  (@chris247474, #28), `developer` messages, `parallel_tool_calls: false`, and cancellation when a client disconnects.

## 0.3.4.1 (27 Sep 2026)

- Prompt processing is back to MLX's speed on every model. Prompts prefill through MLX's own forward on a fixed
  2,048-token grid, so a resumed conversation still equals a fresh one byte for byte.
- Flash Next's peak memory stays within 20 GB of its weights up to a 196k-token prompt.

## 0.3.4 (26 Sep 2026, pre-release)

- Every model runs on the lane engine, and the serial engine is gone. Nemotron drafts on M1 to M4 with row-exact
  kernels.
- Qwen3.8-27B on M1 to M4 decodes at 1.9 to 4x serial, through a new 4-bit matmul on the simdgroup matrix units.
- CUDA: every default path verifies at least two rows a round.

## 0.3.3 (26 Sep 2026)

- Qwen3.8-27B verifies drafted tokens together on every M1 to M5 GPU, with output byte-identical to serial decoding.
- Streamed `/v1/completions` send plain text.

## 0.3.2 (26 Sep 2026)

- `tensorfold update` installs the newest release.
- GLM-5.3-Flash reads Brandon M. Music's EXL3/TR3 weights (re-hosted by Mia-AiLab) on two DGX Sparks (experimental).

## 0.3.1 (26 Sep 2026)

- `tensorfold info` shows how a checkpoint stores its weights and which backends read them. `serve` and `pull` refuse
  checkpoints no engine reads yet, before anything downloads.

## 0.3.0 (26 Sep 2026)

- NVIDIA GPUs: `tensorfold serve` picks CUDA on Linux and runs on one GPU or two (one rank per DGX Spark).
- A new family, GLM-5.3-Flash, on two Sparks.

## 0.2.0 (25 Sep 2026)

- A rewrite: `tensorfold serve`, `pull`, `models` and `info` for Nemotron 3.5 Lightning, Qwen3.8-27B and Qwen3.8
  Flash Next on Apple Silicon, with drafts that never change the output.
