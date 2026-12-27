#!/usr/bin/env bash
# Serve one model from this checkout on a DGX Spark, with the settings the fork measured as best (README, "Run it").
#
#   ./run.sh                   the default: ./run.sh swap nemochonk-nano, every model on one endpoint, NemoChonk loaded first
#   ./run.sh qwen-flash-next   Qwen3.8 Flash Next on 127.0.0.1:30000, with KnowLine-4B beside it as the thinking guard
#   ./run.sh glm-5.3-flash     GLM-5.3 Flash on 127.0.0.1:30000, with its DFlash2 draft model
#   ./run.sh qwen-flash-next-fp4   Qwen3.8 Flash Next from NVIDIA's FP4-Local checkpoint (QAD NVFP4), KnowLine-4B beside it
#   ./run.sh qwen-27b          Qwen3.8-27B dense (EXL3 3.00bpw, 13 GB) with z-lab's DFlash2 draft model
#   ./run.sh nemotron-bolt     Nemotron 3.5 Bolt 74B-A9B (24 GB) with its LiLiCorr draft model
#   ./run.sh lfm2-24b          Liquid's LFM2.5-24B-A2B (block FP8, 24.75 GB): tool routing and sub-agents
#   ./run.sh nemotron-3.5-super    Nemotron 3.5 Super VL 120B-A12B (NVFP4, 75.1 GB) on upstream's native 1.2.2 server
#   ./run.sh deepseek-v4.1-flash   DeepSeek-V4.1-Flash-1214 (EXL3 mul1, DSpark drafts, 1M context) on Mia's Zig recipe
#   ./run.sh nemochonk-nano    Mistral's NemoChonk Nano 95B-A7B (MXFP8 at load, 512K context) on Mia's C++/CUDA recipe (NEMOCHONK_ENGINE=spark: our Engine)
#   ./run.sh qwen4-35b         Qwen4-35B-A3B from RadixArk's NVFP4 checkpoint (46.9 GB) on Flash Next's engine, text only
#   ./run.sh hy4-flash         Tencent's Hy4-flash 220B-A11B (NVFP4 experts, 88.5 GiB; Engram tables read from disk)
#                              With D1=1 each model target but GLM also starts d1-3B, Liquid AI's decision model, on :30003 once
#                              the model answers (POST /v1/systemone and /v1/decisions; docs/d1-sidecar.md)
#   ./run.sh swap              one endpoint on 127.0.0.1:30000 that loads whichever model a request names (swap.py)
#   ./run.sh guard [spark|tensorfold]   restart only the decision model on GUARD_PORT, on that engine (kept for later starts)
#   ./run.sh stop              stop whatever this script started
#   ./run.sh status            what is running and whether it answers
#
# The models do not fit together: starting one stops the other. Run ./prepare.sh first.
# The server listens on loopback only and checks no API key; put a gateway in front of it to reach it from elsewhere.
#
# Settings (environment):
#   MODELS=~/models            where prepare.sh put the checkpoints
#   PORT=30000                 the model's port;  GUARD_PORT=30001 the guard's;  BACKEND_PORT=30002 the model's under swap
#   D1=0 (1: start the d1 decision sidecar)  D1_PORT=30003  D1_CONTEXT=4096: the most tokens one decision reads (state and question)
#   SWAP_DRAIN=600  SWAP_HOLD=0  SWAP_TIMEOUT=3600  SWAP_PERSIST=120   swap.py's waits, in seconds (its header says what each does)
#   TF_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
#   EXTRA="..."                more `tensorfold serve` flags
#   QWEN_MODEL, QWEN_FP4_MODEL, QWEN4_MODEL, QWEN27_MODEL, GUARD_MODEL, GLM_MODEL, BOLT_MODEL, LFM2_MODEL, SUPER_MODEL, HY4_MODEL, D1_MODEL   another checkpoint folder under $MODELS
# Qwen, Qwen FP4, GLM:  STATES=1 (0: kept states stay in memory only)  STATES_GIB=64: what each model's folder in the tensorfold-states volume holds, every build's states together;  STATES_TTL_H=72: hours a state stays unused;  Qwen: STATES_ALL=0: each slot's shortest and longest state go to disk (1: every kept state)
# Qwen:  CONTEXT=262144  PARALLEL=8 (FP4-Local: 4)  KEPT=4 a stream (TENSORFOLD_KEPT_STATES)  KV=int8  THINK_BUDGET=8000 (0: none)  GUARD=1 (0: no guard; GUARD_MODEL a KnowLine or Clef folder, served under its folder's name, GUARD_NAME another)  GUARD_THRESHOLD=0.6 (Clef: 0.8)  VISION=1 (0: text only)  GRID=4096 (TENSORFOLD_GRID_ANCHORS; 0: off)
#        DFLASH2=1 on Flash Next EXL3, 0 elsewhere (a DFlash2 drafter for a stream drafting alone: QWEN_DRAFTER, incoai's by
#        default, DFLASH2_DEPTH=7, DFLASH2_TAPS=mean; Qwen4: QWEN4_DRAFTER, RadixArk's, DFLASH2_DEPTH=0 (its block's 7), DFLASH2_TAPS=mix)
# GLM:   CONTEXT=262144   THINK_BUDGET=8000 (0: none)   ANSWER_BUDGET=24576 (thinking off, no max_tokens asked; 0: none)   DRAFTER=cfontes (modal: the MIT one; none: no draft model)   COPIES=1 (0: no copy drafts in DFlash2 rounds)
#        TIMING=0 (1: time the draft steps at start, which the `auto:...` draft chooser needs)
#        GLM_NAME=glm-5.3-flash: the served name. RigMark Quality reads that name as an alias of nvidia/GLM-5.3-Flash-NVFP4
#        and marks each reply that names it a model mismatch, so a SparkModelBench run sets another (glm-5.3-flash-tf).
#        swap.py finds models by their default names and ./run.sh glm-5.3-flash defers to a running swap.py, so
#        run ./run.sh stop first
# Qwen FP4-Local: Qwen's settings, VISION=0 by default (the image tower run.sh converts belongs to the EXL3 pack)
# Qwen4-35B: Qwen's settings, text only (VISION is ignored until the tower is ported)
# Qwen 27B: CONTEXT=262144 (KV 64 KiB a token)  PARALLEL=8 (1: one stream)  THINK_BUDGET=8000 (0: none); no guard, no disk states
# Hy4:   CONTEXT=262144  THINK_BUDGET=8000  HY4_DRAFT_HEAD=nvfp4  HY4_ADAPTIVE=1  HY4_FLOOR=0.15  HY4_KEYED=1  HY4_DEPTH=5
#        HY4_COPY=qwen (glm: GLM's copy rule)  HY4_TRUNK=Hy4-flash-trunk-v2g (a folder under $MODELS: NVFP4 trunk
#        from the BF16 release; empty: the pack's own)  HY4_TRUNK_ONLY= / HY4_TRUNK_SKIP=o_proj with the default trunk
#        (regexes over projection names: which of the folder's take effect)
#        HY4_DECODE_ROWS=32 (16: copy windows stop at 16 rows)  HY4_RING=1 (sliding layers keep 2,560-row rings,
#        8.4 GiB less at CONTEXT=262144; empty: whole caches)  HY4_ENGRAM_HOT_GIB=0.5 (GiB of hot Engram rows in
#        memory; empty: none)  HY4_EXL3_EXPERTS=TandemLLM-Hy4-flash-EXL3-3.5 (a folder under $MODELS: an EXL3 pack
#        whose routed experts replace the NVFP4 ones; empty: the NVFP4 experts, then set CONTEXT=65536 too)
#        HY4_EXL3_WINDOW=2048 with EXL3 experts (rows an expert launch takes: a prompt chunk in one launch, each trellis
#        read once; 512: four launches a chunk)
# Bolt:  CONTEXT=131072 (a stream's KV is 8 KiB a token)  THINK_BUDGET=8000 (0: none); no disk states, one stream
# LFM2:  CONTEXT=131072 (KV 20 KiB a token)  THINK_BUDGET=8000 (0: none); one stream, no drafts, no disk states.
#        LFM Open License v1.0: commercial use is licensed only under US$10M annual revenue
# Super: CONTEXT=131072  THINK_BUDGET=8000 (0: none)  SUPER_PARALLEL=8  GUARD=1 (the decision model beside it, for the gateway); --precision checkpoint, --vision, MTP drafts; no disk states
#        NATIVE=$MODELS/tensorfold-1.4.6-z1-linux-aarch64: the native server's bin/ and lib/ (1.2.2's from ./prepare.sh nemotron-3.5-super)
# NemoChonk: CONTEXT=524288  PARALLEL=8  THINK_BUDGET=8000  GUARD=1  NEMOCHONK_MODEL  NEMOCHONK_RECIPE (Mia's clone)
#        NEMOCHONK_ENGINE=mia (spark: our NemoChonk Engine from spark-engines, the binary NEMOCHONK_ENGINE_BIN=
#        ~/workspace/spark-engines/build/engines/nemochonk/nemochonk, run on the host; log ~/.local/state/tensorfold-run/nemochonk-spark.log)
set -euo pipefail
shopt -s inherit_errexit            # a failure inside $(image) stops the caller too

MODELS="${MODELS:-$HOME/models}"
BASE="${TF_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
PORT="${PORT:-30000}"
# GUARD_MODEL, GUARD_PORT and the guard-serve container were CLEF_MODEL, CLEF_PORT and clef-serve until 12 Dec; the old
# names still work, and stop and status still find a clef-serve an older checkout started
GUARD_PORT="${GUARD_PORT:-${CLEF_PORT:-30001}}"
GUARD_MODEL="${GUARD_MODEL:-${CLEF_MODEL:-}}"
D1_PORT="${D1_PORT:-30003}"
SRC="$(cd "$(dirname "$0")" && pwd)"
NAMES="tensorfold-serve guard-serve clef-serve tensorfold-q27 tensorfold-glm tensorfold-bolt tensorfold-lfm2 tensorfold-super tensorfold-hy4 tensorfold-dsv41 d1-serve tensorfold-build"
STATE="${XDG_STATE_HOME:-$HOME/.local/state}/tensorfold-run"

die() { echo "run: $*" >&2; exit 1; }
up() { docker ps --format '{{.Names}}' | grep -qx "$1"; }
avail() { awk '/MemAvailable/{printf "%d", $2 / 1048576}' /proc/meminfo; }
avail_mib() { awk '/MemAvailable/{printf "%d", $2 / 1024}' /proc/meminfo; }

uncache() {  # drop the served checkpoints' files from the page cache (they stay on disk)
    local f
    for f in "$MODELS"/{Qwen3.8-Flash-Next-exl3-3.05bpw,Qwen3.8-Flash-Next-FP4-Local,Qwen4-35B-A3B-NVFP4-radixark,Qwen4-35B-A3B-NVFP4-radixark-c1,Qwen3.8-27B-exl3-3.00bpw,Qwen3.8-27B-DFlash2,KnowLine-4B-Gen5.5,clef-flash,glm53-flash-mosaic-12l,glm53-flash-sushi-experts-mosaic-dense,GLM-5.3-Flash-DFlash*,Nemotron-3.5-Bolt-74B-A9B-24GB*,LFM2.5-24B-A2B-FP8,NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4,Hy4-flash-NVFP4,d1-3B}/*.safetensors \
             "$MODELS"/Qwen3.8-Flash-Next-FP4-Local/tensors/*.safetensors \
             "${QWEN_MODEL:-}"/*.safetensors "${QWEN_FP4_MODEL:-}"/*.safetensors "${QWEN4_MODEL:-}"/*.safetensors "${QWEN27_MODEL:-}"/*.safetensors "$GUARD_MODEL"/*.safetensors \
             "${GLM_MODEL:-}"/*.safetensors "${BOLT_MODEL:-}"/*.safetensors "${LFM2_MODEL:-}"/*.safetensors \
             "${SUPER_MODEL:-}"/*.safetensors "${HY4_MODEL:-}"/*.safetensors "${D1_MODEL:-}"/*.safetensors; do
        [ -f "$f" ] && dd if="$f" iflag=nocache count=0 status=none 2>/dev/null
    done
    return 0
}

stop_all() {
    local was=0 n pid start=$SECONDS
    for n in $NAMES; do
        up "$n" && was=1
        docker rm -f "$n" >/dev/null 2>&1 &
    done
    wait
    if nemochonk_up; then was=1; "$(nemochonk_recipe)/stop.sh" >/dev/null; fi
    if pid=$(nemochonk_spark_pid); then was=1; nemochonk_spark_stop "$pid"; fi
    # A killed server's memory is back when the kill returns (1.7 s for GLM's 104 GiB), so the next start follows at
    # once. A GLM start that still finds too little is tried again. What the servers read through the page cache
    # (Qwen's 30 GiB n-gram table) is dropped from it here: left in, the next model's load evicts it page by page.
    [ "$was" = 0 ] || uncache
    [ "$was" = 0 ] || echo "run: stopped what was running, $(avail_mib) MiB available after $((SECONDS - start)) s"
}

# The checkout installed into a local image, rebuilt when a source file changes. A boot from it skips pip, and the
# CUDA extensions and Triton kernels compiled on its first boot stay in the tensorfold-ext volume: 100 s of compiling a
# boot otherwise. Each image keeps its extensions in its own /ext/<tag>: every image installs at one dist-packages
# path, so torch's build command was the same for all of them and ninja compared mtimes only. An image older than
# the last build then loaded another checkout's kernels (13 Dec gate: Qwen4 ran dev's GDN and failed every request).
image() {
    local tag old
    # LC_ALL=C: sort order follows the locale, and a systemd unit (en_US.utf8) and a shell (C.UTF-8) hashed the same
    # source to two tags, each build deleting the other's image (1 Dec)
    tag="tensorfold-run:$(cd "$SRC" && find src pyproject.toml run-constraints.txt -type f -not -name '*.pyc' -print0 | LC_ALL=C sort -z | xargs -0 sha1sum | sha1sum | cut -c1-12)"
    if ! docker image inspect "$tag" >/dev/null 2>&1; then
        echo "run: installing this checkout into the image $tag (once per source change)" >&2
        docker rm -f tensorfold-build >/dev/null 2>&1 || true
        # a failed install must not be committed under the source's hash, nor prune the images that still work
        docker run --name tensorfold-build -v "$SRC:/tf:ro" "$BASE" \
            bash -c "cp -r /tf /tmp/tf && pip install -q -c /tmp/tf/run-constraints.txt '/tmp/tf[vision,grammar]' && rm -rf /tmp/tf" >/dev/null \
            || { docker rm -f tensorfold-build >/dev/null 2>&1; die "installing the checkout into $tag failed"; }
        docker commit --change "LABEL tensorfold.src=$SRC" tensorfold-build "$tag" >/dev/null || die "committing $tag failed"
        docker rm tensorfold-build >/dev/null
        docker image inspect "$tag" >/dev/null 2>&1 || die "$tag is missing after its build"
        # only this checkout's older images: another worktree's (or an unlabelled one a test names) stays
        for old in $(docker images --filter "label=tensorfold.src=$SRC" --format '{{.Repository}}:{{.Tag}}' tensorfold-run); do
            [ "$old" = "$tag" ] && continue
            docker rmi "$old" >/dev/null 2>&1 || true
            docker run --rm -v tensorfold-ext:/ext "$BASE" rm -rf "/ext/${old#*:}" >/dev/null 2>&1 || true
        done
    fi
    echo "$tag"
}

serve() {  # container name, docker flags..., --, tensorfold serve arguments
    local name=$1; shift
    local flags=()
    while [ "$1" != "--" ]; do flags+=("$1"); shift; done
    shift
    for e in ${TF_ENV:-}; do flags+=(-e "$e"); done          # TF_ENV="K=V ...": settings for an A/B, every target
    # NSYS=<folder>: the server runs under an nsys session "tf" with that folder at /out; trace a span with
    # docker exec <name> nsys start --session=tf -o /out/<file>, then nsys stop --session=tf
    local wrap=()
    [ -n "${NSYS:-}" ] && { flags+=(-v "$NSYS:/out"); wrap=(nsys launch -t cuda-sw --session-new=tf); }
    docker run -d --init --name "$name" --gpus all --ipc=host --network host \
        -v "$MODELS:$MODELS:ro" -v tensorfold-ext:/ext -e TORCH_EXTENSIONS_DIR="/ext/${IMAGE##*:}" -e TRITON_CACHE_DIR=/ext/triton -e HF_HUB_OFFLINE=1 "${flags[@]}" "$IMAGE" \
        "${wrap[@]}" tensorfold serve "$@" --no-update-check >/dev/null
}

serve_native() {  # container name, docker flags..., --, tensorfold-native serve arguments
    local name=$1; shift
    local flags=()
    while [ "$1" != "--" ]; do flags+=("$1"); shift; done
    shift
    # upstream's binary from $NATIVE on the base image (any glibc >= 2.28 works); it finds libtfgrammar.so and
    # libturbojpeg.so.0 in the lib/ beside its bin/, and reads libcuda.so.1 from the driver that --gpus mounts
    docker run -d --init --name "$name" --gpus all --ipc=host --network host \
        -v "$MODELS:$MODELS:ro" -v "$NATIVE:/opt/tensorfold:ro" -e HF_HUB_OFFLINE=1 "${flags[@]}" \
        --entrypoint /opt/tensorfold/bin/tensorfold-native "$BASE" serve "$@" --no-update-check >/dev/null
}

# The decision model on GUARD_PORT runs on one of two engines. tensorfold is this checkout's `tensorfold serve`, the
# Reference engine. spark is our KnowLine Engine from spark-engines (C++/CUDA, one model), in the image GUARD_IMAGE,
# which a switch window builds from a tested binary and tags spark-knowline:serve (spark-engines tools/switch).
# `./run.sh guard <engine>` restarts only the guard, and once it answers keeps the choice in $STATE/guard-engine, so
# every later start of the guard, the swap endpoint's included, uses it. GUARD_ENGINE overrides the kept choice for
# one start. With no choice kept the guard runs on tensorfold, so `./run.sh guard tensorfold` is the whole rollback.
guard_engine() {
    local engine="${GUARD_ENGINE:-$(cat "$STATE/guard-engine" 2>/dev/null || echo tensorfold)}"
    case $engine in
        tensorfold|spark) echo "$engine" ;;
        *) die "GUARD_ENGINE=$engine: the guard runs on spark or tensorfold" ;;
    esac
}

guard_serve() {  # decision model folder, served name
    if [ "$(guard_engine)" = spark ]; then
        # the image's entrypoint is the Engine, which takes the same arguments as `tensorfold serve` here and loads no
        # Python; it links libcudart and libcublasLt from the image and libcuda from the driver --gpus mounts
        docker run -d --init --name guard-serve --gpus all --ipc=host --network host -v "$MODELS:$MODELS:ro" \
            "${GUARD_IMAGE:-spark-knowline:serve}" "$1" --host 127.0.0.1 --port "$GUARD_PORT" --name "$2" --context 16384 >/dev/null
    else
        serve guard-serve -- "$1" --host 127.0.0.1 --port "$GUARD_PORT" --name "$2" --context 16384
    fi
}

guard() {  # [engine]: restart only the decision model on GUARD_PORT, on that engine; the loaded model keeps serving
    local guard_dir="${GUARD_MODEL:-$MODELS/KnowLine-4B-Gen5.5-serve}" guard_name engine
    [ -z "${1:-}" ] || GUARD_ENGINE=$1
    engine=$(guard_engine)
    [ -e "$guard_dir/joint_head.safetensors" ] || [ -e "$guard_dir/label_readout.json" ] \
        || die "no decision model at $guard_dir (run ./prepare.sh knowline)"
    guard_name=$(basename "$guard_dir"); guard_name="${GUARD_NAME:-${guard_name%-serve}}"; guard_name="${guard_name,,}"
    if [ "$engine" = spark ]; then
        docker image inspect "${GUARD_IMAGE:-spark-knowline:serve}" >/dev/null 2>&1 \
            || die "no image ${GUARD_IMAGE:-spark-knowline:serve} (spark-engines tools/switch/window.sh builds it)"
    else
        IMAGE=$(image)
    fi
    docker rm -f guard-serve clef-serve >/dev/null 2>&1 || true
    guard_serve "$guard_dir" "$guard_name"
    wait_ready guard-serve "$GUARD_PORT" || failed guard-serve
    mkdir -p "$STATE"
    echo "$engine" > "$STATE/guard-engine"
    echo "run: $guard_name serves on $engine; later guard starts use it too"
}

wait_ready() {  # container name, port; returns 1 when the server exited while loading
    local i
    echo "run: $1 is loading; docker logs -f $1"
    for i in $(seq 3600); do
        curl -sf -m 3 "http://127.0.0.1:$2/v1/models" >/dev/null 2>&1 && { echo "run: $1 answers on http://127.0.0.1:$2/v1"; return 0; }
        up "$1" || return 1
        sleep 0.25
    done
    die "$1 did not answer within 15 minutes"
}

failed() { docker logs "$1" 2>&1 | tail -5 >&2; die "$1 exited while loading"; }

swapping() {  # the swap endpoint's process is alive
    local pid
    pid=$(cat "$STATE/swap.pid" 2>/dev/null) || return 1
    [ -n "$pid" ] && grep -qs swap.py "/proc/$pid/cmdline"
}

# Under the swap endpoint a model is loaded by asking it, so the endpoint knows what is in memory.
ask_swap() {
    [ -z "${TF_SWAP_CHILD:-}" ] && swapping || return 1
    echo "run: asking the swap endpoint on 127.0.0.1:$PORT for $1"
    # a swap may hold the loaded model (SWAP_HOLD), drain (SWAP_DRAIN), persist (SWAP_PERSIST), then load: an image build
    # and up to four GLM tries of 15 minutes each
    local wait
    wait=$(awk -v h="${SWAP_HOLD:-0}" -v d="${SWAP_DRAIN:-600}" -v p="${SWAP_PERSIST:-120}" 'BEGIN { printf "%d", h + d + p + 3900 }')
    curl -sf -m "$wait" -X POST "http://127.0.0.1:$PORT/swap/$1" || die "the swap endpoint could not load $1; see $STATE/swap.log"
    echo
}

stop_swap() {  # swap.py leads its own process group (setsid): the run.sh of a load in flight goes with it
    local pid i
    pid=$(cat "$STATE/swap.pid")
    kill -- -"$pid" 2>/dev/null || kill "$pid"
    for i in $(seq 20); do [ -e "/proc/$pid" ] || break; sleep 0.5; done
    rm -f "$STATE/swap.pid"
    echo "run: stopped the swap endpoint"
}

swap() {
    command -v python3 >/dev/null || die "swap needs python3 on the host"
    swapping && die "the swap endpoint is already running (pid $(cat "$STATE/swap.pid")); ./run.sh stop ends it"
    stop_all
    mkdir -p "$STATE"
    rm -f "$STATE/swap.pid"
    PORT=$PORT BACKEND_PORT="${BACKEND_PORT:-30002}" SWAP_PIDFILE="$STATE/swap.pid" SWAP_WINDOWS="$STATE/windows.json" \
        setsid nohup python3 "$SRC/swap.py" >>"$STATE/swap.log" 2>&1 </dev/null &
    local i
    for i in $(seq 30); do                       # up to 15 s for the pidfile and the port
        swapping && curl -sf -m 1 "http://127.0.0.1:$PORT/swap" >/dev/null 2>&1 && break
        sleep 0.5
    done
    swapping && curl -sf -m 1 "http://127.0.0.1:$PORT/swap" >/dev/null 2>&1 ||
        { tail -3 "$STATE/swap.log" >&2; die "the swap endpoint did not start"; }
    echo "run: swap endpoint on http://127.0.0.1:$PORT/v1 (log: $STATE/swap.log). A request's \"model\" picks one of: $(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import swap; print(", ".join(swap.TARGET))' "$SRC" 2>/dev/null || echo "the names in swap.py")."
    [ -z "${1:-}" ] || ask_swap "$1"
}

# d1-3B beside the loaded model (not GLM): it starts once that model answers, so the model's startup admission never
# counts it, and it admits itself against what the model left. Its startup estimate at D1_CONTEXT=4096 is 7.3 GiB
# (5.8 GiB of bf16 weights with the vision tower, 1.5 GiB of loading buffers), plus its CUDA context. With the default
# reserve (a tenth of the Spark's memory, 12.2 GiB) it would refuse to start beside most models, hence
# TENSORFOLD_MEMORY_RESERVE_GIB=2. A missing checkpoint or a failed load leaves the model serving without it.
d1() {
    [ "${D1:-0}" != 0 ] || return 0                    # opt-in until its GPU parity and latency are measured
    local model="${D1_MODEL:-$MODELS/d1-3B}"
    if [ ! -e "$model/config.json" ]; then
        echo "run: no d1-3B at $model, so no decision sidecar (./prepare.sh d1, or leave D1 unset)" >&2
        return 0
    fi
    serve d1-serve -e TENSORFOLD_MEMORY_RESERVE_GIB=2 -- "$model" --host 127.0.0.1 --port "$D1_PORT" --name d1-3b \
        --context "${D1_CONTEXT:-4096}"
    # under the swap endpoint run.sh returns once the model answers: requests wait for that, not for d1
    [ -z "${TF_SWAP_CHILD:-}" ] || { echo "run: d1-serve is loading on 127.0.0.1:$D1_PORT; docker logs -f d1-serve"; return 0; }
    wait_ready d1-serve "$D1_PORT" && return 0
    docker logs d1-serve 2>&1 | tail -5 >&2
    docker rm -f d1-serve >/dev/null 2>&1 || true
    echo "run: d1-serve exited while loading; the model serves without it" >&2
}

qwen() {  # [served name] [clef_first: 1 starts the decision model before Qwen]
    local model="${QWEN_MODEL:-$MODELS/Qwen3.8-Flash-Next-exl3-3.05bpw}" guard_dir="${GUARD_MODEL:-$MODELS/KnowLine-4B-Gen5.5-serve}"
    local name="${1:-qwen3.8-flash-next}" clef_first="${2:-0}"
    local tower="$MODELS/Qwen3.8-Flash-Next-exl3-3.05bpw-vision/vision-f16-v3.safetensors"
    [ -e "$model/config.json" ] || die "no checkpoint at $model (run ./prepare.sh qwen-flash-next)"
    # checked before anything stops: a missing guard must leave the running model loaded
    [ "${GUARD:-1}" = 0 ] || [ -e "$guard_dir/joint_head.safetensors" ] || [ -e "$guard_dir/label_readout.json" ] \
        || die "no decision model at $guard_dir (run ./prepare.sh knowline, or GUARD=0)"
    # KnowLine-4B (label logits) says yes lower than Clef-Flash: at 0.6 it caught 72/72 complete states with 0/132
    # early cuts, at 0.8 only 61/72; Clef-Flash at 0.8 72/72 with 1/132 (notes tf-runs/decision-models-1104)
    local threshold="${GUARD_THRESHOLD:-0.8}"
    # the decision model answers to its own folder's name (KnowLine-4B-Gen5.5-serve: knowline-4b-gen5.5), so the
    # engine's /v1/models and the gateway's list say which one runs
    local guard_name; guard_name=$(basename "$guard_dir"); guard_name="${GUARD_NAME:-${guard_name%-serve}}"; guard_name="${guard_name,,}"
    [ -n "${GUARD_THRESHOLD:-}" ] || [ ! -e "$guard_dir/label_readout.json" ] || threshold=0.6
    IMAGE=$(image)
    stop_all
    local guard=() budget=() vision=() flags=()
    [ "${GUARD:-1}" = 0 ] || guard=(--thinking-guard "http://127.0.0.1:$GUARD_PORT/v1" --thinking-guard-model "$guard_name" --thinking-guard-threshold "$threshold")
    [ "${THINK_BUDGET:-8000}" = 0 ] || budget=(--thinking-budget "${THINK_BUDGET:-8000}")
    if [ "${VISION:-1}" != 0 ] && [ -e "$tower" ]; then
        vision=(--vision); flags=(-e "TENSORFOLD_VISION_WEIGHTS=$tower")
    fi
    # kept prompt states also go to disk, so a conversation's next turn after a swap or restart reads its state back;
    # Qwen's folder sits beside GLM's checkpoint folders, each holding a subfolder per checkpoint and build
    # FP4-Local's weights left Clef-Flash no room behind Qwen's reserve ("cannot fit requested context 16384"), so the
    # decision model starts first there and Qwen's admission sizes its caches around it: 10.1 GiB for caches, 21 GiB
    # left with Clef-Flash (2026-10-17)
    if [ "${GUARD:-1}" != 0 ] && [ "$clef_first" = 1 ]; then
        guard_serve "$guard_dir" "$guard_name"
        wait_ready guard-serve "$GUARD_PORT" || failed guard-serve
    fi
    [ -z "${KEPT:-}" ] || flags+=(-e "TENSORFOLD_KEPT_STATES=$KEPT")
    # prompt states at every 4,096th token too, so a long document re-sent with a new question resumes: 128k first
    # token 51 s -> 1.4-1.9 s, same reply, four agents' cached tokens unchanged (EXL3, tf-runs/gpu-1104, 2026-11-04)
    [ "${GRID:-4096}" = 0 ] || flags+=(-e "TENSORFOLD_GRID_ANCHORS=${GRID:-4096}")
    # the prompt-tail A/B (tf-runs/prefill-gap-1028 M3): TAIL=1 evens the last two pieces, TILE_ROWS=256 the expert tile
    [ -z "${TAIL:-}" ] || flags+=(-e "TENSORFOLD_PROMPT_TAIL=$TAIL")
    [ -z "${TILE_ROWS:-}" ] || flags+=(-e "TENSORFOLD_EXPERT_TILE_ROWS=$TILE_ROWS")
    # DFLASH2=1: a DFlash2 block drafter beside the MTP head, for a stream drafting alone (qwen4_exp/cuda/dflash2.py).
    # Flash Next's is incoai's: 3 drafts a round as its card measured them, taps read as the streams' mean it was
    # trained on (its SGLang capture patch). qwen4_35b names RadixArk's for Qwen4.
    # On by default for Flash Next EXL3 at depth 7 since 13 Dec (user): one stream's code 103 vs 83 tok/s, json 115 vs 90,
    # 8 streams 299 vs 306; greedy replies 16/16 equal to MTP alone, under load equal alone 18/18 (tf-runs/integration-1213/
    # regate). DFLASH2=0 restores MTP alone
    local extra="${EXTRA:-}" dflash=0 depth=3
    [ "$name" = qwen3.8-flash-next ] && dflash=1 depth=7
    if [ "${DFLASH2:-$dflash}" = 1 ]; then
        local drafter="${QWEN_DRAFTER:-$MODELS/Qwen3.8-Flash-Next-DFlash2-incoai}"
        [ -e "$drafter/config.json" ] || die "no draft model at $drafter"
        extra="--drafter $drafter $extra"
        flags+=(-e "TENSORFOLD_DFLASH2_DEPTH=${DFLASH2_DEPTH-$depth}" -e "TENSORFOLD_DFLASH2_TAPS=${DFLASH2_TAPS-mean}")
    fi
    [ "${STATES:-1}" = 0 ] || flags+=(-v tensorfold-states:/states -e TENSORFOLD_QWEN_STATES=/states/qwen -e "TENSORFOLD_QWEN_STATES_GIB=${STATES_GIB:-64}" -e "TENSORFOLD_QWEN_STATES_TTL_H=${STATES_TTL_H:-72}" -e "TENSORFOLD_QWEN_STATES_ALL=${STATES_ALL:-0}")
    # 8 streams: eight 6-turn agent sessions put out 51.6 tok/s against 31.6 at 4, and one session the same (tf-runs/
    # agents-1026, EXL3, 2026-10-26)
    serve tensorfold-serve "${flags[@]}" -- "$model" --host 127.0.0.1 --port "$PORT" --name "$name" \
        --context "${CONTEXT:-262144}" --max-tokens "${CONTEXT:-262144}" --parallel "${PARALLEL:-8}" --kv-dtype "${KV:-int8}" \
        "${vision[@]}" "${guard[@]}" "${budget[@]}" $extra
    # the decision model starts second: it is ready 17 s before Qwen either way, and Qwen's start is the one a switch waits for
    if [ "${GUARD:-1}" != 0 ] && [ "$clef_first" != 1 ]; then
        guard_serve "$guard_dir" "$guard_name"
        wait_ready guard-serve "$GUARD_PORT" || failed guard-serve
    fi
    wait_ready tensorfold-serve "$PORT" || failed tensorfold-serve
    d1
}

# NVIDIA's QAD FP4-Local checkpoint through the same path: decode 0.71-0.82x the EXL3 pack's, TrueScore 91.0 against
# 87.8 (paired +2.3 [-1.1, +6.4]) and planning +1.5 [-0.4, +3.5], 2026-10-17
qwen_fp4() {
    # FP4-Local keeps 4 streams: at 8 its startup estimate left 1.5 GiB of 85.6 (2026-10-26)
    QWEN_MODEL="${QWEN_FP4_MODEL:-$MODELS/Qwen3.8-Flash-Next-FP4-Local}" VISION="${VISION:-0}" PARALLEL="${PARALLEL:-4}" \
        qwen qwen3.8-flash-next-fp4 1
}

# Qwen4-35B-A3B is Flash Next's architecture at smaller widths, served by the same engine with every width read from
# config.json (notes tf-runs/qwen4-1211/PLAN.md). RadixArk's checkpoint: NVFP4 routed experts, BF16 dense layers and
# head, FP8 n-gram table, the BF16 1207 MTP head. Its tokenizer and template come from tokenizer-compat/. Opt-in swap
# target until the W1 gates and the TrueScore pair decide (playbook 11.9). bf16 KV: on Qwen4 int8 KV costs teacher-forced
# KL 0.036/0.171/0.027 against Flash Next's 0.003/0.048/0.0005, and the weights take 29 GB (tf-runs/qwen4-1211 W1b)
# Defaults since 13 Dec (user): C1 (RadixArk's NVFP4 experts with FP8 1x64 dense, tools/qwen4_requant.py) at 16 routed
# experts a token, weights over the top 8's gate mass. Against 8 experts it scores assistant 58.0 vs 45.8, +12.1
# [+4.0, +20.5], p 0.001, coding +4.1 [-1.3, +9.7], and costs 15% serial and 25-30% drafted decode (tf-runs/qwen4-1211/
# topk16). TOPK=8 restores the checkpoint's routing; a TF_ENV entry for the same key comes later and wins
# Idle prompt pieces of 4,096 rows (2,048 unset, +0.7 GiB): cold prefill 1.02x at 8K and 32K, 1.06x at 128K, 1.05x at
# 258K, greedy replies 16/16 equal (tf-runs/qwen4-1211/prefill, 12 Dec). TF_ENV="TENSORFOLD_PIECE_SCHEDULE=" restores 2,048
# A request decoding alone gets its own graph slot where its graphs are recorded (15 Dec, user): one stream prose 63.3
# vs 61.8, code 101.3 vs 98.2, json 107.7 vs 108.0 tok/s, replies as dev's (tf-runs/integration-1214/c1fix).
# TF_ENV="TENSORFOLD_LONE_GRAPHS=0" restores the shared rounds. TENSORFOLD_MTP_MOE_TOPK=8 stays opt-in: no gain on this
# build (code 97.3 vs 98.2, c1split)
# The HC down projection on one pipelined K loop and block FP8's 128x128 prompt tiles: cold prefill 3,518 vs 3,413 tok/s
# at 8K, 3,426 vs 3,339 at 32K, 3,166 vs 3,089 at 128K, 2,907 vs 2,842 at 258K, greedy replies 16/16 equal, decode
# unchanged (tf-runs/opt-1216 window A, 16 Dec). TF_ENV="TENSORFOLD_HC_DOWN_PIPE=0 TENSORFOLD_QMMF_TILE=0" restores both
qwen4_35b() {
    TF_ENV="TENSORFOLD_MOE_TOPK=${TOPK:-16} TENSORFOLD_MOE_TOPK_SCALE=${TOPK_SCALE:-token_alpha} TENSORFOLD_PIECE_SCHEDULE=4096 TENSORFOLD_LONE_GRAPHS=1 TENSORFOLD_HC_DOWN_PIPE=1 TENSORFOLD_QMMF_TILE=2,2 ${TF_ENV:-}" \
    QWEN_MODEL="${QWEN4_MODEL:-$MODELS/Qwen4-35B-A3B-NVFP4-radixark-c1}" VISION=0 KV="${KV:-bf16}" \
        QWEN_DRAFTER="${QWEN4_DRAFTER:-$MODELS/Qwen4-35B-A3B-Dflash2-radixark}" DFLASH2_DEPTH="${DFLASH2_DEPTH-0}" \
        DFLASH2_TAPS="${DFLASH2_TAPS-mix}" qwen qwen4-35b-a3b
}

# The dense 27B: EXL3 3.00bpw puts out 103 tok/s against NVIDIA's NVFP4 at 86 (one stream, six prompt kinds, greedy and
# T=0.7, DFlash2 drafts), replies identical across boots (tf-runs/qwen27-bringup-1027, 2026-10-27)
qwen27() {
    local model="${QWEN27_MODEL:-$MODELS/Qwen3.8-27B-exl3-3.00bpw}" drafter="$MODELS/Qwen3.8-27B-DFlash2"
    [ -e "$model/config.json" ] || die "no checkpoint at $model (run ./prepare.sh qwen-27b)"
    [ -e "$drafter/config.json" ] || die "no draft model at $drafter (run ./prepare.sh qwen-27b)"
    local budget=() parallel=()
    [ "${THINK_BUDGET:-8000}" = 0 ] || budget=(--thinking-budget "${THINK_BUDGET:-8000}")
    [ "${PARALLEL:-8}" = 1 ] || parallel=(--parallel "${PARALLEL:-8}")   # one user at 8 ties 1 but json -4 to -7%; 8 users 234 tok/s (tf-runs/q27-multi-1028)
    IMAGE=$(image)
    stop_all
    serve tensorfold-q27 -- "$model" --host 127.0.0.1 --port "$PORT" --name qwen3.8-27b --drafter "$drafter" \
        --context "${CONTEXT:-262144}" --max-tokens "${CONTEXT:-262144}" "${parallel[@]}" "${budget[@]}" ${EXTRA:-}
    wait_ready tensorfold-q27 "$PORT" || failed tensorfold-q27
    d1
}

bolt() {
    local model="${BOLT_MODEL:-$MODELS/Nemotron-3.5-Bolt-74B-A9B-24GB}" drafter="$MODELS/Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr"
    [ -e "$model/config.json" ] || die "no checkpoint at $model (run ./prepare.sh nemotron-bolt)"
    local draft=() budget=()
    [ -e "$drafter/config.json" ] && draft=(--drafter "$drafter")
    [ "${THINK_BUDGET:-8000}" = 0 ] || budget=(--thinking-budget "${THINK_BUDGET:-8000}")
    IMAGE=$(image)
    stop_all
    serve tensorfold-bolt -- "$model" --host 127.0.0.1 --port "$PORT" --name nemotron-3.5-bolt \
        --context "${CONTEXT:-131072}" --max-tokens "${CONTEXT:-131072}" "${draft[@]}" "${budget[@]}" ${EXTRA:-}
    wait_ready tensorfold-bolt "$PORT" || failed tensorfold-bolt
    d1
}

# Liquid's sampling (generation_config.json: temperature 0.1, top_k 50) with top_p 1.0 where the server's default is
# 0.95; its repetition penalty (1.05) has no keyed rule on the CUDA engines and is not applied
lfm2() {
    local model="${LFM2_MODEL:-$MODELS/LFM2.5-24B-A2B-FP8}"
    [ -e "$model/config.json" ] || die "no checkpoint at $model (run ./prepare.sh lfm2-24b)"
    local budget=()
    [ "${THINK_BUDGET:-8000}" = 0 ] || budget=(--thinking-budget "${THINK_BUDGET:-8000}")
    IMAGE=$(image)
    stop_all
    serve tensorfold-lfm2 -- "$model" --host 127.0.0.1 --port "$PORT" --name lfm2.5-24b-a2b \
        --context "${CONTEXT:-131072}" --max-tokens "${CONTEXT:-131072}" --top-p 1.0 "${budget[@]}" ${EXTRA:-}
    wait_ready tensorfold-lfm2 "$PORT" || failed tensorfold-lfm2
    d1
}

# Tencent's Hy4-flash from Avifenesh's NVFP4 pack: one stream, no decision model or d1 beside it (88.5 GiB of
# weights). Its template thinks unless told no_think: the app maps enable_thinking false to no_think. Tencent's
# sampling defaults (generation_config.json: temperature 0.9, top_p 1.0).
hy4() {
    local model="${HY4_MODEL:-$MODELS/Hy4-flash-NVFP4}"
    [ -e "$model/config.json" ] || die "no checkpoint at $model (run ./prepare.sh hy4-flash)"
    local budget=()
    [ "${THINK_BUDGET:-8000}" = 0 ] || budget=(--thinking-budget "${THINK_BUDGET:-8000}")
    # DFly2's draft settings (cuda/dfly.py), window 10's measured choice: against the slice + copies, +8-34% at T 0
    # and +4-31% at T 0.9, all 60 drafted replies equal serial (notes/tf-runs/hy4-flash-1121)
    local drafts=(-e "TF_HY4_DRAFT_HEAD=${HY4_DRAFT_HEAD:-nvfp4}" -e "TF_HY4_DFLY_ADAPTIVE=${HY4_ADAPTIVE:-1}"
                  -e "TF_HY4_DFLY_FLOOR=${HY4_FLOOR:-0.15}" -e "TF_HY4_DFLY_KEYED=${HY4_KEYED:-1}"
                  -e "TF_HY4_DFLY_DEPTH=${HY4_DEPTH:-5}" -e "TF_HY4_COPY=${HY4_COPY:-qwen}")
    # HY4_TRUNK: a folder under $MODELS of NVFP4 trunk projections (tools/hy4_trunk.py) that replace the pack's;
    # HY4_TRUNK= (empty) serves the pack's own. Default v2g without o_proj: the only trunk that passed both gate.py
    # checks against the pack in window W1 (assistant 62.0 [54.0, 69.9] vs 58.0, long_context +3.2), chat 21.5-22.2
    # tok/s serial against 15.8-16.1; KL against BF16 0.087/0.047 against the pack's 0.044/0.021 (tf-runs/hy4-1211/w1).
    # The o_proj skip goes with the default folder only: another HY4_TRUNK takes HY4_TRUNK_SKIP as given
    local trunk=${HY4_TRUNK-Hy4-flash-trunk-v2g} skip=${HY4_TRUNK_SKIP-}
    [ -n "${HY4_TRUNK+set}" ] || skip=${HY4_TRUNK_SKIP-o_proj}
    [ -z "$trunk" ] || [ -d "$MODELS/$trunk" ] || die "no trunk at $MODELS/$trunk (HY4_TRUNK= serves the pack's own)"
    [ -z "$trunk" ] || drafts+=(-e "TF_HY4_TRUNK=$MODELS/$trunk")
    [ -z "${HY4_TRUNK_ONLY:-}" ] || drafts+=(-e "TF_HY4_TRUNK_ONLY=$HY4_TRUNK_ONLY")
    [ -z "$skip" ] || drafts+=(-e "TF_HY4_TRUNK_SKIP=$skip")
    [ -z "${HY4_DECODE_ROWS:-}" ] || drafts+=(-e "TF_HY4_DECODE_ROWS=$HY4_DECODE_ROWS")
    # Defaults since 13 Dec: the x3 arm of the port window (tf-runs/hy4-1211/port), 0xBakeer's 3.5-bit EXL3 experts
    # under our v2g-noo trunk, rings and hot Engram rows at 262,144 tokens. Against the NVFP4 experts at 65,536 (noo):
    # coding +1.3 [-5.4, +8.0], assistant -4.0 [-10.5, +2.5], p 0.31, neither a significant loss; weights 70.9 against
    # 85.8 GiB; drafted 44.7-48.1 tok/s against 43.3-47.1, prefill 714 against 948 tok/s at 8K (2,048-row EXL3 windows: 799-803). Lowest MemAvailable
    # 15.9 GiB at a 200K fill with 2 GiB of hot rows; 0.5 GiB is the hit-rate knee (82-83% from 0.5 GiB up) and leaves
    # 1.7 GiB more. NVFP4 experts with rings at 262K fell to 4 GiB available and were killed: with HY4_EXL3_EXPERTS=
    # serve CONTEXT=65536
    local ring=${HY4_RING-1} hot=${HY4_ENGRAM_HOT_GIB-0.5} exl3=${HY4_EXL3_EXPERTS-TandemLLM-Hy4-flash-EXL3-3.5}
    [ -z "$ring" ] || drafts+=(-e "TF_HY4_SLIDING_RING=$ring")
    [ -z "$hot" ] || drafts+=(-e "TF_HY4_ENGRAM_HOT_GIB=$hot")
    if [ -n "$exl3" ]; then
        [ -e "$MODELS/$exl3/config.json" ] || die "no EXL3 pack at $MODELS/$exl3 (HY4_EXL3_EXPERTS= serves the NVFP4 experts)"
        drafts+=(-e "TF_HY4_EXL3_EXPERTS=$MODELS/$exl3")
        # 2,048-row windows since 13 Dec: prefill 1.12-1.24x at 8K, 1.26-1.27x at 32K and 128K, greedy hashes 4/4 equal at
        # each length, drafted decode unchanged (tf-runs/hy4-1211/exl3-prefill). HY4_EXL3_WINDOW=512 restores four launches
        local window=${HY4_EXL3_WINDOW-2048}
        [ -z "$window" ] || drafts+=(-e "TF_HY4_EXL3_WINDOW=$window")
    fi
    IMAGE=$(image)
    stop_all
    # 262,144 tokens with the EXL3 experts and rings (x3 keeps 8 prompt states in 4.0 GiB there). With the NVFP4
    # experts, 65,536: at 131,072 their 89.7 GiB leave the prompt-state store no memory (2026-11-21, hy4-flash-1121)
    serve tensorfold-hy4 "${drafts[@]}" -- "$model" --host 127.0.0.1 --port "$PORT" --name hy4-flash \
        --context "${CONTEXT:-262144}" --max-tokens "${CONTEXT:-262144}" --temperature 0.9 --top-p 1.0 \
        "${budget[@]}" ${EXTRA:-}
    wait_ready tensorfold-hy4 "$PORT" || failed tensorfold-hy4
}

# Upstream TensorFold's native server, not this checkout's Python engine: TrueScore 94.1 and planning 62.6, thinking
# off, ready in 44 s with 40 GiB available after load (2026-10-18). It runs the checkpoint's own FP8/NVFP4 math
# (--precision checkpoint, the Blackwell default), whose replies differ from --precision full's (KL 0.0077 nats).
# Since 20 Dec it runs a source build of upstream main 9b732fc988 (1.4.6) plus our continue_final_message for
# reasoning (Z1) and two load and tool-argument fixes, branch feat/continue-final-message 12f27bea59 in
# tensorfold/continue-final-message: TrueScore 93.5 against 1.2.2's 93.8, paired +0.5 [-2.1, +3.0], decode +2%
# (notes tf-runs/zig-guard-1219/s1). NATIVE=$MODELS/tensorfold-1.2.2-linux-aarch64 serves the release again.
# The native server has no thinking guard of its own. The decision model starts beside it on GUARD_PORT (GUARD=0: none)
# for the gateway's guard check, which keys on the model name. d1 fits beside it too: 7.3 GiB of the 40.
super() {
    local model="${SUPER_MODEL:-$MODELS/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4}"
    local guard_dir="${GUARD_MODEL:-$MODELS/KnowLine-4B-Gen5.5-serve}" guard_name
    NATIVE="${NATIVE:-$MODELS/tensorfold-1.4.6-z1-linux-aarch64}"
    [ -e "$model/config.json" ] || die "no checkpoint at $model (run ./prepare.sh nemotron-3.5-super)"
    [ "${GUARD:-1}" = 0 ] || [ -e "$guard_dir/joint_head.safetensors" ] || [ -e "$guard_dir/label_readout.json" ] \
        || die "no decision model at $guard_dir (run ./prepare.sh knowline, or GUARD=0)"
    guard_name=$(basename "$guard_dir"); guard_name="${GUARD_NAME:-${guard_name%-serve}}"; guard_name="${guard_name,,}"
    [ -x "$NATIVE/bin/tensorfold-native" ] || die "no native server at $NATIVE/bin/tensorfold-native (build it: notes tf-runs/zig-guard-1219, or NATIVE=\$MODELS/tensorfold-1.2.2-linux-aarch64 from ./prepare.sh nemotron-3.5-super)"
    # WebP does not serve: 1.2.2 decodes it only through libwebp 1.6.0's libwebpdecoder, which the archive does not ship
    [ -e "$NATIVE/lib/libturbojpeg.so.0" ] || echo "run: no $NATIVE/lib/libturbojpeg.so.0, so the server refuses JPEG images (PNG serves)" >&2
    local budget=()
    [ "${THINK_BUDGET:-8000}" = 0 ] || budget=(--thinking-budget "${THINK_BUDGET:-8000}")
    [ "${D1:-0}" = 0 ] && [ "${GUARD:-1}" = 0 ] || IMAGE=$(image)   # only d1 and the guard run this checkout's image
    stop_all
    # --parallel 8 as 1.2.2 chose: 1.4.6 picks 64 lanes alone, past Nemotron's 63 slots (TooManySequences, 19 Dec)
    # 1.1.0 and later allocate the prompt cache up front (16 GiB by default: 49 snapshot slots plus copied rows), where 1.0.12 only
    # capped it; at 6 GiB Super leaves room for d1 beside it (18 Oct: 20 GiB available alone with the default)
    serve_native tensorfold-super -- "$model" --host 127.0.0.1 --port "$PORT" --name nemotron-3.5-super \
        --context "${CONTEXT:-131072}" --max-tokens "${CONTEXT:-131072}" --precision checkpoint --vision \
        --prompt-cache-gib "${SUPER_PROMPT_CACHE_GIB:-6}" --parallel "${SUPER_PARALLEL:-8}" "${budget[@]}" ${EXTRA:-}
    if [ "${GUARD:-1}" != 0 ]; then
        guard_serve "$guard_dir" "$guard_name"
        wait_ready guard-serve "$GUARD_PORT" || failed guard-serve
    fi
    wait_ready tensorfold-super "$PORT" || failed tensorfold-super
    d1
}

# DeepSeek V4.1 on Mia's recipe (upstream Zig TensorFold 83b5b7f1 plus its patches, image tensorfold-dsv41:...), where
# this checkout's port trailed it (19 Dec, spark-143b): 37-40 tok/s decode at 1 stream and 83-85 at 4 against 26-30
# and 41-44, prefill 1,916-2,039 tok/s against 755-783, 1M context against 65K (notes tf-runs/dsv41-1218). Its
# start.sh builds nothing here: the image, weights, Engram shards and assets come from its scripts/prepare-tp1.sh.
# Loading takes 17-18 minutes and leaves 4.4 GiB available, so no guard and no d1 run beside it.
dsv41() {
    local recipe="${DSV41_RECIPE:-$HOME/workspace/recipes/DeepSeek-V4.1-Flash-1214-One-DGX-Spark}"
    [ -x "$recipe/start.sh" ] || die "no DeepSeek V4.1 recipe at $recipe"
    stop_all
    # VISION=0: the sidecar needs 6 GiB more. start.sh runs prepare-tp1.sh only when its prepared marker is stale
    ( cd "$recipe" && env CONTAINER_NAME=tensorfold-dsv41 HOST=127.0.0.1 PORT="$PORT" SERVED_NAME=deepseek-v4.1-flash \
        CONTEXT="${CONTEXT:-1048576}" PARALLEL="${PARALLEL:-4}" VISION=0 WAIT_TIMEOUT=2400 \
        ./start.sh ${EXTRA:-} ) || { docker logs tensorfold-dsv41 2>&1 | tail -5 >&2; die "the DeepSeek V4.1 recipe did not start"; }
    wait_ready tensorfold-dsv41 "$PORT" || failed tensorfold-dsv41
}

# NemoChonk Nano 95B-A7B on Mia's recipe: its own C++/CUDA engine and a Python HTTP front, run on the host as the
# systemd user units nemochonk-engine and nemochonk-http (no container). The engine quantizes the safetensors to MXFP8
# at load, which the recipe times at 17 minutes, and holds 86.8 GiB at 524,288 tokens and 8 slots, so no d1 runs
# beside it. KnowLine-4B does (GUARD=1, the default). The clone serves local/spark-serve, our upstream PR branch
# pr/conversations on Mia's b5d52bb: it adds thinking_budget (NC_THINKING_BUDGET is the default, THINK_BUDGET here as
# for TensorFold), gives a request without max_tokens the rest of the window (it stopped at 2,048), and fixes the
# conversations that answered 500. The old clone is local/spark-serve-efa3b08.
nemochonk_recipe() { echo "${NEMOCHONK_RECIPE:-$HOME/workspace/recipes/NemoChonk-Nano-Mistral-5-Nano-DGX-Spark}"; }
nemochonk_up() { systemctl --user is-active --quiet nemochonk-engine nemochonk-http 2>/dev/null; }

# NemoChonk runs on one of two engines. mia is Mia's recipe above, the Reference engine. spark is our NemoChonk Engine
# from spark-engines (C++/CUDA, one model): the binary NEMOCHONK_ENGINE_BIN, run on the host as one process. Its PID
# and binary path sit in $STATE/nemochonk-spark.pid, so stop and status find it by PID. NEMOCHONK_ENGINE=spark picks
# it for that start; with the variable unset run.sh starts Mia's recipe as before. Under the swap endpoint the
# variable comes from the environment of `./run.sh swap`, because swap.py passes its own to the run.sh it starts.
nemochonk_engine() {
    case ${NEMOCHONK_ENGINE:-mia} in
        mia|spark) echo "${NEMOCHONK_ENGINE:-mia}" ;;
        *) die "NEMOCHONK_ENGINE=$NEMOCHONK_ENGINE: NemoChonk runs on spark or mia" ;;
    esac
}
nemochonk_bin() { echo "${NEMOCHONK_ENGINE_BIN:-$HOME/workspace/spark-engines/build/engines/nemochonk/nemochonk}"; }

nemochonk_spark_pid() {  # prints the Engine's PID while the process the pid file names still runs its binary
    local pid bin
    read -r pid bin 2>/dev/null < "$STATE/nemochonk-spark.pid" || return 1
    # the binary's path in the command line, not /proc/<pid>/exe: a rebuild while it serves turns exe into "(deleted)"
    [ -n "$pid" ] && tr '\0' '\n' < "/proc/$pid/cmdline" 2>/dev/null | grep -qxF "$bin" && echo "$pid"
}

nemochonk_spark_stop() {  # pid: SIGTERM, up to 30 s for the Engine to free its memory, then SIGKILL
    local i
    kill "$1" 2>/dev/null || true
    for i in $(seq 120); do [ -e "/proc/$1" ] || break; sleep 0.25; done
    if [ -e "/proc/$1" ]; then
        kill -9 "$1" 2>/dev/null || true
        for i in $(seq 40); do [ -e "/proc/$1" ] || break; sleep 0.25; done
    fi
    rm -f "$STATE/nemochonk-spark.pid"
}

nemochonk_spark() {  # start the Engine on PORT and wait until /v1/models answers
    local bin pid i log="$STATE/nemochonk-spark.log"
    bin=$(readlink -f "$(nemochonk_bin)")
    # The Engine binds its port only once the weights are on the device, so a server already answering there would
    # pass the readiness probe below in its place
    ! curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/" 2>/dev/null || die "something already answers on 127.0.0.1:$PORT"
    mkdir -p "$STATE"
    # setsid: the Engine outlives this run.sh and the swap endpoint's process group, as Mia's systemd units do. A
    # background job of a script leads no process group, so setsid runs the Engine in place and $! is its PID.
    # 9>&-: fd 9 is run.lock here, and an Engine that kept it would block every later run.sh while it serves
    setsid "$bin" "${NEMOCHONK_MODEL:-$MODELS/NemoChonk-Nano-95B-A7B-Preview}" --host 127.0.0.1 --port "$PORT" \
        --name nemochonk-nano --context "${CONTEXT:-524288}" --slots "${PARALLEL:-8}" >>"$log" 2>&1 </dev/null 9>&- &
    pid=$!
    echo "$pid $bin" > "$STATE/nemochonk-spark.pid"
    echo "run: the NemoChonk Engine (pid $pid) is loading; tail -f $log"
    for i in $(seq 9600); do                     # 40 minutes, Mia's ENGINE_TIMEOUT
        curl -sf -m 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && return 0
        if [ ! -e "/proc/$pid" ]; then
            rm -f "$STATE/nemochonk-spark.pid"
            tail -5 "$log" >&2
            die "the NemoChonk Engine exited while loading"
        fi
        sleep 0.25
    done
    nemochonk_spark_stop "$pid"
    die "the NemoChonk Engine did not answer within 40 minutes"
}

nemochonk() {
    local recipe
    local recipe guard_dir="${GUARD_MODEL:-$MODELS/KnowLine-4B-Gen5.5-serve}" guard_name engine
    engine=$(nemochonk_engine)
    recipe=$(nemochonk_recipe)
    if [ "$engine" = spark ]; then
        [ -x "$(nemochonk_bin)" ] || die "no NemoChonk Engine at $(nemochonk_bin) (spark-engines: cmake --preset default && cmake --build build --target nemochonk)"
    else
        [ -x "$recipe/build/nemochonk_engine" ] || die "no NemoChonk engine at $recipe/build (make -C $recipe -j8 TARGET=spark)"
    fi
    [ "${GUARD:-1}" = 0 ] || [ -e "$guard_dir/joint_head.safetensors" ] || [ -e "$guard_dir/label_readout.json" ] \
        || die "no decision model at $guard_dir (run ./prepare.sh knowline, or GUARD=0)"
    guard_name=$(basename "$guard_dir"); guard_name="${GUARD_NAME:-${guard_name%-serve}}"; guard_name="${guard_name,,}"
    [ "${GUARD:-1}" = 0 ] || IMAGE=$(image)
    stop_all
    # start.sh waits for the engine's socket (ENGINE_TIMEOUT) and the HTTP server's /health, then sends one request.
    # 64 global prefix entries (upstream 16) keep outputs as they are: 16 hold one round of 8 agent sessions, and a
    # tool loop that keeps its reasoning reuses its reply entry (notes tf-runs/nemochonk-1222/engine-review B3, 1.7 GiB).
    # A 0.80 draft temperature scale measured no gain on 23 Dec (window 9), so upstream's 0.92 stays.
    # The verify shortlist (recipe phase1/s6) scores 1-stream verify steps from an MXFP4 top 4,096 with an exact
    # rerank: 0 min_p misses and 0 logit mismatches over 52,950 live rows, +3.0% at 1 stream, 408 MiB
    # (notes tf-runs/nemochonk-1222/specs, window 12b). Recipes without it ignore the variable
    # MXFP4 decode copies of the GDP weights (Mia's GDP_QUANT=mxfp4) and of the trunk (TRUNK_QUANT=mxfp4, which keeps
    # MXFP8 for prefill only with upstream PR #17, recipe phase2/s3) change outputs: TrueScore 93.0 against 90.3 for
    # MXFP8, paired quality +2.4 [-0.2, +6.0], and +15.8% decode, +1.6 GiB (window 14, 25 Dec). A recipe without
    # PR #17 loses Track B prefill under TRUNK_QUANT=mxfp4, so serve older recipes with TRUNK_QUANT=mxfp8
    if [ "$engine" = spark ]; then
        nemochonk_spark
    else
        ( cd "$recipe" && env HOST=127.0.0.1 PORT="$PORT" MODEL_NAME=nemochonk-nano MODEL_DIR="${NEMOCHONK_MODEL:-$MODELS/NemoChonk-Nano-95B-A7B-Preview}" \
            MAX_SEQ_LEN="${CONTEXT:-524288}" MAX_SLOTS="${PARALLEL:-8}" ENGINE_TIMEOUT=2400 NO_ANIM=1 NO_COLOR=1 NC_THINKING_BUDGET="${THINK_BUDGET:-8000}" \
            NC_PREFIX_GLOBAL_LRU="${NC_PREFIX_GLOBAL_LRU:-64}" NC_VERIFY_SHORTLIST="${NC_VERIFY_SHORTLIST:-1}" \
            GDP_QUANT="${GDP_QUANT:-mxfp4}" TRUNK_QUANT="${TRUNK_QUANT:-mxfp4}" \
            ./start.sh ) || { tail -5 "$recipe/run/engine.log" >&2; die "the NemoChonk recipe did not start"; }
        curl -sf -m 5 "http://127.0.0.1:$PORT/v1/models" >/dev/null || die "NemoChonk does not answer on 127.0.0.1:$PORT"
    fi
    echo "run: nemochonk answers on http://127.0.0.1:$PORT/v1"
    # The decision model starts after NemoChonk, so its admission counts NemoChonk's memory. It serves harnesses on
    # GUARD_PORT and steers nothing: the gateway's think_guard needs an engine that continues a reply, which the
    # recipe does not. A guard that does not start leaves NemoChonk serving.
    if [ "${GUARD:-1}" != 0 ]; then
        guard_serve "$guard_dir" "$guard_name"
        if wait_ready guard-serve "$GUARD_PORT"; then
            echo "run: $guard_name answers on http://127.0.0.1:$GUARD_PORT/v1, $(avail_mib) MiB available"
        else
            docker logs guard-serve 2>&1 | tail -3 >&2; docker rm -f guard-serve >/dev/null 2>&1
            echo "run: $guard_name did not start beside NemoChonk; NemoChonk serves without it" >&2
        fi
    fi
}

glm() {
    # The hybrid (Sushi's routed experts on Mosaic 12L's dense part) over Mosaic 12L: TrueScore 93.6 against 86.5,
    # paired difference +2.7 [-1.1, +7.3] over 76 scenarios, decode 5-7% slower (2026-10-13)
    # 262,144 tokens since 16 Dec: a 248,532-token prompt filled at 545 tok/s with 12.7 GiB available at least, and a
    # 195,496-token one decoded json at 55.6 tok/s after (tf-runs/opt-1216 window A; was 98,304)
    local model="${GLM_MODEL:-$MODELS/glm53-flash-sushi-experts-mosaic-dense}" drafter=() context=262144
    [ -e "$model/config.json" ] || die "no checkpoint at $model (run ./prepare.sh glm-5.3-flash, or GLM_MODEL=$MODELS/glm53-flash-mosaic-12l)"
    case "${DRAFTER:-cfontes}" in
        cfontes) drafter=(--drafter "$MODELS/GLM-5.3-Flash-DFlash2-TR3-v3") ;;
        modal)   drafter=(--drafter "$MODELS/GLM-5.3-Flash-DFlash") ;;
        none)    ;;
        *)       drafter=(--drafter "$DRAFTER") ;;
    esac
    [ ${#drafter[@]} = 0 ] || [ -e "${drafter[1]}/config.json" ] || die "no draft model at ${drafter[1]} (./prepare.sh glm-5.3-flash, or DRAFTER=none)"
    # Without a budget, single turns of a canon review thought for 17,410 and 21,193 tokens and one ran past 998 s
    # (2026-10-15/16). Each such turn also costs the next one its reasoning again as prompt, at about 310 tok/s.
    local budget=()
    [ "${THINK_BUDGET:-8000}" = 0 ] || budget=(--thinking-budget "${THINK_BUDGET:-8000}")
    # with thinking off GLM reasons in its answer on 3 of 176 coding replies and ran to the 98k window (40-45 min);
    # its longest finished reply was 18,279 tokens (tf-runs/bench3). A request that names max_tokens keeps it
    budget+=(--answer-budget "${ANSWER_BUDGET:-24576}")
    # kept prompt states also go to disk, so a conversation's next turn after a swap or restart reads its state back
    local states=()
    [ "${STATES:-1}" = 0 ] || states=(-v tensorfold-states:/states -e TENSORFOLD_GLM_STATES=/states -e "TENSORFOLD_GLM_STATES_GIB=${STATES_GIB:-64}" -e "TENSORFOLD_GLM_STATES_TTL_H=${STATES_TTL_H:-72}")
    IMAGE=$(image)
    stop_all
    [ "$(avail)" -ge 100 ] || echo "run: $(avail) GiB available; GLM needs about 100 and the server refuses to start with less" >&2
    # TENSORFOLD_MEMORY_RESERVE_GIB=11: the server keeps a tenth of the memory free by default (12.2 GiB), which GLM at
    # 98,304 tokens fits under only while 119.4 of the Spark's 121.7 GiB are available; 2 of 6 loads were refused at
    # 119.2 and 119.4 (2026-10-13). A loaded GLM leaves 14 to 16 GiB available either way.
    # A boot can still be refused while the last of the memory returns: try again, up to 4 times.
    local try
    for try in 1 2 3 4; do
        docker rm -f tensorfold-glm >/dev/null 2>&1 || true
        # Two GLM switches serve off their code defaults. TF_GLM_DENSE_PROMPT=1: prompt rows through the dense matmul,
        # 310 -> 362 tok/s on a 20,500-token prompt; replies change (TrueScore -0.7 [-4.0, +2.6]), and the default 0 is
        # the only path where a resumed reply's end is exact. TF_GLM_CALIBRATE=0: no 5 s of draft timing at start; only
        # the `auto:...` chooser reads it (TIMING=1 keeps it).
        # The code defaults already serve TF_GLM_LAZY_SPARSE=1 (long-context graphs captured at first use),
        # TF_GLM_DFLASH_COPIES=1 and TF_GLM_COPY_BACK=8 (DFlash2 rounds verify copies of earlier text); COPIES=0
        # serves without the copies
        local copies=()
        [ -z "${COPIES:-}" ] || copies=(-e "TF_GLM_DFLASH_COPIES=$COPIES")
        serve tensorfold-glm -e TF_GLM_DENSE_PROMPT=1 -e TF_GLM_CALIBRATE="${TIMING:-0}" -e TENSORFOLD_MEMORY_RESERVE_GIB=11 "${copies[@]}" "${states[@]}" -- "$model" --tp 1 --host 127.0.0.1 --port "$PORT" --name "${GLM_NAME:-glm-5.3-flash}" \
            --context "${CONTEXT:-$context}" --max-tokens "${CONTEXT:-$context}" "${drafter[@]}" "${budget[@]}" ${EXTRA:-}
        # no d1 beside GLM: GLM leaves 17 GiB, and d1's load took it under 8 GiB (2026-10-17)
        wait_ready tensorfold-glm "$PORT" && return 0
        [[ $(docker logs tensorfold-glm 2>&1) == *'memory budget cannot fit'* ]] || break
        echo "run: refused for lack of memory ($(avail) GiB available), trying again in 2 s" >&2
        sleep 2
    done
    failed tensorfold-glm
}

status() {
    local n pid any=0
    swapping && { any=1; echo "swap endpoint: 127.0.0.1:$PORT $(curl -s -m 3 "http://127.0.0.1:$PORT/swap")"; PORT="${BACKEND_PORT:-30002}"; }
    for n in $NAMES; do
        up "$n" || continue
        any=1
        [ "$n" = tensorfold-build ] && { echo "tensorfold-build: installing this checkout into an image"; continue; }
        local port=$PORT
        case $n in guard-serve|clef-serve) port=$GUARD_PORT ;; d1-serve) port=$D1_PORT ;; esac
        curl -sf -m 3 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1 && echo "$n: ready on 127.0.0.1:$port" || echo "$n: loading"
    done
    if nemochonk_up; then
        any=1
        curl -sf -m 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && echo "nemochonk: ready on 127.0.0.1:$PORT" || echo "nemochonk: loading"
    fi
    if pid=$(nemochonk_spark_pid); then
        any=1
        # the Engine answers /health 503 after a sticky CUDA fault, and binds no port until its weights are loaded
        case $(curl -s -o /dev/null -w '%{http_code}' -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null) in
            200) echo "nemochonk (spark Engine, pid $pid): ready on 127.0.0.1:$PORT" ;;
            503) echo "nemochonk (spark Engine, pid $pid): faulted, /health answers 503; ./run.sh stop ends it" ;;
            *)   echo "nemochonk (spark Engine, pid $pid): loading" ;;
        esac
    fi
    [ "$any" = 1 ] || echo "nothing is running"
}

command -v docker >/dev/null || die "docker is not installed"
# one start at a time: two direct runs would both stop_all, then load two models side by side. A run that hands the
# load to the swap endpoint (ask_swap) takes no lock: the endpoint's own run.sh child takes it, and would otherwise wait
# behind this process for the whole swap. A load that falls back from ask_swap (the endpoint ended after the first
# check) takes the lock then
run_locked=
take_lock() {
    [ -n "$run_locked" ] && return
    mkdir -p "$STATE"; exec 9>"$STATE/run.lock"; flock 9; run_locked=1
}
case "${1:-}" in
    qwen-flash-next|glm-5.3-flash|qwen-flash-next-fp4|qwen4-35b|qwen-27b|nemotron-bolt|lfm2-24b|nemotron-3.5-super|hy4-flash|deepseek-v4.1-flash|nemochonk-nano)
        if [ -n "${TF_SWAP_CHILD:-}" ] || ! swapping; then take_lock; fi ;;
esac
case "${1:-}" in
    "")              swap nemochonk-nano ;;
    qwen-flash-next) ask_swap "$1" || { take_lock; qwen; } ;;
    glm-5.3-flash)   ask_swap "$1" || { take_lock; glm; } ;;
    qwen-flash-next-fp4) ask_swap "$1" || { take_lock; qwen_fp4; } ;;
    qwen4-35b)       ask_swap "$1" || { take_lock; qwen4_35b; } ;;
    qwen-27b)        ask_swap "$1" || { take_lock; qwen27; } ;;
    nemotron-bolt)   ask_swap "$1" || { take_lock; bolt; } ;;
    lfm2-24b)        ask_swap "$1" || { take_lock; lfm2; } ;;
    nemotron-3.5-super) ask_swap "$1" || { take_lock; super; } ;;
    hy4-flash)       ask_swap "$1" || { take_lock; hy4; } ;;
    deepseek-v4.1-flash) ask_swap "$1" || { take_lock; dsv41; } ;;
    nemochonk-nano)  ask_swap "$1" || { take_lock; nemochonk; } ;;
    swap)            swap "${2:-}" ;;
    guard)           take_lock; guard "${2:-}" ;;
    stop)            if swapping; then stop_swap; fi
                     stop_all ;;
    status)          status ;;
    *) sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
