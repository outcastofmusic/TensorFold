#!/usr/bin/env bash
# Download what run.sh serves on one DGX Spark, into $MODELS (default ~/models), and build the image-input weights.
#
#   ./prepare.sh                  both models
#   ./prepare.sh qwen-flash-next  Qwen3.8 Flash Next (80 GB), KnowLine-4B (8.8 GB), image tower (0.9 GB)
#   ./prepare.sh glm-5.3-flash    GLM-5.3 Flash hybrid (Sushi experts on Mosaic 12L's dense part, 182 GB of downloads)
#                                 and its draft model (2.3 GB)
#   ./prepare.sh qwen-flash-next-fp4   NVIDIA's Qwen3.8 Flash Next FP4-Local (96 GB) and KnowLine-4B
#   ./prepare.sh qwen4-35b        RadixArk's Qwen4-35B-A3B NVFP4 (46.9 GB) and KnowLine-4B
#   ./prepare.sh qwen-27b         Qwen3.8-27B dense, EXL3 3.00bpw (13 GB), and z-lab's DFlash2 draft model (3.6 GB)
#   ./prepare.sh nemotron-bolt    Nemotron 3.5 Bolt 74B-A9B 24 GB (23 GB) and its LiLiCorr draft model (0.9 GB)
#   ./prepare.sh d1               d1-3B, Liquid AI's decision model (6.3 GB), the sidecar run.sh starts beside each model;
#                                 LFM Open License v1.0: commercial use only below US$10M annual revenue
#   ./prepare.sh knowline         PelaAI's KnowLine-4B (8.8 GB, Apache-2.0), the thinking guard run.sh starts: at 0.6
#                                 it closed the same paragraphs as Clef-Flash, 334/336 against 313/336, in 13 GiB against 20-22
#   ./prepare.sh clef-flash       Cloudflare's Clef-Flash (18 GB), the guard before KnowLine (GUARD_MODEL=$MODELS/clef-flash)
#   ./prepare.sh lfm2-24b         Liquid's LFM2.5-24B-A2B in block FP8 (24.75 GB; LFM Open License v1.0: commercial
#                                 use only under US$10M annual revenue)
#   ./prepare.sh nemotron-3.5-super   Nemotron 3.5 Super VL 120B-A12B NVFP4 (75.1 GB) and upstream TensorFold's native
#                                 1.2.2 server for linux-aarch64 (45.8 MB), which serves it in place of this checkout
#   ./prepare.sh hy4-flash        Tencent's Hy4-flash in Avifenesh's NVFP4 pack (161.1 GB, 66 GB of it Engram tables read
#                                 from disk; Tencent Hy License 1.0)
#
# Needs Docker with the NVIDIA runtime. Downloads run inside the serving image, so the host needs no Python packages.
# A gated or rate-limited download reads HF_TOKEN from the environment. Reruns resume and skip what is complete.
#
# GLM_DRAFTER_REPO picks the GLM draft model. The default, cfontes/GLM-5.3-Flash-DFlash2-TR3-v3, is a finetune of
# incoai/GLM-5.3-Flash-DFlash2 (CC-BY-NC-ND-4.0): personal use. modal-labs/GLM-5.3-Flash-DFlash is MIT and 3-4% slower.
# Both download at a pinned revision; another repo needs GLM_DRAFTER_REV.
#
# GLM_PACK=mosaic fetches Mosaic 12L alone (90 GB). The default also fetches the Sushi pack's 42 routed-expert files
# (82 GB) and assembles the hybrid run.sh serves: TrueScore 93.6 against Mosaic's 86.5, 5-7% slower (2026-10-13).
set -euo pipefail

MODELS="${MODELS:-$HOME/models}"
IMAGE="${TF_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
GLM_DRAFTER_REPO="${GLM_DRAFTER_REPO:-cfontes/GLM-5.3-Flash-DFlash2-TR3-v3}"
declare -A DRAFTER_REV=(
    [cfontes/GLM-5.3-Flash-DFlash2-TR3-v3]=45f7e139584e299f9850c9f92df2c4563a470432
    [modal-labs/GLM-5.3-Flash-DFlash]=dae6d319510889a7f1ac5242d5b7fb2d5d95eb05
)
GLM_DRAFTER_REV="${GLM_DRAFTER_REV:-${DRAFTER_REV[$GLM_DRAFTER_REPO]:-}}"
SRC="$(cd "$(dirname "$0")" && pwd)"

# repo, revision, folder under $MODELS: the revisions the fork's numbers were measured on
QWEN=(turboderp/Qwen3.8-Flash-Next-exl3 69e33439ae950f17bcbe95c98f117d80f759ab6d Qwen3.8-Flash-Next-exl3-3.05bpw)
CLEF=(Cloudflare/clef-flash 17f0b0ad64efb65d273590632833508766b2aae6 clef-flash)
KNOWLINE=(PelaAI/KnowLine-4B-Gen5.5 779944d2cc8ffa19cef386aee83c83bcb967ade2 KnowLine-4B-Gen5.5)
GLM=(0xSero/GLM-5.3-Flash-EXL3-Spark 2642851741fc833764e77d03039117be559dc83e glm53-flash-mosaic-12l)
SUSHI=(beamster/GLM-5.3-Flash-Sushi-2.4bpw 0bc3bf157723d2bb7723e31118addf48b22101b0 glm53-flash-sushi-2.4bpw)
HYBRID=glm53-flash-sushi-experts-mosaic-dense
QWEN_FP4=(nvidia/Qwen3.8-Flash-Next-FP4-Local b9ce18a6887e18c089fdea8509a33e63429a3300 Qwen3.8-Flash-Next-FP4-Local)
QWEN4=(RadixArk/Qwen4-35B-A3B-NVFP4 b5e5f103d0413640b83981af5b9cb932fd0e6d53 Qwen4-35B-A3B-NVFP4-radixark)
QWEN27=(turboderp/Qwen3.8-27B-exl3 6fe61ad620abfe97c5b49f9722c2bceeea4ccc28 Qwen3.8-27B-exl3-3.00bpw)   # branch 3.00bpw
QWEN27_DRAFT=(z-lab/Qwen3.8-27B-DFlash2 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 Qwen3.8-27B-DFlash2)
BOLT=(nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB c6cc2e8ffa353403213d6b9b18aaf8eb684d705a Nemotron-3.5-Bolt-74B-A9B-24GB)
BOLT_DRAFT=(nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr abd478065678ee83a93821c4b3f512da24e4cecb Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr)
D1=(LiquidAI/d1-3B 051bcc464b01b9f92942b364d9586b0ef5912432 d1-3B)
LFM2=(LiquidAI/LFM2.5-24B-A2B-FP8 f54bf39547fd5b7955abb9fe8d1b151e31fbbddb LFM2.5-24B-A2B-FP8)
HY4=(Avifenesh/Hy4-flash-NVFP4 f9eac06cf022cfd3dc2e8ed423922466b2adcd87 Hy4-flash-NVFP4)
SUPER=(nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 82d93699acd3be9e4617c53360fe5b3f5dbeb1b3 NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4)
# upstream's release archive (version, sha256): its bin/ and lib/ are what run.sh's NATIVE points at
NATIVE=(1.2.2 17632c30f761e7f9051255744a17fc36f0b9c0d46343d47617bb34e7ec4e4128)

die() { echo "prepare: $*" >&2; exit 1; }

fetch() {  # repo revision folder [file ...]: the whole repo, or the files named
    local repo=$1 rev=$2 dir="$MODELS/$3"
    shift 3
    echo "prepare: $repo -> $dir"
    # -e HF_TOKEN with no value copies it from this environment, so the token stays out of the command line
    docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_TOKEN \
        -v "$MODELS:$MODELS" "$IMAGE" \
        hf download "$repo" "$@" ${rev:+--revision "$rev"} --local-dir "$dir" >/dev/null
    [ -e "$dir/config.json" ] || die "$dir has no config.json after the download"
}

qwen() {
    fetch "${QWEN[@]}"
    knowline
    # The pack stores its image tower quantized inside the shards; serving reads an FP16 copy, converted once on the CPU.
    local out="$MODELS/${QWEN[2]}-vision/vision-f16-v3.safetensors"
    if [ -e "$out" ]; then
        echo "prepare: image tower already at $out"
        return
    fi
    echo "prepare: converting the image tower (about 2 minutes)"
    mkdir -p "$(dirname "$out")"
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$MODELS:$MODELS" -v "$SRC:/tf:ro" "$IMAGE" \
        bash -c "cp -r /tf /tmp/tf && pip install -q --user --no-warn-script-location '/tmp/tf[vision]' >/dev/null && \
                 python -m tensorfold.vision.exl3_convert '$MODELS/${QWEN[2]}' '$out'"
}

qwen_fp4() {
    fetch "${QWEN_FP4[@]}"
    knowline
}

bolt() {
    fetch "${BOLT[@]}"
    fetch "${BOLT_DRAFT[@]}"
}

lfm2() {
    fetch "${LFM2[@]}"
}

# KnowLine-4B answers from label logits; run.sh serves it from a folder of links to the release plus
# label_readout.json, which names the layout. It is run.sh's default GUARD_MODEL.
knowline() {
    fetch "${KNOWLINE[@]}"
    local src="$MODELS/${KNOWLINE[2]}" view="$MODELS/${KNOWLINE[2]}-serve" f
    mkdir -p "$view"
    for f in "$src"/*; do ln -sfn "$f" "$view/"; done
    echo '{"layout": "knowline", "read_twice": true}' > "$view/label_readout.json"
    echo "prepare: KnowLine's serving folder at $view"
}

# The archive has no libturbojpeg or libwebpdecoder, so the server refuses JPEG images until lib/ holds libjpeg-turbo
# 3.1.4.1's libturbojpeg.so.0, and WebP images until it holds libwebp 1.6.0's libwebpdecoder; PNG serves without either
super() {
    fetch "${SUPER[@]}"
    local v=${NATIVE[0]} dir
    dir="$MODELS/tensorfold-$v-linux-aarch64"
    if [ -x "$dir/bin/tensorfold-native" ]; then
        echo "prepare: native server already at $dir"
        return
    fi
    # Unpacked beside $dir and moved into place only once the binary is there: an interrupted unpack leaves no
    # $dir for a rerun to skip. The trap removes the temp folder on any exit, die included.
    local tmp
    tmp=$(mktemp -d "$MODELS/.tensorfold-$v-native.XXXXXX")
    trap "rm -rf $(printf %q "$tmp")" EXIT
    echo "prepare: TensorFold $v native server -> $dir"
    curl -fsSL -o "$tmp/native.tar.gz" "https://github.com/ashhart/TensorFold/releases/download/v$v/tensorfold-$v-linux-aarch64.tar.gz" \
        || die "downloading the TensorFold $v archive failed"
    echo "${NATIVE[1]}  $tmp/native.tar.gz" | sha256sum -c --quiet \
        || die "the TensorFold $v archive does not match its pinned sha256"
    tar -xzf "$tmp/native.tar.gz" -C "$tmp" || die "unpacking the TensorFold $v archive failed"
    [ -x "$tmp/${dir##*/}/bin/tensorfold-native" ] || die "the TensorFold $v archive has no ${dir##*/}/bin/tensorfold-native"
    rm -rf "$dir"                                  # an earlier unpack's broken folder, if any
    mv "$tmp/${dir##*/}" "$dir"
    rm -rf "$tmp"
    trap - EXIT
}

glm() {
    fetch "${GLM[@]}"
    [ -n "$GLM_DRAFTER_REV" ] || die "no pinned revision for $GLM_DRAFTER_REPO: set GLM_DRAFTER_REV to a commit"
    fetch "$GLM_DRAFTER_REPO" "$GLM_DRAFTER_REV" "$(basename "$GLM_DRAFTER_REPO")"
    [ "${GLM_PACK:-hybrid}" = mosaic ] && return
    # Only the routed experts of MoE layers 3-44: the pack's dense part, MTP layer (L45) and vision tower go unused
    local i experts=(config.json)
    for i in $(seq -w 3 44); do experts+=("model-exl3-L$i.safetensors"); done
    fetch "${SUSHI[@]}" "${experts[@]}"
    if [ -e "$MODELS/$HYBRID/config.json" ]; then
        echo "prepare: hybrid already at $MODELS/$HYBRID"
        return
    fi
    # Copies Mosaic's dense tensors (6.1 GB) and links the expert files, so the Sushi folder must stay
    echo "prepare: assembling $MODELS/$HYBRID"
    docker run --rm --user "$(id -u):$(id -g)" -v "$MODELS:$MODELS" -v "$SRC:/tf:ro" "$IMAGE" \
        python /tf/tools/glm5_stacked_experts_pack.py --dense "$MODELS/${GLM[2]}" --experts "$MODELS/${SUSHI[2]}" \
        --out "$MODELS/$HYBRID"
}

command -v docker >/dev/null || die "docker is not installed"
docker info >/dev/null 2>&1 || die "cannot reach the Docker daemon (is this user in the docker group?)"
docker info 2>/dev/null | grep -qi nvidia || die "Docker has no NVIDIA runtime (install the NVIDIA Container Toolkit)"
mkdir -p "$MODELS"
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"

what="${1:-all}"
glm_need=$([ "${GLM_PACK:-hybrid}" = mosaic ] && echo 93 || echo 182)   # GB, the draft model included
case "$what" in
    qwen-flash-next) need=91 ;;
    glm-5.3-flash)   need=$glm_need ;;
    qwen-flash-next-fp4) need=106 ;;
    qwen4-35b)       need=57 ;;
    qwen-27b)        need=17 ;;
    nemotron-bolt)   need=25 ;;
    d1)              need=7 ;;
    lfm2-24b)        need=26 ;;
    hy4-flash)       need=162 ;;
    knowline)        need=9 ;;
    clef-flash)      need=18 ;;
    nemotron-3.5-super) need=76 ;;
    all)             need=$((91 + glm_need)) ;;
    *) die "unknown target '$what' (qwen-flash-next, glm-5.3-flash, qwen-flash-next-fp4, qwen4-35b, qwen-27b, nemotron-bolt, lfm2-24b, nemotron-3.5-super, hy4-flash, d1, knowline, clef-flash, or nothing for the first two)" ;;
esac
free=$(df -BG --output=avail "$MODELS" | tail -1 | tr -dc 0-9)
[ "$free" -ge "$need" ] || echo "prepare: $MODELS has $free GB free and a first download needs $need GB" >&2

case "$what" in
    qwen-flash-next) qwen ;;
    glm-5.3-flash)   glm ;;
    qwen-flash-next-fp4) qwen_fp4 ;;
    qwen4-35b)       fetch "${QWEN4[@]}"; knowline ;;
    qwen-27b)        fetch "${QWEN27[@]}"; fetch "${QWEN27_DRAFT[@]}" ;;
    nemotron-bolt)   bolt ;;
    d1)              fetch "${D1[@]}" ;;
    lfm2-24b)        lfm2 ;;
    hy4-flash)       fetch "${HY4[@]}" ;;
    knowline)        knowline ;;
    clef-flash)      fetch "${CLEF[@]}" ;;
    nemotron-3.5-super) super ;;
    all)             qwen; glm ;;
esac
echo "prepare: done. Start a model with ./run.sh <target> (./run.sh help lists them), or ./run.sh for the swap endpoint"
