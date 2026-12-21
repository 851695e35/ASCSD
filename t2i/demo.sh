#!/usr/bin/env bash
# Select one backbone and one or more training methods. Settings live in config.yaml.
set -euo pipefail

methods=(ca vel traj cons dm dm_ida dm_vel)

usage() {
    cat <<EOF
Usage: bash t2i/demo.sh BACKBONE METHOD [METHOD ...] [OPTIONS]

Backbones   sd35m sd35l flux4b flux9b
Methods     ${methods[*]}
            Use all to run every method sequentially.

Training    --model DIR --prompts FILE
Options     --batch N --steps N --save-every N --output DIR --config FILE
Preview     --dry-run prints each resolved recipe without using GPUs.

GPUS defaults to 4. Set GPUS=1 for single-process training.
All relative paths start at the repository root.

Examples
  bash t2i/demo.sh sd35m all --dry-run
  bash t2i/demo.sh flux4b vel traj cons --model weights/flux4b --prompts data/train.txt
  GPUS=1 bash t2i/demo.sh sd35m dm_vel --model weights/sd35m --prompts data/train.txt --batch 1
EOF
}

fail() {
    printf '%s\n' "$1" >&2
    exit 2
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    sd35m|sd35l|flux4b|flux9b) backbone=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac

# Check the complete selection before starting the first job.
selected=()
if [[ ${1:-} == all ]]; then
    selected=("${methods[@]}")
    shift
else
    while (( $# )) && [[ $1 != -* ]]; do
        [[ $1 =~ ^[a-z_]+$ && " ${methods[*]} " == *" $1 "* ]] || fail "Unknown method '$1'. See --help."
        [[ " ${selected[*]} " != *" $1 "* ]] || fail "Repeated method '$1'."
        selected+=("$1")
        shift
    done
fi
(( ${#selected[@]} )) || fail "Choose a method or all. See --help."

gpus=${GPUS:-4}
[[ $gpus =~ ^[1-9][0-9]*$ ]] || fail "GPUS must be a positive integer."
dry_run=0
model=""
prompts=""
args=()
while (( $# )); do
    case "$1" in
        --dry-run) dry_run=1; args+=("$1"); shift ;;
        --model|--prompts|--config|--output|--steps|--batch|--save-every)
            [[ -n ${2:-} && $2 != --* ]] || fail "Missing value for $1."
            if [[ $1 == --model ]]; then model=$2; fi
            if [[ $1 == --prompts ]]; then prompts=$2; fi
            args+=("$1" "$2")
            shift 2 ;;
        *) fail "Unknown option '$1'. See --help." ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
launcher=(python -m t2i.train)
if (( ! dry_run )); then
    [[ -d $model ]] || fail "Set --model to a local Diffusers directory."
    [[ -f $prompts ]] || fail "Set --prompts to a text or JSONL file."
    if (( gpus > 1 )); then
        launcher=(torchrun --standalone --nproc_per_node="$gpus" -m t2i.train)
    fi
fi

for method in "${selected[@]}"; do
    printf 'ASCSD  %s / %s\n' "$backbone" "$method" >&2
    "${launcher[@]}" --backbone "$backbone" --method "$method" "${args[@]}"
done
