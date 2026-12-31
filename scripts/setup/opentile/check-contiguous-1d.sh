#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    echo 'usage: check-contiguous-1d.sh BASE_TILE_OPT DMA_TILE_OPT' >&2
    exit 2
fi

here=$(dirname -- "${BASH_SOURCE[0]}")

check() {
    local tile_opt=$1 fixture=$2 prefix=$3
    printf 'Checking %s (%s)\n' "$tile_opt" "$prefix"
    "$tile_opt" --npu-normalize "$fixture" |
        "${FILECHECK:-FileCheck}" --dump-input=fail --check-prefix="$prefix" "$fixture"
}

check "$1" "$here/contiguous-1d-i32.mlir" CHECK
check "$2" "$here/contiguous-1d-i32.mlir" CHECK
check "$1" "$here/contiguous-1d-clamped.mlir" BASE
check "$2" "$here/contiguous-1d-clamped.mlir" PROVEN
