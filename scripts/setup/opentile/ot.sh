#!/usr/bin/env bash
# Run in a child shell. Never change the caller's Triton or device mapping.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
py=${OT_PYTHON:-python}
usage='bash scripts/setup/opentile/ot.sh install | check | smoke <逻辑卡号> | run <命令> [参数...]'
case ${1:-help} in
    help|-h|--help) echo "$usage"; exit 0 ;;
    install|check) [[ $# == 1 ]] || { echo "$usage" >&2; exit 2; } ;;
    smoke) [[ $# == 2 && ${2:-} =~ ^[0-9]+$ ]] || { echo "$usage" >&2; exit 2; } ;;
    run) [[ $# -ge 2 ]] || { echo "$usage" >&2; exit 2; } ;;
    *) echo "$usage" >&2; exit 2 ;;
esac

dma_patch=
case ${OT_DMA_1D:-0} in
    0) ;;
    1) [[ $1 == install ]] || { echo 'OT_DMA_1D 仅用于 install，运行时用 OT_HOME 选择版本。' >&2; exit 2; }
       dma_patch="$here/contiguous-1d.patch" ;;
    *) echo 'OT_DMA_1D 只接受 0 或 1。' >&2; exit 2 ;;
esac

if [[ $1 == install ]]; then
    : "${OT_HOME:?请指定仓库外尚不存在的绝对路径}"
    if [[ -n ${OT_OFFLINE_DIR:-} ]]; then
        tools=(tar rpmkeys rpm2archive sha256sum)
    else
        : "${OT_GIT_BASE:?请指定获授权的镜像组织地址，不含凭据}"
        tools=(cmake make patch)
    fi
    jobs=${OT_JOBS:-4}
    if [[ $OT_HOME != /* || -e $OT_HOME || -L $OT_HOME || ! $jobs =~ ^[1-9][0-9]*$ ]]; then
        echo "OT_HOME 须为全新绝对路径，OT_JOBS 须为正整数。不会覆盖已有目录。" >&2
        exit 2
    fi
    for tool in git "${tools[@]}" "${CXX:-c++}" ccec "$py"; do
        command -v "$tool" >/dev/null || { echo "缺少 $tool，请核对开发依赖。受限网络的 HiDevLab 见 docs/guides/opentile.md 离线安装。" >&2; exit 2; }
    done
    "$py" -m pip --version
    umask 077
    mkdir -p "$(dirname "$OT_HOME")"
    if git -C "$(dirname "$OT_HOME")" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        echo "请将 OT_HOME 放在 Git 工作区外，避免误提交私有依赖。" >&2
        exit 2
    fi
fi

if [[ $1 == install && -n ${OT_OFFLINE_DIR:-} ]]; then
    MAX_JOBS="$jobs" PYTHON="$py" bash "$here/offline.sh" "$dma_patch"
elif [[ $1 == install ]]; then
    mkdir "$OT_HOME"
    base=${OT_GIT_BASE%/}
    for repo in OpenTileAS OpenTileConverter; do
        dir="$OT_HOME/$repo"
        if [[ $repo == OpenTileAS ]]; then
            ref=${OT_AS_REF:-main}
            ir=third_party/OpenTileIR
        else
            ref=${OT_CONVERTER_REF:-main}
            ir=third_party/opentile/OpenTileIR
        fi
        git init -q "$dir"
        git -C "$dir" remote add origin "$base/$repo.git"
        git -C "$dir" fetch --depth 1 origin "$ref"
        git -C "$dir" checkout -q --detach FETCH_HEAD
        git -C "$dir" config "submodule.$ir.url" "$base/OpenTileIR.git"
        git -C "$dir" submodule update --init --depth 1
        {
            echo "$repo $(git -C "$dir" rev-parse HEAD)"
            git -C "$dir" submodule status
        } >> "$OT_HOME/revisions.txt"
    done

    # Upstream's LLVM build resets its submodules. Only use the new clone above.
    as="$OT_HOME/OpenTileAS"
    if [[ -n $dma_patch ]]; then git -C "$as" apply "$dma_patch"; fi
    (cd "$as" && bash build-tools/build.sh -m llvm -j"$jobs")
    cmake -S "$as" -B "$as/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$as/build" --target opentileas tile-opt tile-translate --parallel "$jobs"
    export MAX_JOBS="$jobs" TRITON_HOME="$OT_HOME/runtime"
    export TRITON_BUILD_WITH_CCACHE=false TRITON_BUILD_WITH_CLANG_LLD=false TRITON_SKIP_NVIDIA_DOWNLOAD=1
    "$py" -m pip install --no-deps --target "$OT_HOME/python" "$OT_HOME/OpenTileConverter"
fi
if [[ -n $dma_patch ]]; then
    echo "OT_DMA_1D=1 patch-blob $(git hash-object "$dma_patch")" >> "$OT_HOME/revisions.txt"
fi

if [[ -n ${OT_HOME:-} && -d $OT_HOME/build/as/bin ]]; then
    export PATH="$OT_HOME/build/as/bin:$OT_HOME/build/converter/bin:$OT_HOME/llvm-f6ded0be-ubuntu-x64/bin:$PATH"
    export PYTHONPATH="$OT_HOME/Converter/python${PYTHONPATH:+:$PYTHONPATH}"
    export TRITON_HOME="$OT_HOME/build/runtime" TRITON_CACHE_DIR="$OT_HOME/build/runtime/cache"
elif [[ -n ${OT_HOME:-} ]]; then
    if [[ ! -d $OT_HOME/python/triton || ! -x $OT_HOME/OpenTileAS/build/bin/opentileas ]]; then
        echo "OT_HOME 不完整。若使用已激活的外部环境，请 unset OT_HOME。" >&2
        exit 2
    fi
    export PATH="$OT_HOME/OpenTileAS/build/bin:$OT_HOME/OpenTileAS/third_party/llvm-project/build/bin:$PATH"
    export PYTHONPATH="$OT_HOME/python${PYTHONPATH:+:$PYTHONPATH}"
    export TRITON_HOME="$OT_HOME/runtime" TRITON_CACHE_DIR="$OT_HOME/runtime/cache"
fi
export TRITON_BACKENDS_IN_TREE=1 TRITON_BACKEND=opentile
export OPENTILE_TARGET=opentile_ascend TRITON_ASCEND_ARCH=Ascend950PR_9579
case $1 in
    run) shift; exec "$@" ;;
    check|install) exec "$py" -B "$here/check.py" ;;
    smoke) exec "$py" -B "$here/check.py" "$2" ;;
esac
