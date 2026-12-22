#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Only patch private copies of the CANN headers.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${1:?pass the installed msa_index_score/op_kernel directory}
out=${2:?pass a new output directory or --check}
test -f "$src/arch22/msa_index_score_kernel_arch22.h" || {
    echo "Missing MsaIndexScore A3 headers in $src" >&2
    exit 1
}
if [[ "$out" != --check ]]; then
    root=${ASCEND_HOME_PATH:?source the CANN set_env.sh first}
    mkdir -p "$out"
    out=$(cd "$out" && pwd)
    for file in stock.so cursor.so; do
        if [[ -e "$out/$file" ]]; then
            echo "Already exists: $out/$file" >&2
            exit 1
        fi
    done
fi
work=$(mktemp -d "${TMPDIR:-/tmp}/msa-index-score.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cp -RL "$src" "$work/op_kernel"
cd "$work/op_kernel"
patch -f -F 0 -p1 < "$here/wide.patch"
cp "$here/page16.inc" arch22/
for tag in stock cursor; do
    if [[ "$tag" == cursor ]]; then
        patch -f -F 0 -p1 < "$here/rprefetch.patch"
    fi
    if [[ "$out" == --check ]]; then
        continue
    fi
    "${root}/bin/bisheng" -xasc --npu-arch=dav-2201 -std=c++17 -O2 -fPIC -shared \
        -DMSA_KERNEL="msa_rprefetch_${tag}_k33" \
        -I"$work/op_kernel" -I"$root/include" -I"$root/include/ascendc" \
        -I"$root/compiler/tikcpp/tikcfw" -I"$root/compiler/tikcpp/tikcfw/interface" \
        -I"$root/compiler/tikcpp/tikcfw/impl" \
        "$here/msa_driver.asc" -L"$root/lib64" -lascendcl -lruntime -o "$work/$tag.so"
done
if [[ "$out" != --check ]]; then
    mv "$work/stock.so" "$work/cursor.so" "$out/"
fi
