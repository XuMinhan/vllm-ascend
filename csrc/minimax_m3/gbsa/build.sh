#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=${1:?pass the installed generic_block_sparse_attention/op_kernel directory}
out=${2:?pass a new output directory or --check}
work=$(mktemp -d "${TMPDIR:-/tmp}/m31-gbsa.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
cp -RL "$src" "$work/op_kernel"
(cd "$work/op_kernel" && patch -f -F 0 -p1 < "$here/gbsa.patch")
if [[ "$out" == --check ]]; then
    exit 0
fi

root=${ASCEND_HOME_PATH:?source the CANN set_env.sh first}
mkdir -p "$out"
if [[ -e "$out/gbsa.so" ]]; then
    echo "Already exists: $out/gbsa.so" >&2
    exit 1
fi
# The standalone driver supplies its own tiling data.
mkdir "$work/kernel_tiling"
printf '#pragma once\n' > "$work/kernel_tiling/kernel_tiling.h"
tik="$root/compiler/tikcpp/tikcfw"
"$root/bin/bisheng" -xasc --npu-arch=dav-2201 -std=c++17 -O3 -fPIC -shared \
    -I"$work" -I"$work/op_kernel" -I"$root/include" -I"$tik" -I"$tik/interface" \
    -I"$tik/impl" -I"$tik/lib" "$here/attention.asc" \
    -L"$root/lib64" -lascendcl -lruntime -o "$work/gbsa.so"
mv "$work/gbsa.so" "$out/"
