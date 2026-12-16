#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_LIB="${OUT_LIB_DIR:-$SCRIPT_DIR/../../vllm_ascend/hisparse/cpu_cover/lib}"
mkdir -p "$OUT_LIB"

: "${ASCEND_HOME_PATH:=/usr/local/Ascend/ascend-toolkit/latest}"
if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

echo "=== [1/2] Building libhost_scatter_plan.so ==="
g++ -O3 -shared -fPIC -std=c++17 -pthread \
    -I"$ASCEND_HOME_PATH/include" \
    -L"$ASCEND_HOME_PATH/lib64" \
    "$SCRIPT_DIR/host_scatter_plan.cpp" \
    -lascendcl -ldl -lpthread \
    -o "$OUT_LIB/libhost_scatter_plan.so"

echo "=== [2/2] Building libfused_scatter_sfa.so ==="
BUILD_DIR="$SCRIPT_DIR/kernels/build"
mkdir -p "$BUILD_DIR"
cmake -S "$SCRIPT_DIR/kernels" -B "$BUILD_DIR" \
    -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
cmake --build "$BUILD_DIR" -j"$(nproc)"
cp -f "$BUILD_DIR/libfused_scatter_sfa.so" "$OUT_LIB/libfused_scatter_sfa.so"

echo "Built CPU Cover libraries into: $OUT_LIB"
ls -lh "$OUT_LIB"/lib*.so
