#!/usr/bin/env bash
# Portable reproducible build script for Qwen4-35B-A3B Apple M5 Metal prefill study.
# Builds either the installed-v2 ST=1 control (`ctrl`) or the cand_st2_ACDEFHIJK build (`cand`)
# from pinned upstream ggml-org/llama.cpp@c3e91d61a262592ee475a3f8fd4c48253a0e4432 + exact patches.
#
# Usage:
#   ./build.sh --variant cand --workdir /path/to/build_root [--src-cache /path/to/llama.cpp] [--run-tests]
#   ./build.sh --variant ctrl --workdir /path/to/build_root
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PINNED_COMMIT="$(tr -d '[:space:]' < "$SCRIPT_DIR/pinned_llama_cpp_commit.txt")"
VARIANT="cand"
WORKDIR=""
SRC_CACHE=""
RUN_TESTS=0
JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"

while [ $# -gt 0 ]; do
  case "$1" in
    --variant)   VARIANT="$2"; shift 2 ;;
    --workdir)   WORKDIR="$2"; shift 2 ;;
    --src-cache) SRC_CACHE="$2"; shift 2 ;;
    --run-tests) RUN_TESTS=1; shift 1 ;;
    --jobs)      JOBS="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$WORKDIR" ]; then
  echo "Error: --workdir is required" >&2
  exit 2
fi

case "$VARIANT" in
  ctrl) PATCH="$SCRIPT_DIR/patches/01_st1_control.patch" ;;
  cand) PATCH="$SCRIPT_DIR/patches/02_cand_acdefhijk_full.patch" ;;
  *) echo "Error: --variant must be 'ctrl' or 'cand'" >&2; exit 2 ;;
esac

mkdir -p "$WORKDIR"
SRC_DIR="$WORKDIR/llama_${VARIANT}"

if [ -d "$SRC_DIR" ]; then
  echo "Error: $SRC_DIR already exists; choose a fresh --workdir or remove it first." >&2
  exit 1
fi

echo "==> Preparing ggml-org/llama.cpp@$PINNED_COMMIT into $SRC_DIR"
if [ -n "$SRC_CACHE" ] && [ -d "$SRC_CACHE/.git" ]; then
  git clone --no-checkout "$SRC_CACHE" "$SRC_DIR"
else
  git clone --no-checkout https://github.com/ggml-org/llama.cpp.git "$SRC_DIR"
fi

git -C "$SRC_DIR" checkout "$PINNED_COMMIT"
ACTUAL_COMMIT="$(git -C "$SRC_DIR" rev-parse HEAD)"
if [ "$ACTUAL_COMMIT" != "$PINNED_COMMIT" ]; then
  echo "Commit mismatch: got $ACTUAL_COMMIT expected $PINNED_COMMIT" >&2
  exit 1
fi

echo "==> Applying patch: $(basename "$PATCH")"
git -C "$SRC_DIR" apply "$PATCH"

echo "==> Configuring CMake (Release, Metal embedded library, matching archived control build flags)"
cmake -S "$SRC_DIR" -B "$SRC_DIR/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_BUILD_MTMD=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON

echo "==> Building llama-server (-j $JOBS)"
cmake --build "$SRC_DIR/build" --target llama-server -j "$JOBS"

echo "==> Building standalone macOS GPU/thermal telemetry helper"
clang -O2 -fobjc-arc "$SCRIPT_DIR/telemetry.m" \
  -framework Foundation -framework IOKit -lIOReport \
  -o "$WORKDIR/telemetry"

echo "==> Built artifacts & SHA-256:"
shasum -a 256 \
  "$SRC_DIR/build/bin/llama-server" \
  "$SRC_DIR/build/bin/libggml-metal."*.dylib \
  "$SRC_DIR/build/bin/libllama."*.dylib \
  "$SRC_DIR/build/bin/libllama-server-impl"*.dylib \
  "$WORKDIR/telemetry"

if [ "$RUN_TESTS" -eq 1 ]; then
  echo "==> Compiling & running standalone kernel differential tests"
  mkdir -p "$WORKDIR/tests_bin"
  TEST_LIST="test_sparse_tensor_fa"
  if [ "$VARIANT" = "cand" ]; then
    TEST_LIST="$TEST_LIST test_win_de test_win_fg test_win_ij test_win_k_gdn test_st2"
  fi
  for t in $TEST_LIST; do
    echo "  -> $t"
    clang++ -O2 -std=c++17 "$SCRIPT_DIR/tests/${t}.cpp" \
      -I"$SRC_DIR/ggml/include" \
      -L"$SRC_DIR/build/bin" -Wl,-rpath,"$SRC_DIR/build/bin" \
      -lggml -lggml-base -lggml-cpu -lggml-metal \
      -o "$WORKDIR/tests_bin/$t"
    "$WORKDIR/tests_bin/$t" 2>/dev/null
  done
fi

echo "==> Done: $SRC_DIR/build/bin/llama-server"
