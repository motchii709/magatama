#!/usr/bin/env bash
# Magatama Linux build script — shares GENCODE matrix and Python ptxas 0-Spill Gate with CI & build.ps1.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/build}"
case "$OUT_DIR" in
  /*) ;;
  *) OUT_DIR="$ROOT_DIR/$OUT_DIR" ;;
esac
NVCC="${NVCC:-nvcc}"
CXX="${CXX:-g++}"
PYTHON="${PYTHON:-python3}"
ARCHS="${ARCHS:-}"
BUILD_BENCH="${BUILD_BENCH:-0}"
SKIP_INFER="${SKIP_INFER:-0}"
ALLOW_STACK_FRAME="${ALLOW_STACK_FRAME:-0}"

mkdir -p "$OUT_DIR"

NVCC_VER="$("$NVCC" --version)"
if [[ "$NVCC_VER" =~ release[[:space:]]+([0-9]+)\.([0-9]+) ]]; then
  CUDA_MAJOR="${BASH_REMATCH[1]}"
  CUDA_MINOR="${BASH_REMATCH[2]}"
else
  echo "[magatama] Could not parse CUDA version from $NVCC --version" >&2
  exit 1
fi
echo "[magatama] Detected CUDA ${CUDA_MAJOR}.${CUDA_MINOR}"

if [[ -z "$ARCHS" ]]; then
  if (( CUDA_MAJOR == 12 )); then
    ARCHS="sm_61,sm_75,sm_86,sm_89"
  elif (( CUDA_MAJOR >= 13 )); then
    ARCHS="sm_75,sm_86,sm_89"
  else
    echo "[magatama] CUDA 12.0+ required." >&2
    exit 1
  fi
fi

GENCODE=()
CLEAN_ARCHS=()
MAX_SM=0
IFS=',' read -ra ARCH_LIST <<< "$ARCHS"
for arch in "${ARCH_LIST[@]}"; do
  arch="${arch//[[:space:]]/}"
  [[ -z "$arch" ]] && continue
  if [[ ! "$arch" =~ ^sm_([0-9]+)$ ]]; then
    echo "[magatama] Invalid CUDA arch '$arch' (expected sm_XX, e.g. sm_75)." >&2
    exit 1
  fi
  num="${BASH_REMATCH[1]}"
  CLEAN_ARCHS+=("$arch")
  if (( num > MAX_SM )); then MAX_SM="$num"; fi
  GENCODE+=("-gencode=arch=compute_${num},code=sm_${num}")
done
if (( ${#CLEAN_ARCHS[@]} == 0 )); then
  echo "[magatama] Empty ARCHS list; specify comma-separated sm_XX targets." >&2
  exit 1
fi
GENCODE+=("-gencode=arch=compute_${MAX_SM},code=compute_${MAX_SM}")
EXPECT_ARCHS="$(IFS=,; echo "${CLEAN_ARCHS[*]}")"

GATE_ARGS=("--expect-archs" "$EXPECT_ARCHS")
if [[ "$ALLOW_STACK_FRAME" == "1" ]]; then
  GATE_ARGS+=("--allow-stack-frame")
fi

SO_OUT="$OUT_DIR/libmagatama_cuda.so"
PTX_DLL_LOG="$OUT_DIR/ptxas_dll.log"
echo "[magatama] Building $SO_OUT ..."
"$NVCC" -O3 -std=c++17 --shared -Xcompiler -fPIC --ptxas-options=-v \
  -DMAGATAMA_BUILDING_DLL -I"$ROOT_DIR/include" -I"$ROOT_DIR/kernels" \
  "${GENCODE[@]}" \
  "$ROOT_DIR/src/magatama_engine.cu" "$ROOT_DIR/src/magatama_model.cu" \
  -o "$SO_OUT" 2>&1 | tee "$PTX_DLL_LOG"

LOGS=("$PTX_DLL_LOG")

if [[ "$BUILD_BENCH" == "1" ]]; then
  BENCH_OUT="$OUT_DIR/bench_dp4a_v4"
  PTX_BENCH_LOG="$OUT_DIR/ptxas_bench.log"
  echo "[magatama] Building $BENCH_OUT ..."
  "$NVCC" -O3 -std=c++17 --ptxas-options=-v \
    -I"$ROOT_DIR/include" -I"$ROOT_DIR/kernels" \
    "${GENCODE[@]}" \
    "$ROOT_DIR/tests/bench_dp4a_v4.cu" \
    -o "$BENCH_OUT" 2>&1 | tee "$PTX_BENCH_LOG"
  LOGS+=("$PTX_BENCH_LOG")
fi

if ! "$PYTHON" "$ROOT_DIR/tools/check_ptxas_spill.py" "${GATE_ARGS[@]}" "${LOGS[@]}"; then
  rm -f "$SO_OUT"
  exit 1
fi

if [[ "$SKIP_INFER" != "1" ]]; then
  INFER_OUT="$OUT_DIR/magatama_infer"
  echo "[magatama] Building $INFER_OUT ..."
  "$CXX" -O2 -std=c++17 -Wall -Wextra -I"$ROOT_DIR/include" \
    "$ROOT_DIR/src/magatama_infer.cpp" \
    -L"$OUT_DIR" -Wl,-rpath,'$ORIGIN' -lmagatama_cuda -lpthread -ldl \
    -o "$INFER_OUT"
fi

echo "[magatama] Build complete."
