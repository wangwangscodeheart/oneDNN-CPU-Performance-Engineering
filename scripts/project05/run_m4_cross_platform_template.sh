#!/usr/bin/env bash
# PROJECT 05 M4 cross-platform reproduction template (POSIX/Linux AVX2 host).
# STATUS: template only. NOT executed on the Windows reference host because no
# Linux distribution is installed (WSL2 has no distro). Do not cite output from
# this script as measured evidence until it is actually run on a real host.
#
# It builds three independent source trees with identical Release options and
# runs paired alternating AB/BA benchdnn processes pinned with taskset. Use the
# same compiler, ISA, threading runtime, shapes, affinity and warm-up for every
# variant.
#
# Usage (from an AVX2 Linux host with CMake/Ninja/OpenMP):
#   U_SRC=/path/to/clean-v3.14.2 \
#   A_SRC=/path/to/Candidate-A \
#   B_SRC=/path/to/Candidate-B \
#   SHAPES=/path/to/oneDNN-CPU-Performance-Engineering/scripts/project05/m4_shapes_phasec.txt \
#   THREADS=8 CPUS=0-7 PAIRS=5 MAXMS=100 \
#   bash scripts/project05/run_m4_cross_platform_template.sh
#
# Affinity note: CPUS is the list passed to taskset -c. On hybrid CPUs verify
# the P/E core CPU IDs from lscpu / topology before interpreting results. This
# template intentionally does not hardcode any CPU model or core mapping.
set -euo pipefail

: "${U_SRC:?set U_SRC to clean oneDNN v3.14.2 source tree}"
: "${A_SRC:?set A_SRC to Candidate A source tree}"
: "${B_SRC:?set B_SRC to Candidate B source tree}"
SHAPES="${SHAPES:?set SHAPES to a benchdnn shape list file}"
THREADS="${THREADS:-8}"
CPUS="${CPUS:-0-7}"
PAIRS="${PAIRS:-5}"
MAXMS="${MAXMS:-100}"
ROOT="${ROOT:-$PWD}"
OUT="${OUT:-$ROOT/docs/project05/evidence/m4/cross_platform}"
mkdir -p "$OUT"

configure_and_build() {
    local src="$1" build="$2"
    cmake -S "$src" -B "$build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DONEDNN_BUILD_TESTS=ON \
        -DONEDNN_BUILD_EXAMPLES=OFF \
        -DONEDNN_GPU_RUNTIME=NONE \
        -DONEDNN_CPU_RUNTIME=OMP \
        -DONEDNN_LIBRARY_TYPE=SHARED
    cmake --build "$build" --target benchdnn --parallel
}

configure_and_build "$U_SRC" "$ROOT/build/m4-u-linux"
configure_and_build "$A_SRC" "$ROOT/build/m4-a-linux"
configure_and_build "$B_SRC" "$ROOT/build/m4-b-linux"

BENCH_U="$ROOT/build/m4-u-linux/tests/benchdnn/benchdnn"
BENCH_A="$ROOT/build/m4-a-linux/tests/benchdnn/benchdnn"
BENCH_B="$ROOT/build/m4-b-linux/tests/benchdnn/benchdnn"

run_one() {
    local tag="$1" exe="$2" pair="$3" order="$4"
    local log="$OUT/${tag}_pair${pair}_${order}.log"
    local variant
    if [[ "$order" == "ba" ]]; then
        # run helper order explicitly below
        :
    fi
    echo "run $tag pair=$pair exe=$exe order=$order"
}

run_pair_ab() {
    local label="$1" other="$2"
    local pair i order first second
    for ((pair = 1; pair <= PAIRS; ++pair)); do
        if (( pair % 2 == 1 )); then
            order="ab"; first="$BENCH_U"; second="$other"
        else
            order="ba"; first="$other"; second="$BENCH_U"
        fi
        for slot in 1 2; do
            if [[ "$slot" == "1" ]]; then exe="$first"; side="base"; else exe="$second"; side="cand"; fi
            log="$OUT/${label}_pair${pair}_${order}_${side}.log"
            taskset -c "$CPUS" env OMP_NUM_THREADS="$THREADS" \
                "$exe" --matmul --mode=P --dt=f32 \
                --stag=ab --wtag=ab --dtag=ab \
                --max-ms-per-prb="$MAXMS" \
                --perf-template='%desc%|%-time%|%0time%|%+time%' \
                --batch="$SHAPES" > "$log" 2>&1
        done
    done
}

run_pair_ab "U_vs_A" "$BENCH_A"
run_pair_ab "U_vs_B" "$BENCH_B"

{
    echo "host: $(uname -a)"
    echo "compiler: $(c++ --version | head -n 1 || true)"
    echo "threads=$THREADS cpus=$CPUS pairs=$PAIRS maxms=$MAXMS shapes=$SHAPES"
    sha256sum "$SHAPES" 2>/dev/null || sha256sum "$SHAPES" || true
} > "$OUT/manifest.txt"

echo "Done. Raw paired logs in $OUT. Parse with awk/your own summary script;"
echo "report paired median of per-process min times and keep all raw logs."
