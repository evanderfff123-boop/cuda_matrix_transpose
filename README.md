# CUDA Matrix Transpose Lab

A small standalone repository for learning and benchmarking CUDA matrix
transpose kernels. The project deliberately keeps kernel code separate from
the benchmark and correctness harness so optimized versions can later be moved
into another repository with little friction.

The input and output are row-major `[m, m]` FP32 matrices:

```text
output[col * m + row] = input[row * m + col]
```

## Included kernels

| Version | Technique | Purpose |
|---|---|---|
| `naive` | direct global-memory transpose | simple correctness/performance baseline |
| `v2_tiled` | 32x32 shared-memory tile, 32x33 allocation | coalesced reads/writes and no shared-memory bank conflict |

## Build

CUDA 11.5 supports architectures through `86`. Pick the architecture matching
your GPU:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGPU_ARCH=75
cmake --build build --parallel
```

This machine's GTX 1650 Ti is Turing (`sm_75`), so `75` is also the project
default. Use `80`/`86` for Ampere GPUs. Use a CUDA toolkit that supports your
architecture when targeting newer GPUs.

## Correctness tests

Tests include tiny, unaligned, and tile-boundary square matrices:

```bash
ctest --test-dir build --output-on-failure
# or:
./build/tests/transpose_correctness_test
```

## Benchmark

```bash
# Default square and non-aligned sizes
./build/benchmark/transpose_benchmark

# Verify output while benchmarking
./build/benchmark/transpose_benchmark --check

# One shape or one kernel family
./build/benchmark/transpose_benchmark --size 8192
./build/benchmark/transpose_benchmark --kernel tiled

# CSV suitable for scripts
./build/benchmark/transpose_benchmark --csv --check \
  > docs/benchmark_results.csv
```

The reported effective bandwidth is:

```text
2 * m * m * sizeof(float) / elapsed_time
```

It counts one full matrix read and one full matrix write. `copy_eff` compares
that number with an in-process device-to-device `cudaMemcpy` baseline. It is a
useful local reference, not a claim about the GPU's theoretical bandwidth.

Run the complete build/test/benchmark/plot flow with:

```bash
./scripts/run_all.sh -DGPU_ARCH=75
```

Plotting is optional and requires matplotlib.

## Adding a kernel

1. Add `src/transpose_name.cu` and expose a launcher in
   `include/transpose/kernels.cuh`.
2. Add the source to `src/CMakeLists.txt`.
3. Add one entry to `src/kernel_registry.cu`.
4. Rebuild. The correctness test and benchmark discover it automatically.

Keep launchers on the same contract:

```cpp
void launch_name(int m,
                 float* input, float* output,
                 cudaStream_t stream);
```

Suggested progression:

1. remove shared-memory bank padding and measure the conflict cost;
2. compare tile/block shapes (`16x16`, `32x8`, `32x16`);
3. vectorize aligned loads/stores and keep a scalar edge path;
4. experiment with diagonal block reordering for partition camping;
5. add FP16/BF16/type-generic variants only after the FP32 memory behavior is
   well understood;
6. use Nsight Compute to inspect global load/store efficiency, bank conflicts,
   occupancy, and achieved memory bandwidth.

## Layout

```text
.
├── CMakeLists.txt
├── include/transpose/
│   ├── cuda_check.cuh
│   └── kernels.cuh
├── src/
│   ├── kernel_registry.cu
│   ├── transpose_naive.cu
│   └── transpose_v2_tiled.cu
├── tests/correctness_test.cu
├── benchmark/
│   ├── benchmark.cu
│   └── plot.py
└── scripts/run_all.sh
```
