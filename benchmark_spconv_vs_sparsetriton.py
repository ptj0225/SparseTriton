"""Benchmark: spconv vs SparseTriton sparse convolution performance.

Measures SubMConv3d forward latency. SparseTriton is measured in two modes:
- cached: the same SparseTensor is reused, so hash tables / neighbor maps
  are built once (steady-state of repeated forwards on identical coords)
- cold: a fresh SparseTensor every iteration (each forward pays the full
  coordinate-map construction, the realistic per-sample inference cost)

spconv (no indice_key) rebuilds its index pairs every call, so it is
comparable to the cold mode.
"""

import time

import torch

from sparsetriton import SparseTensor
from sparsetriton.config import ConvAlgo, set_conv_algo
from sparsetriton.nn.modules import SubMConv3D

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

BATCH_SIZE = 2
SPATIAL_SIZE = (64, 64, 64)
IN_CHANNELS = 16
OUT_CHANNELS = 32
KERNEL_SIZE = 3
NNZ_LIST = [50000, 100000, 200000, 500000]
WARMUP = 10
ITERATIONS = 100


def create_sparse_data(batch_size, spatial_size, nnz, in_channels, device, seed=0):
    """Create random sparse tensor data with unique coordinates."""
    g = torch.Generator(device=device).manual_seed(seed)
    sx, sy, sz = spatial_size
    total = batch_size * sx * sy * sz
    flat = torch.randperm(total, generator=g, device=device)[:nnz]
    b = flat // (sx * sy * sz)
    rest = flat % (sx * sy * sz)
    coords = torch.stack(
        [b, rest // (sy * sz), (rest // sz) % sy, rest % sz], dim=1
    ).to(torch.int32)
    features = torch.randn(nnz, in_channels, generator=g, device=device)
    return coords, features


def _time_loop(fn, warmup, iterations):
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / iterations * 1000


def benchmark_spconv(coords, features, spatial_size, warmup, iterations, batch_size):
    import spconv.pytorch as spconv

    indices = coords[:, [0, 3, 2, 1]].contiguous()
    sp_tensor = spconv.SparseConvTensor(features, indices, list(reversed(spatial_size)), batch_size)
    conv = spconv.SubMConv3d(IN_CHANNELS, OUT_CHANNELS, KERNEL_SIZE, bias=False).to(device)
    return _time_loop(lambda: conv(sp_tensor), warmup, iterations)


def benchmark_sparsetriton(coords, features, spatial_size, warmup, iterations, batch_size, algo, cached):
    set_conv_algo(algo)
    conv = SubMConv3D(IN_CHANNELS, OUT_CHANNELS, KERNEL_SIZE, bias=False).to(device)

    def make_tensor():
        return SparseTensor(
            feats=features, coords=coords,
            spatial_shape=spatial_size, batch_size=batch_size,
        )

    if cached:
        sp_tensor = make_tensor()
        return _time_loop(lambda: conv(sp_tensor), warmup, iterations)
    return _time_loop(lambda: conv(make_tensor()), warmup, iterations)


def main():
    header = (
        f"{'NNZ':>8} | {'spconv':>10} | {'HF cached':>10} | {'HF cold':>10} | "
        f"{'PC cached':>10} | {'PC cold':>10}"
    )
    print(f"\n{'=' * len(header)}")
    print("SubMConv3d forward latency (ms), lower is better")
    print(f"In={IN_CHANNELS}, Out={OUT_CHANNELS}, Kernel={KERNEL_SIZE}, "
          f"Spatial={SPATIAL_SIZE}, Batch={BATCH_SIZE}")
    print("HF = ImplicitHashFlyGEMM, PC = PrecomputedNeighborGEMM")
    print(f"{'=' * len(header)}\n")
    print(header)
    print("-" * len(header))

    for nnz in NNZ_LIST:
        coords, features = create_sparse_data(BATCH_SIZE, SPATIAL_SIZE, nnz, IN_CHANNELS, device)

        try:
            spconv_time = benchmark_spconv(coords, features, SPATIAL_SIZE, WARMUP, ITERATIONS, BATCH_SIZE)
        except Exception as e:
            print(f"  [spconv unavailable: {type(e).__name__}]")
            spconv_time = float("nan")

        results = {}
        for label, algo in [("HF", ConvAlgo.ImplicitHashFlyGEMM), ("PC", ConvAlgo.PrecomputedNeighborGEMM)]:
            for cached in (True, False):
                key = f"{label}_{'cached' if cached else 'cold'}"
                try:
                    results[key] = benchmark_sparsetriton(
                        coords, features, SPATIAL_SIZE, WARMUP, ITERATIONS, BATCH_SIZE, algo, cached
                    )
                except Exception as e:
                    print(f"  [{key} error: {type(e).__name__}: {e}]")
                    results[key] = float("nan")

        print(
            f"{nnz:>8} | {spconv_time:>10.3f} | {results['HF_cached']:>10.3f} | "
            f"{results['HF_cold']:>10.3f} | {results['PC_cached']:>10.3f} | {results['PC_cold']:>10.3f}"
        )


if __name__ == "__main__":
    main()
