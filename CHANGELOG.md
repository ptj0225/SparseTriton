# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-06-13

First release. Validated on AMD (Radeon AI PRO R9700, ROCm 7.2) and NVIDIA
(RTX 3060, CUDA): 240+ tests including dense-reference comparisons for all
conv paths, a large-scale (nnz ≥ 10⁵) regression suite, and numerical parity
with spconv 2.3.8.

### Added

- Non-cubic kernels and per-axis `stride`/`padding`/`dilation` for all
  convolution paths (normal, submanifold, transposed), e.g. `(1, 3, 1)`
  kernels and `(1, 2, 1)` strides used by LiDAR backbones.
- Inverse sparse convolution (`sparse_inverse_conv3d`, `SparseInverseConv3D`):
  inverts a downsampling conv and restores the reference tensor's exact
  coordinates — the U-Net decoder pattern (spconv's `SparseInverseConv3d`).
- `SparseTensor` operations: channel-wise `cat()`, element-wise `__mul__`,
  `detach()`, `requires_grad`/`device`/`dtype` properties, `from_dense()`,
  and integer indexing to extract a single batch sample.
- `sparsetriton.interop`: tensor converters to/from spconv, torchsparse,
  and MinkowskiEngine (lazy imports, coordinate-convention handling).
- Large-scale regression tests behind a `slow` pytest marker
  (million-coordinate hash integrity, output-coordinate occupancy vs dense
  conv, cross-algorithm agreement).
- GitHub Actions CI (ruff lint + CPU-safe tests), `py.typed` marker, LICENSE.

### Changed

- `SparseBatchNorm` now matches `nn.BatchNorm1d` over all active points by
  default (the spconv/MinkowskiEngine convention), making train/eval
  normalization consistent; the previous per-sample statistics mode is
  available with `per_sample=True`.
- Output coordinates are deterministic: sorted by the packed
  (batch, x, y, z) key, identical across runs.
- Hash tables key on 64-bit packed coordinates (collision class eliminated)
  and detect probe-insertion failures instead of silently dropping points.
- Conv GEMM kernels honor `torch.backends.cudnn.allow_tf32`; fp32 inputs use
  TF32 on Ampere+ by default and IEEE fp32 when the flag is disabled.
- `SubMConv3D` rejects `stride != 1`; `SparseConvTransposed3D` dropped its
  ignored `subm`/`transposed` arguments; `SparseConvBlock` uses a strided
  `SparseConv3D` when downsampling; `SparseResBlock` rejects `stride != 1`
  (ill-defined residual); `SparseResNet21D` stage 5 uses the
  `(1, 3, 1)`/`(1, 2, 1)` geometry from its docstring.
- `SparseTensor.__add__` validates coordinate identity instead of silently
  adding features of unrelated voxels.

### Fixed

- Pooling coordinate computation produced negative/wrong output coordinates.
- `SparseBatchNorm` crashes: `reset_parameters()`, fp16 inputs, and
  `track_running_stats=False` in eval mode.
- Transposed convolution with `stride > 1` scaled the batch column of
  coordinates along with the spatial columns.
- fp16 training: gradients are accumulated in fp32 (fp16 atomic accumulation
  lost precision); `bwd_weight` bounds checks unified with forward/bwd_feat.
- Triton kernels on CPU tensors now raise a clear error instead of an opaque
  pointer failure.

### Performance

- Neighbor-map construction fused into a single Triton kernel (coordinate
  expansion + bounds check + hash query, no host sync): cold-path SubMConv3d
  latency down 37–52%.
- Cache-hit forwards skip output-coordinate construction entirely; transposed
  convolutions cache scaled hash tables per stride.
- `backward` skips the feature/weight gradient kernels autograd doesn't need
  (first layer, frozen weights).
- RTX 3060 benchmark vs spconv 2.3.8 (SubMConv3d, fp32): 2.1–3.4× faster
  with coordinate-map reuse; faster from 200K nnz even when rebuilding the
  map every call.
