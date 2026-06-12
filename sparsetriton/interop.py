"""Conversion utilities between SparseTriton and other sparse-conv libraries.

Supported libraries (imported lazily, only when the corresponding function is
called): spconv (v2.x), torchsparse, MinkowskiEngine.

Coordinate conventions
----------------------
- SparseTriton: ``coords`` is (N, 4) ``(batch, x, y, z)`` with
  ``spatial_shape = (X, Y, Z)``.
- spconv: ``indices`` is (N, 4) ``(batch, d, h, w)`` with
  ``spatial_shape = [D, H, W]``. SparseTriton's x/y/z map to spconv's w/h/d,
  so both the coordinate columns and the spatial shape are reversed.
- torchsparse (>= 2.1): ``coords`` is (N, 4) ``(batch, x, y, z)``;
  older versions used ``(x, y, z, batch)``. torchsparse tensors carry no
  spatial shape, so it is computed from the coordinates unless provided.
- MinkowskiEngine: ``coordinates`` is (N, 4) ``(batch, x, y, z)``.

Example:
    >>> import torch
    >>> from sparsetriton import SparseTensor
    >>> from sparsetriton.interop import to_spconv, from_spconv  # doctest: +SKIP
"""

from typing import Optional, Tuple

import torch

from sparsetriton.tensor import SparseTensor

__all__ = [
    "from_spconv",
    "to_spconv",
    "from_torchsparse",
    "to_torchsparse",
    "from_minkowski",
    "to_minkowski",
]


def _require(module_name: str):
    import importlib

    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        raise ImportError(
            f"{module_name} is required for this conversion but is not "
            f"installed. Install it to interoperate with {module_name} tensors."
        ) from e


# ---------------------------------------------------------------------------
# spconv
# ---------------------------------------------------------------------------

def from_spconv(tensor) -> SparseTensor:
    """Convert a ``spconv.SparseConvTensor`` to a SparseTensor.

    spconv stores indices as (batch, d, h, w) with spatial_shape [D, H, W];
    both the spatial columns and the spatial shape are reversed to
    SparseTriton's (batch, x, y, z) / (X, Y, Z) convention.
    """
    coords = tensor.indices[:, [0, 3, 2, 1]]
    spatial_shape = tuple(int(s) for s in reversed(tensor.spatial_shape))
    return SparseTensor(
        feats=tensor.features,
        coords=coords,
        spatial_shape=spatial_shape,
        batch_size=int(tensor.batch_size),
    )


def to_spconv(tensor: SparseTensor):
    """Convert a SparseTensor to a ``spconv.SparseConvTensor``."""
    spconv = _require("spconv.pytorch")
    indices = tensor.coords[:, [0, 3, 2, 1]].to(torch.int32).contiguous()
    spatial_shape = [int(s) for s in reversed(tensor.spatial_shape)]
    return spconv.SparseConvTensor(
        features=tensor.feats,
        indices=indices,
        spatial_shape=spatial_shape,
        batch_size=int(tensor.batch_size),
    )


# ---------------------------------------------------------------------------
# torchsparse
# ---------------------------------------------------------------------------

def _torchsparse_batch_first() -> bool:
    """torchsparse >= 2.1 uses (batch, x, y, z); older uses (x, y, z, batch)."""
    torchsparse = _require("torchsparse")
    version = getattr(torchsparse, "__version__", "2.1")
    major_minor = tuple(int(v) for v in version.split(".")[:2] if v.isdigit()) or (2, 1)
    return major_minor >= (2, 1)


def from_torchsparse(
    tensor,
    spatial_shape: Optional[Tuple[int, int, int]] = None,
    batch_size: Optional[int] = None,
) -> SparseTensor:
    """Convert a ``torchsparse.SparseTensor`` to a SparseTensor.

    torchsparse tensors carry no spatial shape or batch size; pass them
    explicitly or they are derived from the coordinates.
    """
    coords = tensor.coords
    if not _torchsparse_batch_first():
        coords = coords[:, [3, 0, 1, 2]]
    return SparseTensor(
        feats=tensor.feats,
        coords=coords,
        spatial_shape=spatial_shape,
        batch_size=batch_size,
    )


def to_torchsparse(tensor: SparseTensor):
    """Convert a SparseTensor to a ``torchsparse.SparseTensor``."""
    torchsparse = _require("torchsparse")
    coords = tensor.coords.to(torch.int32)
    if not _torchsparse_batch_first():
        coords = coords[:, [1, 2, 3, 0]]
    return torchsparse.SparseTensor(feats=tensor.feats, coords=coords.contiguous())


# ---------------------------------------------------------------------------
# MinkowskiEngine
# ---------------------------------------------------------------------------

def from_minkowski(
    tensor,
    spatial_shape: Optional[Tuple[int, int, int]] = None,
    batch_size: Optional[int] = None,
) -> SparseTensor:
    """Convert a ``MinkowskiEngine.SparseTensor`` to a SparseTensor.

    MinkowskiEngine coordinates may be negative (unquantized origin); the
    SparseTensor convention requires non-negative voxel coordinates, so
    shift/quantize before converting if needed.
    """
    return SparseTensor(
        feats=tensor.F,
        coords=tensor.C,
        spatial_shape=spatial_shape,
        batch_size=batch_size,
    )


def to_minkowski(tensor: SparseTensor):
    """Convert a SparseTensor to a ``MinkowskiEngine.SparseTensor``."""
    ME = _require("MinkowskiEngine")
    return ME.SparseTensor(
        features=tensor.feats,
        coordinates=tensor.coords.to(torch.int32),
    )
