"""General utility functions for SparseTriton.

This module provides common helper functions used throughout the library.

Example:
    >>> from sparsetriton.utils import make_ntuple
    >>> make_ntuple(3, 4)
    (3, 3, 3, 3)
    >>> make_ntuple((1, 2, 3, 4), 4)
    (1, 2, 3, 4)
"""

from typing import Any, List, Tuple, Union

import torch


def make_ntuple(value: Union[int, float, Tuple[Any, ...], List[Any]], n: int) -> Tuple[Any, ...]:
    """Convert a single value or sequence to an n-tuple.

    If a single value is provided, repeats it n times.
    If a tuple or list is provided with length >= n, returns first n elements.

    Args:
        value: Single value or sequence (tuple/list)
        n: Desired length of output tuple

    Returns:
        tuple: Tuple of length n

    Raises:
        TypeError: If value is not int, float, tuple, or list

    Example:
        >>> from sparsetriton.utils import make_ntuple
        >>> make_ntuple(3, 4)
        (3, 3, 3, 3)
        >>> make_ntuple((1, 2, 3, 4, 5), 4)
        (1, 2, 3, 4)
        >>> make_ntuple(2.5, 3)
        (2.5, 2.5, 2.5)
    """
    if isinstance(value, (list, tuple)):
        return tuple(value[:n]) if len(value) >= n else tuple(value) + (value[-1],) * (n - len(value))
    elif isinstance(value, (int, float)):
        return tuple(value for _ in range(n))
    else:
        raise TypeError(f"Expected int, float, tuple, or list, got {type(value)}")


def require_gpu(tensor: torch.Tensor, op_name: str) -> None:
    """Raise a clear error when a Triton-backed op receives a CPU tensor.

    Triton kernels can only be launched on GPU (CUDA/ROCm) devices. Without
    this guard, CPU inputs fail deep inside the Triton runtime with an
    opaque pointer error.

    Args:
        tensor: Tensor whose device is checked
        op_name: Operation name used in the error message

    Raises:
        RuntimeError: If the tensor lives on the CPU
    """
    if tensor.device.type == "cpu":
        raise RuntimeError(
            f"{op_name} is implemented with Triton kernels and requires tensors on a "
            f"GPU (CUDA/ROCm) device, but got a CPU tensor. "
            f"Move the input to a GPU first, e.g. tensor.to('cuda')."
        )


def allow_tf32() -> bool:
    """Whether conv GEMM kernels may use TF32 for fp32 inputs.

    Follows ``torch.backends.cudnn.allow_tf32`` (the switch governing cuDNN
    convolutions, which sparse conv replaces). ROCm has no TF32 path.
    """
    return torch.version.hip is None and torch.backends.cudnn.allow_tf32
