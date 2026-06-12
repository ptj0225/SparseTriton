from typing import Optional, Tuple, Union

import torch
import triton
import triton.language as tl

from sparsetriton.utils import make_ntuple, mask_spatial_range
from sparsetriton.utils.hash import flatten_coord, unflatten_coord

__all__ = ["build_out_coords"]

IntOrTuple = Union[int, Tuple[int, int, int]]


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 128}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 256}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 512}, num_warps=8),
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=8),
    ],
    key=['tune_N'],
)
@triton.jit
def expand_coords_kernel(
    in_ptr,           # Input coordinates pointer (N, 4)
    offsets_ptr,      # Pre-computed offsets pointer (K, 3) - (X, Y, Z) only
    out_ptr,          # Output coordinates pointer (N * K, 4)
    N, K,             # N: number of inputs, K: number of kernel points
    tune_N,
    stride_in_n, stride_in_c,
    stride_off_k, stride_off_c,
    stride_out_nk, stride_out_c,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (N * K)

    n_idx = offs // K
    k_idx = offs % K

    b_val = tl.load(in_ptr + n_idx * stride_in_n, mask=mask)

    x_in = tl.load(in_ptr + n_idx * stride_in_n + 1 * stride_in_c, mask=mask)
    x_off = tl.load(offsets_ptr + k_idx * stride_off_k, mask=mask)

    y_in = tl.load(in_ptr + n_idx * stride_in_n + 2 * stride_in_c, mask=mask)
    y_off = tl.load(offsets_ptr + k_idx * stride_off_k + stride_off_c, mask=mask)

    z_in = tl.load(in_ptr + n_idx * stride_in_n + 3 * stride_in_c, mask=mask)
    z_off = tl.load(offsets_ptr + k_idx * stride_off_k + 2 * stride_off_c, mask=mask)

    out_row_ptr = out_ptr + offs * stride_out_nk
    tl.store(out_row_ptr, b_val, mask=mask)
    tl.store(out_row_ptr + stride_out_c, x_in + x_off, mask=mask)
    tl.store(out_row_ptr + 2 * stride_out_c, y_in + y_off, mask=mask)
    tl.store(out_row_ptr + 3 * stride_out_c, z_in + z_off, mask=mask)


# ============================================================================
# Pure kernel offset generation (dilation only)
# ============================================================================

def generate_base_offsets(
    kernel_size: torch.Tensor,
    dilation: torch.Tensor,
    device: torch.device
) -> torch.Tensor:
    """Generate pure kernel offsets with dilation only.

    This creates the canonical kernel offsets without any convolution-specific
    transformations like padding or transposition.

    Args:
        kernel_size: Kernel sizes
        dilation: Dilation rates
        device: Torch device

    Returns:
        Kernel offsets in (X, Y, Z) format

    Example:
        >>> ks = torch.tensor([3, 3, 3])
        >>> dil = torch.tensor([1, 1, 1])
        >>> offsets = generate_base_offsets(ks, dil, device='cpu')
        >>> offsets.shape
        torch.Size([27, 3])
    """
    axes = [torch.arange(s, device=device) - (s // 2) for s in kernel_size]
    grid = torch.meshgrid(*axes, indexing='ij')  # X-Y-Z order
    offsets = torch.stack(grid, dim=-1).reshape(-1, 3) * dilation
    return offsets


def compute_target_offsets_normal(
    base_offsets: torch.Tensor,
    padding: torch.Tensor,
    dilation: torch.Tensor,
    kernel_size: torch.Tensor
) -> torch.Tensor:
    """Compute target offsets for normal sparse convolution.

    For normal conv, we need to find input positions that contribute to each
    output position. This inverts the kernel offsets and applies padding.

    Args:
        base_offsets: Pure kernel offsets
        padding: Padding amounts
        dilation: Dilation rates
        kernel_size: Kernel sizes

    Returns:
        Transformed offsets for normal conv
    """
    return -base_offsets + padding - (kernel_size - 1) * dilation // 2


def compute_target_offsets_transposed(
    base_offsets: torch.Tensor,
    padding: torch.Tensor,
    dilation: torch.Tensor,
    kernel_size: torch.Tensor,
) -> torch.Tensor:
    """Compute target offsets for transposed sparse convolution.

    For transposed conv, we directly add kernel offsets to input coordinates
    to generate output positions. Stride scaling is applied to the input
    coordinates during expansion, not here.

    Args:
        base_offsets: Pure kernel offsets
        padding: Padding amounts
        dilation: Dilation rates
        kernel_size: Kernel sizes

    Returns:
        Transformed offsets for transposed conv
    """
    return base_offsets - padding + (kernel_size - 1) * dilation // 2


# ============================================================================
# Output coordinate building functions
# ============================================================================

def _unique_sorted_coords(
    candidate_keys: torch.Tensor,
    coords_dtype: torch.dtype,
) -> torch.Tensor:
    """Deduplicate packed coordinate keys and return sorted coordinates.

    Sorting by the packed (batch, x, y, z) key makes the output coordinate
    order deterministic across runs and improves gather locality in the
    GEMM kernels.
    """
    unique_keys = torch.unique(candidate_keys)
    return unflatten_coord(unique_keys).to(coords_dtype)


def _build_out_coords_normal(
    in_coords: torch.Tensor,
    spatial_shape: Tuple[int, int, int],
    kernel_size: Tuple[int, int, int],
    stride: Tuple[int, int, int],
    dilation: Tuple[int, int, int],
    padding: Tuple[int, int, int],
    submanifold: bool,
    chunk_size: Optional[int] = None
) -> Tuple[torch.Tensor, Tuple[int, int, int], torch.Tensor]:
    """Build output coordinates for normal sparse convolution.

    Args:
        in_coords: Input coordinates
        spatial_shape: Input spatial shape
        kernel_size: Per-axis kernel size
        stride: Per-axis convolution stride
        dilation: Per-axis convolution dilation
        padding: Per-axis convolution padding
        submanifold: Whether to preserve input sparsity pattern
        chunk_size: Processing chunk size

    Returns:
        Tuple of (out_coords, new_spatial_shape, kernel_offsets).
        out_coords are unique and sorted by (batch, x, y, z).
    """
    device = in_coords.device
    N = in_coords.shape[0]

    ks = torch.tensor(kernel_size, device=device)
    dil = torch.tensor(dilation, device=device)
    pad = torch.tensor(padding, device=device)

    # Generate base kernel offsets (dilation only)
    base_offsets = generate_base_offsets(ks, dil, device)

    # Compute target offsets for normal conv
    target_offsets = compute_target_offsets_normal(base_offsets, pad, dil, ks)
    kernel_offsets = target_offsets.to(in_coords.dtype)

    # Compute output spatial shape on the host (plain ints, no GPU sync)
    new_spatial_shape = tuple(
        (int(s) - (k - 1) * d + 2 * p - 1) // st + 1
        for s, k, st, d, p in zip(spatial_shape, kernel_size, stride, dilation, padding)
    )

    # Submanifold: return input coords as output
    if (
        submanifold
        and all(st == 1 for st in stride)
        and all(((k - 1) * d) // 2 == p for k, d, p in zip(kernel_size, dilation, padding))
    ):
        return in_coords, tuple(int(s) for s in spatial_shape), kernel_offsets

    expand_offsets = target_offsets
    K_N = expand_offsets.shape[0]
    if chunk_size is None:
        chunk_size = K_N

    candidate_keys = []
    for i in range(0, len(expand_offsets), chunk_size):
        curr_offsets = expand_offsets[i:i + chunk_size]
        curr_K = curr_offsets.shape[0]

        # Expand coordinates
        chunk_out = torch.empty((N * curr_K, 4), dtype=in_coords.dtype, device=device)
        grid = lambda meta: (triton.cdiv(N * curr_K, meta['BLOCK_SIZE']), )

        expand_coords_kernel[grid](
            in_coords,
            curr_offsets, chunk_out,
            N, curr_K,
            triton.next_power_of_2(N),
            in_coords.stride(0), in_coords.stride(1),
            curr_offsets.stride(0), curr_offsets.stride(1),
            chunk_out.stride(0), chunk_out.stride(1)
        )

        # Apply stride filtering
        if any(st > 1 for st in stride):
            stride_t = torch.tensor(stride, device=device, dtype=chunk_out.dtype)
            mask_st = torch.all(chunk_out[:, 1:] % stride_t == 0, dim=1)
            chunk_out = chunk_out[mask_st]
            chunk_out[:, 1:] //= stride_t

        # Spatial range filtering
        mask_range = mask_spatial_range(
            chunk_out,
            (0, new_spatial_shape[0] - 1),
            (0, new_spatial_shape[1] - 1),
            (0, new_spatial_shape[2] - 1)
        )
        chunk_out = chunk_out[mask_range]

        if chunk_out.shape[0] > 0:
            candidate_keys.append(flatten_coord(chunk_out))

    if not candidate_keys:
        return torch.empty((0, 4), dtype=in_coords.dtype, device=device), new_spatial_shape, kernel_offsets

    final_coords = _unique_sorted_coords(torch.cat(candidate_keys), in_coords.dtype)
    return final_coords, new_spatial_shape, kernel_offsets


def _build_out_coords_transposed(
    in_coords: torch.Tensor,
    spatial_shape: Tuple[int, int, int],
    kernel_size: Tuple[int, int, int],
    stride: Tuple[int, int, int],
    dilation: Tuple[int, int, int],
    padding: Tuple[int, int, int],
    submanifold: bool,
    chunk_size: Optional[int] = None
) -> Tuple[torch.Tensor, Tuple[int, int, int], torch.Tensor]:
    """Build output coordinates for transposed sparse convolution.

    Args:
        in_coords: Input coordinates
        spatial_shape: Input spatial shape
        kernel_size: Per-axis kernel size
        stride: Per-axis upsampling stride
        dilation: Per-axis convolution dilation
        padding: Per-axis convolution padding
        submanifold: Whether to preserve input sparsity pattern
        chunk_size: Processing chunk size

    Returns:
        Tuple of (out_coords, new_spatial_shape, kernel_offsets).
        out_coords are unique and sorted by (batch, x, y, z).
    """
    device = in_coords.device
    N = in_coords.shape[0]

    ks = torch.tensor(kernel_size, device=device)
    dil = torch.tensor(dilation, device=device)
    pad = torch.tensor(padding, device=device)

    # Generate base kernel offsets (dilation only)
    base_offsets = generate_base_offsets(ks, dil, device)

    # Compute target offsets for transposed conv (no stride scaling)
    target_offsets = compute_target_offsets_transposed(base_offsets, pad, dil, ks)
    kernel_offsets = target_offsets.to(in_coords.dtype)

    # Compute output spatial shape on the host (plain ints, no GPU sync)
    new_spatial_shape = tuple(
        (int(s) - 1) * st + (k - 1) * d - 2 * p + 1
        for s, k, st, d, p in zip(spatial_shape, kernel_size, stride, dilation, padding)
    )

    # Submanifold: return input coords as output
    if (
        submanifold
        and all(st == 1 for st in stride)
        and all(((k - 1) * d) // 2 == p for k, d, p in zip(kernel_size, dilation, padding))
    ):
        return in_coords, tuple(int(s) for s in spatial_shape), kernel_offsets

    expand_offsets = target_offsets
    K_N = expand_offsets.shape[0]
    if chunk_size is None:
        chunk_size = K_N

    candidate_keys = []
    for i in range(0, len(expand_offsets), chunk_size):
        curr_offsets = expand_offsets[i:i + chunk_size]
        curr_K = curr_offsets.shape[0]

        # Expand coordinates (stride is applied to input positions; the
        # batch column keeps scale 1)
        stride_scale = torch.tensor((1, *stride), device=device, dtype=in_coords.dtype)
        chunk_out = torch.empty((N * curr_K, 4), dtype=in_coords.dtype, device=device)
        grid = lambda meta: (triton.cdiv(N * curr_K, meta['BLOCK_SIZE']), )

        expand_coords_kernel[grid](
            in_coords * stride_scale,
            curr_offsets, chunk_out,
            N, curr_K,
            triton.next_power_of_2(N),
            in_coords.stride(0), in_coords.stride(1),
            curr_offsets.stride(0), curr_offsets.stride(1),
            chunk_out.stride(0), chunk_out.stride(1)
        )

        # Spatial range filtering
        mask_range = mask_spatial_range(
            chunk_out,
            (0, new_spatial_shape[0] - 1),
            (0, new_spatial_shape[1] - 1),
            (0, new_spatial_shape[2] - 1)
        )
        chunk_out = chunk_out[mask_range]

        if chunk_out.shape[0] > 0:
            candidate_keys.append(flatten_coord(chunk_out))

    if not candidate_keys:
        return torch.empty((0, 4), dtype=in_coords.dtype, device=device), new_spatial_shape, kernel_offsets

    final_coords = _unique_sorted_coords(torch.cat(candidate_keys), in_coords.dtype)
    return final_coords, new_spatial_shape, kernel_offsets


def build_out_coords(
    in_coords: torch.Tensor,
    spatial_shape: Tuple[int, int, int],
    kernel_size: IntOrTuple,
    stride: IntOrTuple = 1,
    dilation: IntOrTuple = 1,
    padding: IntOrTuple = 1,
    transposed: bool = False,
    submanifold: bool = True,
    chunk_size: Optional[int] = None
) -> Tuple[torch.Tensor, Tuple[int, int, int], torch.Tensor]:
    """Build output coordinates for sparse convolution.

    This function dispatches to the appropriate implementation based on
    whether it's a normal or transposed convolution. Except for the
    submanifold fast path (which returns the input coordinates as-is),
    output coordinates are unique and sorted by (batch, x, y, z), so the
    result is deterministic across runs.

    Args:
        in_coords: Input coordinates tensor
        spatial_shape: Input spatial shape
        kernel_size: Size of convolution kernel (int or per-axis tuple)
        stride: Convolution stride (int or per-axis tuple)
        dilation: Convolution dilation (int or per-axis tuple)
        padding: Convolution padding (int or per-axis tuple)
        transposed: Whether to use transposed convolution
        submanifold: Whether to preserve input sparsity pattern
        chunk_size: Processing chunk size

    Returns:
        Tuple of (out_coords, new_spatial_shape, kernel_offsets), where
        new_spatial_shape is a tuple of Python ints.

    Example:
        >>> in_coords = torch.tensor([[0, 1, 1, 1]], dtype=torch.int16)
        >>> spatial_shape = (8, 8, 8)
        >>> out_coords, new_shape, offsets = build_out_coords(
        ...     in_coords, spatial_shape, kernel_size=3, stride=1, padding=1
        ... )
        >>> out_coords.shape[1]
        4
    """
    kernel_size = make_ntuple(kernel_size, 3)
    stride = make_ntuple(stride, 3)
    dilation = make_ntuple(dilation, 3)
    padding = make_ntuple(padding, 3)

    if transposed:
        return _build_out_coords_transposed(
            in_coords, spatial_shape, kernel_size, stride, dilation, padding,
            submanifold, chunk_size
        )
    else:
        return _build_out_coords_normal(
            in_coords, spatial_shape, kernel_size, stride, dilation, padding,
            submanifold, chunk_size
        )
