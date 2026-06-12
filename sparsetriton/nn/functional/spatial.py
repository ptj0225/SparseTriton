"""Functional API for sparse spatial operations.

This module provides functional implementations of pooling and
upsampling operations for sparse tensors.

These operations are implemented with Triton kernels and require tensors on
a GPU (CUDA/ROCm) device.

Example:
    >>> import torch
    >>> from sparsetriton import randn
    >>> from sparsetriton.nn.functional import sparse_pooling, sparse_upsample
    >>> sp_tensor = randn((16, 16, 16), batch_size=2, nnz=10, channels=4, device="cuda")  # doctest: +SKIP
    >>> output = sparse_pooling(sp_tensor, kernel_size=2, padding=0, stride=2, mode="max")  # doctest: +SKIP
"""

from typing import Tuple
import torch
from sparsetriton import SparseTensor
import triton
import triton.language as tl
from sparsetriton.utils.hash import flatten_coord, unflatten_coord
from sparsetriton.utils.utils import require_gpu


# --- Sparse Pooling ---


class SparsePoolingFunction(torch.autograd.Function):
    """Autograd function for sparse pooling operations."""

    # NOTE: no @triton.autotune here. Autotuning benchmarks each config by
    # launching the kernel repeatedly, and these kernels accumulate into
    # their output buffers with atomics, so benchmark launches would corrupt
    # the results (and the saved avg-pooling counts used by backward).
    @staticmethod
    @triton.jit
    def _sparse_pooling_forward_kernel(
        in_feats_ptr,
        out_feats_ptr,
        add_cnt_ptr,
        src_ptr,
        map_ptr,
        M,
        C,
        MODE: tl.constexpr,  # 0: max, 1: avg
        BLOCK_SIZE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Forward kernel for sparse pooling.

        Processes (input voxel, output window) membership pairs: row m reads
        input row src_ptr[m] and accumulates into output row map_ptr[m].

        Args:
            in_feats_ptr: Input feature pointer (N_IN, C)
            out_feats_ptr: Output feature pointer (N_OUT, C)
            add_cnt_ptr: Accumulation count pointer (for avg pooling, float32)
            src_ptr: Input row index per membership pair (M,)
            map_ptr: Output row index per membership pair (M,)
            M: Number of membership pairs
            C: Number of channels
            MODE: 0 for max pooling, 1 for avg pooling
            BLOCK_SIZE: Block size for processing
            BLOCK_C: Block size for channel dimension
        """
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = offs < M

        src = tl.load(src_ptr + offs, mask=active, other=0)
        out_idx = tl.load(map_ptr + offs, mask=active, other=0)

        in_base_ptr = in_feats_ptr + src[:, None] * C

        # Count each membership pair exactly once (not once per channel chunk).
        if MODE == 1:
            tl.atomic_add(add_cnt_ptr + out_idx, 1.0, mask=active)

        for c_start in range(0, C, BLOCK_C):
            c_offs = c_start + tl.arange(0, BLOCK_C)
            c_mask = c_offs < C
            op_mask = active[:, None] & c_mask[None, :]

            val = tl.load(in_base_ptr + c_offs[None, :], mask=op_mask, other=0.0)

            target_ptr = out_feats_ptr + out_idx[:, None] * C + c_offs[None, :]

            if MODE == 0:
                tl.atomic_max(target_ptr, val, mask=op_mask)
            elif MODE == 1:
                tl.atomic_add(target_ptr, val, mask=op_mask)

    @staticmethod
    def forward(
        ctx,
        in_feats,
        in_coords,
        spatial_shape,
        kernel_size,
        padding,
        stride,
        mode="max",
    ):
        """Forward pass for sparse pooling.

        Args:
            ctx: Autograd context
            in_feats: Input features (N_IN, C)
            in_coords: Input coordinates (N_IN, 4)
            spatial_shape: Original spatial shape
            kernel_size: Pooling kernel size
            padding: Padding size
            stride: Stride size
            mode: "max" or "avg"

        Returns:
            Tuple: (out_feats, out_coords, new_spatial_shape)
        """
        if mode not in ("max", "avg"):
            raise ValueError(f"Unsupported mode: {mode}")
        if stride is None:
            stride = kernel_size

        new_spatial_shape = tuple((s + 2 * padding - kernel_size) // stride + 1 for s in spatial_shape)

        device = in_coords.device
        N_IN, C = in_feats.shape
        in_feats = in_feats.contiguous()

        # An input voxel c (in padded space) belongs to every output window o with
        #   o * stride <= c + padding <= o * stride + kernel_size - 1
        # i.e. o in [ceil((c + padding - kernel_size + 1) / stride), (c + padding) // stride].
        padded = in_coords[:, 1:].to(torch.int64) + padding  # (N_IN, 3)
        o_max = torch.div(padded, stride, rounding_mode="floor")
        o_min = torch.div(padded - kernel_size + stride, stride, rounding_mode="floor")

        out_lims = torch.tensor(new_spatial_shape, device=device, dtype=torch.int64)
        batch_col = in_coords[:, :1].to(torch.int64)
        base_idx = torch.arange(N_IN, device=device)

        # Enumerate up to n_off candidate windows per axis (1 when kernel_size <= stride).
        n_off = (kernel_size - 1) // stride + 1
        src_list, coord_list = [], []
        for jx in range(n_off):
            for jy in range(n_off):
                for jz in range(n_off):
                    j = torch.tensor([jx, jy, jz], device=device, dtype=torch.int64)
                    o = o_max - j
                    valid = ((o >= o_min) & (o >= 0) & (o < out_lims)).all(dim=1)
                    if bool(valid.any()):
                        src_list.append(base_idx[valid])
                        coord_list.append(torch.cat([batch_col[valid], o[valid]], dim=1))

        if src_list:
            src_idx = torch.cat(src_list).contiguous()
            out_coords_full = torch.cat(coord_list, dim=0)
        else:
            src_idx = base_idx[:0]
            out_coords_full = torch.zeros((0, 4), device=device, dtype=torch.int64)

        flat_coords = flatten_coord(out_coords_full)
        unique_flat, inverse_indices = torch.unique(flat_coords, sorted=True, return_inverse=True)
        unique_coords = unflatten_coord(unique_flat)
        inverse_indices = inverse_indices.contiguous()

        M = src_idx.shape[0]
        N_OUT = unique_coords.shape[0]
        out_feats = torch.empty((N_OUT, C), device=device, dtype=in_feats.dtype)
        add_cnt = None
        if mode == "max":
            out_feats.fill_(float("-inf"))
            mode_const = 0
        else:
            out_feats.fill_(0.0)
            add_cnt = torch.zeros((N_OUT, 1), device=device, dtype=torch.float32)
            mode_const = 1

        if M > 0:
            BLOCK_SIZE = 256
            grid = (triton.cdiv(M, BLOCK_SIZE),)
            BLOCK_C = 64
            if C < 64:
                BLOCK_C = triton.next_power_of_2(C)
            SparsePoolingFunction._sparse_pooling_forward_kernel[grid](
                in_feats_ptr=in_feats,
                out_feats_ptr=out_feats,
                add_cnt_ptr=add_cnt,
                src_ptr=src_idx,
                map_ptr=inverse_indices,
                M=M,
                C=C,
                MODE=mode_const,
                BLOCK_SIZE=BLOCK_SIZE,
                BLOCK_C=BLOCK_C,
                num_warps=4,
            )
        if mode == "avg" and N_OUT > 0:
            out_feats /= add_cnt.to(out_feats.dtype)

        ctx.save_for_backward(in_feats, src_idx, inverse_indices, out_feats, add_cnt)
        ctx.mode = mode
        ctx.M = M
        ctx.N_IN = N_IN
        return out_feats, unique_coords, new_spatial_shape

    # NOTE: no @triton.autotune — see _sparse_pooling_forward_kernel.
    @staticmethod
    @triton.jit
    def _sparse_pooling_backward_kernel(
        grad_out_feats_ptr,
        grad_in_feats_ptr,
        in_feats_ptr,
        out_feats_ptr,
        src_ptr,
        map_ptr,
        count_ptr,
        M,
        C,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Backward kernel for sparse pooling (per membership pair)."""
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        active = offs < M

        src = tl.load(src_ptr + offs, mask=active, other=0)
        out_idx = tl.load(map_ptr + offs, mask=active, other=0)

        in_base_ptr = in_feats_ptr + src[:, None] * C
        grad_in_base_ptr = grad_in_feats_ptr + src[:, None] * C
        out_base_ptr = out_feats_ptr + out_idx[:, None] * C
        grad_out_base_ptr = grad_out_feats_ptr + out_idx[:, None] * C

        if MODE == 1:  # AVG
            cnt = tl.load(count_ptr + out_idx, mask=active, other=1.0)[:, None]

        for c_start in range(0, C, BLOCK_C):
            c_offs = c_start + tl.arange(0, BLOCK_C)
            c_mask = c_offs < C
            op_mask = active[:, None] & c_mask[None, :]

            grad_out = tl.load(grad_out_base_ptr + c_offs[None, :], mask=op_mask, other=0.0)
            grad_val = 0.0

            if MODE == 0:  # MAX
                in_val = tl.load(in_base_ptr + c_offs[None, :], mask=op_mask, other=0.0)
                out_val = tl.load(out_base_ptr + c_offs[None, :], mask=op_mask, other=0.0)
                is_max = (in_val == out_val)
                grad_val = tl.where(is_max, grad_out, 0.0)
            elif MODE == 1:  # AVG
                grad_val = grad_out / cnt

            tl.atomic_add(
                grad_in_base_ptr + c_offs[None, :],
                grad_val.to(grad_in_feats_ptr.dtype.element_ty),
                mask=op_mask,
            )

    @staticmethod
    def backward(ctx, grad_out_feats, grad_out_coords, grad_spatial_shape):
        """Backward pass for sparse pooling."""
        grad_out_feats = grad_out_feats.contiguous()
        in_feats, src_idx, map_tensor, out_feats, count = ctx.saved_tensors
        in_feats = in_feats.contiguous()
        out_feats = out_feats.contiguous()
        mode = ctx.mode
        M = ctx.M
        C = in_feats.shape[1]

        grad_in = torch.zeros_like(in_feats)

        if M > 0:
            BLOCK_SIZE = 256
            grid = (triton.cdiv(M, BLOCK_SIZE),)
            BLOCK_C = 64
            if C < 64:
                BLOCK_C = triton.next_power_of_2(C)

            mode_const = 0 if mode == "max" else 1

            SparsePoolingFunction._sparse_pooling_backward_kernel[grid](
                grad_out_feats_ptr=grad_out_feats,
                grad_in_feats_ptr=grad_in,
                in_feats_ptr=in_feats,
                out_feats_ptr=out_feats,
                src_ptr=src_idx,
                map_ptr=map_tensor,
                count_ptr=count if count is not None else map_tensor,
                M=M,
                C=C,
                MODE=mode_const,
                BLOCK_SIZE=BLOCK_SIZE,
                BLOCK_C=BLOCK_C,
                num_warps=4,
            )

        return grad_in, None, None, None, None, None, None


def sparse_pooling(
    input: SparseTensor, kernel_size: int, padding: int, stride: int, mode: str
) -> SparseTensor:
    """Apply pooling operation to sparse tensor.

    Requires a GPU (CUDA/ROCm) device; the operation is implemented with
    Triton kernels.

    Args:
        input: Input sparse tensor
        kernel_size: Size of pooling kernel
        padding: Padding size
        stride: Stride size (None uses kernel_size)
        mode: "max" for max pooling, "avg" for average pooling

    Returns:
        SparseTensor: Pooled sparse tensor

    Example:
        >>> import torch
        >>> from sparsetriton import randn
        >>> from sparsetriton.nn.functional import sparse_pooling
        >>> sp_tensor = randn((16, 16, 16), batch_size=2, nnz=10, channels=4, device="cuda")  # doctest: +SKIP
        >>> output = sparse_pooling(sp_tensor, kernel_size=2, padding=0, stride=2, mode="max")  # doctest: +SKIP
    """
    if mode not in ("max", "avg"):
        raise ValueError(f"Unsupported mode: {mode}")
    require_gpu(input.F, "sparse_pooling")
    out_feats, out_coords, new_spatial_shape = SparsePoolingFunction.apply(
        input.F, input.C, input.spatial_shape, kernel_size, padding, stride, mode
    )
    return SparseTensor(
        out_feats, out_coords, spatial_shape=new_spatial_shape, batch_size=input.batch_size
    )


# --- Sparse Upsample ---


class SparseUpsampleFunction(torch.autograd.Function):
    """Autograd function for sparse upsampling operations."""

    @staticmethod
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE": 128}, num_warps=4),
            triton.Config({"BLOCK_SIZE": 256}, num_warps=8),
        ],
        key=["scale_factor"],
    )
    @triton.jit
    def _sparse_upsample_forward_kernel(
        in_coords_ptr,
        in_feats_ptr,
        out_coords_ptr,
        out_feats_ptr,
        N_IN,
        C,
        N_OUT,
        scale_factor: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Forward kernel for sparse upsampling.

        Replicates each input voxel to scale_factor^3 output voxels.

        Args:
            in_coords_ptr: Input coordinate pointer
            in_feats_ptr: Input feature pointer
            out_coords_ptr: Output coordinate pointer
            out_feats_ptr: Output feature pointer
            N_IN: Number of input points
            C: Number of channels
            N_OUT: Number of output points
            scale_factor: Upsampling factor
            BLOCK_SIZE: Block size for processing
            BLOCK_C: Block size for channel dimension
        """
        pid = tl.program_id(0)

        s = scale_factor
        prod_scale = s * s * s

        in_start = pid * BLOCK_SIZE

        in_offs = in_start + tl.arange(0, BLOCK_SIZE)
        n_mask = in_offs < N_IN

        in_b = tl.load(in_coords_ptr + (in_offs * 4) + 0, mask=n_mask, other=0)
        in_x = tl.load(in_coords_ptr + (in_offs * 4) + 1, mask=n_mask, other=0)
        in_y = tl.load(in_coords_ptr + (in_offs * 4) + 2, mask=n_mask, other=0)
        in_z = tl.load(in_coords_ptr + (in_offs * 4) + 3, mask=n_mask, other=0)

        for c_start in range(0, C, BLOCK_C):
            c_offs = c_start + tl.arange(0, BLOCK_C)
            c_mask = c_offs < C

            load_mask = n_mask[:, None] & c_mask[None, :]

            feat_chunk = tl.load(
                in_feats_ptr + (in_offs[:, None] * C + c_offs[None, :]), mask=load_mask, other=0.0
            )

            step = 0
            for dx in range(scale_factor):
                for dy in range(scale_factor):
                    for dz in range(scale_factor):
                        curr_out_offs = in_offs * prod_scale + step

                        out_mask = (curr_out_offs < N_OUT) & n_mask

                        store_mask = out_mask[:, None] & c_mask[None, :]
                        tl.store(
                            out_feats_ptr + (curr_out_offs[:, None] * C + c_offs[None, :]),
                            feat_chunk,
                            mask=store_mask,
                        )

                        if c_start == 0:
                            tl.store(out_coords_ptr + curr_out_offs * 4 + 0, in_b, mask=out_mask)
                            tl.store(
                                out_coords_ptr + curr_out_offs * 4 + 1,
                                in_x * scale_factor + dx,
                                mask=out_mask,
                            )
                            tl.store(
                                out_coords_ptr + curr_out_offs * 4 + 2,
                                in_y * scale_factor + dy,
                                mask=out_mask,
                            )
                            tl.store(
                                out_coords_ptr + curr_out_offs * 4 + 3,
                                in_z * scale_factor + dz,
                                mask=out_mask,
                            )

                        step += 1

    @staticmethod
    def forward(ctx, feats: torch.Tensor, coords: torch.Tensor, spatial_shape: Tuple, scale_factor: int):
        """Forward pass for sparse upsampling.

        Args:
            ctx: Autograd context
            feats: Input features (N_IN, C)
            coords: Input coordinates (N_IN, 4)
            spatial_shape: Original spatial shape
            scale_factor: Upsampling factor

        Returns:
            Tuple: (output_feats, output_coords, new_spatial_shape)
        """
        feats, coords = feats.contiguous(), coords.contiguous()
        ctx.scale_factor = scale_factor
        N, C = feats.shape
        _, D = coords.shape
        N_OUT = N * (scale_factor**3)
        ctx.N_IN = N
        ctx.N_OUT = N_OUT

        output_feats = torch.empty((N_OUT, C), device=feats.device, dtype=feats.dtype)
        output_coords = torch.empty((N_OUT, 4), device=coords.device, dtype=coords.dtype)
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)

        BLOCK_C = 64
        if C < 64:
            BLOCK_C = triton.next_power_of_2(C)

        SparseUpsampleFunction._sparse_upsample_forward_kernel[grid](
            in_coords_ptr=coords,
            in_feats_ptr=feats,
            out_coords_ptr=output_coords,
            out_feats_ptr=output_feats,
            scale_factor=scale_factor,
            N_IN=N,
            C=C,
            N_OUT=N_OUT,
            BLOCK_C=BLOCK_C,
        )
        new_spatial_shape = tuple(s * scale_factor for s in spatial_shape)
        return output_feats, output_coords, new_spatial_shape

    @staticmethod
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_SIZE_N": 128}, num_warps=4),
            triton.Config({"BLOCK_SIZE_N": 256}, num_warps=8),
        ],
        key=["scale_factor"],
    )
    @triton.jit
    def _sparse_upsample_backward_kernel(
        grad_out_feats_ptr,
        grad_in_feats_ptr,
        scale_factor: tl.constexpr,
        N_OUT,
        N_IN,
        C,
        BLOCK_SIZE_N: tl.constexpr,
        BLOCK_SIZE_C: tl.constexpr,
    ):
        """Backward kernel for sparse upsampling."""
        pid_n = tl.program_id(0)
        in_offs = BLOCK_SIZE_N * pid_n + tl.arange(0, BLOCK_SIZE_N)
        in_mask = in_offs < N_IN
        prod_scale = scale_factor * scale_factor * scale_factor

        for c in range(0, C, BLOCK_SIZE_C):
            c_off = c + tl.arange(0, BLOCK_SIZE_C)
            c_mask = c_off < C
            acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_C), dtype=grad_in_feats_ptr.dtype.element_ty)
            for step in range(prod_scale):
                out_offs = in_offs * prod_scale + step
                out_mask = out_offs < N_OUT
                acc += tl.load(
                    grad_out_feats_ptr + out_offs[:, None] * C + c_off[None, :],
                    mask=out_mask[:, None] & c_mask,
                    other=0,
                )
            tl.store(
                grad_in_feats_ptr + in_offs[:, None] * C + c_off[None, :],
                acc,
                mask=in_mask[:, None] & c_mask[None, :],
            )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor, output_coords, new_spatial_shape):
        """Backward pass for sparse upsampling."""
        grad_output = grad_output.contiguous()
        N_OUT, C = grad_output.shape
        N_IN = ctx.N_IN
        scale_factor = ctx.scale_factor

        grad_input_feats = torch.zeros((N_IN, C), device=grad_output.device, dtype=grad_output.dtype)
        grad_input_coords = None
        grid = lambda meta: (triton.cdiv(N_IN, meta["BLOCK_SIZE_N"]),)
        BLOCK_SIZE_C = 64
        if C < 64:
            BLOCK_SIZE_C = triton.next_power_of_2(C)
        SparseUpsampleFunction._sparse_upsample_backward_kernel[grid](
            grad_out_feats_ptr=grad_output,
            grad_in_feats_ptr=grad_input_feats,
            scale_factor=scale_factor,
            N_OUT=N_OUT,
            N_IN=N_IN,
            C=C,
            BLOCK_SIZE_C=BLOCK_SIZE_C,
        )

        return grad_input_feats, None, None, None


def sparse_upsample(input: SparseTensor, scale_factor: int = None) -> SparseTensor:
    """Upsample sparse tensor by replicating voxels.

    Each input voxel is replicated to scale_factor^3 output voxels
    in a cubic pattern.

    Requires a GPU (CUDA/ROCm) device; the operation is implemented with
    Triton kernels.

    Args:
        input: Input sparse tensor
        scale_factor: Upsampling factor (e.g., 2 for 2x upsampling)

    Returns:
        SparseTensor: Upsampled sparse tensor

    Example:
        >>> import torch
        >>> from sparsetriton import randn
        >>> from sparsetriton.nn.functional import sparse_upsample
        >>> sp_tensor = randn((16, 16, 16), batch_size=2, nnz=5, channels=4, device="cuda")  # doctest: +SKIP
        >>> output = sparse_upsample(sp_tensor, scale_factor=2)  # doctest: +SKIP
        >>> output.feats.shape[0] == sp_tensor.feats.shape[0] * 8  # 2^3 = 8  # doctest: +SKIP
        True
    """
    require_gpu(input.F, "sparse_upsample")
    if scale_factor is None:
        raise ValueError("sparse_upsample requires an explicit integer scale_factor")
    output_feats, output_coords, new_spatial_shape = SparseUpsampleFunction.apply(
        input.F, input.C, input.spatial_shape, scale_factor
    )
    return SparseTensor(
        output_feats, output_coords, new_spatial_shape, batch_size=input.batch_size
    )
