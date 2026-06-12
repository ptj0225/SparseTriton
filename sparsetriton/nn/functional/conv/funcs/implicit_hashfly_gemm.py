import torch
import triton
import triton.language as tl

from sparsetriton.utils.hash import flatten_coords_kernel, hash_coords_kernel, query_hash_table_impl
from sparsetriton.utils.utils import allow_tf32

_ROCM_MODE = torch.version.hip is not None

_BWD_FEAT_CONFIGS = [
    triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_IN': 16, 'BLOCK_SIZE_C_OUT': 16}, num_warps=4, num_stages=2),
] if _ROCM_MODE else [
    triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_IN': 16, 'BLOCK_SIZE_C_OUT': 16}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 16, 'BLOCK_SIZE_C_OUT': 16}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_IN': 16, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_IN': 32, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 16, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 32, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 32}, num_warps=8, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 64}, num_warps=8, num_stages=3),
    # Larger configs
    triton.Config({'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_C_IN': 32, 'BLOCK_SIZE_C_OUT': 32}, num_warps=8, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 32}, num_warps=8, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 64}, num_warps=8, num_stages=4),
]

_BWD_WEIGHT_CONFIGS = [
    triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_IN': 16, 'BLOCK_SIZE_C_OUT': 16}, num_warps=4, num_stages=2),
] if _ROCM_MODE else [
    triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_IN': 16, 'BLOCK_SIZE_C_OUT': 16}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 16, 'BLOCK_SIZE_C_OUT': 16}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_IN': 16, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_IN': 32, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=2),
    triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 16, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 32}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 64}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 64}, num_warps=8, num_stages=3),
    # Larger configs
    triton.Config({'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_C_IN': 32, 'BLOCK_SIZE_C_OUT': 32}, num_warps=8, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 32}, num_warps=8, num_stages=3),
    triton.Config({'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_C_IN': 64, 'BLOCK_SIZE_C_OUT': 64}, num_warps=8, num_stages=4),
]

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_OUT': 16, 'BLOCK_SIZE_C_IN': 16}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_OUT': 16, 'BLOCK_SIZE_C_IN': 16}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_OUT': 16, 'BLOCK_SIZE_C_IN': 32}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_OUT': 32, 'BLOCK_SIZE_C_IN': 32}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_C_OUT': 64, 'BLOCK_SIZE_C_IN': 32}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_OUT': 16, 'BLOCK_SIZE_C_IN': 32}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_OUT': 32, 'BLOCK_SIZE_C_IN': 32}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_OUT': 64, 'BLOCK_SIZE_C_IN': 32}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_OUT': 32, 'BLOCK_SIZE_C_IN': 16}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_OUT': 64, 'BLOCK_SIZE_C_IN': 64}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_OUT': 64, 'BLOCK_SIZE_C_IN': 32}, num_warps=8, num_stages=3),
        # Larger configs for better occupancy
        triton.Config({'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_C_OUT': 32, 'BLOCK_SIZE_C_IN': 32}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_C_OUT': 64, 'BLOCK_SIZE_C_IN': 32}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_C_OUT': 64, 'BLOCK_SIZE_C_IN': 64}, num_warps=8, num_stages=4),
        triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_OUT': 128, 'BLOCK_SIZE_C_IN': 32}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_C_OUT': 128, 'BLOCK_SIZE_C_IN': 64}, num_warps=8, num_stages=4),
    ],
    key=['C_in', 'C_out'],
)
@triton.jit
def implicit_gemm_hash_on_fly_fwd_kernel(
    features_ptr, weights_ptr, out_ptr,
    coords_ptr,
    k_offsets_ptr, # (K_N, 3)
    hash_table_keys_ptr, hash_table_vals_ptr,
    table_size,
    N, C_in, C_out,
    lookup_stride_x, lookup_stride_y, lookup_stride_z,
    spatial_shape_x, spatial_shape_y, spatial_shape_z,
    BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_C_OUT: tl.constexpr,
    BLOCK_SIZE_C_IN: tl.constexpr, K_VOL: tl.constexpr,
    ALLOW_TF32: tl.constexpr = True,
    max_probe_step: tl.constexpr = 128
):
    """
    Sparse Convolution Forward Kernel (Implicit GEMM with On-the-fly Hash Lookup)

    Computes: Output = Input * Weight

    Block Shapes:
      - Input Feature Tile: (BLOCK_SIZE_N, BLOCK_SIZE_C_IN)
      - Weight Tile:        (BLOCK_SIZE_C_IN, BLOCK_SIZE_C_OUT)
      - Output Tile:        (BLOCK_SIZE_N, BLOCK_SIZE_C_OUT)

    Grid: (N / BLOCK_SIZE_N, C_out / BLOCK_SIZE_C_OUT)
    """
    pid_n = tl.program_id(0)
    pid_cout = tl.program_id(1)

    off_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)  # (BLOCK_SIZE_N,)
    off_cout = pid_cout * BLOCK_SIZE_C_OUT + tl.arange(0, BLOCK_SIZE_C_OUT)  # (BLOCK_SIZE_C_OUT,)

    mask_n = off_n < N  # (BLOCK_SIZE_N,)
    mask_cout = off_cout < C_out  # (BLOCK_SIZE_C_OUT,)
    b = tl.load(coords_ptr + off_n * 4, mask=mask_n)  # (BLOCK_SIZE_N,)
    x = tl.load(coords_ptr + off_n * 4 + 1, mask=mask_n)  # (BLOCK_SIZE_N,)
    y = tl.load(coords_ptr + off_n * 4 + 2, mask=mask_n)  # (BLOCK_SIZE_N,)
    z = tl.load(coords_ptr + off_n * 4 + 3, mask=mask_n)  # (BLOCK_SIZE_N,)

    acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_C_OUT), dtype=tl.float32)  # (BLOCK_SIZE_N, BLOCK_SIZE_C_OUT)
    for k in range(K_VOL):
        dx = tl.load(k_offsets_ptr + k * 3 )
        dy = tl.load(k_offsets_ptr + k * 3 + 1)
        dz = tl.load(k_offsets_ptr + k * 3 + 2)
        curr_x = x * lookup_stride_x - dx  # (BLOCK_SIZE_N,)
        curr_y = y * lookup_stride_y - dy  # (BLOCK_SIZE_N,)
        curr_z = z * lookup_stride_z - dz  # (BLOCK_SIZE_N,)
        hashes = hash_coords_kernel(b, curr_x, curr_y, curr_z)  # (BLOCK_SIZE_N,)
        keys = flatten_coords_kernel(b, curr_x, curr_y, curr_z)  # (BLOCK_SIZE_N,)
        in_indices = query_hash_table_impl(
            hashes,
            keys,
            hash_table_keys_ptr,
            hash_table_vals_ptr,
            table_size,
            off_n,
            N,
            BLOCK_SIZE_N
        )  # (BLOCK_SIZE_N,)

        valid_mask = (in_indices >= 0) & mask_n & (curr_x >= 0) & (curr_y >= 0) & (curr_z >= 0) & (curr_x < spatial_shape_x) & (curr_y < spatial_shape_y) & (curr_z < spatial_shape_z)

        for c_in_off in range(0, C_in, BLOCK_SIZE_C_IN):
            off_cin = c_in_off + tl.arange(0, BLOCK_SIZE_C_IN)  # (BLOCK_SIZE_C_IN,)
            mask_cin = off_cin < C_in  # (BLOCK_SIZE_C_IN,)

            f_tile = tl.load(
                features_ptr + in_indices[:, None] * C_in + off_cin[None, :],
                mask=valid_mask[:, None] & mask_cin[None, :],
                other=0.0
            )  # (BLOCK_SIZE_N, BLOCK_SIZE_C_IN)

            w_tile = tl.load(
                weights_ptr + (k * C_in * C_out) + (off_cin[:, None] * C_out + off_cout[None, :]),
                mask=mask_cin[:, None] & mask_cout[None, :],
                other=0.0
            )  # (BLOCK_SIZE_C_IN, BLOCK_SIZE_C_OUT)

            acc = tl.dot(f_tile, w_tile, acc=acc, input_precision="tf32" if ALLOW_TF32 else "ieee")

    out_off = off_n[:, None] * C_out + off_cout[None, :]  # (BLOCK_SIZE_N, BLOCK_SIZE_C_OUT)
    tl.store(out_ptr + out_off, acc.to(out_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_cout[None, :])


@triton.autotune(
    configs=_BWD_FEAT_CONFIGS,
    key=['C_in', 'C_out'],
    reset_to_zero=['d_features_ptr'],
)
@triton.jit
def implicit_gemm_bwd_feat_kernel(
    d_out_ptr, weights_ptr, d_features_ptr,
    coords_ptr,
    k_offsets_ptr,
    hash_table_keys_ptr, hash_table_vals_ptr,
    table_size,
    N, C_in, C_out,
    lookup_stride_x, lookup_stride_y, lookup_stride_z,
    spatial_shape_x, spatial_shape_y, spatial_shape_z,
    BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_C_IN: tl.constexpr,
    BLOCK_SIZE_C_OUT: tl.constexpr, K_VOL: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    """
    Sparse Convolution Backward Data Kernel (d_Input)

    Computes: d_Input += d_Output * Weight^T

    Block Shapes:
      - d_Output Tile:       (BLOCK_SIZE_N, BLOCK_SIZE_C_OUT)
      - Weight Tile:         (BLOCK_SIZE_C_IN, BLOCK_SIZE_C_OUT)
      - d_Input Accumulator: (BLOCK_SIZE_N, BLOCK_SIZE_C_IN)

    Grid: (N / BLOCK_SIZE_N, C_in / BLOCK_SIZE_C_IN)

    Note: Uses atomic_add to accumulate gradients into d_features_ptr because multiple output points might map to the same input point (scatter).
    """
    pid_n = tl.program_id(0)
    pid_cin = tl.program_id(1)

    off_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)  # (BLOCK_SIZE_N,)
    off_cin = pid_cin * BLOCK_SIZE_C_IN + tl.arange(0, BLOCK_SIZE_C_IN)  # (BLOCK_SIZE_C_IN,)

    mask_n = off_n < N  # (BLOCK_SIZE_N,)
    mask_cin = off_cin < C_in  # (BLOCK_SIZE_C_IN,)

    b = tl.load(coords_ptr + off_n * 4, mask=mask_n, other=0)  # (BLOCK_SIZE_N,)
    x = tl.load(coords_ptr + off_n * 4 + 1, mask=mask_n, other=0)  # (BLOCK_SIZE_N,)
    y = tl.load(coords_ptr + off_n * 4 + 2, mask=mask_n, other=0)  # (BLOCK_SIZE_N,)
    z = tl.load(coords_ptr + off_n * 4 + 3, mask=mask_n, other=0)  # (BLOCK_SIZE_N,)

    for k in range(K_VOL):
        dx = tl.load(k_offsets_ptr + k * 3)
        dy = tl.load(k_offsets_ptr + k * 3 + 1)
        dz = tl.load(k_offsets_ptr + k * 3 + 2)

        curr_x = x * lookup_stride_x - dx  # (BLOCK_SIZE_N,)
        curr_y = y * lookup_stride_y - dy  # (BLOCK_SIZE_N,)
        curr_z = z * lookup_stride_z - dz  # (BLOCK_SIZE_N,)

        hashes = hash_coords_kernel(b, curr_x, curr_y, curr_z)  # (BLOCK_SIZE_N,)
        keys = flatten_coords_kernel(b, curr_x, curr_y, curr_z)  # (BLOCK_SIZE_N,)
        in_indices = query_hash_table_impl(
            hashes, keys, hash_table_keys_ptr, hash_table_vals_ptr,
            table_size, off_n, N, BLOCK_SIZE_N
        )  # (BLOCK_SIZE_N,)

        valid_mask = (in_indices >= 0) & mask_n & (curr_x >= 0) & (curr_y >= 0) & (curr_z >= 0) & (curr_x < spatial_shape_x) & (curr_y < spatial_shape_y) & (curr_z < spatial_shape_z)

        acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_C_IN), dtype=tl.float32)  # (BLOCK_SIZE_N, BLOCK_SIZE_C_IN)

        for c_out_off in range(0, C_out, BLOCK_SIZE_C_OUT):
            off_cout = c_out_off + tl.arange(0, BLOCK_SIZE_C_OUT)  # (BLOCK_SIZE_C_OUT,)
            mask_cout = off_cout < C_out  # (BLOCK_SIZE_C_OUT,)

            do_tile = tl.load(
                d_out_ptr + off_n[:, None] * C_out + off_cout[None, :],
                mask=mask_n[:, None] & mask_cout[None, :],
                other=0.0
            )  # (BLOCK_SIZE_N, BLOCK_SIZE_C_OUT)

            w_tile = tl.load(
                weights_ptr + (k * C_in * C_out) + (off_cin[:, None] * C_out + off_cout[None, :]),
                mask=mask_cin[:, None] & mask_cout[None, :],
                other=0.0
            )
            acc = tl.dot(do_tile, tl.trans(w_tile), acc=acc, input_precision="tf32" if ALLOW_TF32 else "ieee")

        # Keep pointer math in-bounds for masked-out lanes on ROCm.
        in_indices_safe = tl.where(in_indices >= 0, in_indices, 0)
        target_ptrs = d_features_ptr + in_indices_safe[:, None] * C_in + off_cin[None, :]  # (BLOCK_SIZE_N, BLOCK_SIZE_C_IN)
        tl.atomic_add(target_ptrs, acc.to(d_features_ptr.dtype.element_ty), mask=valid_mask[:, None] & mask_cin[None, :])

@triton.autotune(
    configs=_BWD_WEIGHT_CONFIGS,
    key=['C_in', 'C_out'],
    reset_to_zero=['d_weights_ptr'],
)
@triton.jit
def implicit_gemm_bwd_weight_kernel(
    features_ptr, d_out_ptr, d_weights_ptr,
    coords_ptr,
    k_offsets_ptr,
    hash_table_keys_ptr, hash_table_vals_ptr,
    table_size,
    N, C_in, C_out,
    lookup_stride_x, lookup_stride_y, lookup_stride_z,
    spatial_shape_x, spatial_shape_y, spatial_shape_z,
    BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_C_IN: tl.constexpr,
    BLOCK_SIZE_C_OUT: tl.constexpr, K_VOL: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    """
    Sparse Convolution Backward Weight Kernel (d_Weight)

    Computes: d_Weight = Input^T * d_Output

    Block Shapes:
      - Input Feature Tile:   (BLOCK_SIZE_N, BLOCK_SIZE_C_IN)
      - d_Output Tile:        (BLOCK_SIZE_N, BLOCK_SIZE_C_OUT)
      - d_Weight Accumulator: (BLOCK_SIZE_C_IN, BLOCK_SIZE_C_OUT)

    Grid: (N / BLOCK_SIZE_N, K, (C_in / BLOCK_SIZE_C_IN) * (C_out / BLOCK_SIZE_C_OUT))

    Note: Parallelizes over N, accumulating gradients into d_weights via atomic_add.
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_c = tl.program_id(2)

    num_pid_cout = (C_out + BLOCK_SIZE_C_OUT - 1) // BLOCK_SIZE_C_OUT
    pid_cin = pid_c // num_pid_cout
    pid_cout = pid_c % num_pid_cout

    off_cin = pid_cin * BLOCK_SIZE_C_IN + tl.arange(0, BLOCK_SIZE_C_IN)  # (BLOCK_SIZE_C_IN,)
    off_cout = pid_cout * BLOCK_SIZE_C_OUT + tl.arange(0, BLOCK_SIZE_C_OUT)  # (BLOCK_SIZE_C_OUT,)

    mask_cin = off_cin < C_in  # (BLOCK_SIZE_C_IN,)
    mask_cout = off_cout < C_out  # (BLOCK_SIZE_C_OUT,)

    dx = tl.load(k_offsets_ptr + pid_k * 3)
    dy = tl.load(k_offsets_ptr + pid_k * 3 + 1)
    dz = tl.load(k_offsets_ptr + pid_k * 3 + 2)

    off_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)  # (BLOCK_SIZE_N,)
    mask_n = off_n < N  # (BLOCK_SIZE_N,)

    b = tl.load(coords_ptr + off_n * 4, mask=mask_n, other=0)  # (BLOCK_SIZE_N,)
    x = tl.load(coords_ptr + off_n * 4 + 1, mask=mask_n, other=0)  # (BLOCK_SIZE_N,)
    y = tl.load(coords_ptr + off_n * 4 + 2, mask=mask_n, other=0)  # (BLOCK_SIZE_N,)
    z = tl.load(coords_ptr + off_n * 4 + 3, mask=mask_n, other=0)  # (BLOCK_SIZE_N,)

    curr_x = x * lookup_stride_x - dx  # (BLOCK_SIZE_N,)
    curr_y = y * lookup_stride_y - dy  # (BLOCK_SIZE_N,)
    curr_z = z * lookup_stride_z - dz  # (BLOCK_SIZE_N,)

    hashes = hash_coords_kernel(b, curr_x, curr_y, curr_z)  # (BLOCK_SIZE_N,)
    keys = flatten_coords_kernel(b, curr_x, curr_y, curr_z)  # (BLOCK_SIZE_N,)
    in_indices = query_hash_table_impl(
        hashes, keys, hash_table_keys_ptr, hash_table_vals_ptr,
        table_size, off_n, N, BLOCK_SIZE_N
    )  # (BLOCK_SIZE_N,)

    valid_mask = (in_indices >= 0) & mask_n & (curr_x >= 0) & (curr_y >= 0) & (curr_z >= 0) & (curr_x < spatial_shape_x) & (curr_y < spatial_shape_y) & (curr_z < spatial_shape_z)

    # Clamp in_indices to avoid negative indexing
    in_indices_safe = tl.where(in_indices >= 0, in_indices, 0)

    f_tile = tl.load(
        features_ptr + in_indices_safe[:, None] * C_in + off_cin[None, :],
        mask=valid_mask[:, None] & mask_cin[None, :],
        other=0.0
    )  # (BLOCK_SIZE_N, BLOCK_SIZE_C_IN)

    do_tile = tl.load(
        d_out_ptr + off_n[:, None] * C_out + off_cout[None, :],
        mask=valid_mask[:, None] & mask_cout[None, :],
        other=0.0
    )  # (BLOCK_SIZE_N, BLOCK_SIZE_C_OUT)

    acc = tl.dot(tl.trans(f_tile), do_tile, input_precision="tf32" if ALLOW_TF32 else "ieee")

    w_offset = (pid_k * C_in * C_out) + (off_cin[:, None] * C_out + off_cout[None, :])  # (BLOCK_SIZE_C_IN, BLOCK_SIZE_C_OUT)
    tl.atomic_add(d_weights_ptr + w_offset, acc.to(d_weights_ptr.dtype.element_ty), mask=mask_cin[:, None] & mask_cout[None, :])

class ConvHashOnTheFlyImplicitGEMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, weights, coords, kernel_offsets, hash_table_keys, hash_table_vals, spatial_shape, lookup_stride):
        """
        Args:
            features: (N_in, C_in) 입력 특징 텐서
            weights: (K, C_in, C_out) 가중치 텐서
            coords: (N_out, 4) 출력 좌표
            kernel_offsets: (K, 3) 커널 오프셋
            hash_table_keys: 해시 테이블 키
            hash_table_vals: 해시 테이블 값
            spatial_shape: (3,) 입력 공간 크기 (X, Y, Z)
            lookup_stride: (3,) 축별 lookup stride (sx, sy, sz)
        """
        # 입력 검증 및 차원 확인
        N_in, C_in = features.shape
        K, _, C_out = weights.shape
        N_out = coords.shape[0]

        # 커널 실행을 위한 텐서 준비 (contiguous 필수)
        features = features.contiguous()
        weights = weights.contiguous()
        coords = coords.contiguous()
        kernel_offsets = kernel_offsets.contiguous()
        # 출력 텐서 할당
        out_features = torch.zeros((N_out, C_out), device=features.device, dtype=features.dtype)


        # Grid 설정
        grid = lambda META: (
            triton.cdiv(N_out, META['BLOCK_SIZE_N']),
            triton.cdiv(C_out, META['BLOCK_SIZE_C_OUT'])
        )

        implicit_gemm_hash_on_fly_fwd_kernel[grid](
            features_ptr=features,
            weights_ptr=weights,
            out_ptr=out_features,
            coords_ptr=coords,
            k_offsets_ptr=kernel_offsets,
            hash_table_keys_ptr=hash_table_keys,
            hash_table_vals_ptr=hash_table_vals,
            table_size=len(hash_table_keys),
            N=N_out,
            C_in=C_in,
            C_out=C_out,
            lookup_stride_x=lookup_stride[0],
            lookup_stride_y=lookup_stride[1],
            lookup_stride_z=lookup_stride[2],
            spatial_shape_x=spatial_shape[0],
            spatial_shape_y=spatial_shape[1],
            spatial_shape_z=spatial_shape[2],
            K_VOL=K,
            ALLOW_TF32=allow_tf32(),
        )

        ctx.save_for_backward(features, weights, coords, kernel_offsets, hash_table_keys, hash_table_vals)
        ctx.K = K
        ctx.C_in = C_in
        ctx.C_out = C_out
        ctx.N_out = N_out
        ctx.spatial_shape = spatial_shape
        ctx.lookup_stride = lookup_stride

        return out_features

    @staticmethod
    def backward(ctx, grad_output):
        features, weights, coords, kernel_offsets, hash_table_keys, hash_table_vals = ctx.saved_tensors
        K = ctx.K
        C_in = ctx.C_in
        C_out = ctx.C_out
        N_out = ctx.N_out
        kernel_offsets = kernel_offsets.contiguous()
        weights = weights.contiguous()
        grad_output = grad_output.contiguous()
        hash_table_keys = hash_table_keys.contiguous()
        hash_table_vals = hash_table_vals.contiguous()

        # Accumulate gradients in fp32: atomic_add in fp16/bf16 across many
        # contributions loses precision badly (especially for d_weights).
        acc_dtype = torch.float32 if features.dtype in (torch.float16, torch.bfloat16) else features.dtype

        grad_input = None
        grad_weights = None

        if ctx.needs_input_grad[0]:
            grad_input = torch.zeros(features.shape, dtype=acc_dtype, device=features.device)
            grid_feat = lambda META: (
                triton.cdiv(N_out, META['BLOCK_SIZE_N']),
                triton.cdiv(C_in, META['BLOCK_SIZE_C_IN'])
            )
            implicit_gemm_bwd_feat_kernel[grid_feat](
                d_out_ptr=grad_output,
                weights_ptr=weights,
                d_features_ptr=grad_input,
                coords_ptr=coords,
                k_offsets_ptr=kernel_offsets,
                hash_table_keys_ptr=hash_table_keys,
                hash_table_vals_ptr=hash_table_vals,
                table_size=len(hash_table_keys),
                N=N_out, C_in=C_in, C_out=C_out,
                lookup_stride_x=ctx.lookup_stride[0],
                lookup_stride_y=ctx.lookup_stride[1],
                lookup_stride_z=ctx.lookup_stride[2],
                spatial_shape_x=ctx.spatial_shape[0],
                spatial_shape_y=ctx.spatial_shape[1],
                spatial_shape_z=ctx.spatial_shape[2],
                K_VOL=K,
            ALLOW_TF32=allow_tf32(),
            )
            grad_input = grad_input.to(features.dtype)

        if ctx.needs_input_grad[1]:
            grad_weights = torch.zeros(weights.shape, dtype=acc_dtype, device=weights.device)
            grid_weight = lambda META: (
                triton.cdiv(N_out, META['BLOCK_SIZE_N']),
                K,
                triton.cdiv(C_in, META['BLOCK_SIZE_C_IN']) * triton.cdiv(C_out, META['BLOCK_SIZE_C_OUT'])
            )
            implicit_gemm_bwd_weight_kernel[grid_weight](
                features_ptr=features,
                d_out_ptr=grad_output,
                d_weights_ptr=grad_weights,
                coords_ptr=coords,
                k_offsets_ptr=kernel_offsets,
                hash_table_keys_ptr=hash_table_keys,
                hash_table_vals_ptr=hash_table_vals,
                table_size=len(hash_table_keys),
                N=N_out, C_in=C_in, C_out=C_out,
                lookup_stride_x=ctx.lookup_stride[0],
                lookup_stride_y=ctx.lookup_stride[1],
                lookup_stride_z=ctx.lookup_stride[2],
                spatial_shape_x=ctx.spatial_shape[0],
                spatial_shape_y=ctx.spatial_shape[1],
                spatial_shape_z=ctx.spatial_shape[2],
                K_VOL=K,
            ALLOW_TF32=allow_tf32(),
            )
            grad_weights = grad_weights.to(weights.dtype)

        return (
            grad_input,
            grad_weights,
            None, None, None, None, None, None,
        )
