from typing import Optional, Tuple, Union

import torch

from sparsetriton import SparseTensor
from sparsetriton.config import ConvAlgo, get_conv_algo, get_h_table_f
from sparsetriton.utils import make_ntuple
from sparsetriton.utils.hash import HashTable
from sparsetriton.utils.utils import require_gpu

from .funcs import ConvHashOnTheFlyImplicitGEMM
from .funcs.implicit_precomputed_gemm import ConvPrecomputedNeighborGEMM
from .kmap import (
    build_out_coords,
    compute_target_offsets_transposed,
    generate_base_offsets,
)


def compute_neighbor_indices(
    in_hash_table: HashTable,
    out_coords: torch.Tensor,
    kernel_offsets: torch.Tensor,
    spatial_shape: Tuple[int, int, int],
    stride: Tuple[int, int, int],
) -> torch.Tensor:
    """Compute neighbor indices for each output coordinate.

    Vectorized PyTorch implementation for speed.

    Args:
        in_hash_table: Hash table mapping input coordinates to indices
        out_coords: (N_out, 4) output coordinates [batch, x, y, z]
        kernel_offsets: (K, 3) kernel offsets (already includes padding/dilation transform)
        spatial_shape: (X, Y, Z) spatial dimensions
        stride: Per-axis convolution stride

    Returns:
        neighbor_indices: (N_out, K) tensor of input indices (-1 if not found)
    """
    N_out = out_coords.shape[0]
    K = kernel_offsets.shape[0]
    device = out_coords.device

    # Expand out_coords: (N_out, 1, 4) -> (N_out, K, 4)
    out_coords_expanded = out_coords.unsqueeze(1).expand(-1, K, -1)  # (N_out, K, 4)

    # Expand kernel_offsets: (1, K, 3) -> (N_out, K, 3)
    kernel_offsets_expanded = kernel_offsets.unsqueeze(0).expand(N_out, -1, -1)  # (N_out, K, 3)

    # Compute neighbor coords: input_coord = output_coord * stride - kernel_offset
    # (matches ImplicitHashFlyGEMM: curr_x = x * lookup_stride - dx)
    neighbor_coords = out_coords_expanded.clone()
    neighbor_coords[:, :, 1] = out_coords_expanded[:, :, 1] * stride[0] - kernel_offsets_expanded[:, :, 0]
    neighbor_coords[:, :, 2] = out_coords_expanded[:, :, 2] * stride[1] - kernel_offsets_expanded[:, :, 1]
    neighbor_coords[:, :, 3] = out_coords_expanded[:, :, 3] * stride[2] - kernel_offsets_expanded[:, :, 2]

    # Check bounds
    valid = (
        (neighbor_coords[:, :, 1] >= 0) & (neighbor_coords[:, :, 1] < spatial_shape[0]) &
        (neighbor_coords[:, :, 2] >= 0) & (neighbor_coords[:, :, 2] < spatial_shape[1]) &
        (neighbor_coords[:, :, 3] >= 0) & (neighbor_coords[:, :, 3] < spatial_shape[2])
    )

    # Flatten for batch query
    neighbor_coords_flat = neighbor_coords.reshape(-1, 4)  # (N_out * K, 4)
    valid_flat = valid.reshape(-1)  # (N_out * K,)

    # Query hash table
    indices_flat = torch.full((N_out * K,), -1, dtype=torch.int32, device=device)
    if valid_flat.any():
        valid_coords = neighbor_coords_flat[valid_flat]
        queried_indices = in_hash_table.query(valid_coords)
        indices_flat[valid_flat] = queried_indices

    # Reshape back
    neighbor_indices = indices_flat.reshape(N_out, K)

    return neighbor_indices

def sparse_conv3d(
    tensor: SparseTensor,
    weight: torch.Tensor,
    kernel_size: Union[int, Tuple[int, int, int]],
    bias: torch.Tensor = None,
    stride: Union[int, Tuple[int, int, int]] = 1,
    dilation: Union[int, Tuple[int, int, int]] = 1,
    padding: Union[int, Tuple[int, int, int]] = 0,
    transposed: bool = False,
    submanifold: bool = True,
) -> SparseTensor:
    """
    3D sparse convolution function.

    Args:
        tensor (SparseTensor): Input sparse tensor.
        weight (torch.Tensor): Convolution weights. Shape should be (kx * ky * kz, C_in, C_out).
        kernel_size (int or tuple): Size of the convolution kernel.
        bias (torch.Tensor, optional): Bias tensor. Defaults to None.
        stride (int or tuple, optional): Stride of the convolution. Defaults to 1.
        dilation (int or tuple, optional): Dilation of the convolution. Defaults to 1.
        padding (int or tuple, optional): Padding of the convolution. Defaults to 0.
        transposed (bool, optional): If True, performs a transposed sparse convolution. Defaults to False.
        submanifold (bool, optional): If True, performs a submanifold sparse convolution. Defaults to True.
    """
    require_gpu(tensor.F, "sparse_conv3d")
    k_size = make_ntuple(kernel_size, 3)
    s = make_ntuple(stride, 3)
    d = make_ntuple(dilation, 3)

    if submanifold:
        p = tuple(((k - 1) * di) // 2 for k, di in zip(k_size, d))
    else:
        p = make_ntuple(padding, 3)

    if submanifold:
        assert not transposed, "Submanifold convolution does not support transposed=True"

    device = tensor.F.device
    K, C_in, C_out = weight.shape
    k_vol = k_size[0] * k_size[1] * k_size[2]

    assert C_in == tensor.F.shape[1], f"Input channels in weight({C_in}) and tensor({tensor.F.shape[1]}) must match"
    assert K == k_vol, f"Kernel size in weight({K}) and argument({k_vol}) must match"

    algo = get_conv_algo()
    cache_key = (k_size, s, p, d, submanifold, transposed)

    cached = (
        tensor._cache.neighbor_indices.get(cache_key)
        if algo == ConvAlgo.PrecomputedNeighborGEMM
        else None
    )
    if cached is not None:
        # Cache hit: skip hash table construction and build_out_coords entirely.
        out_coords, neighbor_indices, new_spatial_shape = cached
        out_feats = ConvPrecomputedNeighborGEMM.apply(
            tensor.F,
            weight,
            neighbor_indices,
        )
        return _finalize_conv_output(tensor, out_feats, out_coords, new_spatial_shape, bias, submanifold)

    upsampled = transposed and any(st > 1 for st in s)
    in_hash_table = _get_in_hash_table(tensor, s if upsampled else None)

    out_coords, new_spatial_shape, kernel_offsets = build_out_coords(
        tensor.C,
        tensor.spatial_shape,
        k_size,
        s,
        d,
        p,
        transposed=transposed,
        submanifold=submanifold
    )
    if out_coords.shape[0] == 0:
        return SparseTensor(
            feats=torch.empty((0, C_out), device=device, dtype=tensor.F.dtype),
            coords=torch.empty((0, 4), device=device, dtype=tensor.C.dtype),
            spatial_shape=new_spatial_shape,
            batch_size=tensor.batch_size,
        )

    if algo == ConvAlgo.PrecomputedNeighborGEMM:
        if upsampled:
            spatial_shape_for_lookup = tuple(x * st for x, st in zip(tensor.spatial_shape, s))
        else:
            spatial_shape_for_lookup = tensor.spatial_shape

        neighbor_indices = compute_neighbor_indices(
            in_hash_table, out_coords, kernel_offsets, spatial_shape_for_lookup,
            s if not transposed else (1, 1, 1),
        )

        # Cache for future use
        tensor._cache.neighbor_indices[cache_key] = (out_coords, neighbor_indices, new_spatial_shape)

        out_feats = ConvPrecomputedNeighborGEMM.apply(
            tensor.F,
            weight,
            neighbor_indices,
        )
    elif algo == ConvAlgo.ImplicitHashFlyGEMM:
        if transposed:
            if upsampled:
                spatial_shape = tuple(x * st for x, st in zip(tensor.spatial_shape, s))
            else:
                spatial_shape = tensor.spatial_shape

            out_feats = ConvHashOnTheFlyImplicitGEMM.apply(
                tensor.F,
                weight,
                out_coords,
                kernel_offsets,
                in_hash_table.table_keys,
                in_hash_table.table_values,
                spatial_shape,
                (1, 1, 1),
            )
        else:
            out_feats = ConvHashOnTheFlyImplicitGEMM.apply(
                tensor.F,
                weight,
                out_coords,
                kernel_offsets,
                in_hash_table.table_keys,
                in_hash_table.table_values,
                tensor.spatial_shape,
                s,
            )
    else:
        raise ValueError(f"Unsupported convolution algorithm: {algo!r}")

    return _finalize_conv_output(tensor, out_feats, out_coords, new_spatial_shape, bias, submanifold)


def _get_in_hash_table(tensor: SparseTensor, scale: Optional[Tuple[int, int, int]]) -> HashTable:
    """Return (and cache) a hash table over the input coordinates.

    With ``scale`` set, spatial coordinates are pre-multiplied per axis before
    insertion (the lookup grid of an upsampling transposed/inverse conv).
    """
    device = tensor.F.device
    if scale is not None:
        in_hash_table = tensor._cache.scaled_hashtables.get(scale)
        if in_hash_table is None:
            in_hash_table = HashTable(int(tensor.C.shape[0] * get_h_table_f()), device=device)
            key_coords = tensor.C.clone()
            key_coords[:, 1:] *= torch.tensor(scale, device=device, dtype=key_coords.dtype)
            in_hash_table.insert(key_coords)
            tensor._cache.scaled_hashtables[scale] = in_hash_table
        return in_hash_table

    if tensor._cache.hashtable is None:
        in_hash_table = HashTable(int(tensor.C.shape[0] * get_h_table_f()), device=device)
        in_hash_table.insert(tensor.C)
        tensor._cache.hashtable = in_hash_table
    return tensor._cache.hashtable


def sparse_inverse_conv3d(
    tensor: SparseTensor,
    weight: torch.Tensor,
    kernel_size: Union[int, Tuple[int, int, int]],
    ref: SparseTensor,
    bias: torch.Tensor = None,
    stride: Union[int, Tuple[int, int, int]] = 1,
    dilation: Union[int, Tuple[int, int, int]] = 1,
    padding: Union[int, Tuple[int, int, int]] = 0,
) -> SparseTensor:
    """3D inverse sparse convolution (spconv's ``SparseInverseConv3d``).

    Inverts a previous downsampling ``sparse_conv3d`` with the same geometry:
    the output coordinates are exactly ``ref.coords`` (the tensor that went
    *into* the downsampling conv), so U-Net decoders restore the encoder's
    sparsity pattern instead of generating a dilated one. Numerically this is
    a transposed convolution evaluated only at the reference coordinates:
    ``out[x] += in[i] @ W[j]`` for every ``(i, j)`` with
    ``x = i * stride - padding + j * dilation`` (per axis).

    Args:
        tensor (SparseTensor): Input sparse tensor (encoder output / decoder feature).
        weight (torch.Tensor): Convolution weights of shape (kx * ky * kz, C_in, C_out).
        kernel_size (int or tuple): Kernel size of the conv being inverted.
        ref (SparseTensor): Tensor whose coordinates and spatial shape the
            output restores (the input of the conv being inverted).
        bias (torch.Tensor, optional): Bias tensor. Defaults to None.
        stride (int or tuple, optional): Stride of the conv being inverted. Defaults to 1.
        dilation (int or tuple, optional): Dilation of the conv being inverted. Defaults to 1.
        padding (int or tuple, optional): Padding of the conv being inverted. Defaults to 0.

    Returns:
        SparseTensor: Output with ``ref``'s coordinates, spatial shape, and cache.
    """
    require_gpu(tensor.F, "sparse_inverse_conv3d")
    k_size = make_ntuple(kernel_size, 3)
    s = make_ntuple(stride, 3)
    d = make_ntuple(dilation, 3)
    p = make_ntuple(padding, 3)

    device = tensor.F.device
    K, C_in, C_out = weight.shape
    k_vol = k_size[0] * k_size[1] * k_size[2]
    assert C_in == tensor.F.shape[1], f"Input channels in weight({C_in}) and tensor({tensor.F.shape[1]}) must match"
    assert K == k_vol, f"Kernel size in weight({K}) and argument({k_vol}) must match"
    assert tensor.batch_size == ref.batch_size, "tensor and ref must have the same batch_size"

    expected_in_shape = tuple(
        (r - (k - 1) * di + 2 * pi - 1) // st + 1
        for r, k, st, di, pi in zip(ref.spatial_shape, k_size, s, d, p)
    )
    if tuple(tensor.spatial_shape) != expected_in_shape:
        raise ValueError(
            f"sparse_inverse_conv3d geometry mismatch: a conv with kernel_size={k_size}, "
            f"stride={s}, padding={p}, dilation={d} maps ref spatial shape "
            f"{tuple(ref.spatial_shape)} to {expected_in_shape}, but the input tensor has "
            f"spatial shape {tuple(tensor.spatial_shape)}."
        )

    upsampled = any(st > 1 for st in s)
    in_hash_table = _get_in_hash_table(tensor, s if upsampled else None)

    ks_t = torch.tensor(k_size, device=device)
    dil_t = torch.tensor(d, device=device)
    pad_t = torch.tensor(p, device=device)
    base_offsets = generate_base_offsets(ks_t, dil_t, device)
    kernel_offsets = compute_target_offsets_transposed(base_offsets, pad_t, dil_t, ks_t).to(tensor.C.dtype)

    out_coords = ref.C
    if upsampled:
        spatial_shape_for_lookup = tuple(x * st for x, st in zip(tensor.spatial_shape, s))
    else:
        spatial_shape_for_lookup = tensor.spatial_shape

    algo = get_conv_algo()
    if algo == ConvAlgo.PrecomputedNeighborGEMM:
        neighbor_indices = compute_neighbor_indices(
            in_hash_table, out_coords, kernel_offsets, spatial_shape_for_lookup, (1, 1, 1),
        )
        out_feats = ConvPrecomputedNeighborGEMM.apply(tensor.F, weight, neighbor_indices)
    elif algo == ConvAlgo.ImplicitHashFlyGEMM:
        out_feats = ConvHashOnTheFlyImplicitGEMM.apply(
            tensor.F,
            weight,
            out_coords,
            kernel_offsets,
            in_hash_table.table_keys,
            in_hash_table.table_values,
            spatial_shape_for_lookup,
            (1, 1, 1),
        )
    else:
        raise ValueError(f"Unsupported convolution algorithm: {algo!r}")

    if bias is not None:
        out_feats = out_feats + bias

    # Reuse the reference tensor's cache: the output shares its coordinates,
    # so hash tables and neighbor maps built at the encoder level apply.
    return SparseTensor(
        feats=out_feats,
        coords=out_coords,
        spatial_shape=ref.spatial_shape,
        batch_size=ref.batch_size,
        cache=ref._cache,
    )


def _finalize_conv_output(
    tensor: SparseTensor,
    out_feats: torch.Tensor,
    out_coords: torch.Tensor,
    new_spatial_shape,
    bias: torch.Tensor,
    submanifold: bool,
) -> SparseTensor:
    """Apply bias and wrap convolution results into a SparseTensor."""
    if bias is not None:
        out_feats = out_feats + bias

    if submanifold:
        if out_coords.shape == tensor.C.shape and torch.equal(out_coords, tensor.C):
            return tensor.replace(out_feats)

    return SparseTensor(
        feats=out_feats,
        coords=out_coords,
        spatial_shape=new_spatial_shape,
        batch_size=tensor.batch_size,
    )
