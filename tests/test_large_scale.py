"""Large-scale regression tests (GPU, marked slow).

Hash collisions, probe exhaustion, and coordinate dedup bugs only show
up at point-cloud scale (nnz >= 1e5). Run with: pytest -m slow
"""
import pytest
import torch
import torch.nn.functional as F

from sparsetriton import SparseTensor
from sparsetriton.nn.functional import sparse_conv3d
from sparsetriton.utils.hash import HashTable, flatten_coord

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

DEVICE = "cuda"


def _random_sparse(spatial, batch_size, nnz, channels, seed=0):
    """Unique random coordinates over a large grid (int32 to allow big shapes)."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    sx, sy, sz = spatial
    total = batch_size * sx * sy * sz
    flat = torch.randperm(total, generator=g, device=DEVICE)[:nnz]
    b = flat // (sx * sy * sz)
    rest = flat % (sx * sy * sz)
    coords = torch.stack([b, rest // (sy * sz), (rest // sz) % sy, rest % sz], dim=1).to(torch.int32)
    feats = torch.randn(nnz, channels, generator=g, device=DEVICE)
    return SparseTensor(feats, coords, spatial_shape=spatial, batch_size=batch_size)


class TestLargeScaleHashTable:
    def test_million_coords_exact_roundtrip(self):
        sp = _random_sparse((256, 256, 256), batch_size=4, nnz=1_000_000, channels=1)
        table = HashTable(int(sp.C.shape[0] * 1.5), device=DEVICE)
        table.insert(sp.C)
        idx = table.query(sp.C)
        assert torch.equal(idx.long(), torch.arange(sp.C.shape[0], device=DEVICE))

    def test_million_coords_absent_not_found(self):
        sp = _random_sparse((256, 256, 256), batch_size=2, nnz=500_000, channels=1)
        table = HashTable(int(sp.C.shape[0] * 1.5), device=DEVICE)
        table.insert(sp.C)
        absent = sp.C.clone()
        absent[:, 1] += 256  # outside the occupied x-range
        assert torch.all(table.query(absent) == -1)


class TestLargeScaleOutCoords:
    @pytest.mark.parametrize("stride, padding", [(1, 0), (2, 1)])
    def test_matches_dense_occupancy(self, stride, padding):
        """Output coordinate set must equal the active set of a dense conv."""
        from sparsetriton.nn.functional.conv.kmap import build_out_coords

        sp = _random_sparse((128, 128, 128), batch_size=2, nnz=100_000, channels=1, seed=1)
        out_coords, new_shape, _ = build_out_coords(
            sp.C, sp.spatial_shape, kernel_size=3, stride=stride,
            dilation=1, padding=padding, submanifold=False,
        )

        occ = torch.zeros((2, 1, 128, 128, 128), device=DEVICE)
        c = sp.C.long()
        occ[c[:, 0], 0, c[:, 1], c[:, 2], c[:, 3]] = 1.0
        ref = F.conv3d(occ, torch.ones(1, 1, 3, 3, 3, device=DEVICE), stride=stride, padding=padding)
        rb, _, rx, ry, rz = (ref > 0).nonzero(as_tuple=True)
        ref_coords = torch.stack([rb, rx, ry, rz], dim=1)

        ref_keys, _ = torch.sort(flatten_coord(ref_coords))
        out_keys = flatten_coord(out_coords)
        assert tuple(new_shape) == tuple(ref.shape[-3:])
        assert torch.equal(out_keys, ref_keys)


class TestLargeScaleConv:
    def test_algorithms_agree(self):
        """Both conv algorithms must produce identical results at scale."""
        from sparsetriton.config import ConvAlgo, get_conv_algo, set_conv_algo

        sp = _random_sparse((192, 192, 192), batch_size=2, nnz=200_000, channels=16, seed=2)
        weight = torch.randn(27, 16, 16, device=DEVICE) / 27

        old = get_conv_algo()
        results = {}
        try:
            for algo in (ConvAlgo.PrecomputedNeighborGEMM, ConvAlgo.ImplicitHashFlyGEMM):
                set_conv_algo(algo)
                fresh = SparseTensor(sp.F.clone(), sp.C.clone(),
                                     spatial_shape=sp.spatial_shape, batch_size=sp.batch_size)
                out = sparse_conv3d(fresh, weight, kernel_size=3, stride=2, padding=1, submanifold=False)
                results[algo] = out
        finally:
            set_conv_algo(old)

        a, b = results.values()
        assert torch.equal(a.coords, b.coords)
        torch.testing.assert_close(a.feats, b.feats, atol=1e-3, rtol=1e-3)
