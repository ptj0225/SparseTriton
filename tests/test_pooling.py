import pytest
import torch

from sparsetriton import SparseTensor, randn
from sparsetriton.nn.functional import sparse_pooling, sparse_upsample
from sparsetriton.nn.modules import SparseDownsample, SparsePooling, SparseUpsample


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda")


def _ref_pool(coords, feats, spatial_shape, kernel_size, stride, padding, mode):
    """Brute-force sparse pooling reference (pure Python)."""
    out_sizes = [(s + 2 * padding - kernel_size) // stride + 1 for s in spatial_shape]
    windows = {}
    for i in range(coords.shape[0]):
        b, x, y, z = (int(v) for v in coords[i])
        axes = []
        for c in (x, y, z):
            p = c + padding
            o_max = p // stride
            o_min = -((-(p - kernel_size + 1)) // stride)  # ceil division
            axes.append(range(max(o_min, 0), o_max + 1))
        for ox in axes[0]:
            for oy in axes[1]:
                for oz in axes[2]:
                    if ox < out_sizes[0] and oy < out_sizes[1] and oz < out_sizes[2]:
                        windows.setdefault((b, ox, oy, oz), []).append(i)
    out = {}
    for key, members in windows.items():
        vals = feats[members]
        out[key] = vals.max(dim=0).values if mode == "max" else vals.mean(dim=0)
    return out


def _assert_matches_ref(out_coords, out_feats, ref, atol=1e-5):
    got = {tuple(int(v) for v in out_coords[i]): out_feats[i] for i in range(out_coords.shape[0])}
    assert set(got.keys()) == set(ref.keys()), (
        f"coordinate sets differ: extra={set(got) - set(ref)}, missing={set(ref) - set(got)}"
    )
    for key, val in ref.items():
        torch.testing.assert_close(got[key], val, atol=atol, rtol=1e-4)


class TestSparsePoolingCorrectness:
    """Value-level checks against a brute-force reference and dense pooling."""

    @pytest.mark.parametrize("mode", ["max", "avg"])
    @pytest.mark.parametrize(
        "kernel_size, stride, padding",
        [(2, 2, 0), (3, 2, 1), (2, 1, 0), (3, 1, 1), (3, 3, 0)],
    )
    def test_matches_bruteforce_reference(self, mode, kernel_size, stride, padding):
        device = _cuda()
        torch.manual_seed(0)
        spatial_shape = (8, 8, 8)

        sp = randn(spatial_shape, batch_size=2, nnz=200, channels=4, device=device)
        sp.F = sp.F.detach()

        out = sparse_pooling(sp, kernel_size=kernel_size, padding=padding, stride=stride, mode=mode)

        assert (out.C >= 0).all(), "pooling produced negative output coordinates"
        ref = _ref_pool(sp.C.cpu(), sp.F.cpu(), spatial_shape, kernel_size, stride, padding, mode)
        _assert_matches_ref(out.C.cpu(), out.F.cpu(), ref)

    def test_max_matches_dense_full_cube(self):
        """A fully dense 4^3 cube max-pooled k=2/s=2 must equal dense max_pool3d."""
        device = _cuda()
        coords = torch.tensor(
            [[0, x, y, z] for x in range(4) for y in range(4) for z in range(4)],
            dtype=torch.int16, device=device,
        )
        feats = torch.randperm(64, device=device).float().reshape(64, 1) + 1
        sp = SparseTensor(feats, coords, spatial_shape=(4, 4, 4), batch_size=1)

        out = sparse_pooling(sp, kernel_size=2, padding=0, stride=2, mode="max")
        dense_ref = torch.nn.functional.max_pool3d(
            sp.dense().permute(0, 4, 1, 2, 3), kernel_size=2, stride=2
        ).permute(0, 2, 3, 4, 1)

        assert out.C.shape[0] == 8
        torch.testing.assert_close(out.dense(), dense_ref)

    def test_stride_none_defaults_to_kernel_size(self):
        device = _cuda()
        coords = torch.tensor(
            [[0, x, y, z] for x in range(2) for y in range(2) for z in range(2)],
            dtype=torch.int16, device=device,
        )
        feats = torch.arange(8, device=device).float().reshape(8, 1) + 1
        sp = SparseTensor(feats, coords, spatial_shape=(4, 4, 4), batch_size=1)
        out = sparse_pooling(sp, kernel_size=2, padding=0, stride=None, mode="max")
        assert out.C.shape[0] == 1
        assert out.F.item() == 8.0

    @pytest.mark.parametrize("mode", ["max", "avg"])
    def test_backward_matches_reference(self, mode):
        device = _cuda()
        torch.manual_seed(1)
        spatial_shape = (6, 6, 6)
        nnz, C = 50, 3

        sp = randn(spatial_shape, batch_size=1, nnz=nnz, channels=C, device=device)
        # Distinct values avoid max-pooling gradient ties.
        feats = (torch.randperm(nnz * C, device=device).float().reshape(nnz, C) / 7.0).requires_grad_(True)
        sp.F = feats

        out = sparse_pooling(sp, kernel_size=2, padding=0, stride=2, mode=mode)
        upstream = torch.randn_like(out.F)
        out.F.backward(upstream)

        ref = _ref_pool(sp.C.cpu(), feats.detach().cpu(), spatial_shape, 2, 2, 0, mode)
        up = {tuple(int(v) for v in out.C[i]): upstream[i].cpu() for i in range(out.C.shape[0])}
        windows = {}
        for i in range(nnz):
            b, x, y, z = (int(v) for v in sp.C[i])
            windows.setdefault((b, x // 2, y // 2, z // 2), []).append(i)

        expected = torch.zeros(nnz, C)
        f_cpu = feats.detach().cpu()
        for key, members in windows.items():
            if key not in ref:
                continue
            g = up[key]
            if mode == "avg":
                for i in members:
                    expected[i] += g / len(members)
            else:
                maxv = ref[key]
                for c in range(C):
                    for i in members:
                        if f_cpu[i, c] == maxv[c]:
                            expected[i, c] += g[c]

        torch.testing.assert_close(feats.grad.cpu(), expected, atol=1e-4, rtol=1e-4)


class TestSparseUpsampleFunctional:
    @pytest.mark.parametrize("scale_factor", [1, 2, 3])
    def test_forward(self, scale_factor):
        device = _cuda()
        coords = torch.tensor([[0, 0, 0, 0]], dtype=torch.int16, device=device)
        feats = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32, device=device)
        sp = SparseTensor(feats, coords, spatial_shape=(10, 10, 10), batch_size=1)

        out = sparse_upsample(sp, scale_factor=scale_factor)

        expected_count = scale_factor**3
        assert out.F.shape[0] == expected_count
        assert torch.allclose(out.F, feats.repeat(expected_count, 1))

        expected_coords = []
        for x in range(scale_factor):
            for y in range(scale_factor):
                for z in range(scale_factor):
                    expected_coords.append([0, x, y, z])
        expected_coords = torch.tensor(expected_coords, dtype=torch.int16, device=device)

        out_sorted = out.C[out.C[:, 0].argsort()]
        exp_sorted = expected_coords[expected_coords[:, 0].argsort()]
        assert torch.equal(out_sorted, exp_sorted)

        expected_shape = tuple(s * scale_factor for s in (10, 10, 10))
        assert tuple(out.spatial_shape) == expected_shape


class TestSparsePoolingModule:
    def test_init_max(self):
        pool = SparsePooling(kernel_size=2, mode="max", stride=2, padding=0)
        assert pool.kernel_size == 2
        assert pool.stride == 2

    def test_init_avg(self):
        pool = SparsePooling(kernel_size=2, mode="avg", stride=2)
        assert pool.mode == "avg"

    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="mode must be"):
            SparsePooling(kernel_size=2, mode="invalid")

    def test_forward_cuda(self):
        device = _cuda()
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
                              dtype=torch.int16, device=device)
        feats = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32, device=device)
        sp = SparseTensor(feats, coords, spatial_shape=(2, 2, 2), batch_size=1)

        pool = SparsePooling(kernel_size=2, mode="avg", stride=2, padding=0)
        out = pool(sp)
        assert isinstance(out, SparseTensor)


class TestSparseUpsampleModule:
    def test_init(self):
        up = SparseUpsample(scale_factor=2)
        assert up.scale_factor == 2

    def test_forward_cuda(self):
        device = _cuda()
        coords = torch.tensor([[0, 0, 0, 0]], dtype=torch.int16, device=device)
        feats = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32, device=device)
        sp = SparseTensor(feats, coords, spatial_shape=(10, 10, 10), batch_size=1)

        up = SparseUpsample(scale_factor=2)
        out = up(sp)
        assert isinstance(out, SparseTensor)


class TestSparseDownsampleModule:
    def test_init_max(self):
        ds = SparseDownsample(scale_factor=2, mode="max")
        assert ds.kernel_size == 2
        assert ds.stride == 2

    def test_init_avg(self):
        ds = SparseDownsample(scale_factor=2, mode="avg")
        assert ds.mode == "avg"

    def test_forward_cuda(self):
        device = _cuda()
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1]],
                              dtype=torch.int16, device=device)
        feats = torch.tensor([[1.0], [2.0]], dtype=torch.float32, device=device)
        sp = SparseTensor(feats, coords, spatial_shape=(4, 4, 4), batch_size=1)

        ds = SparseDownsample(scale_factor=2, mode="avg")
        out = ds(sp)
        assert isinstance(out, SparseTensor)
