import pytest
import torch
import torch.nn.functional as F

from sparsetriton import SparseTensor, randn
from sparsetriton.nn.functional import sparse_conv3d, sparse_inverse_conv3d

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda")


class TestSparseConv3DForward:
    @pytest.mark.parametrize(
        "C_in, C_out, kernel_size, stride, padding, dilation",
        [
            (8, 16, 3, 1, 1, 1),
            (4, 8, 3, 2, 1, 1),
            (16, 16, 5, 2, 2, 1),
            (16, 16, 5, 1, 2, 1),
        ],
    )
    def test_matches_dense(self, C_in, C_out, kernel_size, stride, padding, dilation):
        device = _cuda()
        sp = randn((10, 10, 10), batch_size=1, channels=C_in, nnz=27, device=device).half()
        weight = torch.rand(kernel_size**3, C_in, C_out, device=device, dtype=torch.float16)

        st_out = sparse_conv3d(
            sp, weight, kernel_size=kernel_size, stride=stride,
            padding=padding, dilation=dilation, submanifold=False,
        ).float()

        k = kernel_size
        w_torch = weight.view(k, k, k, C_in, C_out).permute(4, 3, 0, 1, 2).contiguous().float()
        dense_in = sp.dense().permute(0, 4, 1, 2, 3).contiguous().float()
        dense_out = F.conv3d(dense_in, w_torch, stride=stride, padding=padding, dilation=dilation)

        st_dense = st_out.dense()
        torch_dense = dense_out.permute(0, 2, 3, 4, 1).contiguous()
        torch.testing.assert_close(st_dense, torch_dense, atol=1e-3, rtol=1e-3)


class TestSparseConvTranspose3DForward:
    @pytest.mark.parametrize(
        "C_in, C_out, kernel_size, stride, padding, dilation",
        [
            (16, 16, 3, 1, 1, 1),
            (32, 32, 3, 1, 1, 1),
            (32, 32, 5, 1, 2, 1),
            (4, 8, 3, 2, 1, 1),
            (8, 16, 3, 2, 1, 1),
            (8, 16, 3, 4, 1, 1),
        ],
    )
    def test_matches_dense(self, C_in, C_out, kernel_size, stride, padding, dilation):
        device = _cuda()
        sp = randn((10, 10, 10), batch_size=1, channels=C_in, nnz=27, device=device).half()
        weight = torch.rand(kernel_size**3, C_in, C_out, device=device, dtype=torch.float16) / kernel_size**3

        st_out = sparse_conv3d(
            sp, weight, kernel_size=kernel_size, stride=stride,
            padding=padding, dilation=dilation, submanifold=False, transposed=True,
        ).float()

        k = kernel_size
        w_torch = weight.view(k, k, k, C_in, C_out).permute(3, 4, 0, 1, 2).contiguous().float()
        dense_in = sp.dense().permute(0, 4, 1, 2, 3).contiguous().float()
        dense_out = F.conv_transpose3d(dense_in, w_torch, stride=stride, padding=padding, dilation=dilation)

        st_dense = st_out.dense()
        torch_dense = dense_out.permute(0, 2, 3, 4, 1).contiguous()
        torch.testing.assert_close(st_dense, torch_dense, atol=1e-3, rtol=1e-3)


class TestSparseConv3DBackward:
    @pytest.mark.parametrize(
        "C_in, C_out, kernel_size, stride, padding, dilation",
        [
            (16, 16, 3, 1, 2, 1),
            (32, 32, 3, 1, 0, 1),
            (32, 32, 5, 1, 2, 1),
            (16, 16, 3, 2, 1, 1),
            (16, 16, 3, 2, 1, 2),
        ],
    )
    def test_gradients_vs_dense(self, C_in, C_out, kernel_size, stride, padding, dilation):
        device = _cuda()

        sp_in = randn((64, 64, 64), batch_size=1, channels=C_in, nnz=32**3, device=device)
        feats = sp_in.F.half().requires_grad_(True)
        feats.retain_grad()
        sp_in.F = feats

        weight = torch.randn(kernel_size**3, C_in, C_out, device=device, dtype=torch.float16) / kernel_size**3
        weight.requires_grad_(True)

        st_out = sparse_conv3d(
            sp_in, weight, kernel_size=kernel_size, stride=stride,
            padding=padding, dilation=dilation, submanifold=False,
        )
        st_out.dense().float().abs().mean().backward()
        sp_w_grad = weight.grad.clone()
        sp_f_grad = feats.grad.clone()

        k = kernel_size
        w_torch = weight.view(k, k, k, C_in, C_out).permute(4, 3, 0, 1, 2).contiguous()
        dense_in = sp_in.dense().permute(0, 4, 1, 2, 3).contiguous().detach().requires_grad_(True)

        dense_out = F.conv3d(dense_in, w_torch, stride=stride, padding=padding, dilation=dilation)
        dense_out = dense_out.permute(0, 2, 3, 4, 1).contiguous()
        dense_out.float().abs().mean().backward()

        coords = sp_in.coords.long()
        dense_f_grad = dense_in.grad.permute(0, 2, 3, 4, 1).contiguous()
        dense_f_grad_sparse = dense_f_grad[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]]

        torch.testing.assert_close(weight.grad, sp_w_grad, atol=5e-2, rtol=5e-2)
        torch.testing.assert_close(dense_f_grad_sparse, sp_f_grad, atol=5e-2, rtol=5e-2)

    @pytest.mark.parametrize(
        "spatial_shape, nnz",
        [((32, 32, 32), 4096), ((48, 48, 48), 8192)],
    )
    def test_gradients_finite(self, spatial_shape, nnz):
        device = _cuda()
        C_in, C_out, ks = 16, 16, 3

        sp_in = randn(spatial_shape, batch_size=1, channels=C_in, nnz=nnz, device=device)
        feats = sp_in.F.half().requires_grad_(True)
        feats.retain_grad()
        sp_in.F = feats
        weight = torch.randn(ks**3, C_in, C_out, device=device, dtype=torch.float16) / ks**3
        weight.requires_grad_(True)

        st_out = sparse_conv3d(
            sp_in, weight, kernel_size=ks, stride=1, padding=1, dilation=1, submanifold=False,
        )
        st_out.dense().float().abs().mean().backward()

        assert torch.isfinite(weight.grad).all()
        assert torch.isfinite(sp_in.F.grad).all()


class TestSubmanifoldConv3D:
    @staticmethod
    def _dense_ref(st_in, st_out, weight, ks, padding, dilation, C_in, C_out):
        w_torch = weight.view(ks, ks, ks, C_in, C_out).permute(4, 3, 0, 1, 2).contiguous().float()
        dense_in = st_in.dense().permute(0, 4, 1, 2, 3).contiguous().float()
        dense_out = F.conv3d(dense_in, w_torch, stride=1, padding=padding, dilation=dilation)
        dense_out = dense_out.permute(0, 2, 3, 4, 1).contiguous()
        c = st_out.coords.long()
        return dense_out[c[:, 0], c[:, 1], c[:, 2], c[:, 3]]

    @pytest.mark.parametrize(
        "C_in, C_out, ks, padding, dilation, nnz",
        [(8, 16, 3, 1, 1, 100), (8, 16, 5, 2, 1, 120)],
    )
    def test_center_padding_matches_dense(self, C_in, C_out, ks, padding, dilation, nnz):
        device = _cuda()
        sp_in = randn((10, 10, 10), batch_size=1, channels=C_in, nnz=nnz, device=device).half()
        weight = torch.rand(ks**3, C_in, C_out, device=device, dtype=torch.float16)

        st_out = sparse_conv3d(
            sp_in, weight, kernel_size=ks, stride=1, padding=padding,
            dilation=dilation, submanifold=True,
        )

        assert torch.equal(st_out.coords, sp_in.coords)
        assert st_out.F.shape == (sp_in.F.shape[0], C_out)

        ref = self._dense_ref(sp_in, st_out, weight, ks, padding, dilation, C_in, C_out)
        torch.testing.assert_close(st_out.F.float(), ref, atol=1e-3, rtol=1e-3)

    @pytest.mark.parametrize(
        "C_in, C_out, ks, padding, dilation, nnz",
        [(8, 16, 3, 0, 1, 120)],
    )
    def test_non_center_padding_finite(self, C_in, C_out, ks, padding, dilation, nnz):
        device = _cuda()
        sp_in = randn((10, 10, 10), batch_size=1, channels=C_in, nnz=nnz, device=device).half()
        weight = torch.rand(ks**3, C_in, C_out, device=device, dtype=torch.float16)

        st_out = sparse_conv3d(
            sp_in, weight, kernel_size=ks, stride=1, padding=padding,
            dilation=dilation, submanifold=True,
        )

        assert isinstance(st_out, SparseTensor)
        assert st_out.F.shape[1] == C_out
        assert torch.isfinite(st_out.F).all()


class TestOutputCoordDeterminism:
    """Non-submanifold output coordinates must be sorted and identical across runs."""

    @pytest.mark.parametrize("transposed, stride", [(False, 1), (False, 2), (True, 2)])
    def test_sorted_and_deterministic(self, transposed, stride):
        device = _cuda()
        from sparsetriton.nn.functional.conv.kmap import build_out_coords
        from sparsetriton.utils.hash import flatten_coord

        torch.manual_seed(0)
        sp = randn((16, 16, 16), batch_size=2, channels=4, nnz=300, device=device)

        results = [
            build_out_coords(
                sp.C, sp.spatial_shape, kernel_size=3, stride=stride,
                dilation=1, padding=1, transposed=transposed, submanifold=False,
            )[0]
            for _ in range(3)
        ]
        for other in results[1:]:
            assert torch.equal(results[0], other)

        keys = flatten_coord(results[0])
        assert torch.all(keys[1:] > keys[:-1]), "coords must be strictly sorted (unique)"

    def test_spatial_shape_is_host_tuple(self):
        device = _cuda()
        from sparsetriton.nn.functional.conv.kmap import build_out_coords

        sp = randn((16, 16, 16), batch_size=1, channels=4, nnz=20, device=device)
        _, new_shape, _ = build_out_coords(
            sp.C, sp.spatial_shape, kernel_size=3, stride=2,
            dilation=1, padding=1, submanifold=False,
        )
        assert isinstance(new_shape, tuple)
        assert all(isinstance(s, int) for s in new_shape)


class TestNonCubicKernels:
    """Per-axis kernel_size/stride/padding/dilation must match dense conv."""

    def _set_algo(self, algo_name):
        from sparsetriton.config import ConvAlgo, get_conv_algo, set_conv_algo
        old = get_conv_algo()
        set_conv_algo(getattr(ConvAlgo, algo_name))
        return old, set_conv_algo

    @pytest.mark.parametrize("algo_name", ["PrecomputedNeighborGEMM", "ImplicitHashFlyGEMM"])
    @pytest.mark.parametrize(
        "kernel_size, stride, padding, dilation",
        [
            ((3, 1, 1), (1, 1, 1), (1, 0, 0), (1, 1, 1)),
            ((1, 3, 1), (1, 1, 1), (0, 1, 0), (1, 1, 1)),
            ((3, 3, 1), (2, 2, 1), (1, 1, 0), (1, 1, 1)),
            ((3, 3, 3), (2, 2, 1), (1, 1, 1), (1, 1, 1)),
            ((5, 3, 1), (1, 2, 1), (2, 1, 0), (2, 1, 1)),
        ],
    )
    def test_matches_dense(self, algo_name, kernel_size, stride, padding, dilation):
        device = _cuda()
        old, set_conv_algo = self._set_algo(algo_name)
        try:
            torch.manual_seed(0)
            C_in, C_out = 8, 16
            kx, ky, kz = kernel_size
            sp = randn((10, 10, 10), batch_size=2, channels=C_in, nnz=80, device=device)
            weight = torch.rand(kx * ky * kz, C_in, C_out, device=device)

            st_out = sparse_conv3d(
                sp, weight, kernel_size=kernel_size, stride=stride,
                padding=padding, dilation=dilation, submanifold=False,
            )

            w_torch = weight.view(kx, ky, kz, C_in, C_out).permute(4, 3, 0, 1, 2).contiguous()
            dense_in = sp.dense().permute(0, 4, 1, 2, 3).contiguous()
            dense_out = F.conv3d(dense_in, w_torch, stride=stride, padding=padding, dilation=dilation)

            torch_dense = dense_out.permute(0, 2, 3, 4, 1).contiguous()
            torch.testing.assert_close(st_out.dense(), torch_dense, atol=1e-4, rtol=1e-4)
        finally:
            set_conv_algo(old)

    def test_submanifold_non_cubic(self):
        device = _cuda()
        torch.manual_seed(1)
        C_in, C_out = 4, 8
        kernel_size = (1, 3, 1)
        sp = randn((10, 10, 10), batch_size=1, channels=C_in, nnz=60, device=device)
        weight = torch.rand(3, C_in, C_out, device=device)

        st_out = sparse_conv3d(sp, weight, kernel_size=kernel_size, submanifold=True)
        assert torch.equal(st_out.coords, sp.coords)

        # Submanifold == masked dense conv with center padding per axis
        w_torch = weight.view(1, 3, 1, C_in, C_out).permute(4, 3, 0, 1, 2).contiguous()
        dense_in = sp.dense().permute(0, 4, 1, 2, 3).contiguous()
        dense_out = F.conv3d(dense_in, w_torch, padding=(0, 1, 0)).permute(0, 2, 3, 4, 1)
        c = sp.coords.long()
        expected = dense_out[c[:, 0], c[:, 1], c[:, 2], c[:, 3]]
        torch.testing.assert_close(st_out.feats, expected, atol=1e-4, rtol=1e-4)

    def test_transposed_non_cubic_multibatch(self):
        device = _cuda()
        torch.manual_seed(2)
        C_in, C_out = 4, 8
        kernel_size, stride, padding = (1, 3, 3), (1, 2, 2), (0, 1, 1)
        sp = randn((6, 6, 6), batch_size=2, channels=C_in, nnz=40, device=device)
        weight = torch.rand(9, C_in, C_out, device=device) / 9

        st_out = sparse_conv3d(
            sp, weight, kernel_size=kernel_size, stride=stride,
            padding=padding, submanifold=False, transposed=True,
        )

        w_torch = weight.view(1, 3, 3, C_in, C_out).permute(3, 4, 0, 1, 2).contiguous()
        dense_in = sp.dense().permute(0, 4, 1, 2, 3).contiguous()
        dense_out = F.conv_transpose3d(dense_in, w_torch, stride=stride, padding=padding)

        torch_dense = dense_out.permute(0, 2, 3, 4, 1).contiguous()
        torch.testing.assert_close(st_out.dense(), torch_dense, atol=1e-4, rtol=1e-4)

    def test_non_cubic_backward(self):
        device = _cuda()
        torch.manual_seed(3)
        C_in, C_out = 4, 8
        kernel_size, stride, padding = (3, 3, 1), (2, 2, 1), (1, 1, 0)
        kx, ky, kz = kernel_size

        sp = randn((10, 10, 10), batch_size=1, channels=C_in, nnz=60, device=device)
        feats = sp.F.detach().clone().requires_grad_(True)
        sp.F = feats
        weight = (torch.rand(kx * ky * kz, C_in, C_out, device=device) / 9).requires_grad_(True)

        st_out = sparse_conv3d(
            sp, weight, kernel_size=kernel_size, stride=stride,
            padding=padding, submanifold=False,
        )
        st_out.feats.pow(2).sum().backward()

        dense_in = sp.dense().detach().permute(0, 4, 1, 2, 3).requires_grad_(True)
        w_torch = weight.detach().view(kx, ky, kz, C_in, C_out).permute(4, 3, 0, 1, 2).contiguous().requires_grad_(True)
        dense_out = F.conv3d(dense_in, w_torch, stride=stride, padding=padding)
        dense_out.pow(2).sum().backward()

        c = sp.coords.long()
        expected_feat_grad = dense_in.grad.permute(0, 2, 3, 4, 1)[c[:, 0], c[:, 1], c[:, 2], c[:, 3]]
        torch.testing.assert_close(feats.grad, expected_feat_grad, atol=1e-3, rtol=1e-3)

        expected_w_grad = w_torch.grad.permute(2, 3, 4, 1, 0).reshape(kx * ky * kz, C_in, C_out)
        torch.testing.assert_close(weight.grad, expected_w_grad, atol=1e-3, rtol=1e-3)

    def test_subm_conv_module_rejects_stride(self):
        from sparsetriton.nn.modules import SubMConv3D
        with pytest.raises(ValueError, match="stride=1"):
            SubMConv3D(4, 8, kernel_size=3, stride=2)


class TestNeedsInputGrad:
    """backward must only compute the gradients autograd actually needs."""

    def _run(self, algo_name, feat_grad, weight_grad):
        device = _cuda()
        from sparsetriton.config import ConvAlgo, get_conv_algo, set_conv_algo
        old = get_conv_algo()
        set_conv_algo(getattr(ConvAlgo, algo_name))
        try:
            torch.manual_seed(0)
            sp = randn((10, 10, 10), batch_size=1, channels=4, nnz=40, device=device)
            feats = sp.F.detach().clone().requires_grad_(feat_grad)
            sp.F = feats
            weight = (torch.rand(27, 4, 8, device=device) / 27).requires_grad_(weight_grad)
            out = sparse_conv3d(sp, weight, kernel_size=3, submanifold=True)
            out.feats.sum().backward()
            return feats, weight
        finally:
            set_conv_algo(old)

    @pytest.mark.parametrize("algo_name", ["PrecomputedNeighborGEMM", "ImplicitHashFlyGEMM"])
    def test_frozen_weight(self, algo_name):
        feats, weight = self._run(algo_name, feat_grad=True, weight_grad=False)
        assert feats.grad is not None and torch.isfinite(feats.grad).all()
        assert weight.grad is None

    @pytest.mark.parametrize("algo_name", ["PrecomputedNeighborGEMM", "ImplicitHashFlyGEMM"])
    def test_frozen_features(self, algo_name):
        feats, weight = self._run(algo_name, feat_grad=False, weight_grad=True)
        assert feats.grad is None
        assert weight.grad is not None and torch.isfinite(weight.grad).all()


class TestSparseInverseConv:
    """Inverse conv must restore the reference coordinates exactly and match
    a dense transposed conv evaluated at those positions."""

    def _dense_inverse_ref(self, down, ref, weight, kernel_size, stride, padding):
        kx, ky, kz = kernel_size
        C_in, C_out = weight.shape[1], weight.shape[2]
        w_torch = weight.view(kx, ky, kz, C_in, C_out).permute(3, 4, 0, 1, 2).contiguous()
        dense_in = down.dense().permute(0, 4, 1, 2, 3).contiguous()
        out_pad = tuple(
            r - ((i - 1) * s + (k - 1) - 2 * p + 1)
            for r, i, k, s, p in zip(ref.spatial_shape, down.spatial_shape, kernel_size, stride, padding)
        )
        dense_out = F.conv_transpose3d(
            dense_in, w_torch, stride=stride, padding=padding, output_padding=out_pad
        ).permute(0, 2, 3, 4, 1)
        c = ref.coords.long()
        return dense_out[c[:, 0], c[:, 1], c[:, 2], c[:, 3]]

    @pytest.mark.parametrize("algo_name", ["PrecomputedNeighborGEMM", "ImplicitHashFlyGEMM"])
    def test_restores_ref_coords_and_values(self, algo_name):
        device = _cuda()
        from sparsetriton.config import ConvAlgo, get_conv_algo, set_conv_algo
        old = get_conv_algo()
        set_conv_algo(getattr(ConvAlgo, algo_name))
        try:
            torch.manual_seed(0)
            sp0 = randn((10, 10, 10), batch_size=2, channels=4, nnz=60, device=device)
            w_down = torch.rand(27, 4, 8, device=device) / 27
            down = sparse_conv3d(sp0, w_down, kernel_size=3, stride=2, padding=1, submanifold=False)

            w_up = torch.rand(27, 8, 4, device=device) / 27
            out = sparse_inverse_conv3d(down, w_up, kernel_size=3, ref=sp0, stride=2, padding=1)

            assert torch.equal(out.coords, sp0.coords)
            assert tuple(out.spatial_shape) == tuple(sp0.spatial_shape)
            expected = self._dense_inverse_ref(down, sp0, w_up, (3, 3, 3), (2, 2, 2), (1, 1, 1))
            torch.testing.assert_close(out.feats, expected, atol=1e-4, rtol=1e-4)
        finally:
            set_conv_algo(old)

    def test_non_cubic_inverse(self):
        device = _cuda()
        torch.manual_seed(1)
        kernel_size, stride, padding = (1, 3, 3), (1, 2, 2), (0, 1, 1)
        sp0 = randn((6, 10, 10), batch_size=2, channels=4, nnz=50, device=device)
        w_down = torch.rand(9, 4, 8, device=device) / 9
        down = sparse_conv3d(
            sp0, w_down, kernel_size=kernel_size, stride=stride, padding=padding, submanifold=False
        )

        w_up = torch.rand(9, 8, 4, device=device) / 9
        out = sparse_inverse_conv3d(
            down, w_up, kernel_size=kernel_size, ref=sp0, stride=stride, padding=padding
        )

        assert torch.equal(out.coords, sp0.coords)
        expected = self._dense_inverse_ref(down, sp0, w_up, kernel_size, stride, padding)
        torch.testing.assert_close(out.feats, expected, atol=1e-4, rtol=1e-4)

    def test_backward(self):
        device = _cuda()
        torch.manual_seed(2)
        sp0 = randn((10, 10, 10), batch_size=1, channels=4, nnz=40, device=device)
        w_down = torch.rand(27, 4, 8, device=device) / 27
        down = sparse_conv3d(sp0, w_down, kernel_size=3, stride=2, padding=1, submanifold=False)

        feats = down.F.detach().clone().requires_grad_(True)
        down.F = feats
        w_up = (torch.rand(27, 8, 4, device=device) / 27).requires_grad_(True)
        out = sparse_inverse_conv3d(down, w_up, kernel_size=3, ref=sp0, stride=2, padding=1)
        out.feats.pow(2).sum().backward()
        assert feats.grad is not None and torch.isfinite(feats.grad).all()
        assert w_up.grad is not None and torch.isfinite(w_up.grad).all()

    def test_geometry_mismatch_raises(self):
        device = _cuda()
        sp0 = randn((10, 10, 10), batch_size=1, channels=4, nnz=40, device=device)
        w_down = torch.rand(27, 4, 8, device=device)
        down = sparse_conv3d(sp0, w_down, kernel_size=3, stride=2, padding=1, submanifold=False)
        w_up = torch.rand(27, 8, 4, device=device)
        with pytest.raises(ValueError, match="geometry mismatch"):
            sparse_inverse_conv3d(down, w_up, kernel_size=3, ref=sp0, stride=2, padding=0)

    def test_module_roundtrip(self):
        device = _cuda()
        from sparsetriton.nn.modules import SparseConv3D, SparseInverseConv3D
        torch.manual_seed(3)
        sp0 = randn((10, 10, 10), batch_size=2, channels=4, nnz=60, device=device)
        downm = SparseConv3D(4, 8, kernel_size=3, stride=2, padding=1).to(device)
        upm = SparseInverseConv3D(8, 4, kernel_size=3, stride=2, padding=1).to(device)
        out = upm(downm(sp0), sp0)
        assert torch.equal(out.coords, sp0.coords)
        assert out.feats.shape == sp0.feats.shape


class TestNeighborCache:
    def test_cache_hit_skips_out_coords_rebuild(self, monkeypatch):
        device = _cuda()
        import sparsetriton.nn.functional.conv.conv as conv_mod

        calls = {"n": 0}
        orig = conv_mod.build_out_coords

        def counting(*args, **kwargs):
            calls["n"] += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(conv_mod, "build_out_coords", counting)

        sp = randn((16, 16, 16), batch_size=2, channels=4, nnz=50, device=device)
        weight = torch.randn(27, 4, 8, device=device)

        out1 = sparse_conv3d(sp, weight, kernel_size=3, stride=2, padding=1, submanifold=False)
        out2 = sparse_conv3d(sp, weight, kernel_size=3, stride=2, padding=1, submanifold=False)

        assert calls["n"] == 1, "second call must reuse the cached neighbor map"
        assert torch.equal(out1.coords, out2.coords)
        torch.testing.assert_close(out1.feats, out2.feats)

    def test_transposed_hashtable_cached(self):
        device = _cuda()
        sp = randn((8, 8, 8), batch_size=1, channels=4, nnz=30, device=device)
        weight = torch.randn(27, 4, 4, device=device)

        from sparsetriton.config import ConvAlgo, get_conv_algo, set_conv_algo
        old = get_conv_algo()
        set_conv_algo(ConvAlgo.ImplicitHashFlyGEMM)
        try:
            sparse_conv3d(sp, weight, kernel_size=3, stride=2, padding=1,
                          transposed=True, submanifold=False)
            table_first = sp._cache.scaled_hashtables.get((2, 2, 2))
            assert table_first is not None
            sparse_conv3d(sp, weight, kernel_size=3, stride=2, padding=1,
                          transposed=True, submanifold=False)
            assert sp._cache.scaled_hashtables.get((2, 2, 2)) is table_first
        finally:
            set_conv_algo(old)


class TestFp16GradAccumulation:
    """fp16 gradients must be accumulated in fp32 and stay close to the fp32 path."""

    @pytest.mark.parametrize("algo_name", ["PrecomputedNeighborGEMM", "ImplicitHashFlyGEMM"])
    def test_fp16_grads_match_fp32_path(self, algo_name):
        device = _cuda()
        from sparsetriton.config import ConvAlgo, get_conv_algo, set_conv_algo

        torch.manual_seed(0)
        old = get_conv_algo()
        set_conv_algo(getattr(ConvAlgo, algo_name))
        try:
            base = randn((32, 32, 32), batch_size=1, channels=16, nnz=4096, device=device)

            feats32 = base.F.detach().clone().requires_grad_(True)
            sp32 = SparseTensor(feats32, base.C.clone(), spatial_shape=(32, 32, 32), batch_size=1)
            w32 = (torch.randn(27, 16, 16, device=device) / 27).requires_grad_(True)
            out32 = sparse_conv3d(sp32, w32, kernel_size=3, stride=1, padding=1, submanifold=False)
            out32.F.sum().backward()

            feats16 = base.F.detach().half().requires_grad_(True)
            sp16 = SparseTensor(feats16, base.C.clone(), spatial_shape=(32, 32, 32), batch_size=1)
            w16 = w32.detach().half().requires_grad_(True)
            out16 = sparse_conv3d(sp16, w16, kernel_size=3, stride=1, padding=1, submanifold=False)
            out16.F.float().sum().backward()

            assert w16.grad.dtype == torch.float16
            assert feats16.grad.dtype == torch.float16
            torch.testing.assert_close(w16.grad.float(), w32.grad, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(feats16.grad.float(), feats32.grad, atol=2e-2, rtol=2e-2)
        finally:
            set_conv_algo(old)
