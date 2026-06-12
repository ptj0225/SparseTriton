import pytest
import torch

from sparsetriton import SparseTensor, randn
from sparsetriton.nn.functional import sparse_batch_norm, sparse_pooling, sparse_upsample


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda")


class TestSparseBatchNorm:
    def test_training_output_shape(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=10, channels=4, device="cpu")
        out = sparse_batch_norm(sp, weight=torch.ones(4), bias=torch.zeros(4),
                                training=True, eps=1e-5, momentum=0.1)
        assert isinstance(out, SparseTensor)
        assert out.feats.shape == sp.feats.shape
        assert torch.equal(out.coords, sp.coords)

    def test_inference_output_shape(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=10, channels=4, device="cpu")
        out = sparse_batch_norm(
            sp, training=False,
            running_mean=torch.zeros(4), running_var=torch.ones(4),
        )
        assert isinstance(out, SparseTensor)

    def test_affine_scaling(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=10, channels=4, device="cpu")
        w = torch.tensor([2.0, 2.0, 2.0, 2.0])
        b = torch.tensor([1.0, 1.0, 1.0, 1.0])
        out = sparse_batch_norm(
            sp, weight=w, bias=b, training=False,
            running_mean=torch.zeros(4), running_var=torch.ones(4),
        )
        expected = sp.feats * 2.0 + 1.0
        torch.testing.assert_close(out.feats, expected, atol=1e-4, rtol=1e-4)

    def test_default_matches_batchnorm1d_training(self):
        torch.manual_seed(0)
        sp = randn((16, 16, 16), batch_size=3, nnz=200, channels=4, device="cpu")
        ref = torch.nn.BatchNorm1d(4)
        rm, rv = torch.zeros(4), torch.ones(4)
        out = sparse_batch_norm(
            sp, weight=ref.weight, bias=ref.bias,
            running_mean=rm, running_var=rv, training=True,
        )
        expected = ref(sp.feats.detach())
        torch.testing.assert_close(out.feats.detach(), expected.detach(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(rm, ref.running_mean)
        torch.testing.assert_close(rv, ref.running_var)

    def test_default_matches_batchnorm1d_eval(self):
        torch.manual_seed(1)
        sp = randn((16, 16, 16), batch_size=2, nnz=100, channels=4, device="cpu")
        ref = torch.nn.BatchNorm1d(4).eval()
        with torch.no_grad():
            ref.running_mean.normal_()
            ref.running_var.uniform_(0.5, 2.0)
        out = sparse_batch_norm(
            sp, weight=ref.weight, bias=ref.bias,
            running_mean=ref.running_mean.clone(), running_var=ref.running_var.clone(),
            training=False,
        )
        torch.testing.assert_close(out.feats.detach(), ref(sp.feats.detach()).detach(), atol=1e-5, rtol=1e-5)

    def test_default_fp16(self):
        torch.manual_seed(2)
        sp = randn((16, 16, 16), batch_size=2, nnz=100, channels=4, device="cpu").half()
        out = sparse_batch_norm(sp, running_mean=torch.zeros(4), running_var=torch.ones(4), training=True)
        assert out.feats.dtype == torch.float16
        ref = torch.nn.BatchNorm1d(4, affine=False)(sp.feats.detach().float())
        torch.testing.assert_close(out.feats.detach().float(), ref, atol=1e-2, rtol=1e-2)

    def test_per_sample_normalizes_each_sample(self):
        torch.manual_seed(3)
        sp = randn((16, 16, 16), batch_size=2, nnz=200, channels=4, device="cpu")
        # Shift sample 1 far away; per-sample mode should still normalize it.
        feats = sp.feats.detach().clone()
        feats[sp.coords[:, 0] == 1] += 100.0
        sp = sp.replace(feats)
        out = sparse_batch_norm(sp, training=True, per_sample=True)
        for b in range(2):
            sample_feats = out.feats[sp.coords[:, 0] == b]
            torch.testing.assert_close(sample_feats.mean(0), torch.zeros(4), atol=1e-4, rtol=0)
            torch.testing.assert_close(sample_feats.var(0, unbiased=False), torch.ones(4), atol=1e-3, rtol=1e-3)


class TestSparsePooling:
    @pytest.mark.parametrize("mode", ["max", "avg"])
    def test_forward_cuda(self, mode):
        device = _cuda()
        sp = randn((16, 16, 16), batch_size=2, nnz=50, channels=4, device=device)
        out = sparse_pooling(sp, kernel_size=2, padding=0, stride=2, mode=mode)
        assert isinstance(out, SparseTensor)
        assert out.feats.shape[1] == 4

    def test_invalid_mode(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=10, channels=4, device="cpu")
        with pytest.raises(ValueError, match="Unsupported mode"):
            sparse_pooling(sp, kernel_size=2, padding=0, stride=2, mode="invalid")


class TestSparseUpsample:
    @pytest.mark.parametrize("scale_factor", [2, 3])
    def test_forward_cuda(self, scale_factor):
        device = _cuda()
        sp = randn((16, 16, 16), batch_size=2, nnz=10, channels=4, device=device)
        out = sparse_upsample(sp, scale_factor=scale_factor)
        assert isinstance(out, SparseTensor)
        assert out.feats.shape[1] == 4


class TestCpuGuard:
    """Triton-backed entry points must reject CPU tensors with a clear error."""

    def test_sparse_pooling_cpu_raises(self):
        sp = randn((8, 8, 8), batch_size=1, nnz=10, channels=4, device="cpu")
        with pytest.raises(RuntimeError, match="GPU"):
            sparse_pooling(sp, kernel_size=2, padding=0, stride=2, mode="max")

    def test_sparse_upsample_cpu_raises(self):
        sp = randn((8, 8, 8), batch_size=1, nnz=10, channels=4, device="cpu")
        with pytest.raises(RuntimeError, match="GPU"):
            sparse_upsample(sp, scale_factor=2)

    def test_sparse_conv_cpu_raises(self):
        from sparsetriton.nn.functional import sparse_conv3d

        sp = randn((8, 8, 8), batch_size=1, nnz=10, channels=4, device="cpu")
        weight = torch.randn(27, 4, 8)
        with pytest.raises(RuntimeError, match="GPU"):
            sparse_conv3d(sp, weight, kernel_size=3, submanifold=True)

    def test_to_dense_cpu_raises(self):
        sp = randn((8, 8, 8), batch_size=1, nnz=10, channels=4, device="cpu")
        with pytest.raises(RuntimeError, match="GPU"):
            sp.dense()
