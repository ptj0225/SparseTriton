import pytest
import torch

from sparsetriton import SparseTensor, randn
from sparsetriton.nn.modules import (
    GELU,
    LeakyReLU,
    ReLU,
    Sigmoid,
    SiLU,
    SparseBatchNorm,
    SparseConv3D,
    SparseConvTransposed3D,
    SparseDownsample,
    SparseLayerNorm,
    SparseLinear,
    SparsePooling,
    SparseUpsample,
    SubMConv3D,
    Tanh,
)


def _cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return torch.device("cuda")


class TestSparseConv3D:
    def test_init(self):
        conv = SparseConv3D(in_channels=4, out_channels=8, kernel_size=3)
        assert conv.in_channels == 4
        assert conv.out_channels == 8
        assert conv.kernel_size == (3, 3, 3)
        assert conv.stride == (1, 1, 1)
        assert conv.weight.shape == (27, 4, 8)
        assert conv.bias is not None

    def test_init_no_bias(self):
        conv = SparseConv3D(in_channels=4, out_channels=8, kernel_size=3, bias=False)
        assert conv.bias is None

    def test_init_custom_params(self):
        conv = SparseConv3D(in_channels=4, out_channels=8, kernel_size=3, stride=2, padding=1)
        assert conv.stride == (2, 2, 2)
        assert conv.padding == (1, 1, 1)

    def test_reset_parameters_changes_weight(self):
        conv = SparseConv3D(in_channels=4, out_channels=8, kernel_size=3)
        w_before = conv.weight.data.clone()
        conv.reset_parameters()
        assert not torch.allclose(conv.weight.data, w_before)

    def test_forward(self):
        device = _cuda()
        sp = randn((16, 16, 16), batch_size=2, nnz=10, channels=4, device=device)
        conv = SparseConv3D(in_channels=4, out_channels=8, kernel_size=3).to(device)
        out = conv(sp)
        assert isinstance(out, SparseTensor)
        assert out.feats.shape[1] == 8


class TestSubMConv3D:
    def test_init(self):
        conv = SubMConv3D(in_channels=4, out_channels=8, kernel_size=3)
        assert conv.subm is True

    def test_forward(self):
        device = _cuda()
        sp = randn((16, 16, 16), batch_size=2, nnz=10, channels=4, device=device)
        conv = SubMConv3D(in_channels=4, out_channels=8, kernel_size=3).to(device)
        out = conv(sp)
        assert isinstance(out, SparseTensor)
        assert torch.equal(out.coords, sp.coords)

    def test_default_padding(self):
        conv = SubMConv3D(in_channels=4, out_channels=8, kernel_size=5)
        assert conv.padding == (0, 0, 0)


class TestSparseConvTransposed3D:
    def test_init(self):
        conv = SparseConvTransposed3D(in_channels=4, out_channels=8, kernel_size=3)
        assert conv.transposed is True


class TestSparseLinear:
    def test_init(self):
        linear = SparseLinear(in_features=4, out_features=8)
        assert linear.weight.shape == (8, 4)
        assert linear.bias is not None

    def test_forward_sparse(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=5, channels=4, device="cpu")
        linear = SparseLinear(in_features=4, out_features=8)
        out = linear(sp)
        assert isinstance(out, SparseTensor)
        assert out.feats.shape == (5, 8)
        assert torch.equal(out.coords, sp.coords)

    def test_forward_dense(self):
        dense = torch.randn(5, 4)
        linear = SparseLinear(in_features=4, out_features=8)
        assert linear(dense).shape == (5, 8)


class TestSparseBatchNorm:
    def test_init(self):
        bn = SparseBatchNorm(num_features=4)
        assert bn.num_features == 4

    def test_forward(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=5, channels=4, device="cpu")
        bn = SparseBatchNorm(num_features=4)
        out = bn(sp)
        assert isinstance(out, SparseTensor)
        assert out.feats.shape == sp.feats.shape

    def test_reset_parameters(self):
        bn = SparseBatchNorm(num_features=4)
        with torch.no_grad():
            bn.weight.fill_(3.0)
            bn.bias.fill_(-1.0)
            bn.running_mean.fill_(5.0)
        bn.reset_parameters()
        assert torch.all(bn.weight == 1.0)
        assert torch.all(bn.bias == 0.0)
        assert torch.all(bn.running_mean == 0.0)
        assert torch.all(bn.running_var == 1.0)

    def test_half_precision_forward(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=20, channels=4, device="cpu").half()
        bn = SparseBatchNorm(num_features=4)
        out = bn(sp)
        assert out.feats.dtype == torch.float16
        assert torch.isfinite(out.feats).all()

    def test_eval_without_running_stats_uses_batch_stats(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=50, channels=4, device="cpu")
        bn = SparseBatchNorm(num_features=4, track_running_stats=False).eval()
        out = bn(sp)
        assert isinstance(out, SparseTensor)
        assert torch.isfinite(out.feats).all()

    def test_eval_uses_running_stats(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=50, channels=4, device="cpu")
        bn = SparseBatchNorm(num_features=4).eval()
        out = bn(sp)
        # Identity running stats (mean 0 / var 1) keep features unchanged.
        torch.testing.assert_close(out.feats, sp.feats, atol=1e-4, rtol=1e-4)


class TestSparseLayerNorm:
    def test_init(self):
        ln = SparseLayerNorm(normalized_shape=4)
        assert ln.normalized_shape == (4,)

    def test_forward(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=5, channels=4, device="cpu")
        ln = SparseLayerNorm(normalized_shape=4)
        out = ln(sp)
        assert isinstance(out, SparseTensor)
        assert out.feats.shape == sp.feats.shape


class TestActivations:
    @pytest.mark.parametrize("cls", [ReLU, LeakyReLU, SiLU, GELU, Sigmoid, Tanh])
    def test_forward(self, cls):
        sp = randn((16, 16, 16), batch_size=2, nnz=5, channels=4, device="cpu")
        act = cls(negative_slope=0.01) if cls is LeakyReLU else cls()
        out = act(sp)
        assert isinstance(out, SparseTensor)
        assert out.feats.shape == sp.feats.shape

    def test_relu_zeroes_negatives(self):
        feats = torch.tensor([[-1.0], [0.0], [1.0]])
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]])
        out = ReLU()(SparseTensor(feats, coords))
        assert torch.all(out.F >= 0)
        assert out.F[0, 0].item() == 0.0
        assert out.F[2, 0].item() == 1.0

    def test_sigmoid_range(self):
        feats = torch.tensor([[-100.0], [0.0], [100.0]])
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]])
        out = Sigmoid()(SparseTensor(feats, coords))
        assert torch.all((out.F >= 0) & (out.F <= 1))

    def test_tanh_range(self):
        feats = torch.tensor([[-100.0], [0.0], [100.0]])
        coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]])
        out = Tanh()(SparseTensor(feats, coords))
        assert torch.all((out.F >= -1) & (out.F <= 1))


class TestSparsePooling:
    def test_init_max(self):
        pool = SparsePooling(kernel_size=2, mode="max")
        assert pool.mode == "max"

    def test_init_avg(self):
        pool = SparsePooling(kernel_size=2, mode="avg")
        assert pool.mode == "avg"

    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="mode must be"):
            SparsePooling(kernel_size=2, mode="invalid")

    def test_forward_cuda(self):
        device = _cuda()
        sp = randn((16, 16, 16), batch_size=2, nnz=50, channels=4, device=device)
        pool = SparsePooling(kernel_size=2, mode="avg").to(device)
        out = pool(sp)
        assert isinstance(out, SparseTensor)


class TestSparseUpsample:
    def test_init(self):
        up = SparseUpsample(scale_factor=2)
        assert up.scale_factor == 2


class TestSparseDownsample:
    def test_init_max(self):
        ds = SparseDownsample(scale_factor=2, mode="max")
        assert ds.mode == "max"

    def test_init_avg(self):
        ds = SparseDownsample(scale_factor=2, mode="avg")
        assert ds.mode == "avg"


class TestBlocks:
    def test_conv_block_stride1_is_submanifold(self):
        from sparsetriton.nn.modules.blocks import SparseConvBlock
        block = SparseConvBlock(4, 8, kernel_size=3, stride=1)
        assert isinstance(block[0], SubMConv3D)

    def test_conv_block_stride2_is_regular_conv(self):
        from sparsetriton.nn.modules.blocks import SparseConvBlock
        block = SparseConvBlock(4, 8, kernel_size=3, stride=2)
        assert isinstance(block[0], SparseConv3D)
        assert block[0].padding == (1, 1, 1)

    def test_res_block_rejects_stride(self):
        from sparsetriton.nn.modules.blocks import SparseResBlock
        with pytest.raises(ValueError, match="stride=1"):
            SparseResBlock(4, 8, kernel_size=3, stride=2)

    def test_res_block_forward_cuda(self):
        device = _cuda()
        from sparsetriton.nn.modules.blocks import SparseResBlock
        sp = randn((16, 16, 16), batch_size=2, nnz=50, channels=4, device=device)
        block = SparseResBlock(4, 8, kernel_size=3).to(device)
        out = block(sp)
        assert isinstance(out, SparseTensor)
        assert out.feats.shape == (50, 8)
        assert torch.equal(out.coords, sp.coords)


class TestSparseResNet21D:
    def test_forward_backward_cuda(self):
        device = _cuda()
        from sparsetriton.nn.backbones import SparseResNet21D
        torch.manual_seed(0)
        model = SparseResNet21D(in_channels=4).to(device)
        sp = randn((32, 32, 32), batch_size=2, nnz=400, channels=4, device=device)
        sp.F = sp.F.detach().requires_grad_(True)
        outputs = model(sp)
        assert len(outputs) == 5
        # Stage 5 downsamples y only: x and z extents match stage 4.
        s4, s5 = outputs[3].spatial_shape, outputs[4].spatial_shape
        assert s5[0] == s4[0] and s5[2] == s4[2] and s5[1] < s4[1]
        outputs[-1].feats.sum().backward()
        assert sp.F.grad is not None
