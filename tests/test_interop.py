import importlib.util

import pytest
import torch

from sparsetriton import SparseTensor, randn
from sparsetriton.interop import from_spconv, to_spconv

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
requires_spconv = pytest.mark.skipif(
    importlib.util.find_spec("spconv") is None, reason="spconv not installed"
)


@requires_spconv
class TestSpconvInterop:
    def _make(self, device="cuda"):
        torch.manual_seed(0)
        return randn((8, 12, 16), batch_size=2, nnz=50, channels=4, device=device)

    @requires_cuda
    def test_roundtrip(self):
        sp = self._make()
        back = from_spconv(to_spconv(sp))
        assert torch.equal(back.coords, sp.coords)
        torch.testing.assert_close(back.feats, sp.feats)
        assert tuple(back.spatial_shape) == tuple(sp.spatial_shape)
        assert back.batch_size == sp.batch_size

    @requires_cuda
    def test_axis_convention(self):
        sp = self._make()
        sp_spconv = to_spconv(sp)
        assert list(sp_spconv.spatial_shape) == [16, 12, 8]  # (Z, Y, X)
        # spconv dense is (B, C, D, H, W) = (B, C, Z, Y, X)
        st_dense = sp.dense().permute(0, 4, 3, 2, 1)
        torch.testing.assert_close(sp_spconv.dense(), st_dense)

    @requires_cuda
    def test_matches_existing_test_convention(self):
        """to_spconv must produce the same layout the spconv comparison tests use."""
        sp = self._make()
        sp_spconv = to_spconv(sp)
        expected_indices = sp.coords[:, [0, 3, 2, 1]].to(torch.int32)
        assert torch.equal(sp_spconv.indices, expected_indices)


class TestTorchsparseInterop:
    def test_import_error_message(self):
        if importlib.util.find_spec("torchsparse") is not None:
            pytest.skip("torchsparse installed; error-path test not applicable")
        from sparsetriton.interop import to_torchsparse
        sp = SparseTensor(torch.randn(1, 2), torch.tensor([[0, 0, 0, 0]]))
        with pytest.raises(ImportError, match="torchsparse"):
            to_torchsparse(sp)


class TestMinkowskiInterop:
    def test_import_error_message(self):
        if importlib.util.find_spec("MinkowskiEngine") is not None:
            pytest.skip("MinkowskiEngine installed; error-path test not applicable")
        from sparsetriton.interop import to_minkowski
        sp = SparseTensor(torch.randn(1, 2), torch.tensor([[0, 0, 0, 0]]))
        with pytest.raises(ImportError, match="MinkowskiEngine"):
            to_minkowski(sp)
