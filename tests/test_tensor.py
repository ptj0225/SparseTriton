import pytest
import torch

from sparsetriton import SparseTensor, cat, from_dense, randn


class TestSparseTensorInit:
    def _make(self, feats=None, coords=None, **kw):
        if feats is None:
            feats = torch.randn(3, 4)
        if coords is None:
            coords = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 3, 3]])
        return SparseTensor(feats, coords, **kw)

    def test_basic(self):
        sp = self._make(feats=torch.randn(5, 3),
                        coords=torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3],[1,0,0,0],[1,1,1,1]]))
        assert sp.feats.shape == (5, 3)
        assert sp.batch_size == 2

    def test_explicit_spatial_shape(self):
        sp = self._make(spatial_shape=(10, 10, 10))
        assert sp.spatial_shape == torch.Size([10, 10, 10])

    def test_explicit_batch_size(self):
        sp = self._make(batch_size=5)
        assert sp.batch_size == 5

    def test_empty(self):
        sp = SparseTensor(torch.empty(0, 3), torch.empty(0, 4, dtype=torch.int16))
        assert sp.feats.shape == (0, 3)
        assert sp.batch_size == 0

    def test_shape_mismatch_raises(self):
        with pytest.raises(AssertionError, match="must match"):
            SparseTensor(torch.randn(5, 3), torch.tensor([[0, 1, 2, 3]]))

    def test_invalid_coords_ndim_raises(self):
        with pytest.raises(AssertionError, match="shape .*N, 4.*"):
            SparseTensor(torch.randn(5, 3), torch.randn(5, 3))

    def test_invalid_feats_ndim_raises(self):
        with pytest.raises(AssertionError, match="must be 2D"):
            SparseTensor(torch.randn(5, 3, 2), torch.randn(5, 4))

    def test_invalid_batch_size_raises(self):
        with pytest.raises(AssertionError, match="batch_size .* must be >"):
            SparseTensor(
                torch.randn(3, 4),
                torch.tensor([[0,1,2,3],[0,1,2,4],[5,1,3,3]]),
                batch_size=3,
            )


class TestSparseTensorProperties:
    def test_f_getter(self):
        sp = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]))
        assert torch.equal(sp.F, sp.feats)

    def test_f_setter(self):
        sp = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]))
        new_f = torch.randn(3, 5)
        sp.F = new_f
        assert torch.equal(sp.feats, new_f)

    def test_c_getter(self):
        sp = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]))
        assert torch.equal(sp.C, sp.coords)

    def test_c_setter(self):
        sp = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]))
        new_c = torch.tensor([[0,2,3,4],[0,2,3,5],[0,2,4,4]])
        sp.C = new_c
        assert torch.equal(sp.coords, new_c)


class TestSparseTensorMethods:
    def test_to_cpu(self):
        sp = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]))
        assert sp.to("cpu").feats.device.type == "cpu"

    def test_cpu(self):
        sp = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]))
        assert sp.cpu().feats.device.type == "cpu"

    def test_half(self):
        sp = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]))
        assert sp.half().feats.dtype == torch.float16

    def test_float(self):
        sp = SparseTensor(torch.randn(3, 4, dtype=torch.float16),
                          torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]))
        assert sp.float().feats.dtype == torch.float32

    def test_replace_preserves_metadata(self):
        sp = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]),
                          spatial_shape=(10, 10, 10), batch_size=2)
        new_f = torch.randn(3, 5)
        sp2 = sp.replace(new_f)
        assert torch.equal(sp2.feats, new_f)
        assert torch.equal(sp2.coords, sp.coords)
        assert sp2.spatial_shape == sp.spatial_shape
        assert sp2.batch_size == sp.batch_size

    def test_repr(self):
        sp = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]))
        r = repr(sp)
        assert "SparseTensor" in r
        assert "spatial_shape=" in r

    def test_add_same_coords(self):
        coords = torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]])
        sp1 = SparseTensor(torch.randn(3, 4), coords)
        sp2 = sp1.replace(torch.randn(3, 4))
        out = sp1 + sp2
        torch.testing.assert_close(out.feats, sp1.feats + sp2.feats)
        assert torch.equal(out.coords, sp1.coords)

    def test_add_mismatched_coords_raises(self):
        sp1 = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]]))
        sp2 = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[0,2,3,3]]))
        with pytest.raises(ValueError, match="identical"):
            sp1 + sp2

    def test_add_reordered_coords_raises(self):
        coords = torch.tensor([[0,1,2,3],[0,1,2,4],[0,1,3,3]])
        sp1 = SparseTensor(torch.randn(3, 4), coords)
        sp2 = SparseTensor(torch.randn(3, 4), coords.flip(0))
        with pytest.raises(ValueError, match="identical"):
            sp1 + sp2


class TestSparseTensorOps:
    def _pair(self, c1=4, c2=4):
        coords = torch.tensor([[0,1,2,3],[0,1,2,4],[1,1,3,3]])
        sp1 = SparseTensor(torch.randn(3, c1), coords, spatial_shape=(8, 8, 8), batch_size=2)
        sp2 = sp1.replace(torch.randn(3, c2)) if c1 == c2 else \
            SparseTensor(torch.randn(3, c2), coords, spatial_shape=(8, 8, 8), batch_size=2)
        return sp1, sp2

    def test_device_dtype_properties(self):
        sp, _ = self._pair()
        assert sp.device == sp.feats.device
        assert sp.dtype == torch.float32

    def test_requires_grad(self):
        sp, _ = self._pair()
        assert not sp.requires_grad
        sp.requires_grad_()
        assert sp.requires_grad

    def test_detach(self):
        sp, _ = self._pair()
        sp.requires_grad_()
        det = sp.detach()
        assert not det.requires_grad
        assert sp.requires_grad  # original untouched
        assert torch.equal(det.feats, sp.feats)
        assert det._cache is sp._cache

    def test_mul_scalar(self):
        sp, _ = self._pair()
        torch.testing.assert_close((sp * 2.0).feats, sp.feats * 2.0)
        torch.testing.assert_close((3 * sp).feats, sp.feats * 3)

    def test_mul_per_channel_tensor(self):
        sp, _ = self._pair()
        scale = torch.randn(4)
        torch.testing.assert_close((sp * scale).feats, sp.feats * scale)

    def test_mul_sparse(self):
        sp1, sp2 = self._pair()
        torch.testing.assert_close((sp1 * sp2).feats, sp1.feats * sp2.feats)

    def test_mul_mismatched_coords_raises(self):
        sp1, _ = self._pair()
        sp2 = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[1,2,3,3]]))
        with pytest.raises(ValueError, match="identical"):
            sp1 * sp2

    def test_getitem_batch(self):
        sp, _ = self._pair()
        sample = sp[1]
        assert sample.batch_size == 1
        assert sample.feats.shape == (1, 4)
        assert torch.equal(sample.coords, torch.tensor([[0, 1, 3, 3]], dtype=sample.coords.dtype))
        torch.testing.assert_close(sample.feats, sp.feats[2:3])

    def test_getitem_negative_index(self):
        sp, _ = self._pair()
        assert torch.equal(sp[-1].feats, sp[1].feats)

    def test_getitem_out_of_range(self):
        sp, _ = self._pair()
        with pytest.raises(IndexError):
            sp[2]

    def test_cat(self):
        sp1, sp2 = self._pair(c1=4, c2=6)
        out = cat([sp1, sp2])
        assert out.feats.shape == (3, 10)
        torch.testing.assert_close(out.feats, torch.cat([sp1.feats, sp2.feats], dim=1))
        assert torch.equal(out.coords, sp1.coords)

    def test_cat_mismatched_coords_raises(self):
        sp1, _ = self._pair()
        sp2 = SparseTensor(torch.randn(3, 4), torch.tensor([[0,1,2,3],[0,1,2,4],[1,2,3,3]]))
        with pytest.raises(ValueError, match="identical"):
            cat([sp1, sp2])

    def test_cat_empty_list_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            cat([])


class TestFromDense:
    def test_roundtrip_values(self):
        dense = torch.zeros(2, 4, 4, 4, 3)
        dense[0, 1, 2, 3] = torch.tensor([1.0, 2.0, 3.0])
        dense[1, 0, 0, 0] = torch.tensor([4.0, 5.0, 6.0])
        sp = from_dense(dense)
        assert sp.batch_size == 2
        assert sp.spatial_shape == torch.Size([4, 4, 4])
        assert sp.coords.tolist() == [[0, 1, 2, 3], [1, 0, 0, 0]]
        torch.testing.assert_close(sp.feats, torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))

    def test_preserves_grad(self):
        dense = torch.zeros(1, 2, 2, 2, 1)
        dense[0, 0, 0, 0] = 1.0
        dense.requires_grad_()
        sp = from_dense(dense)
        sp.feats.sum().backward()
        assert dense.grad is not None

    def test_invalid_ndim_raises(self):
        with pytest.raises(ValueError, match="B, X, Y, Z, C"):
            from_dense(torch.zeros(2, 4, 4, 4))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_inverse_of_dense(self):
        sp = randn((8, 8, 8), batch_size=2, nnz=20, channels=3, device="cuda")
        sp2 = from_dense(sp.dense())
        # randn coords are unordered; compare as sets via dense roundtrip
        torch.testing.assert_close(sp2.dense(), sp.dense())


class TestRandn:
    def test_basic(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=10, channels=4, device="cpu")
        assert sp.feats.shape == (10, 4)
        assert sp.batch_size == 2
        assert sp.spatial_shape == torch.Size([16, 16, 16])

    def test_unique_coords(self):
        sp = randn((16, 16, 16), batch_size=2, nnz=100, channels=4, device="cpu")
        assert torch.unique(sp.coords, dim=0).shape[0] == 100

    def test_dtype(self):
        sp = randn((16, 16, 16), batch_size=1, nnz=10, channels=4, device="cpu", dtype=torch.float64)
        assert sp.feats.dtype == torch.float64

    def test_invalid_nnz(self):
        with pytest.raises(ValueError, match="nnz .* exceeds"):
            randn((2, 2, 2), batch_size=1, nnz=10, channels=1, device="cpu")

    def test_single_voxel(self):
        sp = randn((2, 2, 2), batch_size=1, nnz=1, channels=4, device="cpu")
        assert sp.feats.shape == (1, 4)


class TestTensorCache:
    def test_init(self):
        from sparsetriton.tensor import TensorCache
        cache = TensorCache()
        assert len(cache.kmaps) == 0
        assert cache.hashtable is None

    def test_kmaps_storage(self):
        from sparsetriton.tensor import TensorCache
        cache = TensorCache()
        cache.kmaps[(3, 3, 1)] = "test"
        assert cache.kmaps[(3, 3, 1)] == "test"
