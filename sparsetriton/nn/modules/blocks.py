"""
Building blocks for sparse neural networks.

This module provides common building blocks used in sparse convolution networks
for autonomous driving and 3D point cloud processing.
"""

from typing import List, Tuple, Union

from torch import nn

from sparsetriton import SparseTensor
from sparsetriton.nn.modules.activation import ReLU
from sparsetriton.nn.modules.conv import SparseConv3D, SparseConvTransposed3D, SubMConv3D
from sparsetriton.nn.modules.norm import SparseBatchNorm
from sparsetriton.utils import make_ntuple

__all__ = ["SparseConvBlock", "SparseConvTransposeBlock", "SparseResBlock"]


class SparseConvBlock(nn.Sequential):
    """Sparse convolution block with batch normalization and ReLU activation.

    With ``stride=1`` this is a submanifold convolution (sparsity pattern is
    preserved); with ``stride>1`` it is a regular sparse convolution with
    center padding, i.e. a downsampling block.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of convolution kernel
        stride: Stride for downsampling
        dilation: Dilation factor
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, List[int], Tuple[int, ...]],
        stride: Union[int, List[int], Tuple[int, ...]] = 1,
        dilation: int = 1,
    ) -> None:
        if make_ntuple(stride, 3) == (1, 1, 1):
            conv = SubMConv3D(
                in_channels, out_channels, kernel_size, dilation=dilation
            )
        else:
            ks = make_ntuple(kernel_size, 3)
            dil = make_ntuple(dilation, 3)
            padding = tuple(((k - 1) * d) // 2 for k, d in zip(ks, dil))
            conv = SparseConv3D(
                in_channels, out_channels, kernel_size,
                stride=stride, padding=padding, dilation=dilation,
            )
        super().__init__(
            conv,
            SparseBatchNorm(out_channels),
            ReLU(inplace=True),
        )


class SparseConvTransposeBlock(nn.Sequential):
    """Sparse transposed convolution block with batch normalization and ReLU activation.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of convolution kernel
        stride: Stride for upsampling
        dilation: Dilation factor
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, List[int], Tuple[int, ...]],
        stride: Union[int, List[int], Tuple[int, ...]] = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__(
            SparseConvTransposed3D(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                dilation=dilation,
            ),
            SparseBatchNorm(out_channels),
            ReLU(inplace=True),
        )


class SparseResBlock(nn.Module):
    """Sparse residual block.

    Implements a residual connection for sparse convolution networks.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of convolution kernel
        stride: Stride for downsampling
        dilation: Dilation factor
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, List[int], Tuple[int, ...]],
        stride: Union[int, List[int], Tuple[int, ...]] = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        if make_ntuple(stride, 3) != (1, 1, 1):
            raise ValueError(
                f"SparseResBlock requires stride=1 (got {stride}): with stride>1 "
                "the main and shortcut paths produce different output coordinate "
                "sets, so the residual addition is ill-defined. Downsample with a "
                "SparseConvBlock before the residual block instead."
            )
        self.main = nn.Sequential(
            SubMConv3D(
                in_channels, out_channels, kernel_size, dilation=dilation
            ),
            SparseBatchNorm(out_channels),
            ReLU(inplace=True),
            SubMConv3D(out_channels, out_channels, kernel_size, dilation=dilation),
            SparseBatchNorm(out_channels),
        )

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                SubMConv3D(in_channels, out_channels, 1),
                SparseBatchNorm(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = ReLU(inplace=True)

    def forward(self, x: SparseTensor) -> SparseTensor:
        return self.relu(self.main(x) + self.shortcut(x))
