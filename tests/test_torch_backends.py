"""Compatibility with the PyTorch 2.9 inductor TF32 reader."""

import pytest
import torch

from supermimic.scripts.train_utils import setup_device


@pytest.mark.skipif(
  not torch.__version__.startswith("2.9."), reason="2.9 compiler compatibility"
)
def test_setup_device_keeps_legacy_inductor_tf32_reader_usable():
  try:
    setup_device("cpu")
    assert torch.backends.cuda.matmul.allow_tf32
  finally:
    torch.backends.cuda.matmul.fp32_precision = "none"
    torch.backends.cudnn.fp32_precision = "none"
