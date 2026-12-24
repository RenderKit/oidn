## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import contextlib
import io
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export
import geometry
import model
import tza


class ExportConstantsTests(unittest.TestCase):
  def setUp(self):
    # The archive reader keeps its file open
    warnings.filterwarnings('ignore', message=r'unclosed file .*\.tza', category=ResourceWarning)

  # Exports the constants of a model into a file, and returns its reader
  def export_constants(self, kpunet, filename):
    with tza.Writer(filename) as output_file, torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
      export.export_constants(output_file, kpunet.eval())
    return tza.Reader(filename)

  def test_temporal_model_exports_its_constants(self):
    # One-element FP32 tensors: the accumulation scale, and the threshold of the input disocclusion mask
    with tempfile.TemporaryDirectory() as dir:
      kpunet = model.KPUNet({'col', 'z', 'mvzb'}, lambda x: x, num_timesteps=32)
      constants = self.export_constants(kpunet, os.path.join(dir, 'constants.tza'))
      self.assertEqual(len(constants), 2)
      expected = {'accum_scale':            torch.tensor(kpunet.accum_scale),
                  'disocclusion_threshold': torch.tensor(geometry.DISOCCLUSION_THRESHOLD)}
      indices = constants.get_indices()
      for name, value in expected.items():
        tensor, layout = constants[indices[name]]
        self.assertEqual((tensor.dtype, tuple(tensor.shape), layout), (torch.float32, (1,), 'x'), name)
        self.assertEqual(tensor.item(), value.item(), name)

  def test_exporting_is_pure(self):
    with tempfile.TemporaryDirectory() as dir:
      kpunet = model.KPUNet({'col', 'z', 'mvzb'}, lambda x: x, num_timesteps=32)
      filenames = [os.path.join(dir, name) for name in ['a.tza', 'b.tza']]
      for filename in filenames:
        self.export_constants(kpunet, filename)
      self.assertEqual(Path(filenames[0]).read_bytes(), Path(filenames[1]).read_bytes())

  def test_spatial_model_has_no_constants(self):
    with tempfile.TemporaryDirectory() as dir:
      kpunet = model.KPUNet({'col'}, lambda x: x)
      self.assertEqual(len(self.export_constants(kpunet, os.path.join(dir, 'constants.tza'))), 0)


if __name__ == '__main__':
  unittest.main()
