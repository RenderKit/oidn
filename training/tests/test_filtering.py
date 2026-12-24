## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from filtering import nearest_resample_unjitter2d


class ResampleTests(unittest.TestCase):
  def test_motion_is_scaled_per_axis(self):
    # 4 x 8 to 8 x 32: twice the rows and four times the columns
    motion = torch.empty(1, 2, 4, 8)
    motion[:, 0] = 3. # x
    motion[:, 1] = 5. # y
    for input_size in [None, torch.tensor([[4, 8]])]:
      with self.subTest(input_size=input_size):
        output, _ = nearest_resample_unjitter2d(motion, None, input_size, (8, 32), scale_xy=True)
        self.assertEqual(tuple(output.shape), (1, 2, 8, 32))
        self.assertTrue(torch.all(output[:, 0] == 3. * 4.))
        self.assertTrue(torch.all(output[:, 1] == 5. * 2.))

  def test_values_are_not_scaled_otherwise(self):
    input = torch.full((1, 2, 4, 8), 3.)
    output, _ = nearest_resample_unjitter2d(input, None, None, (8, 32))
    self.assertTrue(torch.all(output == 3.))


if __name__ == '__main__':
  unittest.main()
