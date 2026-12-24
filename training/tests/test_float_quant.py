## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantization import FloatQuant


class FloatQuantTests(unittest.TestCase):
  def setUp(self):
    torch.manual_seed(73)
    self.devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    self.quant = FloatQuant(exp_bits=3, mant_bits=4, exp_bias=2)

  def test_exponent_bias(self):
    code = torch.arange(128)
    exp, mant = code >> 4, (code & 15).double()
    for exp_bias in [2, 3, 0, -1]:
      with self.subTest(exp_bias=exp_bias):
        quant = FloatQuant(exp_bits=3, mant_bits=4, exp_bias=exp_bias)
        expected = torch.where(exp > 0, (1. + mant / 16.) * 2.**(exp - exp_bias),
                                        (mant / 16.) * 2.**(1 - exp_bias))
        actual = quant.dequantize(code.to(torch.uint8)).double()
        torch.testing.assert_close(actual, expected, rtol=0., atol=0.)
        self.assertEqual(quant.step_size * quant.inv_step_size, 1.)
        self.assertTrue(torch.equal(quant.quantize(actual.float()), code.to(torch.uint8)))

  def test_e3m4_values(self):
    self.assertEqual(self.quant.step_size, 1. / 32.)
    self.assertEqual(self.quant.inv_step_size, 32.)
    self.assertEqual(self.quant.get_step_size().shape, torch.Size([]))

    values = self.quant.dequantize(torch.arange(256, dtype=torch.uint8))
    torch.testing.assert_close(values[128:], -values[:128], rtol=0., atol=0.) # sign in the top bit
    magnitudes = values[:128]
    self.assertEqual(magnitudes[0].item(), 0.)
    self.assertEqual(magnitudes[127].item(), 62.)
    self.assertTrue(torch.all(magnitudes[1:] > magnitudes[:-1]).item())
    self.assertEqual(torch.unique(values).numel(), 255)

    # The subnormals and the first binade share a step, which then doubles with every binade. The
    # step from the last value of a binade to the next binade is still its own.
    steps = magnitudes[1:] - magnitudes[:-1]
    for exp in range(8):
      actual = steps[16 * exp : 16 * (exp + 1)]
      expected = torch.full_like(actual, 2.**(max(exp, 1) - 1) / 32.)
      torch.testing.assert_close(actual, expected, rtol=0., atol=0.)

  def test_codes_round_trip(self):
    for device in self.devices:
      for exp_bits, mant_bits in [(3, 4), (4, 3), (2, 5), (1, 6), (4, 1), (2, 2)]:
        with self.subTest(device=device, exp_bits=exp_bits, mant_bits=mant_bits):
          quant = FloatQuant(exp_bits=exp_bits, mant_bits=mant_bits, exp_bias=2)
          code = torch.arange(2**(1 + exp_bits + mant_bits), dtype=torch.uint8, device=device)
          self.assertTrue(torch.equal(quant.quantize(quant.dequantize(code)), code))

  def test_rounds_to_nearest_value(self):
    magnitudes = self.quant.dequantize(torch.arange(128, dtype=torch.uint8)).double()
    for device in self.devices:
      for dtype in [torch.float32, torch.float16]:
        with self.subTest(device=device, dtype=dtype):
          x = torch.cat((torch.linspace(-70., 70., 100001), torch.randn(50000) * 4.,
                         magnitudes.float(), (magnitudes[1:] + magnitudes[:-1]).float() / 2.))
          x = x.to(device=device, dtype=dtype)
          actual = self.quant(x)
          self.assertEqual(actual.dtype, dtype)

          # Reference: the nearest value, by exhaustive search in double precision, which is exact. Of
          # two equally near values, the first has the smaller code: a tie goes to the even one.
          x = x.double().cpu()
          dist = (x.abs()[:, None] - magnitudes[None, :]).abs()
          code = dist.argmin(dim=1)
          next_code = (code + 1).clamp(max=127)
          is_tie = (next_code != code) & \
                   (dist.gather(1, next_code[:, None])[:, 0] == dist.gather(1, code[:, None])[:, 0])
          code = torch.where(is_tie & (code % 2 == 1), next_code, code)
          self.assertGreaterEqual(int(is_tie.sum()), 127) # the midpoints
          expected = torch.where(torch.signbit(x), -magnitudes[code], magnitudes[code])
          torch.testing.assert_close(actual.double().cpu(), expected, rtol=0., atol=0.)

  def test_saturates(self):
    for device in self.devices:
      with self.subTest(device=device):
        x = torch.tensor([62., 63., 1e6, float('inf'), -62., -63., -1e6, float('-inf')], device=device)
        expected = torch.tensor([62.] * 4 + [-62.] * 4, device=device)
        torch.testing.assert_close(self.quant(x), expected, rtol=0., atol=0.)

  def test_rejects_unsupported_formats(self):
    # Too few or too many bits for a byte, or magnitudes too large for a 32-bit integer
    for exp_bits, mant_bits in [(0, 4), (3, 0), (4, 4), (5, 2)]:
      with self.subTest(exp_bits=exp_bits, mant_bits=mant_bits):
        with self.assertRaises(ValueError):
          FloatQuant(exp_bits=exp_bits, mant_bits=mant_bits, exp_bias=0)


if __name__ == '__main__':
  unittest.main()
