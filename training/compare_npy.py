#!/usr/bin/env python3

## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import argparse
import sys
import numpy as np

def error(*args):
  print('Error:', *args)
  sys.exit(1)

def load_npy(filename):
  try:
    return np.load(filename)
  except Exception as e:
    error('failed to load "%s": %s' % (filename, e))

def main():
  parser = argparse.ArgumentParser(
    description='Compares two NumPy arrays and prints the error.')
  parser.add_argument('input', type=str, nargs=2,
                      help='input .npy files')
  cfg = parser.parse_args()

  array1 = load_npy(cfg.input[0])
  array2 = load_npy(cfg.input[1])

  if array1.shape != array2.shape:
    error('shape mismatch: %s vs %s' % (array1.shape, array2.shape))

  if array1.dtype != array2.dtype:
    error('data type mismatch: %s vs %s' % (array1.dtype, array2.dtype))

  array1 = array1.astype(np.float64)
  array2 = array2.astype(np.float64)

  abs_error = np.abs(array2 - array1)
  rmse = np.sqrt(np.mean((array2 - array1) ** 2, dtype=np.float64))
  mae = np.max(abs_error)
  rel_error = abs_error / (np.abs(array2) + np.abs(array1) + 0.01)
  smape = np.mean(rel_error, dtype=np.float64)
  print('RMSE  = %.8g' % rmse)
  print('MAE   = %.8g' % mae)
  print('SMAPE = %.8g' % smape)

if __name__ == '__main__':
  main()
