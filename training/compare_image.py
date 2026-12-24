#!/usr/bin/env python3

## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

from config import *
from util import *
from dataset import *
from image import *
from color import *

def main():
  # Parse the command line arguments
  cfg = parse_args(description='Compares two AOV images using the specified quality metrics.')

  # Load the images
  image1, _ = load_image(cfg.input[0])
  image2, _ = load_image(cfg.input[1])

  aov1 = get_aov_from_filename(cfg.input[0])
  aov2 = get_aov_from_filename(cfg.input[1])
  if aov1 != aov2:
    error('cannot compare different AOVs')

  # Get the tonemap exposure from the command line or the metadata of the first image if it exists
  if cfg.exposure is not None:
    tonemap_exposure = cfg.exposure
  else:
    metadata = load_image_metadata(get_image_name_from_filename(cfg.input[0]))
    tonemap_exposure = metadata.get('exposure', 1.)

  # Transform the images to sRGB
  image1 = transform_aov(image1, aov1, 'srgb', tonemap_exposure)
  image2 = transform_aov(image2, aov2, 'srgb', tonemap_exposure)

  # Compute the metrics
  metric_str = ''
  for metric in cfg.metric:
    value = compare_images(image1.unsqueeze(0), image2.unsqueeze(0), metric)
    if metric_str:
      metric_str += ', '
    metric_str += '%s = %.4f' % (metric, value)
  if metric_str:
    print(metric_str)

if __name__ == '__main__':
  main()