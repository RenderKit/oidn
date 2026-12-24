#!/usr/bin/env python3

## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import os

from config import *
from util import *
from dataset import *
from image import *

def main():
  # Parse the command line arguments
  cfg = parse_args(description='Converts a feature image to a different image format.')

  # Load the input image
  image, _ = load_image(cfg.input)

  # Get the tonemap exposure from the command line or the metadata of the image if it exists
  if cfg.exposure is not None:
    tonemap_exposure = cfg.exposure
  else:
    metadata = load_image_metadata(get_image_name_from_filename(cfg.input))
    tonemap_exposure = metadata.get('exposure', 1.)

  # Transform the image
  input_aov  = get_aov_from_filename(cfg.input)
  output_aov = get_aov_from_filename(cfg.output)
  image = transform_aov(image, input_aov, output_aov, tonemap_exposure)

  # Save the image
  save_image(cfg.output, image)

if __name__ == '__main__':
  main()