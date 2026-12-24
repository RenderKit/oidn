#!/usr/bin/env python3
## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

"""Exercise input capture through the public C API (default API namespace).

Usage: python scripts/test_debug_capture.py path/to/OpenImageDenoise.dll
Requires an OIDN_DEBUG_TEMPORAL_CAPTURE=ON build and a supported SYCL device.
Initialize the SYCL runtime environment before running this script.
"""

import ctypes as ct
import io
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import zlib


def load_api(path):
  api = ct.CDLL(str(path))
  p, s, i, f, c = ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_float, ct.c_char_p
  signatures = {
    'NewDevice': (p, [i]), 'CommitDevice': (None, [p]), 'ReleaseDevice': (None, [p]),
    'GetDeviceError': (i, [p, ct.POINTER(c)]), 'SyncDevice': (None, [p]),
    'NewBufferWithStorage': (p, [p, s, i]), 'ReleaseBuffer': (None, [p]),
    'GetBufferData': (p, [p]), 'WriteBufferAsync': (None, [p, s, s, p]),
    'ReadBuffer': (None, [p, s, s, p]), 'NewFilter': (p, [p, c]),
    'SetFilterImage': (None, [p, c, p, i, s, s, s, s, s]),
    'SetSharedFilterImage': (None, [p, c, p, i, s, s, s, s, s]),
    'SetFilterFloat': (None, [p, c, f]), 'SetFilterFloat2': (None, [p, c, f, f]),
    'SetFilterBool': (None, [p, c, ct.c_bool]), 'CommitFilter': (None, [p]),
    'ExecuteFilterAsync': (None, [p]), 'ReleaseFilter': (None, [p]),
  }
  for name, (result, args) in signatures.items():
    fn = getattr(api, 'oidn' + name)
    fn.restype, fn.argtypes = result, args
    setattr(api, name, fn)
  return api


def check(api, device, expected=0):
  message = ct.c_char_p()
  error = api.GetDeviceError(device, ct.byref(message))
  assert error == expected, (error, message.value)


def read_exr(path):
  # Independently decode the capture writer's single-part, ZIP-compressed scanline EXRs.
  def string(file):
    result = bytearray()
    while (value := file.read(1)) != b'\0':
      assert value, 'truncated EXR string'
      result.extend(value)
    return result.decode('ascii')

  file = io.BytesIO(path.read_bytes())
  assert struct.unpack('<II', file.read(8)) == (20000630, 2)
  attributes = {}
  while name := string(file):
    kind = string(file)
    size, = struct.unpack('<I', file.read(4))
    attributes[name] = file.read(size)
  assert attributes['compression'] == b'\x03'  # ZIP, 16 scanlines per chunk
  assert attributes['lineOrder'] == b'\0'
  x0, y0, x1, y1 = struct.unpack('<4i', attributes['dataWindow'])
  assert (x0, y0) == (0, 0)
  w, h = x1 + 1, y1 + 1
  channel_data = io.BytesIO(attributes['channels'])
  channels = []
  while name := string(channel_data):
    pixel_type, linear, xs, ys = struct.unpack('<iB3xii', channel_data.read(16))
    assert pixel_type in (1, 2) and (xs, ys) == (1, 1)
    channels.append((name, 'e' if pixel_type == 1 else 'f'))
  planes = {name: [0.] * (w * h) for name, _ in channels}
  offsets = struct.unpack('<' + 'Q' * ((h + 15) // 16), file.read(8 * ((h + 15) // 16)))
  for offset in offsets:
    file.seek(offset)
    y, size = struct.unpack('<iI', file.read(8))
    rows = min(16, h - y)
    expected_size = rows * w * sum(struct.calcsize(fmt) for _, fmt in channels)
    packed = file.read(size)
    if size < expected_size:
      predicted = bytearray(zlib.decompress(packed))
      for i in range(1, len(predicted)):
        predicted[i] = (predicted[i - 1] + predicted[i] - 128) & 255
      raw = bytearray(expected_size)
      split = (expected_size + 1) // 2
      raw[::2], raw[1::2] = predicted[:split], predicted[split:]
    else:
      raw = packed
    assert len(raw) == expected_size
    data = io.BytesIO(raw)
    for row in range(y, y + rows):
      for name, fmt in channels:
        values = struct.unpack('<' + fmt * w, data.read(w * struct.calcsize(fmt)))
        planes[name][row * w:(row + 1) * w] = values
  order = ['Y'] if len(channels) == 1 else list('RGBA')[:len(channels)]
  assert set(planes) == set(order)
  return w, h, dict(channels), [planes[name][i] for i in range(w * h) for name in order]


# Mixed formats, channel counts, byte offsets, and padded rows in one interleaved buffer.
aovs = [
  ('color', 'col', 4, 'f', 4, 0),
  ('diffuseAlbedo', 'dalb', 258, 'e', 2, 16),
  ('specularAlbedo', 'salb', 257, 'e', 1, 24),
  ('normal', 'nrm', 5, 'f', 3, 32),
  ('roughness', 'rgh', 257, 'e', 1, 48),
  ('depth', 'z', 1, 'f', 1, 56),
  ('motion', 'mvb', 3, 'f', 3, 64),
]


def exposure(t):
  return (t + 1) / 8  # exactly representable in FP16


def pixel(t, a, y, x, c, fmt):
  value = t + a / 16 + y / 128 + x / 4096 + c / 64
  if t == 5 and a == 0 and y == 0 and x == 0:
    value = float('nan') if c == 0 else float('inf')
  return struct.unpack('<' + fmt, struct.pack('<' + fmt, value))[0]


def run_filter(api, device, root, count='4', binding='buffer', executions=6, reset=True,
               dump_error=False, inverted_depth=None, exposure_format=None):
  if count is None:
    os.environ.pop('OIDN_DEBUG_TEMPORAL_CAPTURE', None)
  else:
    os.environ['OIDN_DEBUG_TEMPORAL_CAPTURE'] = count
  existing = set(root.glob('oidn_capture_*'))
  filter = api.NewFilter(device, b'RTViewportTemporalDenoiseUpscale')
  w, h, stride, offset = 17, 9, 96, 64
  row_stride = w * stride + 64
  size = offset + row_stride * h
  buffers = [api.NewBufferWithStorage(device, size, 2)
             for _ in range(len(aovs) + 1 if binding in ('changing', 'resizing') else
                            len(aovs) if binding == 'separate' else 1)]
  output_size = w * 2 * h * 2 * 4 * 4
  output = api.NewBufferWithStorage(device, output_size, 2)
  exposure_buffer = api.NewBufferWithStorage(device, 8, 2)
  for a, (name, _, fmt, _, _, byte_offset) in enumerate(aovs):
    buffer = buffers[a] if binding == 'separate' else buffers[0]
    if binding == 'pointer':
      api.SetSharedFilterImage(filter, name.encode(), api.GetBufferData(buffer), fmt,
                               w, h, offset + byte_offset, stride, row_stride)
    else:
      api.SetFilterImage(filter, name.encode(), buffer, fmt, w, h,
                         offset + byte_offset, stride, row_stride)
  api.SetFilterImage(filter, b'output', output, 4, w * 2, h * 2, 0, 0, 0)
  if inverted_depth is not None:
    api.SetFilterBool(filter, b'hwDepth', True)
    api.SetFilterBool(filter, b'invertedDepth', inverted_depth)
    api.SetFilterFloat(filter, b'cameraNear', 0.25)
    api.SetFilterFloat(filter, b'cameraFar', float('inf'))
  api.CommitFilter(filter)
  if count in ('-1', 'abc', '2junk', '184467440737095516160'):
    check(api, device, 2)  # InvalidArgument
    executions = 0
  else:
    check(api, device)

  uploads = []  # asynchronous writes borrow these buffers until filter release
  for t in range(executions):
    data = bytearray(size)
    for a, (_, _, _, fmt, channels, byte_offset) in enumerate(aovs):
      for y in range(h):
        for x in range(w):
          struct.pack_into('<' + fmt * channels, data,
                           offset + y * row_stride + x * stride + byte_offset,
                           *(pixel(t, a, y, x, c, fmt) for c in range(channels)))
    upload = ct.create_string_buffer(bytes(data))
    uploads.append(upload)
    for buffer in buffers:
      api.WriteBufferAsync(buffer, 0, size, upload)
    if binding in ('changing', 'resizing'):
      separate = t % 2 if binding == 'changing' else t in (1, 2)
      for a, (name, _, fmt, _, _, byte_offset) in enumerate(aovs):
        api.SetFilterImage(filter, name.encode(), buffers[a + 1] if separate else buffers[0],
                           fmt, w, h, offset + byte_offset, stride, row_stride)
    api.SetFilterFloat2(filter, b'jitterOffset', t / 32, -t / 64)
    api.SetFilterFloat2(filter, b'motionScale', 2, -3)
    if inverted_depth is not None:
      api.SetFilterFloat(filter, b'cameraNear', 0.25)
      api.SetFilterFloat(filter, b'cameraFar', 100 if t % 2 else float('inf'))
    if exposure_format is None:
      api.SetFilterFloat(filter, b'exposure', exposure(t))
    else:  # 1x1 image, which has a different value in every frame
      upload = ct.create_string_buffer(struct.pack('<4x' + exposure_format, exposure(t)), 8)
      uploads.append(upload)
      api.WriteBufferAsync(exposure_buffer, 0, 8, upload)
      api.SetFilterImage(filter, b'exposure', exposure_buffer, 257 if exposure_format == 'e' else 1,
                         1, 1, 4, 0, 0)
    if reset and t == 3:
      api.SetFilterBool(filter, b'resetHistory', True)
    api.CommitFilter(filter)
    api.ExecuteFilterAsync(filter)
    check(api, device)
  assert set(root.glob('oidn_capture_*')) == existing, 'dump happened before destruction'
  api.ReleaseFilter(filter)  # deliberately no explicit sync
  api.SyncDevice(device)
  check(api, device, 1 if dump_error else 0)
  check(api, device)
  result = ct.create_string_buffer(output_size)
  if executions:
    api.ReadBuffer(output, 0, output_size, result)
  for buffer in buffers + [output, exposure_buffer]:
    api.ReleaseBuffer(buffer)
  check(api, device)
  return set(root.glob('oidn_capture_*')) - existing, result.raw


def verify(directories, indices, reset=True, inverted_depth=None):
  metadata_files = sorted(path for directory in directories for path in directory.glob('*.json'))
  sequence_indices = {}
  for t in indices:
    sequence_indices.setdefault(2 if reset and t >= 3 else 1, []).append(t)
  sequence_dirs = {}
  captured_indices = []
  for path in metadata_files:
    meta = json.loads(path.read_text())
    camera_planes = {'cameraNear', 'cameraFar'} if inverted_depth is not None else set()
    assert set(meta) == {'exposure', 'jitterOffset', 'motionScale', 'cameraAspectRatio'} | camera_planes
    t = int(path.stem.rsplit('.', 1)[1])
    captured_indices.append(t)
    sequence = 2 if reset and t >= 3 else 1
    sequence_dirs.setdefault(sequence, set()).add(path.parent)
    width = len(str(max(sequence_indices[sequence])))
    assert path.name == f'{path.parent.name}.{t:0{width}d}.json'
    assert meta['exposure'] == exposure(t)
    assert meta['jitterOffset'] == [t / 32, -t / 64]
    assert meta['motionScale'] == [2, -3]
    if camera_planes:  # set only for hardware depth, omitted otherwise
      assert meta['cameraNear'] == 0.25
      assert meta['cameraFar'] == (100 if t % 2 else None)
    assert math.isclose(meta['cameraAspectRatio'], 17 / 9, rel_tol=1e-6)
    base, frame = path.stem.rsplit('.', 1)
    for a, (name, aov, _, fmt, channels, _) in enumerate(aovs):
      if name == 'depth' and inverted_depth is not None:
        aov = 'hwz'
      w, h, output_channels, values = read_exr(path.parent / f'{base}.{aov}.{frame}.exr')
      assert (w, h, len(output_channels)) == (17, 9, channels)
      assert set(output_channels.values()) == {fmt}
      expected = [pixel(t, a, y, x, c, fmt)
                  for y in range(h) for x in range(w) for c in range(channels)]
      if name == 'depth' and inverted_depth is False:
        # Non-inverted hardware depth is saved as reverse-Z hardware depth
        expected = [struct.unpack('<f', struct.pack('<f', 1 - e))[0] for e in expected]
      assert all(v == e or (math.isnan(v) and math.isnan(e))
                 for v, e in zip(values, expected)), (t, aov)
  assert sorted(captured_indices) == list(indices)
  assert len(directories) == len(sequence_dirs)
  assert all(len(paths) == 1 for paths in sequence_dirs.values())


def check_spatial(api, device, root):
  os.environ['OIDN_DEBUG_TEMPORAL_CAPTURE'] = 'invalid but ignored for spatial'
  existing = set(root.glob('oidn_capture_*'))
  filter = api.NewFilter(device, b'RTViewportSpatialDenoise')
  size = 17 * 9 * 3 * 4
  source = api.NewBufferWithStorage(device, size, 1)
  output = api.NewBufferWithStorage(device, size, 2)
  ct.memset(api.GetBufferData(source), 0, size)
  for name in (b'color', b'albedo', b'normal'):
    api.SetFilterImage(filter, name, source, 3, 17, 9, 0, 0, 0)
  api.SetFilterImage(filter, b'output', output, 3, 17, 9, 0, 0, 0)
  api.CommitFilter(filter)
  check(api, device)
  api.ExecuteFilterAsync(filter)
  api.ReleaseFilter(filter)
  check(api, device)
  assert set(root.glob('oidn_capture_*')) == existing
  for buffer in (source, output):
    api.ReleaseBuffer(buffer)


def main():
  library = Path(sys.argv[1]).resolve()
  dll_dirs = []
  if os.name == 'nt':
    dll_dirs.append(os.add_dll_directory(str(library.parent)))
    sycl_ls = shutil.which('sycl-ls')
    if sycl_ls:
      dll_dirs.append(os.add_dll_directory(str(Path(sycl_ls).parent)))
  api = load_api(library)
  device = api.NewDevice(2)  # SYCL
  api.CommitDevice(device)
  check(api, device)
  saved_env = {key: os.environ.get(key) for key in ('OIDN_DEBUG_TEMPORAL_CAPTURE', 'OIDN_DEBUG_TEMPORAL_CAPTURE_PATH')}
  with tempfile.TemporaryDirectory(prefix='capture-test-', dir=library.parent) as temp:
    root = Path(temp).resolve()
    assert root.is_relative_to(library.parent)
    os.environ['OIDN_DEBUG_TEMPORAL_CAPTURE_PATH'] = str(root)
    for disabled in (None, '0'):
      directories, baseline = run_filter(api, device, root, count=disabled)
      assert not directories
    for binding in ('buffer', 'pointer', 'separate'):
      directories, output = run_filter(api, device, root, binding=binding)
      verify(directories, range(2, 6))
      assert output == baseline, 'capture changed filter output'
    for exposure_format in ('f', 'e'):
      directories, output = run_filter(api, device, root, exposure_format=exposure_format)
      verify(directories, range(2, 6))
      assert output == baseline, 'exposure image changed filter output'
    for inverted_depth in (True, False):
      _, hw_baseline = run_filter(api, device, root, count=None, inverted_depth=inverted_depth)
      directories, output = run_filter(api, device, root, inverted_depth=inverted_depth)
      verify(directories, range(2, 6), inverted_depth=inverted_depth)
      assert output == hw_baseline, 'capture changed filter output'
    directories, output = run_filter(api, device, root, binding='changing', count='3')
    verify(directories, range(3, 6))
    assert output == baseline
    directories, _ = run_filter(api, device, root, binding='changing', count='3', executions=2)
    verify(directories, range(2))  # growth preserves the first snapshot
    for count in ('1', '3'):
      directories, output = run_filter(api, device, root, binding='resizing', count=count)
      verify(directories, range(6 - int(count), 6))  # shrinking preserves retained snapshots
      assert output == baseline
    for count, executions in (('1', 6), ('10', 12), ('60', 12)):
      directories, _ = run_filter(api, device, root, count=count, executions=executions)
      verify(directories, range(max(0, executions - int(count)), executions))
    for invalid in ('-1', 'abc', '2junk', '184467440737095516160'):
      directories, _ = run_filter(api, device, root, count=invalid)
      assert not directories
    directories, _ = run_filter(api, device, root, executions=0)
    assert not directories
    check_spatial(api, device, root)
    blocked = root / 'not a directory'
    blocked.write_text('dump failure fixture')
    os.environ['OIDN_DEBUG_TEMPORAL_CAPTURE_PATH'] = str(blocked)
    directories, _ = run_filter(api, device, root, count='1', executions=1, dump_error=True)
    assert not directories
    # Default dump location and unique names across repeated releases.
    os.environ.pop('OIDN_DEBUG_TEMPORAL_CAPTURE_PATH')
    previous_cwd = Path.cwd()
    try:
      os.chdir(root)
      for _ in range(2):
        directories, _ = run_filter(api, device, root, count='1', executions=1)
        assert len(directories) == 1
        verify(directories, range(1))
    finally:
      os.chdir(previous_cwd)
  for key, value in saved_env.items():
    if value is None:
      os.environ.pop(key, None)
    else:
      os.environ[key] = value
  api.ReleaseDevice(device)
  for directory in dll_dirs:
    directory.close()
  print('Capture tests passed: async ring, interleaving, strides, formats, metadata, exposure images, hardware depth, resets, activation, paths, output invariance.')


if __name__ == '__main__':
  main()
