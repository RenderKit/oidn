## Copyright 2018 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

import torch
import struct
import zstandard
import os
import math
import ctypes
import multiprocessing as mp

from util import round_down, round_up

# Tensor Archive (TZA) file format
VERSION = (3, 0)
_MAGIC = 0x41D7

# Sentinel "data type" for packed signed 4-bit integers (values in [-8, 7]).
# torch has no native int4 type, so such tensors are passed to/from the archive as int8
# and stored packed two-per-byte. The class object itself is used as a unique, picklable marker.
class int4:
  pass

# Packs a tensor of signed 4-bit values (in [-8, 7]) into bytes, two values per byte.
# Elements are taken in C-contiguous order; the even-indexed element goes into the low nibble
# and the odd-indexed element into the high nibble (two's complement). If the number of elements
# is odd, the final high nibble is zero-padded.
def _pack_int4(tensor):
  x = tensor.detach().cpu().contiguous().to(torch.int64).reshape(-1)
  if x.numel() % 2 != 0:
    x = torch.cat((x, x.new_zeros(1)))
  nibbles = x & 0xF
  return (nibbles[0::2] | (nibbles[1::2] << 4)).to(torch.uint8)

# Unpacks bytes produced by _pack_int4 back into an int8 tensor of the given shape.
def _unpack_int4(data, shape):
  if isinstance(data, torch.Tensor):
    packed = data
  else:
    packed = torch.frombuffer(bytearray(data), dtype=torch.uint8)
  lo = packed & 0xF
  hi = (packed >> 4) & 0xF
  nibbles = torch.stack((lo, hi), dim=1).reshape(-1).to(torch.int8)
  nibbles = torch.where(nibbles >= 8, nibbles - 16, nibbles).to(torch.int8) # sign-extend
  numel = 1
  for dim in shape:
    numel *= dim
  return nibbles[:numel].reshape(shape)

# Base class for writing tensors to a TZA file
class _WriterBase(object):
  def __init__(self):
    # We will lazily initialize the compression context
    self._cctx = None

  def __enter__(self):
    return self

  def __exit__(self, type, value, tb):
    self.close()

  # Encodes tensor data
  def _encode_data(self, tensor, dtype, compressed):
    if dtype is int4:
      tensor = _pack_int4(tensor)
    data = tensor.cpu().contiguous().numpy().tobytes()
    if compressed:
      if self._cctx is None:
        self._cctx = zstandard.ZstdCompressor(level=3)
      return self._cctx.compress(data)
    else:
      return data

  def _submit_write(self, name, shape, layout, dtype, compressed, data):
    raise NotImplementedError('subclass must implement _submit_write')

  # Writes a tensor to the file
  # The data type is inferred from the tensor unless overridden via dtype (e.g. tza.int4, which
  # stores a [-8, 7] int8 tensor packed two values per byte).
  def write(self, name, tensor, layout, compressed=False, dtype=None):
    shape = tensor.shape
    ndims = len(shape)
    if len(layout) != ndims:
      raise ValueError('invalid tensor layout')
    if dtype is None:
      dtype = tensor.dtype
    data = self._encode_data(tensor, dtype, compressed)
    self._submit_write(name, shape, layout, dtype, compressed, data)

  # Closes the file
  def close(self):
    pass

# Writes tensors to a TZA file
class Writer(_WriterBase):
  # Creates a new file
  def __init__(self, filename):
    super().__init__()
    self._table = []
    self._file = open(filename, 'wb')
    self._write_header()

  # Encodes data type
  def _encode_dtype(self, dtype):
    if dtype == torch.float32:
      return 'f'
    elif dtype == torch.float16:
      return 'h'
    elif dtype == torch.int8:
      return 'b'
    elif dtype == torch.uint8:
      return 'B'
    elif dtype is int4:
      return 'n'
    else:
      raise ValueError('unsupported tensor data type')

  # Encodes compression method
  def _encode_compression(self, compressed):
    if compressed:
      return 'z'
    else:
      return '\0'

  def _write_uint8(self, x):
    self._file.write(struct.pack('B', x))

  def _write_uint16(self, x):
    self._file.write(struct.pack('H', x))

  def _write_uint32(self, x):
    self._file.write(struct.pack('I', x))

  def _write_uint64(self, x):
    self._file.write(struct.pack('Q', x))

  # Writes a raw byte string (without length) to the file
  def _write_raw_str(self, str):
    self._file.write(str.encode(encoding='ascii'))

  # Writes an UTF-8 string to the file
  def _write_str(self, str):
    data = str.encode()
    self._write_uint16(len(data))
    self._file.write(data)

  # Writes padding to the file
  def _write_pad(self, alignment=64):
    offset = self._file.tell()
    pad = (offset + alignment - 1) // alignment * alignment - offset
    for _ in range(pad):
      self._write_uint8(0)

  # Writes the header to the file
  def _write_header(self):
    self._write_uint16(_MAGIC)
    self._write_uint8(VERSION[0])
    self._write_uint8(VERSION[1])
    self._write_uint64(0) # placeholder for the table offset

  # Writes the table to the file
  def _write_table(self):
    self._write_pad()
    table_offset = self._file.tell()
    self._write_uint32(len(self._table))

    for name, shape, layout, dtype, compressed, offset, size in self._table:
      self._write_str(name)
      ndims = len(shape)
      self._write_uint8(ndims)
      for dim in shape:
        self._write_uint32(dim)
      self._write_raw_str(layout)
      self._write_raw_str(self._encode_dtype(dtype))
      self._write_raw_str(self._encode_compression(compressed))
      self._write_uint64(offset)
      self._write_uint64(size)

    self._file.seek(4) # skip magic and version
    self._write_uint64(table_offset)

  def _write(self, name, shape, layout, dtype, compressed, data):
    if not compressed:
      self._write_pad()
    offset = self._file.tell()
    self._file.write(data)
    self._table.append((name, shape, layout, dtype, compressed, offset, len(data)))

  def _submit_write(self, name, shape, layout, dtype, compressed, data):
    self._write(name, shape, layout, dtype, compressed, data)

  def close(self):
    self._write_table()
    self._file.close()
    self._file = None

# Proxy for MultiprocessWriter that can be passed to other processes
class MultiprocessWriterProxy(_WriterBase):
  def __init__(self, queue):
    super().__init__()
    self._queue = queue

  def _submit_write(self, name, shape, layout, dtype, compressed, data):
    # Submit the write to the worker process
    self._queue.put((name, shape, layout, dtype, compressed, data))

# Worker function for MultiprocessWriter
def _multiprocess_writer_worker(queue, filename):
  writer = Writer(filename)
  while True:
    item = queue.get()
    if item is None:
      break
    writer._write(*item)
    queue.task_done()
  writer.close()

# Writes tensors to a TZA file from multiple processes
# This object cannot be passed to other processes, call get_proxy() to get a proxy object
class MultiprocessWriter(_WriterBase):
  # Creates a new file
  def __init__(self, filename, max_workers=None, manager=None):
    super().__init__()
    if max_workers is None:
      max_workers = os.cpu_count()
    if manager is None:
      manager = mp.Manager()
    self._queue = manager.Queue(maxsize=max_workers * 2)
    self._writer_process = mp.Process(target=_multiprocess_writer_worker, args=(self._queue, filename))
    self._writer_process.start()

  def close(self):
    # Signal the writer process to stop
    self._queue.put(None)
    self._writer_process.join()

  def _submit_write(self, name, shape, layout, dtype, compressed, data):
    # Submit the write to the writer process
    self._queue.put((name, shape, layout, dtype, compressed, data))

  def get_proxy(self):
    return MultiprocessWriterProxy(self._queue)

# Reads tensors from a TZA file, given their indices in the table of contents. The table is kept without
# the names in a shared tensor, which copies of the reader in other processes (e.g. DataLoader workers)
# share instead of duplicating it, and get_indices() reads the names from the file on request.
class Reader(object):
  # Opens a file
  def __init__(self, filename, direct_io=False):
    self.filename = filename
    self._dio = direct_io

    # Read the header and the table of contents: the distinct descriptors of the tensors (shape, layout,
    # data type, compression), which are few in practice, and the offset, size and descriptor index of
    # each tensor
    with open(filename, 'rb') as file:
      self._read_header(file)
      desc_indices = {}
      entries = []
      for _, *desc, offset, size in self._read_table(file):
        entries.append((offset, size, desc_indices.setdefault(tuple(desc), len(desc_indices))))
    self._descs   = list(desc_indices)
    self._entries = torch.tensor(entries, dtype=torch.int64).reshape(-1, 3).share_memory_()

    # We will lazily open the file, keeping the object serializable (for multiprocessing), and initialize
    # the decompression context
    self._file = None
    self._dctx = None

  # Returns the number of stored tensors
  def __len__(self):
    return len(self._entries)

  # Returns the indices of the stored tensors by name, read from the file, in which the names must be unique
  def get_indices(self):
    with open(self.filename, 'rb') as file:
      indices = {name: index for index, (name, *_) in enumerate(self._read_table(file))}
    if len(indices) != len(self._entries):
      raise ValueError('tensor names are not unique')
    return indices

  # Returns the shapes of the tensors with the specified indices, without reading their data
  def get_shapes(self, indices):
    return [self._descs[desc_index][0] for desc_index in self._entries[indices, 2].tolist()]

  # Returns a (tensor, layout) tuple given the index of a tensor
  def __getitem__(self, index):
    # Look up the requested tensor in the table
    offset, size, desc_index = self._entries[index].tolist()
    shape, layout, dtype, compressed = self._descs[desc_index]

    # The size of the stored data must match the shape and data type before any buffer is allocated
    numel = math.prod(shape)
    data_size = (numel + 1) // 2 if dtype is int4 else numel * dtype.itemsize
    if not compressed and size != data_size:
      raise IOError('invalid tensor data size')

    # Read the tensor data from the file
    if self._dio:
      # Use direct I/O to bypass file system buffering
      # This may be much faster than regular cached I/O when training with a dataset larger than
      # memory stored on an NVMe drive
      if self._file is None:
        self._file = os.open(self.filename, os.O_RDONLY | os.O_DIRECT)
        self._dio_offset_align = 512 # FIXME: query stx_dio_read_offset_align
        self._dio_mem_align = self._dio_offset_align # FIXME: query stx_dio_mem_align

      # Compute the aligned read offset and size
      aligned_offset = round_down(offset, self._dio_offset_align)
      offset_pad = offset - aligned_offset
      aligned_size = round_up(offset_pad + size, self._dio_offset_align)

      # Allocate an aligned buffer for the data
      buffer = bytearray(aligned_size + self._dio_mem_align - 1)
      buffer_addr = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
      buffer_pad = (-buffer_addr) % self._dio_mem_align
      buffer = memoryview(buffer)[buffer_pad : buffer_pad + aligned_size]

      # Read the aligned data and discard the paddings
      if os.preadv(self._file, [buffer], aligned_offset) < offset_pad + size:
        raise IOError('failed to read tensor data from file')
      data = buffer[offset_pad : offset_pad + size]
    else:
      if self._file is None:
        self._file = open(self.filename, 'rb', buffering=0)
      self._file.seek(offset)
      data = self._file.read(size)
      if len(data) < size:
        raise IOError('failed to read tensor data from file')

    # Decompress the data if needed, directly into an uninitialized writable tensor buffer (avoiding
    # NumPy allocations, whose madvise(MADV_HUGEPAGE) can stall in kernel compaction under memory
    # pressure)
    if compressed:
      if self._dctx is None:
        self._dctx = zstandard.ZstdDecompressor()
      content_size = zstandard.frame_content_size(data)
      if content_size != data_size:
        raise IOError('invalid decompressed tensor data size')
      buffer = torch.empty(content_size, dtype=torch.uint8)
      with self._dctx.stream_reader(data) as reader:
        if reader.readinto(buffer.numpy()) < content_size:
          raise IOError('failed to decompress tensor data')
      data = buffer

    if dtype is int4:
      tensor = _unpack_int4(data, shape)
    elif compressed:
      tensor = data.view(dtype).reshape(shape)
    else:
      tensor = torch.frombuffer(bytearray(data), dtype=dtype).reshape(shape)

    # Return the tensor and its layout
    return tensor, layout

  # Decodes data type
  def _decode_dtype(self, dtype):
    if dtype == 'f':
      return torch.float32
    elif dtype == 'h':
      return torch.float16
    elif dtype == 'b':
      return torch.int8
    elif dtype == 'B':
      return torch.uint8
    elif dtype == 'n':
      return int4
    else:
      raise ValueError('unsupported tensor data type')

  # Decodes compression method
  def _decode_compression(self, compression):
    if compression == 'z':
      return True
    elif compression == '\0':
      return False
    else:
      raise ValueError('unsupported tensor compression')

  def _read_uint8(self, file):
    return struct.unpack('B', file.read(1))[0]

  def _read_uint16(self, file):
    return struct.unpack('H', file.read(2))[0]

  def _read_uint32(self, file):
    return struct.unpack('I', file.read(4))[0]

  def _read_uint64(self, file):
    return struct.unpack('Q', file.read(8))[0]

  # Reads a raw byte string (without length) from the file
  def _read_raw_str(self, file, size):
    return file.read(size).decode(encoding='ascii')

  # Reads an UTF-8 string from the file
  def _read_str(self, file):
    n = self._read_uint16(file)
    data = file.read(n)
    return data.decode()

  # Reads the header from the file
  def _read_header(self, file):
    magic = self._read_uint16(file)
    if magic != _MAGIC:
      raise ValueError('invalid tensor format')
    self._version = (self._read_uint8(file), self._read_uint8(file))
    if self._version[0] != VERSION[0]:
      raise ValueError('unsupported tensor format version')
    self._table_offset = self._read_uint64(file)

  # Reads the table from the file, yielding the (name, shape, layout, dtype, compressed, offset, size)
  # entry of each tensor
  def _read_table(self, file):
    file_size = os.fstat(file.fileno()).st_size
    file.seek(self._table_offset)
    num_tensors = self._read_uint32(file)

    for _ in range(num_tensors):
      name   = self._read_str(file)
      ndims  = self._read_uint8(file)
      shape  = tuple(self._read_uint32(file) for _ in range(ndims))
      layout = self._read_raw_str(file, ndims)
      dtype  = self._decode_dtype(self._read_raw_str(file, 1))
      compressed = self._decode_compression(self._read_raw_str(file, 1))
      offset = self._read_uint64(file)
      size   = self._read_uint64(file)
      if offset + size > file_size:
        raise ValueError('invalid tensor data offset or size')

      yield name, shape, layout, dtype, compressed, offset, size
