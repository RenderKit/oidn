## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

# Packages are ZIP archives in a dataset whose files are seen as if they were extracted next to
# the archive. They store files without directories. A dataset can mix packages and extracted
# files freely, an extracted file takes the place of a packaged one of the same path, and how
# the files of a directory are grouped into packages does not matter.

import os
import struct
import zipfile
import tempfile
import contextlib
import threading
from fnmatch import fnmatch
from functools import lru_cache

PACKAGE_EXT = '.zip'

# Returns the files in the packages of a directory as a dict from their names to their packages
# and ZIP entries, given the names of the files in the directory
def _index_packages(dir, filenames):
  files = {}
  for filename in sorted(filenames):
    if not filename.lower().endswith(PACKAGE_EXT):
      continue
    package = os.path.join(dir, filename)
    try:
      with zipfile.ZipFile(package) as archive:
        infos = archive.infolist()
    except zipfile.BadZipFile as e:
      raise zipfile.BadZipFile(f'invalid package "{package}": {e}') from e
    for info in infos:
      if '/' in info.filename:
        raise ValueError(f'package with directories: "{package}"')
      if info.filename in files:
        raise ValueError(f'"{info.filename}" is in packages "{files[info.filename][0]}" and "{package}"')
      files[info.filename] = (package, info.header_offset, info.file_size, info.compress_type)
  return files

# The packaged files of the directories that were used last, which are mostly the same ones
@lru_cache(maxsize=128)
def _get_packaged_files(dir):
  try:
    with os.scandir(dir) as entries:
      filenames = [entry.name for entry in entries if not entry.is_dir()]
  except (FileNotFoundError, NotADirectoryError):
    return {}
  return _index_packages(dir, filenames)

# Returns the package and ZIP entry of a packaged file, or None
def _find_packaged_file(path):
  dir, name = os.path.split(os.path.abspath(path))
  return _get_packaged_files(dir).get(name)

# Returns the offset of the data of a stored file, which follows its local header, whose name
# and extra field have their own lengths
def _get_data_offset(f, path, package, offset):
  f.seek(offset)
  header = f.read(30)
  if len(header) != 30 or header[:4] != b'PK\x03\x04':
    raise zipfile.BadZipFile(f'invalid local header of "{path}" in "{package}"')
  name_size, extra_size = struct.unpack('<HH', header[26:30])
  return offset + 30 + name_size + extra_size

# Reads the data of a packaged file
def _read_packaged_file(path, entry):
  package, offset, size, compress_type = entry
  if compress_type != zipfile.ZIP_STORED:
    with zipfile.ZipFile(package) as archive:
      return archive.read(os.path.basename(path))
  with open(package, 'rb') as f:
    f.seek(_get_data_offset(f, path, package, offset))
    data = f.read(size)
  if len(data) != size:
    raise zipfile.BadZipFile(f'truncated "{path}" in "{package}"')
  return data

# The file in memory of each thread of the process, into which the kernel copies a packaged
# file directly from the page cache, reusing its pages
_memory_files = threading.local()

def _get_memory_file():
  pid, fd = getattr(_memory_files, 'file', (None, None))
  if pid != os.getpid(): # not inherited across fork, whose processes would share it
    fd = os.memfd_create('package', os.MFD_CLOEXEC)
    _memory_files.file = (os.getpid(), fd)
  return fd

# Copies a packaged file into a file in memory, and returns its path
def _copy_to_memory_file(fd, path, entry):
  package, offset, size, compress_type = entry
  os.lseek(fd, 0, os.SEEK_SET)
  if compress_type != zipfile.ZIP_STORED:
    data = memoryview(_read_packaged_file(path, entry))
    while data:
      data = data[os.write(fd, data):]
  else:
    with open(package, 'rb') as f:
      position, left = _get_data_offset(f, path, package, offset), size
      while left:
        sent = os.sendfile(fd, f.fileno(), position, left)
        if sent == 0:
          raise zipfile.BadZipFile(f'truncated "{path}" in "{package}"')
        position += sent
        left -= sent
  os.ftruncate(fd, size)
  return f'/proc/self/fd/{fd}'

# Returns whether a file exists, extracted or packaged
def isfile(path):
  return os.path.isfile(path) or _find_packaged_file(path) is not None

# Reads the data of a file, extracted or packaged
def read_file(path):
  try:
    with open(path, 'rb') as f:
      return f.read()
  except FileNotFoundError:
    entry = _find_packaged_file(path)
    if entry is None:
      raise
    return _read_packaged_file(path, entry)

# Returns a directory and its subdirectories, except the hidden ones
def find_dirs(dir):
  dirs = []
  for root, dirnames, _ in os.walk(dir, followlinks=True):
    dirnames[:] = [d for d in dirnames if not d.startswith('.')]
    dirs.append(root)
  return dirs

# Returns the names of the files in a directory, extracted or packaged, that match a pattern
def list_files(dir, pattern):
  with os.scandir(dir) as entries:
    extracted = {entry.name for entry in entries if not entry.is_dir()}
  packaged = _get_packaged_files(os.path.abspath(dir))
  return [name for name in sorted(extracted | packaged.keys())
          if not name.startswith('.') and fnmatch(name, pattern)]

# Returns the paths of the files in a directory and its subdirectories, extracted or packaged,
# whose names match a pattern, like glob(os.path.join(dir, '**', pattern), recursive=True)
def find_files(dir, pattern):
  return [os.path.join(subdir, name) for subdir in find_dirs(dir) for name in list_files(subdir, pattern)]

# Provides a path in the file system for the data of a file, extracted or packaged, for
# libraries that read files by their paths, until the context ends. A packaged file is copied
# into memory, into the file in memory of the thread unless it is in use.
@contextlib.contextmanager
def local_path(path):
  if os.path.isfile(path):
    yield path
    return
  entry = _find_packaged_file(path)
  if entry is None:
    yield path # not found, which the reader reports
  elif hasattr(os, 'memfd_create'):
    reused = not getattr(_memory_files, 'in_use', False)
    fd = _get_memory_file() if reused else os.memfd_create('package', os.MFD_CLOEXEC)
    _memory_files.in_use = True
    try:
      yield _copy_to_memory_file(fd, path, entry)
    finally:
      if reused:
        _memory_files.in_use = False
      else:
        os.close(fd)
  else:
    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(path)[1], delete=False) as f:
      f.write(_read_packaged_file(path, entry))
    try:
      yield f.name
    finally:
      os.remove(f.name)
