## Copyright 2026 Intel Corporation
## SPDX-License-Identifier: Apache-2.0

# Generates the source file holding the source revision: the git commit hash, abbreviated to 12 characters,
# with a "-dirty" suffix if tracked files have uncommitted changes. Runs in script mode on every build, so
# the revision is never stale, and rewrites the output only if it changes. Outside a git checkout the
# revision is empty.
#
# Input variables: GIT_EXECUTABLE, SOURCE_DIR, INPUT, OUTPUT

set(OIDN_REVISION "")

# The .git check keeps a source tree without one from picking up the revision of an enclosing repository
if(GIT_EXECUTABLE AND EXISTS "${SOURCE_DIR}/.git")
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
    WORKING_DIRECTORY "${SOURCE_DIR}"
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _hash
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )

  if(_result EQUAL 0 AND _hash MATCHES "^[0-9a-f]+$")
    string(SUBSTRING "${_hash}" 0 12 OIDN_REVISION)

    # No optional locks: the build must not write the index. A failed check counts as dirty.
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" --no-optional-locks status --porcelain --untracked-files=no
      WORKING_DIRECTORY "${SOURCE_DIR}"
      RESULT_VARIABLE _result
      OUTPUT_VARIABLE _status
      ERROR_QUIET
    )
    if(NOT _result EQUAL 0 OR NOT _status STREQUAL "")
      string(APPEND OIDN_REVISION "-dirty")
    endif()
  endif()
endif()

configure_file("${INPUT}" "${OUTPUT}" @ONLY)
