// Copyright 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common/platform.h"

OIDN_NAMESPACE_BEGIN

  // Returns the abbreviated source revision (commit hash) the library was built from, with a "-dirty"
  // suffix for uncommitted changes, or an empty string if unknown
  std::string getRevision();

OIDN_NAMESPACE_END
