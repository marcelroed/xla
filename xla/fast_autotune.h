/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_FAST_AUTOTUNE_H_
#define XLA_FAST_AUTOTUNE_H_

#include <cstdlib>
#include <string_view>

namespace xla {

// These opt-outs historically accept only the literal value "1".
inline bool EnvVarIsOne(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr && std::string_view(value) == "1";
}

inline bool ReadFastAutotuneEnabled() {
  return !EnvVarIsOne("XLA_DISABLE_FAST_AUTOTUNE");
}

// Hot paths sample the setting once per translation unit. Compiler entry
// points that re-read it for each compilation use ReadFastAutotuneEnabled.
static inline bool FastAutotuneEnabled() {
  static const bool enabled = ReadFastAutotuneEnabled();
  return enabled;
}

}  // namespace xla

#endif  // XLA_FAST_AUTOTUNE_H_
