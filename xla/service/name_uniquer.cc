/* Copyright 2017 The OpenXLA Authors.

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

#include "xla/service/name_uniquer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "tsl/platform/logging.h"
#include "xla/primitive_util.h"
#include "xla/types.h"

namespace xla {

namespace {

constexpr std::array<bool, 256> MakeAllowedCharTable() {
  std::array<bool, 256> table{};
  for (int c = '0'; c <= '9'; ++c) table[c] = true;
  for (int c = 'A'; c <= 'Z'; ++c) table[c] = true;
  for (int c = 'a'; c <= 'z'; ++c) table[c] = true;
  table[static_cast<unsigned char>('_')] = true;
  table[static_cast<unsigned char>('.')] = true;
  table[static_cast<unsigned char>('-')] = true;
  return table;
}

constexpr std::array<bool, 256> MakeFirstCharAllowedTable() {
  std::array<bool, 256> table{};
  for (int c = 'A'; c <= 'Z'; ++c) table[c] = true;
  for (int c = 'a'; c <= 'z'; ++c) table[c] = true;
  table[static_cast<unsigned char>('_')] = true;
  return table;
}

constexpr std::array<bool, 256> kAllowedChar = MakeAllowedCharTable();
constexpr std::array<bool, 256> kFirstCharAllowed = MakeFirstCharAllowedTable();

bool IsAllowed(char character) {
  return kAllowedChar[static_cast<unsigned char>(character)];
}

// Fast negative filter for HLO primitive type keyword names (excluding "tuple"
// and "buffer") built dynamically from PrimitiveType_ARRAYSIZE so it never
// misses newly added types while avoiding a flat_hash_map lookup on >99.9% of
// instruction names.
struct PrimitiveTypeFilter {
  uint32_t len_mask_by_first_char[26] = {};
  bool valid_second_char[256] = {};
  bool valid_last_char[256] = {};
  size_t max_len = 0;
  bool has_unfiltered = false;

  PrimitiveTypeFilter() {
    auto add = [&](absl::string_view s) {
      if (s == "tuple" || s == "buffer") {
        return;
      }
      if (s.size() < 2 || s.size() >= 32 || s[0] < 'a' || s[0] > 'z') {
        has_unfiltered = true;
        return;
      }
      len_mask_by_first_char[s[0] - 'a'] |= (uint32_t{1} << s.size());
      valid_second_char[static_cast<unsigned char>(s[1])] = true;
      valid_last_char[static_cast<unsigned char>(s.back())] = true;
      if (s.size() > max_len) {
        max_len = s.size();
      }
    };
    for (int i = 0; i < PrimitiveType_ARRAYSIZE; ++i) {
      if (PrimitiveType_IsValid(i) && i != PRIMITIVE_TYPE_INVALID) {
        add(primitive_util::LowercasePrimitiveTypeName(
            static_cast<PrimitiveType>(i)));
      }
    }
    add("opaque");
  }
};

bool IsKeywordPrimitiveTypeName(absl::string_view name) {
  static const PrimitiveTypeFilter* const filter = new PrimitiveTypeFilter();
  if (!filter->has_unfiltered) {
    const size_t len = name.size();
    if (len < 2 || len > filter->max_len) {
      return false;
    }
    const unsigned char first = static_cast<unsigned char>(name[0]);
    if (first < 'a' || first > 'z') {
      return false;
    }
    if ((filter->len_mask_by_first_char[first - 'a'] &
         (uint32_t{1} << len)) == 0) {
      return false;
    }
    if (!filter->valid_second_char[static_cast<unsigned char>(name[1])] ||
        !filter->valid_last_char[static_cast<unsigned char>(name.back())]) {
      return false;
    }
  }
  return primitive_util::IsPrimitiveTypeName(name) && name != "tuple" &&
         name != "buffer";
}

bool HasDisallowedDoubleUnderscorePrefix(absl::string_view name) {
  return name.size() >= 2 && name[0] == '_' && name[1] == '_' &&
         !absl::StartsWith(name, "__xla_");
}

bool IsAlreadySanitized(absl::string_view name) {
  if (name.empty()) {
    return false;
  }
  if (!kFirstCharAllowed[static_cast<unsigned char>(name[0])]) {
    return false;
  }
  const char* data = name.data();
  const size_t size = name.size();
  for (size_t i = 1; i < size; ++i) {
    if (!kAllowedChar[static_cast<unsigned char>(data[i])]) {
      return false;
    }
  }
  if (HasDisallowedDoubleUnderscorePrefix(name)) {
    return false;
  }
  if (IsKeywordPrimitiveTypeName(name)) {
    return false;
  }
  return true;
}

std::string SanitizeIntoString(absl::string_view name) {
  std::string result(name);
  if (!kFirstCharAllowed[static_cast<unsigned char>(result[0])]) {
    result[0] = '_';
  }
  for (size_t i = 1, iter_limit = result.length(); i < iter_limit; ++i) {
    if (!kAllowedChar[static_cast<unsigned char>(result[i])]) {
      result[i] = '_';
    }
  }

  // HLO primitive type names (with the exception of 'tuple' and 'buffer') are
  // keywords in the HLO text representation and cannot be names, so append an
  // underscore if the name is a primitive type.
  if (IsKeywordPrimitiveTypeName(result)) {
    result += "_";
  }

  if (HasDisallowedDoubleUnderscorePrefix(result)) {
    // Morph name prefix __ that is not __xla_, to avoid using name prefixes
    // reserved by the backends, such as __llvm_retpoline_ reserved by the LLVM
    // x86 backend.
    result[0] = 'a';
  }

  return result;
}

}  // namespace

NameUniquer::NameUniquer(const std::string& separator) {
  for (char c : separator) {
    CHECK(IsAllowed(c)) << "separator should comprises allowed characters only";
  }
  separator_ = separator;
}

/*static*/ std::string NameUniquer::GetSanitizedName(absl::string_view name) {
  if (name.empty()) {
    return "";
  }
  if (IsAlreadySanitized(name)) {
    return std::string(name);
  }
  return SanitizeIntoString(name);
}

std::string NameUniquer::GetUniqueName(absl::string_view prefix) {
  const absl::string_view input =
      prefix.empty() ? absl::string_view("name") : prefix;
  std::string sanitized_buf;
  absl::string_view root_view = input;
  if (!IsAlreadySanitized(input)) {
    sanitized_buf = SanitizeIntoString(input);
    root_view = sanitized_buf;
  }

  // Strip away numeric suffix (if any). Only recognize separator if it is in
  // the middle of the name.
  bool has_numeric_suffix = false;
  int64_t numeric_suffix = 0;
  const size_t separator_index = separator_.size() == 1
                                     ? root_view.rfind(separator_[0])
                                     : root_view.rfind(separator_);
  if (separator_index != absl::string_view::npos && (separator_index > 0) &&
      (separator_index < root_view.size() - separator_.size())) {
    absl::string_view after_suffix =
        root_view.substr(separator_index + separator_.size());
    if (absl::SimpleAtoi(after_suffix, &numeric_suffix)) {
      has_numeric_suffix = true;
      // Remove numeric suffix from root.
      root_view = root_view.substr(0, separator_index);
    } else {
      // absl::SimpleAtoi may modify numeric_suffix even if it returns false.
      numeric_suffix = 0;
    }
  }

  SequentialIdGenerator& id_generator =
      generated_names_.try_emplace(root_view).first->second;
  numeric_suffix = id_generator.RegisterId(numeric_suffix);
  if (numeric_suffix == 0) {
    if (has_numeric_suffix) {
      return absl::StrCat(root_view, separator_, 0);
    }
    return sanitized_buf.empty() ? std::string(root_view)
                                 : std::move(sanitized_buf);
  }
  return absl::StrCat(root_view, separator_, numeric_suffix);
}

}  // namespace xla
