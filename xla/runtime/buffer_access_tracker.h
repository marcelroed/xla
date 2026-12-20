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

#ifndef XLA_RUNTIME_BUFFER_ACCESS_TRACKER_H_
#define XLA_RUNTIME_BUFFER_ACCESS_TRACKER_H_

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <utility>

namespace xla {

// Tracks the last writer and outstanding readers of disjoint byte ranges
// within one allocation. Most allocations only use one slice, so defer tree
// insertion until a different range is accessed. Zero-sized slices conflict
// at the same offset or strictly inside a nonempty interval.
template <typename Id, Id kInvalid, typename Readers,
          template <typename...> class Map>
class BufferAccessTracker {
 public:
  struct AccessState {
    Id last_writer = kInvalid;
    Readers active_readers;

    void RecordRead(Id node) {
      if (active_readers.empty() || active_readers.back() != node) {
        active_readers.push_back(node);
      }
    }

    void RecordWrite(Id node) {
      last_writer = node;
      active_readers.clear();
    }

    template <typename Emit>
    void QueryConflicts(bool is_write, Id current, Emit emit) const {
      if (is_write && !active_readers.empty()) {
        for (Id reader : active_readers) {
          if (reader != current) {
            emit(reader);
          }
        }
      } else if (last_writer != kInvalid && last_writer != current) {
        emit(last_writer);
      }
    }
  };

 private:
  struct IntervalEntry {
    int64_t end;
    AccessState state;
  };

  bool has_single_ = false;
  bool use_map_ = false;
  int64_t single_start_ = 0;
  int64_t single_end_ = 0;
  AccessState single_state_;

  Map<int64_t, IntervalEntry> intervals_;
  Map<int64_t, AccessState> zero_slices_;

  // A single nonempty interval fits inline. Move it into the map only
  // when a second, distinct range or a zero-size access arrives.
  AccessState* SingleSlice(int64_t start, int64_t size) {
    if (!use_map_) {
      const int64_t end = start + size;
      if (size > 0 &&
          (!has_single_ || (single_start_ == start && single_end_ == end))) {
        has_single_ = true;
        single_start_ = start;
        single_end_ = end;
        return &single_state_;
      }
      use_map_ = true;
      if (has_single_) {
        intervals_.emplace(
            single_start_,
            IntervalEntry{single_end_, std::move(single_state_)});
        has_single_ = false;
      }
    }
    return size == 0 ? &zero_slices_[start] : nullptr;
  }

  template <typename Iterator>
  Iterator IncludeOverlap(Iterator it, int64_t start) const {
    if (it != intervals_.begin()) {
      auto prev = std::prev(it);
      if (prev->second.end > start) return prev;
    }
    return it;
  }

 public:
  template <typename Emit>
  void QueryConflicts(int64_t offset, int64_t size, bool is_write, Id current,
                      Emit emit) const {
    auto add_state_conflicts = [&](const AccessState& state) {
      state.QueryConflicts(is_write, current, emit);
    };

    if (!use_map_) {
      if (!has_single_) {
        return;
      }
      const bool overlaps =
          (size == 0) ? (single_start_ < offset && offset < single_end_)
                      : (offset < single_end_ && offset + size > single_start_);
      if (overlaps) {
        add_state_conflicts(single_state_);
      }
      return;
    }

    if (size == 0) {
      if (auto zit = zero_slices_.find(offset); zit != zero_slices_.end()) {
        add_state_conflicts(zit->second);
      }
      auto it = intervals_.lower_bound(offset);
      if (it != intervals_.begin()) {
        --it;
        if (it->first < offset && offset < it->second.end) {
          add_state_conflicts(it->second.state);
        }
      }
      return;
    }

    const int64_t start = offset;
    const int64_t end = offset + size;
    auto it = intervals_.lower_bound(start);
    it = IncludeOverlap(it, start);
    while (it != intervals_.end() && it->first < end) {
      add_state_conflicts(it->second.state);
      ++it;
    }

    if (!zero_slices_.empty()) {
      for (auto zit = zero_slices_.upper_bound(start);
           zit != zero_slices_.end() && zit->first < end; ++zit) {
        add_state_conflicts(zit->second);
      }
    }
  }

  void RecordRead(int64_t offset, int64_t size, Id node) {
    if (AccessState* state = SingleSlice(offset, size)) {
      state->RecordRead(node);
      return;
    }
    const int64_t start = offset;
    const int64_t end = offset + size;
    auto it = intervals_.lower_bound(start);
    if (it != intervals_.end() && it->first == start && it->second.end == end) {
      it->second.state.RecordRead(node);
      return;
    }

    it = IncludeOverlap(it, start);
    int64_t cursor = start;
    while (it != intervals_.end() && it->first < end) {
      const int64_t seg_start = it->first;
      const int64_t seg_end = it->second.end;
      if (seg_start > cursor) {
        AccessState gap_state;
        gap_state.active_readers.push_back(node);
        it = intervals_.emplace_hint(
            it, cursor,
            IntervalEntry{std::min(seg_start, end), std::move(gap_state)});
        ++it;
      }
      const int64_t overlap_start = std::max(seg_start, start);
      const int64_t overlap_end = std::min(seg_end, end);
      if (seg_start == overlap_start && seg_end == overlap_end) {
        it->second.state.RecordRead(node);
        cursor = overlap_end;
        ++it;
      } else {
        AccessState orig_state = std::move(it->second.state);
        auto next_it = intervals_.erase(it);
        if (seg_start < overlap_start) {
          next_it = intervals_.emplace_hint(
              next_it, seg_start, IntervalEntry{overlap_start, orig_state});
          ++next_it;
        }
        AccessState mid_state = orig_state;
        mid_state.RecordRead(node);
        next_it = intervals_.emplace_hint(
            next_it, overlap_start,
            IntervalEntry{overlap_end, std::move(mid_state)});
        ++next_it;
        if (overlap_end < seg_end) {
          next_it = intervals_.emplace_hint(
              next_it, overlap_end,
              IntervalEntry{seg_end, std::move(orig_state)});
          ++next_it;
        }
        cursor = overlap_end;
        it = next_it;
      }
    }
    if (cursor < end) {
      AccessState gap_state;
      gap_state.active_readers.push_back(node);
      intervals_.emplace_hint(it, cursor,
                              IntervalEntry{end, std::move(gap_state)});
    }
  }

  void RecordWrite(int64_t offset, int64_t size, Id node) {
    if (AccessState* state = SingleSlice(offset, size)) {
      state->RecordWrite(node);
      return;
    }
    const int64_t start = offset;
    const int64_t end = offset + size;
    if (!zero_slices_.empty()) {
      auto zit = zero_slices_.upper_bound(start);
      while (zit != zero_slices_.end() && zit->first < end) {
        zit = zero_slices_.erase(zit);
      }
    }

    auto it = intervals_.lower_bound(start);
    if (it != intervals_.end() && it->first == start && it->second.end == end) {
      it->second.state.RecordWrite(node);
      return;
    }

    it = IncludeOverlap(it, start);
    std::optional<std::pair<int64_t, IntervalEntry>> left_piece;
    std::optional<std::pair<int64_t, IntervalEntry>> right_piece;
    while (it != intervals_.end() && it->first < end) {
      const int64_t seg_start = it->first;
      const int64_t seg_end = it->second.end;
      if (seg_start < start) {
        left_piece.emplace(seg_start, IntervalEntry{start, it->second.state});
      }
      if (seg_end > end) {
        right_piece.emplace(
            end, IntervalEntry{seg_end, std::move(it->second.state)});
      }
      it = intervals_.erase(it);
    }
    if (left_piece.has_value()) {
      it = intervals_.emplace_hint(it, left_piece->first,
                                   std::move(left_piece->second));
      ++it;
    }
    AccessState write_state;
    write_state.last_writer = node;
    it = intervals_.emplace_hint(it, start,
                                 IntervalEntry{end, std::move(write_state)});
    ++it;
    if (right_piece.has_value()) {
      intervals_.emplace_hint(it, right_piece->first,
                              std::move(right_piece->second));
    }
  }
};

}  // namespace xla

#endif  // XLA_RUNTIME_BUFFER_ACCESS_TRACKER_H_
