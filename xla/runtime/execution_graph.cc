/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/runtime/execution_graph.h"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/const_init.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/btree_map.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/runtime/buffer_access_tracker.h"
#include "xla/runtime/buffer_use.h"
#include "xla/runtime/resource_use.h"
#include "xla/util.h"

namespace xla {

// Give aliases to the edge kinds to make code more readable.
static constexpr auto kExecution = ExecutionGraph::NodeEdge::Kind::kExecution;
static constexpr auto kScheduling = ExecutionGraph::NodeEdge::Kind::kScheduling;

// A helper function to create a predicate that checks if a given node edge
// points to a given node id.
static auto EdgePredicate(ExecutionGraph::NodeId id) {
  return [id](const ExecutionGraph::NodeEdge& edge) { return edge.id == id; };
}

namespace {

using AllocationTracker =
    BufferAccessTracker<ExecutionGraph::NodeId, ExecutionGraph::kInvalidNodeId,
                        absl::InlinedVector<ExecutionGraph::NodeId, 4>,
                        absl::btree_map>;
using AccessState = AllocationTracker::AccessState;

}  // namespace

ExecutionGraph::ExecutionGraph(NodesEdges nodes_in_edges,
                               NodesEdges nodes_out_edges,
                               std::vector<NodeDef> nodes_defs)
    : nodes_in_edges_(std::move(nodes_in_edges)),
      nodes_out_edges_(std::move(nodes_out_edges)),
      nodes_defs_(std::move(nodes_defs)),
      is_sequential_(true) {
  // Identify source and sink nodes in the execution graph.
  for (NodeId i = 0; i < nodes_defs_.size(); ++i) {
    // Mark nodes with empty in-edges as source nodes.
    if (nodes_defs_[i].in_edges.empty()) {
      source_.push_back(i);
    }

    // Mark nodes with no outgoing execution edges as sink nodes.
    if (nodes_defs_[i].is_sink()) {
      sink_.push_back(i);
    }
  }

  // Check if constructed execution DAG is sequential: every node depends on the
  // completion of the previous node. Because `in_edges` is sorted ascending by
  // id and all in-edges have id < i, only `in_edges.back()` can have id == i-1.
  for (NodeId i = 1; i < nodes_defs_.size() && is_sequential_; ++i) {
    const absl::Span<const NodeEdge> in_edges = nodes_defs_[i].in_edges;
    is_sequential_ &= !in_edges.empty() && in_edges.back().id == i - 1 &&
                      in_edges.back().kind == kExecution;
  }

  VLOG(2) << absl::StreamFormat(
      "Constructed execution graph with %d nodes: #source_nodes=%d "
      "#sink_nodes=%d, is_sequential=%v",
      nodes_defs_.size(), source_.size(), sink_.size(), is_sequential_);

  // Sanity check that all vectors are empty or all vectors are non-empty.
  DCHECK((!source_.empty() && !sink_.empty()) ||
         (source_.empty() && sink_.empty()));
}

absl::StatusOr<ExecutionGraph> ExecutionGraph::Create(
    absl::Span<const Operation* const> operations) {
  // Make sure that operations sequence size fits into NodeId.
  if (operations.size() > std::numeric_limits<NodeId>::max()) {
    return Internal("Can't create ExecutionGraph for more than %d operations",
                    std::numeric_limits<NodeId>::max());
  }

  std::vector<NodeDefBuilder> builders(operations.size());

  // Forward pass tracking last_writer and active_readers per allocation slice
  // (handling arbitrary partial overlaps via disjoint byte intervals) and per
  // Resource*, avoiding the O(T^2) pairwise conflict scan.
  absl::flat_hash_map<int64_t, AllocationTracker> buffer_trackers;
  absl::flat_hash_map<const Resource*, AccessState> resource_trackers;
  resource_trackers.reserve(operations.size());
  absl::InlinedVector<NodeEdge, 16> candidate_in_edges;

  for (NodeId i = 0; i < operations.size(); ++i) {
    VLOG(2) << "Processing operation " << i << " " << operations[i]->ToString();
    builders[i].id = i;
    candidate_in_edges.clear();

    const Operation* op = operations[i];
    absl::Span<const BufferUse> buffer_uses = op->BufferUses();
    absl::Span<const ResourceUse> resource_uses = op->ResourceUses();

    // 1. Query conflicts against operations [0..i-1].
    for (const BufferUse& use : buffer_uses) {
      auto it = buffer_trackers.find(use.slice().index());
      if (it == buffer_trackers.end()) {
        continue;
      }
      it->second.QueryConflicts(
          use.slice().offset(), use.slice().size(),
          use.access() == BufferUse::MemoryAccess::kWrite, i, [&](NodeId pred) {
            candidate_in_edges.push_back({kExecution, pred});
          });
    }

    for (const ResourceUse& use : resource_uses) {
      const Resource* resource = use.resource().get();
      auto it = resource_trackers.find(resource);
      if (it == resource_trackers.end()) {
        continue;
      }
      const NodeEdge::Kind kind = NodeEdge::KindOf(resource->kind());
      it->second.QueryConflicts(
          use.access() == ResourceUse::kWrite, i,
          [&](NodeId pred) { candidate_in_edges.push_back({kind, pred}); });
    }

    // 2. Sort and deduplicate candidate in-edges, keeping the stronger
    // EdgeKind (kExecution > kScheduling) when both exist for the same node.
    if (candidate_in_edges.size() == 1) {
      const NodeEdge edge = candidate_in_edges[0];
      builders[i].in_edges.push_back(edge);
      builders[edge.id].out_edges.push_back(NodeEdge{edge.kind, i});
      VLOG(2) << "Added edge " << edge.id << " -> " << i << " " << edge.kind;
    } else if (candidate_in_edges.size() == 2) {
      NodeEdge a = candidate_in_edges[0];
      NodeEdge b = candidate_in_edges[1];
      if (a.id == b.id) {
        const NodeEdge stronger = (a.kind >= b.kind) ? a : b;
        builders[i].in_edges.push_back(stronger);
        builders[stronger.id].out_edges.push_back(NodeEdge{stronger.kind, i});
        VLOG(2) << "Added edge " << stronger.id << " -> " << i << " "
                << stronger.kind;
      } else {
        if (b.id < a.id) {
          std::swap(a, b);
        }
        builders[i].in_edges.push_back(a);
        builders[a.id].out_edges.push_back(NodeEdge{a.kind, i});
        VLOG(2) << "Added edge " << a.id << " -> " << i << " " << a.kind;
        builders[i].in_edges.push_back(b);
        builders[b.id].out_edges.push_back(NodeEdge{b.kind, i});
        VLOG(2) << "Added edge " << b.id << " -> " << i << " " << b.kind;
      }
    } else if (!candidate_in_edges.empty()) {
      absl::c_sort(candidate_in_edges,
                   [](const NodeEdge& a, const NodeEdge& b) {
                     if (a.id != b.id) {
                       return a.id < b.id;
                     }
                     return a.kind > b.kind;
                   });
      NodeId last_id = kInvalidNodeId;
      for (const NodeEdge& edge : candidate_in_edges) {
        if (edge.id == last_id) {
          continue;
        }
        last_id = edge.id;
        builders[i].in_edges.push_back(edge);
        builders[edge.id].out_edges.push_back(NodeEdge{edge.kind, i});
        VLOG(2) << "Added edge " << edge.id << " -> " << i << " " << edge.kind;
      }
    }

    // 3. Update trackers: record reads first, then writes (so writes supersede
    // reads when the same operation both reads and writes a slice/resource).
    for (const BufferUse& use : buffer_uses) {
      if (use.access() == BufferUse::MemoryAccess::kRead) {
        buffer_trackers[use.slice().index()].RecordRead(
            use.slice().offset(), use.slice().size(), i);
      }
    }
    for (const BufferUse& use : buffer_uses) {
      if (use.access() == BufferUse::MemoryAccess::kWrite) {
        buffer_trackers[use.slice().index()].RecordWrite(
            use.slice().offset(), use.slice().size(), i);
      }
    }

    for (const ResourceUse& use : resource_uses) {
      if (use.access() == ResourceUse::kRead) {
        resource_trackers[use.resource().get()].RecordRead(i);
      }
    }
    for (const ResourceUse& use : resource_uses) {
      if (use.access() == ResourceUse::kWrite) {
        resource_trackers[use.resource().get()].RecordWrite(i);
      }
    }
  }

  // Verify that both in-edges and out-edges are sorted in ascending order
  // according to node id as we use this property later.
  for (NodeId i = 0; i < builders.size(); ++i) {
    auto by_id = [](const NodeEdge& a, const NodeEdge& b) {
      return a.id < b.id;
    };
    DCHECK(absl::c_is_sorted(builders[i].out_edges, by_id));
    DCHECK(absl::c_is_sorted(builders[i].in_edges, by_id));
  }

  // Erase redundant edges between nodes.
  int64_t num_erased_edges =
      RunTransitiveReductionAndUpdatePriorities(absl::MakeSpan(builders));
  VLOG(5) << absl::StreamFormat(
      "Transitive reduction erased %d edges from the execution graph",
      num_erased_edges);

  auto [in_edges, out_edges, nodes_defs] = CreateNodeDefs(std::move(builders));
  return ExecutionGraph(std::move(in_edges), std::move(out_edges),
                        std::move(nodes_defs));
}

std::tuple<ExecutionGraph::NodesEdges, ExecutionGraph::NodesEdges,
           std::vector<ExecutionGraph::NodeDef>>
ExecutionGraph::CreateNodeDefs(std::vector<NodeDefBuilder> builders) {
  // Find how many in-edges and out-edges we have in total.
  size_t num_in_edges = 0, num_out_edges = 0;
  for (const NodeDefBuilder& b : builders) {
    num_in_edges += b.in_edges.size();
    num_out_edges += b.out_edges.size();
  }

  NodesEdges nodes_in_edges;
  NodesEdges nodes_out_edges;
  std::vector<NodeDef> nodes_defs;

  // Reserve memory to avoid re-allocation and dangling spans into freed memory.
  nodes_in_edges.reserve(num_in_edges);
  nodes_out_edges.reserve(num_out_edges);
  nodes_defs.reserve(builders.size());

  for (const NodeDefBuilder& b : builders) {
    size_t num_in_edges = b.in_edges.size();
    size_t num_out_edges = b.out_edges.size();

    auto inserted_in_edges = nodes_in_edges.insert(
        nodes_in_edges.end(), b.in_edges.begin(), b.in_edges.end());
    auto inserted_out_edges = nodes_out_edges.insert(
        nodes_out_edges.end(), b.out_edges.begin(), b.out_edges.end());

    nodes_defs.push_back(NodeDef{
        b.id,
        num_in_edges ? absl::MakeConstSpan(&*inserted_in_edges, num_in_edges)
                     : absl::Span<const NodeEdge>(),
        num_out_edges ? absl::MakeConstSpan(&*inserted_out_edges, num_out_edges)
                      : absl::Span<const NodeEdge>(),
        b.priority,
    });
  }

  return std::make_tuple(std::move(nodes_in_edges), std::move(nodes_out_edges),
                         std::move(nodes_defs));
}

int64_t ExecutionGraph::EraseEdge(NodeDefBuilder& from, NodeDefBuilder& to,
                                  NodeEdge::Kind kind) {
  DCHECK_NE(from.id, to.id) << "Nodes must be different";
  DCHECK_LT(from.id, to.id) << "Nodes must be ordered";

  // Short-circuit if out or in-edges are empty.
  if (from.out_edges.empty() || to.in_edges.empty()) {
    DCHECK_EQ(absl::c_count_if(from.out_edges, EdgePredicate(to.id)), 0)
        << "Unexpected out edge from " << from.id << " to " << to.id;
    DCHECK_EQ(absl::c_count_if(to.in_edges, EdgePredicate(from.id)), 0)
        << "Unexpected in edge from " << from.id << " to " << to.id;
    return 0;
  }

  // Short-circuit if out-edges or in-edges don't intersect with `to` or `from`
  // node ids (remember that edges are sorted).
  if (from.out_edges.back().id < to.id || to.in_edges.front().id > from.id) {
    DCHECK_EQ(absl::c_count_if(from.out_edges, EdgePredicate(to.id)), 0)
        << "Unexpected out edge from " << from.id << " to " << to.id;
    DCHECK_EQ(absl::c_count_if(to.in_edges, EdgePredicate(from.id)), 0)
        << "Unexpected in edge from " << from.id << " to " << to.id;
    return 0;
  }

  // Comparator to find a node edge with a given node id.
  auto less_than = [](const NodeEdge& edge, NodeId id) { return edge.id < id; };

  // Check if `from` node has an out edge to `to` node.
  auto out_edges_it = absl::c_lower_bound(from.out_edges, to.id, less_than);
  bool has_out_edge =
      out_edges_it != from.out_edges.end() && out_edges_it->id == to.id;

  // Short-circuit if there is no out edge from `from` node to `to` node.
  if (!has_out_edge) {
    DCHECK_EQ(absl::c_count_if(to.in_edges, EdgePredicate(from.id)), 0)
        << "Unexpected in edge from " << from.id << " to " << to.id;
    return 0;
  }

  // Check if `to` node has an in edge from `from` node.
  auto in_edges_it = absl::c_lower_bound(to.in_edges, from.id, less_than);
  bool has_in_edge =
      in_edges_it != to.in_edges.end() && in_edges_it->id == from.id;

  DCHECK(has_in_edge) << "In-edge must exist if out-edge exists";
  DCHECK_EQ(static_cast<int>(in_edges_it->kind),
            static_cast<int>(out_edges_it->kind))
      << "Edges kind must match";

  // At this point we must have exactly one edge between `from` and `to` nodes.
  DCHECK_EQ(absl::c_count_if(from.out_edges, EdgePredicate(to.id)), 1)
      << "Expected exactly one out edge from " << from.id << " to " << to.id;
  DCHECK_EQ(absl::c_count_if(to.in_edges, EdgePredicate(from.id)), 1)
      << "Expected exactly one in edge from " << from.id << " to " << to.id;

  // We can't erase an edge with a stronger ordering guarantee.
  if (in_edges_it->kind > kind) {
    return 0;
  }

  // We erased exactly one edge between `from` and `to` nodes.
  from.out_edges.erase(out_edges_it);
  to.in_edges.erase(in_edges_it);
  return 1;
}

std::string ExecutionGraph::ToString() const {
  auto edges_to_string = [](absl::Span<const NodeEdge> edges) {
    std::string s;
    bool first = true;
    for (const NodeEdge& e : edges) {
      if (!first) absl::StrAppend(&s, ", ");
      first = false;
      absl::StrAppendFormat(&s, "%v", e);
    }
    return s;
  };

  std::string out;
  absl::StrAppendFormat(&out,
                        "ExecutionGraph: %d nodes, #source_nodes=%d "
                        "#sink_nodes=%d, is_sequential=%v\n",
                        nodes_defs_.size(), source_.size(), sink_.size(),
                        is_sequential_);

  for (NodeId i = 0; i < nodes_defs_.size(); ++i) {
    const NodeDef& def = nodes_defs_[i];
    absl::StrAppendFormat(&out, "node %d (priority=%d): in=[%s] out=[%s]\n", i,
                          def.priority, edges_to_string(def.in_edges),
                          edges_to_string(def.out_edges));
  }

  return out;
}

int64_t ExecutionGraph::RunTransitiveReductionAndUpdatePriorities(
    absl::Span<NodeDefBuilder> builders) {
  const size_t num_nodes = builders.size();
  if (num_nodes <= 1) {
    return 0;
  }

  // Runs exact transitive reduction and computes exact reachability priorities
  // using chunked fixed-width bitsets. Processes target nodes in chunks
  // [c0, c1) of `kWords * 64` bits in ascending order, propagating strict
  // reachability backwards from `c1 - 1` down to `0` in O(E * T / 64) word ops
  // with O(T * kWords) memory.
  //
  // Semantics preserved identically to the two-pass DFS:
  // - `exec_reach2(u)` = union of strict reachability sets R(v) over all
  //   kExecution out-edges (u -> v).
  // - `all_reach2(u)` = exec_reach2(u) union union of R(v) over all kScheduling
  //   out-edges (u -> v).
  // - A kExecution out-edge (u -> w) is redundant iff w in exec_reach2(u).
  // - A kScheduling out-edge (u -> w) is redundant iff w in all_reach2(u).
  // - `priority(u)` = |R(u)| = sum over chunks of popcount(R_chunk(u)).
  auto run_chunked = [&]<size_t kWords>() -> int64_t {
    static constexpr size_t kChunkBits = kWords * 64;
    int64_t num_erased_edges = 0;

    using ChunkBits = std::array<uint64_t, kWords>;
    std::vector<ChunkBits> reach(num_nodes);

    // Because chunks [c0, c1) are processed in ascending order and a node's
    // smallest out-edge (out_edges.front()) can never be transitively reduced
    // (all edges go strictly forward), any node with out_edges.empty() or
    // out_edges.front().id >= c1 has never been written in any earlier chunk
    // and its `reach[u]` entry is guaranteed to still be all zeros.
    for (size_t c0 = 0; c0 < num_nodes; c0 += kChunkBits) {
      const size_t c1 = std::min(num_nodes, c0 + kChunkBits);

      for (int64_t u = static_cast<int64_t>(c1) - 1; u >= 0; --u) {
        auto& out_edges = builders[u].out_edges;
        if (out_edges.empty() ||
            static_cast<size_t>(out_edges.front().id) >= c1) {
          continue;
        }

        // Fast path: a node with a single outgoing edge cannot have any
        // redundant out-edge.
        if (out_edges.size() == 1) {
          const size_t v = static_cast<size_t>(out_edges[0].id);
          ChunkBits bits = reach[v];
          if (v >= c0) {
            const size_t bit = v - c0;
            bits[bit >> 6] |= (uint64_t{1} << (bit & 63));
          }
          reach[u] = bits;
          int64_t pop = 0;
          for (size_t w = 0; w < kWords; ++w) {
            pop += std::popcount(bits[w]);
          }
          builders[u].priority += pop;
          continue;
        }

        bool has_sched = false;
        for (const NodeEdge& edge : out_edges) {
          if (static_cast<size_t>(edge.id) >= c1) {
            break;
          }
          if (edge.kind == kScheduling) {
            has_sched = true;
            break;
          }
        }

        // Specialize the common execution-only case to a single mask.
        auto reduce = [&]<bool kHasScheduling>() {
          ChunkBits exec_reach2{};
          ChunkBits all_reach2{};
          for (const NodeEdge& edge : out_edges) {
            const size_t v = static_cast<size_t>(edge.id);
            if (v >= c1) {
              break;
            }
            const ChunkBits& rv = reach[v];
            if (!kHasScheduling || edge.kind == kExecution) {
              for (size_t w = 0; w < kWords; ++w) {
                exec_reach2[w] |= rv[w];
              }
            } else {
              for (size_t w = 0; w < kWords; ++w) {
                all_reach2[w] |= rv[w];
              }
            }
          }
          if constexpr (kHasScheduling) {
            for (size_t w = 0; w < kWords; ++w) {
              all_reach2[w] |= exec_reach2[w];
            }
          } else {
            all_reach2 = exec_reach2;
          }

          ChunkBits all_reach = all_reach2;
          if (static_cast<size_t>(out_edges.back().id) >= c0) {
            size_t write_idx = 0;
            for (size_t idx = 0; idx < out_edges.size(); ++idx) {
              const NodeEdge edge = out_edges[idx];
              const size_t v = static_cast<size_t>(edge.id);
              if (v >= c0 && v < c1) {
                const size_t bit = v - c0;
                const uint64_t mask = uint64_t{1} << (bit & 63);
                const ChunkBits& prune_mask =
                    (!kHasScheduling || edge.kind == kExecution) ? exec_reach2
                                                                 : all_reach2;
                if (prune_mask[bit >> 6] & mask) {
                  ++num_erased_edges;
                  continue;
                }
                all_reach[bit >> 6] |= mask;
              }
              out_edges[write_idx++] = edge;
            }
            if (write_idx < out_edges.size()) {
              out_edges.erase(out_edges.begin() + write_idx, out_edges.end());
            }
          }

          reach[u] = all_reach;
          int64_t pop = 0;
          for (size_t w = 0; w < kWords; ++w) {
            pop += std::popcount(all_reach[w]);
          }
          builders[u].priority += pop;
        };
        if (has_sched) {
          reduce.template operator()<true>();
        } else {
          reduce.template operator()<false>();
        }
      }
    }

    // Rebuild `in_edges` in ascending NodeId order in O(V + E) if any edges
    // were removed.
    if (num_erased_edges > 0) {
      for (NodeDefBuilder& b : builders) {
        b.in_edges.clear();
      }
      for (NodeId u = 0; u < static_cast<NodeId>(num_nodes); ++u) {
        for (const NodeEdge& edge : builders[u].out_edges) {
          builders[edge.id].in_edges.push_back(NodeEdge{edge.kind, u});
        }
      }
    }

    return num_erased_edges;
  };

  if (num_nodes <= 64) {
    return run_chunked.operator()<1>();
  }
  if (num_nodes <= 256) {
    return run_chunked.operator()<4>();
  }
  return run_chunked.operator()<16>();
}

// Execution graph renderer registration logic

absl::Mutex renderer_mu(absl::kConstInit);
ExecutionGraph::Renderer* graph_renderer ABSL_GUARDED_BY(renderer_mu) = nullptr;

ExecutionGraph::Renderer* ExecutionGraph::GetRenderer() {
  absl::MutexLock lock(renderer_mu);
  return graph_renderer;
}

void ExecutionGraph::RegisterRenderer(
    std::unique_ptr<ExecutionGraph::Renderer> renderer) {
  absl::MutexLock lock(renderer_mu);
  if (graph_renderer != nullptr) {
    LOG(WARNING) << "Multiple calls to RegisterRenderer. Last "
                    "call wins, but because order of initialization in C++ is "
                    "nondeterministic, this may not be what you want.";
    delete graph_renderer;
  }
  graph_renderer = renderer.release();
}

}  // namespace xla
