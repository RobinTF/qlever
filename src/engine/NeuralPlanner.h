// Copyright 2026 The QLever Authors, in particular:
//
// 2026 Robin Textor-Falconi <textorr@cs.uni-freiburg.de>, UFR
//
// UFR = University of Freiburg, Chair of Algorithms and Data Structures

#ifndef QLEVER_SRC_ENGINE_NEURALPLANNER_H
#define QLEVER_SRC_ENGINE_NEURALPLANNER_H

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// EXPERIMENTAL: a learned join-order planner. A cost model that was trained
// only on measured execution times (no statistics, no cost formulas) predicts
// the time of every step (join of two groups, or filter on a group) of the
// connected component of a query graph. An exact dynamic program over the
// groups (connected set of triples, set of applied filters) finds the plan
// with the lowest predicted total time. The model runs with ONNX Runtime, so
// QLever must be built with `-DQLEVER_NEURAL_PLANNER_ONNXRUNTIME=<dir>`;
// otherwise `NeuralPlanner::isAvailable()` is false.
namespace qlever::neural {

// One connected component, in the textual form the model was trained on.
struct ComponentInput {
  // Subject, predicate and object of each triple. IRIs in angle brackets (as
  // `TripleComponent::toString`), variables with their leading `?`.
  std::vector<std::array<std::string, 3>> triples_;
  struct Filter {
    // The text of the filter expression, without the enclosing parentheses
    // (e.g. `STRSTARTS(?name, "Ab")`).
    std::string text_;
    // The variables of the expression. All of them must occur in `triples_`.
    std::vector<std::string> variables_;
  };
  std::vector<Filter> filters_;
};

// The plan for a component: every group that the plan builds, as bit sets of
// the indices in `ComponentInput::triples_` and `ComponentInput::filters_`.
// Single triples without filters are not listed.
struct ComponentPlan {
  std::vector<std::pair<uint64_t, uint64_t>> groups_;
  // Size of the search space and time spent (model + dynamic program).
  size_t numGroups_ = 0;
  size_t numTransitions_ = 0;
  std::chrono::microseconds planningTime_{0};
  std::chrono::microseconds modelTime_{0};
};

class NeuralPlanner {
 public:
  // The limits beyond which `plan` returns `std::nullopt` (the caller then
  // falls back to the regular planner). The search space grows exponentially
  // with the number of triples and filters.
  static constexpr size_t maxTriples = 16;
  static constexpr size_t maxFilters = 12;
  static constexpr size_t maxGroups = 50'000;
  static constexpr size_t maxTransitions = 1'000'000;

  // Whether QLever was built with ONNX Runtime.
  static bool isAvailable();

  // The planner for the model in `modelDir` (`query.onnx`, `groups.onnx`,
  // `steps.onnx` and the vocabulary `neural_planner.json`, written by
  // `export_onnx.py`). Loaded once per directory and thread count, then
  // shared. Throws if the model cannot be loaded or QLever was built without
  // ONNX Runtime.
  static std::shared_ptr<const NeuralPlanner> get(const std::string& modelDir,
                                                  size_t numThreads);

  // The plan with the lowest predicted time, or `std::nullopt` if the
  // component is disconnected or exceeds the limits above. Thread-safe.
  std::optional<ComponentPlan> plan(const ComponentInput& input) const;

  ~NeuralPlanner();
  NeuralPlanner(const NeuralPlanner&) = delete;
  NeuralPlanner& operator=(const NeuralPlanner&) = delete;

  // The text of a filter line as the model was trained on it: `FILTER `
  // followed by the expression with its variables renamed to `?v0`, `?v1`,
  // ... in order of appearance. Exposed for testing.
  static std::string filterLine(std::string_view expression);

 private:
  struct Impl;
  explicit NeuralPlanner(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace qlever::neural

#endif  // QLEVER_SRC_ENGINE_NEURALPLANNER_H
