// Copyright 2026, University of Freiburg,
// Chair of Algorithms and Data Structures
// Author: Robin Textor-Falconi <textorr@cs.uni-freiburg.de>

// EXPERIMENTAL driver for the learned-planner experiments. Reads one JSON
// request per line from stdin and writes one JSON line per request to stdout:
//
//   {"id": ..., "query": "...", "mode": "dp" | "greedy" | "constrained",
//    "tree": [{"triples": ["s p o", ...], "filters": ["expr", ...]}, ...],
//    "reps": 3, "timeoutSeconds": 60, "maxRepeatMs": 5000, "warmup": true}
//
// Responses are prefixed with `PLANEXP ` (the log also goes to stdout).
// For each request, the query is planned (DP with the default budget, greedy
// with budget 0, or DP restricted to the given join tree), then the full
// result is computed once as a warm-up (unless `warmup` is false, then there is
// no `plan` in the response) and `reps` times measured (but not repeated after
// a measured run that takes longer than `maxRepeatMs`). Caching is disabled.
// The deadline applies to the planning and to each execution.

#include <absl/cleanup/cleanup.h>

#include <condition_variable>
#include <iostream>
#include <mutex>

#include "engine/QueryPlanner.h"
#include "global/RuntimeParameters.h"
#include "libqlever/Qlever.h"
#include "util/Timer.h"
#include "util/jthread.h"

namespace {

using Json = nlohmann::ordered_json;

// Cancel `handle` with a timeout once `timeLimit` has passed, unless the
// object is destroyed before.
class Deadline {
 public:
  Deadline(ad_utility::SharedCancellationHandle handle,
           std::chrono::milliseconds timeLimit)
      : thread_{[this, handle = std::move(handle), timeLimit]() {
          std::unique_lock lock{mutex_};
          if (!cv_.wait_for(lock, timeLimit, [this]() { return done_; })) {
            handle->cancel(ad_utility::CancellationState::TIMEOUT);
          }
        }} {}

  ~Deadline() {
    {
      std::lock_guard lock{mutex_};
      done_ = true;
    }
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool done_ = false;
  // Declared last, so that it is joined before the members it uses are
  // destroyed.
  ad_utility::JThread thread_;
};

// A query planned for a single run, see `planQuery`.
struct PlannedRun {
  qlever::ParsedQueryAndContext parsed_;
  std::shared_ptr<QueryExecutionTree> qet_;
  ad_utility::SharedCancellationHandle handle_;
};

// Parse and plan the query of `request` with a fresh cancellation handle (see
// the comment at the top of the file for the modes). Throws if the planning
// times out or the join tree of a constrained request is not applied.
PlannedRun planQuery(const qlever::Qlever& qlever, const Json& request,
                     std::chrono::milliseconds timeLimit, Json& response) {
  const auto mode = request.at("mode").get<std::string>();
  auto handle = std::make_shared<ad_utility::CancellationHandle<>>();
  auto parsed = qlever.parseQuery(
      request.at("query").get<std::string>(), {}, [](std::string) {}, false,
      false, handle);
  QueryPlanner planner{&parsed.queryExecutionContext(), handle};
  const size_t defaultBudget =
      getRuntimeParameter<&RuntimeParameters::queryPlanningBudget_>();
  if (mode == "greedy") {
    setRuntimeParameter<&RuntimeParameters::queryPlanningBudget_>(0);
  } else if (mode == "constrained") {
    std::vector<QueryPlanner::JoinTreeNode> tree;
    for (const auto& node : request.at("tree")) {
      tree.push_back({node.at("triples").get<std::vector<std::string>>(),
                      node.at("filters").get<std::vector<std::string>>()});
    }
    planner.setJoinOrderConstraint(std::move(tree));
  } else {
    AD_CONTRACT_CHECK(mode == "dp", "Unknown mode ", mode);
  }
  absl::Cleanup restoreBudget{[defaultBudget]() {
    setRuntimeParameter<&RuntimeParameters::queryPlanningBudget_>(
        defaultBudget);
  }};
  Deadline deadline{handle, timeLimit};
  ad_utility::Timer timer{ad_utility::Timer::Started};
  auto qet = planner.createExecutionTree(parsed.parsedQuery());
  response["planningMs"] = timer.msecs().count();
  AD_CONTRACT_CHECK(
      mode != "constrained" || planner.numJoinOrderConstrainedComponents() > 0,
      "The join tree does not cover any connected component");
  qet->isRoot() = true;
  return {std::move(parsed), std::move(qet), std::move(handle)};
}

// Process a single request, see the comment at the top of the file. The query
// is planned again for every run, so that no state is shared between runs;
// the reported planning time is the one of the first run.
Json processRequest(const qlever::Qlever& qlever, const Json& request) {
  Json response;
  response["id"] = request.value("id", Json{});
  response["mode"] = request.at("mode");
  const auto reps = request.value("reps", size_t{3});
  const auto maxRepeatMs = request.value("maxRepeatMs", int64_t{5000});
  const std::chrono::milliseconds timeLimit{
      static_cast<int64_t>(request.value("timeoutSeconds", 60.0) * 1000)};

  Json executionMs = Json::array();
  const size_t firstRun = request.value("warmup", true) ? 0 : 1;
  for (size_t i = firstRun; i <= reps; ++i) {
    Json planningInfo;
    std::optional<PlannedRun> run;
    try {
      run = planQuery(qlever, request, timeLimit, planningInfo);
    } catch (const ad_utility::CancellationException&) {
      response["timeout"] = "planning";
      break;
    }
    if (i == firstRun) {
      response["planningMs"] = planningInfo["planningMs"];
    }
    try {
      Deadline deadline{run->handle_, timeLimit};
      ad_utility::Timer timer{ad_utility::Timer::Started};
      auto result = run->qet_->getResult(false);
      // The first run is a warm-up.
      if (i > 0) {
        executionMs.push_back(timer.msecs().count());
        // Noise is negligible for slow runs, so don't repeat them.
        if (timer.msecs().count() > maxRepeatMs) {
          response["numRows"] = result->idTableView().numRows();
          break;
        }
      } else {
        Json plan;
        to_json(plan, run->qet_->getRootOperation()->runtimeInfo());
        response["plan"] = std::move(plan);
      }
      response["numRows"] = result->idTableView().numRows();
    } catch (const ad_utility::CancellationException&) {
      response["timeout"] = "execution";
      break;
    }
  }
  response["executionMs"] = std::move(executionMs);
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0]
              << " <index basename> [memory limit in GB, default 4]"
              << std::endl;
    return 1;
  }
  qlever::EngineConfig config;
  config.baseName_ = argv[1];
  config.memoryLimit_ = ad_utility::MemorySize::gigabytes(
      argc > 2 ? std::stoull(argv[2]) : size_t{4});
  config.disableCaching_ = QueryExecutionContext::DisableCaching::True;
  qlever::Qlever qlever{config};
  std::cout << "PLANEXP " << Json{{"ready", true}}.dump() << std::endl;

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) {
      continue;
    }
    Json response;
    try {
      response = processRequest(qlever, Json::parse(line));
    } catch (const std::exception& e) {
      response["error"] = e.what();
    }
    std::cout << "PLANEXP " << response.dump() << std::endl;
  }
  return 0;
}
