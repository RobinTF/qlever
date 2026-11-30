// Copyright 2026 The QLever Authors, in particular:
//
// 2026 Robin Textor-Falconi <textorr@cs.uni-freiburg.de>, UFR
//
// UFR = University of Freiburg, Chair of Algorithms and Data Structures

#include "engine/NeuralPlanner.h"

#include <absl/container/flat_hash_map.h>
#include <absl/strings/ascii.h>
#include <absl/strings/str_cat.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>

#include "util/Exception.h"
#include "util/Log.h"
#include "util/json.h"

#ifdef QLEVER_HAS_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace qlever::neural {

namespace {
// A byte that can be part of a variable name in a filter line (the training
// data used Python's `\w`; all non-ASCII bytes count as word characters).
bool isWordByte(char c) {
  return absl::ascii_isalnum(static_cast<unsigned char>(c)) || c == '_' ||
         static_cast<unsigned char>(c) >= 0x80;
}

bool isVariable(std::string_view term) {
  return !term.empty() && (term[0] == '?' || term[0] == '$');
}

// The model's character ids of `line`: one per Unicode code point,
// `min(codePoint, 127) + 1`, at most `maxChars`.
std::vector<int64_t> charIds(std::string_view line, size_t maxChars) {
  std::vector<int64_t> ids;
  for (size_t i = 0; i < line.size() && ids.size() < maxChars;) {
    auto c = static_cast<unsigned char>(line[i]);
    // Only the code point's range matters: everything above 127 maps to 128.
    size_t len = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    ids.push_back(c < 0x80 ? int64_t{c} + 1 : 128);
    i += len;
  }
  return ids;
}

// log(exp(a) + exp(b)).
double logAddExp(double a, double b) {
  if (a == -std::numeric_limits<double>::infinity() ||
      b == -std::numeric_limits<double>::infinity()) {
    return std::max(a, b);
  }
  return std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
}

// All subsets of `mask`, ordered by size and then by value.
std::vector<uint64_t> subsetsBySize(uint64_t mask) {
  std::vector<uint64_t> result;
  for (uint64_t s = mask;; s = (s - 1) & mask) {
    result.push_back(s);
    if (s == 0) {
      break;
    }
  }
  std::sort(result.begin(), result.end(), [](uint64_t a, uint64_t b) {
    return std::pair{std::popcount(a), a} < std::pair{std::popcount(b), b};
  });
  return result;
}

template <typename F>
void forEachBit(uint64_t mask, F f) {
  for (; mask != 0; mask &= mask - 1) {
    f(static_cast<size_t>(std::countr_zero(mask)));
  }
}
}  // namespace

// _____________________________________________________________________________
std::string NeuralPlanner::filterLine(std::string_view expression) {
  std::string result = "FILTER ";
  std::vector<std::string_view> names;
  for (size_t i = 0; i < expression.size();) {
    if (expression[i] == '?' && i + 1 < expression.size() &&
        isWordByte(expression[i + 1])) {
      size_t end = i + 1;
      while (end < expression.size() && isWordByte(expression[end])) {
        ++end;
      }
      auto name = expression.substr(i, end - i);
      auto it = std::find(names.begin(), names.end(), name);
      if (it == names.end()) {
        names.push_back(name);
        it = names.end() - 1;
      }
      absl::StrAppend(&result, "?v", it - names.begin());
      i = end;
    } else {
      result.push_back(expression[i]);
      ++i;
    }
  }
  return result;
}

#ifdef QLEVER_HAS_ONNXRUNTIME

namespace {
Ort::Env& ortEnv() {
  static Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "qlever-neural-planner"};
  return env;
}

// A non-owning ONNX tensor over `data`.
template <typename T>
Ort::Value tensor(T* data, size_t size, std::vector<int64_t> shape) {
  static const auto memoryInfo =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  return Ort::Value::CreateTensor<T>(memoryInfo, data, size, shape.data(),
                                     shape.size());
}

// The data and shape of an output tensor.
struct Output {
  Ort::Value value_;
  std::vector<int64_t> shape_;
  float* data() { return value_.GetTensorMutableData<float>(); }
  size_t size() const {
    size_t s = 1;
    for (auto d : shape_) s *= static_cast<size_t>(d);
    return s;
  }
  // A non-owning view, to pass the output to another session.
  Ort::Value view() { return tensor(data(), size(), shape_); }
};

std::vector<Output> run(Ort::Session& session,
                        const std::vector<const char*>& inputNames,
                        std::vector<Ort::Value>& inputs,
                        const std::vector<const char*>& outputNames) {
  auto values =
      session.Run(Ort::RunOptions{nullptr}, inputNames.data(), inputs.data(),
                  inputs.size(), outputNames.data(), outputNames.size());
  std::vector<Output> result;
  for (auto& v : values) {
    auto shape = v.GetTensorTypeAndShapeInfo().GetShape();
    result.push_back(Output{std::move(v), std::move(shape)});
  }
  return result;
}
}  // namespace

struct NeuralPlanner::Impl {
  absl::flat_hash_map<std::string, int64_t> vocabulary_;
  int64_t unknownId_ = 0;
  int64_t noGraphId_ = 0;
  size_t maxFilterChars_ = 256;
  size_t groupDim_ = 0;
  // `Ort::Session::Run` is thread-safe.
  mutable Ort::Session query_{nullptr};
  mutable Ort::Session groups_{nullptr};
  mutable Ort::Session steps_{nullptr};
};

// _____________________________________________________________________________
bool NeuralPlanner::isAvailable() { return true; }

// _____________________________________________________________________________
std::shared_ptr<const NeuralPlanner> NeuralPlanner::get(
    const std::string& modelDir, size_t numThreads) {
  static std::mutex mutex;
  static std::map<std::pair<std::string, size_t>,
                  std::shared_ptr<const NeuralPlanner>>
      planners;
  std::lock_guard lock{mutex};
  auto& planner = planners[{modelDir, numThreads}];
  if (planner) {
    return planner;
  }
  auto impl = std::make_unique<Impl>();
  std::ifstream metaFile{modelDir + "/neural_planner.json"};
  if (!metaFile) {
    throw std::runtime_error(absl::StrCat("Neural planner: cannot read ",
                                          modelDir, "/neural_planner.json"));
  }
  auto meta = nlohmann::json::parse(metaFile);
  for (const auto& [term, id] : meta.at("vocab").items()) {
    impl->vocabulary_.emplace(term, id.get<int64_t>());
  }
  impl->unknownId_ = meta.at("unk").get<int64_t>();
  impl->noGraphId_ = meta.at("none").get<int64_t>();
  impl->maxFilterChars_ = meta.at("max_filter_chars").get<size_t>();
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(
      static_cast<int>(std::max<size_t>(numThreads, 1)));
  options.SetInterOpNumThreads(1);
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  auto load = [&](const char* name) {
    return Ort::Session{ortEnv(), absl::StrCat(modelDir, "/", name).c_str(),
                        options};
  };
  impl->query_ = load("query.onnx");
  impl->groups_ = load("groups.onnx");
  impl->steps_ = load("steps.onnx");
  impl->groupDim_ = static_cast<size_t>(impl->groups_.GetOutputTypeInfo(0)
                                            .GetTensorTypeAndShapeInfo()
                                            .GetShape()
                                            .back());
  AD_LOG_INFO << "Loaded the neural query planner from " << modelDir << " ("
              << impl->vocabulary_.size() << " vocabulary terms, " << numThreads
              << " threads)" << std::endl;
  planner.reset(new NeuralPlanner{std::move(impl)});
  return planner;
}

// _____________________________________________________________________________
std::optional<ComponentPlan> NeuralPlanner::plan(
    const ComponentInput& input) const {
  using namespace std::chrono;
  auto start = steady_clock::now();
  const Impl& impl = *impl_;
  const size_t n = input.triples_.size();
  const size_t nf = input.filters_.size();
  if (n == 0 || n > maxTriples || nf > maxFilters) {
    return std::nullopt;
  }

  // The variables of the component and the variables of each triple and
  // filter, as bit sets.
  absl::flat_hash_map<std::string_view, size_t> varIndex;
  std::vector<uint64_t> tripleVars(n, 0);
  for (size_t i = 0; i < n; ++i) {
    for (const auto& term : input.triples_[i]) {
      if (isVariable(term)) {
        auto idx = varIndex.try_emplace(term, varIndex.size()).first->second;
        if (idx >= 64) {
          return std::nullopt;
        }
        tripleVars[i] |= uint64_t{1} << idx;
      }
    }
  }
  const size_t nv = varIndex.size();
  if (nv == 0) {
    return std::nullopt;
  }
  std::vector<uint64_t> filterVars(nf, 0);
  for (size_t j = 0; j < nf; ++j) {
    for (const auto& var : input.filters_[j].variables_) {
      auto it = varIndex.find(var);
      if (it == varIndex.end()) {
        return std::nullopt;
      }
      filterVars[j] |= uint64_t{1} << it->second;
    }
  }

  // The connected triple sets, and the filters applicable to each of them.
  const uint64_t full = (uint64_t{1} << n) - 1;
  std::vector<uint64_t> varsOf(full + 1, 0);
  std::vector<uint8_t> connected(full + 1, 0);
  for (uint64_t m = 1; m <= full; ++m) {
    varsOf[m] = varsOf[m & (m - 1)] | tripleVars[std::countr_zero(m)];
    if (std::has_single_bit(m)) {
      connected[m] = 1;
      continue;
    }
    forEachBit(m, [&](size_t i) {
      uint64_t rest = m & ~(uint64_t{1} << i);
      connected[m] |= connected[rest] && (tripleVars[i] & varsOf[rest]);
    });
  }
  if (!connected[full]) {
    return std::nullopt;
  }
  std::vector<uint64_t> masks;
  for (uint64_t m = 1; m <= full; ++m) {
    if (connected[m]) {
      masks.push_back(m);
    }
  }
  std::stable_sort(masks.begin(), masks.end(), [](uint64_t a, uint64_t b) {
    return std::popcount(a) < std::popcount(b);
  });
  std::vector<uint64_t> applicableFilters(full + 1, 0);
  for (uint64_t m : masks) {
    for (size_t j = 0; j < nf; ++j) {
      if ((filterVars[j] & ~varsOf[m]) == 0) {
        applicableFilters[m] |= uint64_t{1} << j;
      }
    }
  }
  auto applicable = [&](uint64_t m) { return applicableFilters[m]; };

  // The groups (triple set, filter set) in the order of the dynamic program.
  struct Group {
    uint64_t triples_;
    uint64_t filters_;
  };
  std::vector<Group> groups;
  absl::flat_hash_map<uint64_t, uint32_t> groupIndex;
  auto key = [](uint64_t triples, uint64_t filters) {
    return (triples << maxFilters) | filters;
  };
  absl::flat_hash_map<uint64_t, std::vector<uint64_t>> filterSubsets;
  for (uint64_t m : masks) {
    auto& subsets = filterSubsets[m] = subsetsBySize(applicable(m));
    for (uint64_t f : subsets) {
      groupIndex.emplace(key(m, f), static_cast<uint32_t>(groups.size()));
      groups.push_back({m, f});
    }
    if (groups.size() > maxGroups) {
      return std::nullopt;
    }
  }
  auto indexOf = [&](uint64_t triples, uint64_t filters) -> int64_t {
    return groupIndex.at(key(triples, filters));
  };

  // The transitions (steps) into each group, in the same order.
  std::vector<int64_t> ta, tb, tf, to;
  for (uint64_t m : masks) {
    const uint64_t lowest = m & -m;
    const uint64_t app = applicable(m);
    for (uint64_t f : filterSubsets.at(m)) {
      int64_t out = indexOf(m, f);
      forEachBit(f, [&](size_t j) {
        ta.push_back(indexOf(m, f & ~(uint64_t{1} << j)));
        tb.push_back(-1);
        tf.push_back(static_cast<int64_t>(j));
        to.push_back(out);
      });
      for (uint64_t sub = (m - 1) & m; sub != 0; sub = (sub - 1) & m) {
        uint64_t m1 = sub, m2 = m & ~sub;
        if (!(m1 & lowest) || !connected[m1] || !connected[m2] ||
            !(varsOf[m1] & varsOf[m2])) {
          continue;
        }
        uint64_t app2 = app & applicable(m2);
        uint64_t f1Mask = f & applicable(m1);
        for (uint64_t f1 = f1Mask;; f1 = (f1 - 1) & f1Mask) {
          uint64_t f2 = f & ~f1;
          if ((f2 & ~app2) == 0) {
            ta.push_back(indexOf(m1, f1));
            tb.push_back(indexOf(m2, f2));
            tf.push_back(-1);
            to.push_back(out);
          }
          if (f1 == 0) {
            break;
          }
        }
      }
    }
    if (ta.size() > maxTransitions) {
      return std::nullopt;
    }
  }
  const size_t numGroups = groups.size();
  const size_t numTransitions = ta.size();
  auto modelStart = steady_clock::now();

  // Inputs of the query encoder: the term ids of each triple's locally
  // canonical form (variables renamed `?v0`, `?v1`, ... per triple) and the
  // character ids of the filter lines.
  std::vector<int64_t> ids(n * 4);
  for (size_t i = 0; i < n; ++i) {
    std::vector<std::string_view> localVars;
    for (size_t s = 0; s < 3; ++s) {
      const auto& term = input.triples_[i][s];
      std::string lookup;
      if (isVariable(term)) {
        auto it = std::find(localVars.begin(), localVars.end(),
                            std::string_view{term});
        if (it == localVars.end()) {
          localVars.push_back(term);
          it = localVars.end() - 1;
        }
        lookup = absl::StrCat("?v", it - localVars.begin());
      }
      const std::string& t = isVariable(term) ? lookup : term;
      auto it = impl.vocabulary_.find(t);
      ids[i * 4 + s] =
          it == impl.vocabulary_.end() ? impl.unknownId_ : it->second;
    }
    ids[i * 4 + 3] = impl.noGraphId_;
  }
  const size_t nfe = std::max<size_t>(nf, 1);
  std::vector<std::vector<int64_t>> lines;
  for (const auto& filter : input.filters_) {
    lines.push_back(charIds(filterLine(filter.text_), impl.maxFilterChars_));
  }
  if (lines.empty()) {
    lines.push_back(charIds("FILTER", impl.maxFilterChars_));
  }
  size_t maxLen = 1;
  for (const auto& l : lines) maxLen = std::max(maxLen, l.size());
  std::vector<int64_t> fbytes(nfe * maxLen, 0);
  for (size_t j = 0; j < nfe; ++j) {
    std::copy(lines[j].begin(), lines[j].end(), fbytes.begin() + j * maxLen);
  }
  std::vector<Ort::Value> queryIn;
  queryIn.push_back(tensor(ids.data(), ids.size(), {int64_t(n), 4}));
  queryIn.push_back(
      tensor(fbytes.data(), fbytes.size(), {int64_t(nfe), int64_t(maxLen)}));
  auto queryOut = run(impl.query_, {"ids", "fbytes"}, queryIn,
                      {"H", "PT", "VS", "FT", "FV"});

  // Incidences of triple slots and filters with the component's variables.
  std::vector<float> sv(n * 4 * nv, 0.0f), fi(nfe * nv, 0.0f);
  for (size_t i = 0; i < n; ++i) {
    for (size_t s = 0; s < 3; ++s) {
      const auto& term = input.triples_[i][s];
      if (isVariable(term)) {
        sv[(i * 4 + s) * nv + varIndex.at(term)] = 1.0f;
      }
    }
  }
  for (size_t j = 0; j < nf; ++j) {
    forEachBit(filterVars[j], [&](size_t v) { fi[j * nv + v] = 1.0f; });
  }

  // The group encoder, in buckets of groups with the same number of tokens
  // (CLS, triples, variables, filters), so that there is no padding.
  std::vector<float> groupVecs(numGroups * impl.groupDim_);
  std::map<size_t, std::vector<uint32_t>> buckets;
  for (uint32_t k = 0; k < numGroups; ++k) {
    const auto& g = groups[k];
    buckets[1 + std::popcount(g.triples_) + std::popcount(varsOf[g.triples_]) +
            std::popcount(g.filters_)]
        .push_back(k);
  }
  constexpr size_t chunkSize = 1024;
  for (const auto& [numTokens, members] : buckets) {
    for (size_t begin = 0; begin < members.size(); begin += chunkSize) {
      size_t end = std::min(members.size(), begin + chunkSize);
      size_t k = end - begin;
      std::vector<float> p(k * n, 0.0f);
      std::vector<int64_t> idx;
      idx.reserve(k * numTokens);
      for (size_t r = 0; r < k; ++r) {
        const auto& g = groups[members[begin + r]];
        idx.push_back(0);
        forEachBit(g.triples_, [&](size_t i) {
          p[r * n + i] = 1.0f;
          idx.push_back(static_cast<int64_t>(1 + i));
        });
        forEachBit(varsOf[g.triples_], [&](size_t v) {
          idx.push_back(static_cast<int64_t>(1 + n + v));
        });
        forEachBit(g.filters_, [&](size_t j) {
          idx.push_back(static_cast<int64_t>(1 + n + nv + j));
        });
      }
      std::vector<Ort::Value> in;
      in.push_back(queryOut[1].view());
      in.push_back(queryOut[2].view());
      in.push_back(queryOut[3].view());
      in.push_back(tensor(sv.data(), sv.size(), {int64_t(n), 4, int64_t(nv)}));
      in.push_back(tensor(fi.data(), fi.size(), {int64_t(nfe), int64_t(nv)}));
      in.push_back(tensor(p.data(), p.size(), {int64_t(k), int64_t(n)}));
      in.push_back(
          tensor(idx.data(), idx.size(), {int64_t(k), int64_t(numTokens)}));
      auto out = run(impl.groups_, {"PT", "VS", "FT", "SV", "FI", "P", "idx"},
                     in, {"gv"});
      const float* gv = out[0].data();
      for (size_t r = 0; r < k; ++r) {
        std::copy_n(gv + r * impl.groupDim_, impl.groupDim_,
                    groupVecs.begin() + members[begin + r] * impl.groupDim_);
      }
    }
  }

  // The step costs of all transitions (log predicted ms, up to a constant).
  std::vector<float> pAll(numGroups * n, 0.0f), fAll(numGroups * nfe, 0.0f);
  for (size_t k = 0; k < numGroups; ++k) {
    forEachBit(groups[k].triples_, [&](size_t i) { pAll[k * n + i] = 1.0f; });
    forEachBit(groups[k].filters_, [&](size_t j) { fAll[k * nfe + j] = 1.0f; });
  }
  std::vector<float> cost(numTransitions);
  constexpr size_t stepChunk = 1 << 17;
  for (size_t begin = 0; begin < numTransitions; begin += stepChunk) {
    size_t e = std::min(numTransitions, begin + stepChunk) - begin;
    std::vector<Ort::Value> in;
    in.push_back(queryOut[0].view());
    in.push_back(queryOut[4].view());
    in.push_back(tensor(groupVecs.data(), groupVecs.size(),
                        {int64_t(numGroups), int64_t(impl.groupDim_)}));
    in.push_back(
        tensor(pAll.data(), pAll.size(), {int64_t(numGroups), int64_t(n)}));
    in.push_back(
        tensor(fAll.data(), fAll.size(), {int64_t(numGroups), int64_t(nfe)}));
    for (auto* t : {&ta, &tb, &tf, &to}) {
      in.push_back(tensor(t->data() + begin, e, {int64_t(e)}));
    }
    auto out =
        run(impl.steps_, {"H", "FV", "gv", "P", "Fm", "ta", "tb", "tf", "to"},
            in, {"cost"});
    std::copy_n(out[0].data(), e, cost.begin() + begin);
  }
  auto modelEnd = steady_clock::now();

  // The exact dynamic program over the groups: the cheapest predicted time to
  // build each group (log of the sum of its steps' predicted times).
  constexpr double inf = std::numeric_limits<double>::infinity();
  std::vector<double> best(numGroups, inf);
  std::vector<std::pair<int64_t, int64_t>> back(numGroups, {-1, -1});
  for (size_t i = 0; i < n; ++i) {
    best[indexOf(uint64_t{1} << i, 0)] = -inf;
  }
  for (size_t t = 0; t < numTransitions; ++t) {
    double v = logAddExp(cost[t], best[ta[t]]);
    if (tb[t] >= 0) {
      v = logAddExp(v, best[tb[t]]);
    }
    if (v < best[to[t]]) {
      best[to[t]] = v;
      back[to[t]] = {ta[t], tb[t]};
    }
  }
  int64_t root = indexOf(full, (uint64_t{1} << nf) - 1);
  if (best[root] == inf) {
    return std::nullopt;
  }
  ComponentPlan result;
  std::vector<int64_t> todo{root};
  while (!todo.empty()) {
    int64_t k = todo.back();
    todo.pop_back();
    if (back[k].first < 0) {
      continue;
    }
    result.groups_.emplace_back(groups[k].triples_, groups[k].filters_);
    todo.push_back(back[k].first);
    if (back[k].second >= 0) {
      todo.push_back(back[k].second);
    }
  }
  result.numGroups_ = numGroups;
  result.numTransitions_ = numTransitions;
  result.modelTime_ = duration_cast<microseconds>(modelEnd - modelStart);
  result.planningTime_ =
      duration_cast<microseconds>(steady_clock::now() - start);
  return result;
}

#else  // QLEVER_HAS_ONNXRUNTIME

struct NeuralPlanner::Impl {};

// _____________________________________________________________________________
bool NeuralPlanner::isAvailable() { return false; }

// _____________________________________________________________________________
std::shared_ptr<const NeuralPlanner> NeuralPlanner::get(const std::string&,
                                                        size_t) {
  throw std::runtime_error(
      "The neural query planner is not available: QLever was built without "
      "ONNX Runtime (-DQLEVER_NEURAL_PLANNER_ONNXRUNTIME=<dir>)");
}

// _____________________________________________________________________________
std::optional<ComponentPlan> NeuralPlanner::plan(const ComponentInput&) const {
  return std::nullopt;
}

#endif  // QLEVER_HAS_ONNXRUNTIME

// _____________________________________________________________________________
NeuralPlanner::NeuralPlanner(std::unique_ptr<Impl> impl)
    : impl_{std::move(impl)} {}

// _____________________________________________________________________________
NeuralPlanner::~NeuralPlanner() = default;

}  // namespace qlever::neural
