// Copyright 2026 The QLever Authors, in particular:
//
// 2026 Robin Textor-Falconi <textorr@cs.uni-freiburg.de>, UFR

// UFR = University of Freiburg, Chair of Algorithms and Data Structures

// You may not use this file except in compliance with the Apache 2.0 License,
// which can be found in the `LICENSE` file at the root of the QLever project.

#ifndef QLEVER_SRC_ENGINE_OPERATION_RUNTIMEJOINFILTER_H
#define QLEVER_SRC_ENGINE_OPERATION_RUNTIMEJOINFILTER_H

#include <absl/container/inlined_vector.h>

#include <memory>
#include <optional>
#include <vector>

#include "engine/Result.h"
#include "index/Permutation.h"

// The lazy input of a join (the "join side") that restricts an `IndexScan`
// (the "scan side") to the blocks that can match one of its values in the join
// column. The scan can be anywhere in the other input of the join, see
// `Operation::makeTreeWithRuntimeJoinFilter`.
//
// The scan attaches itself via `tryAttachScan` when it is computed. If the join
// side is consumed before a scan has attached, then no scan can attach anymore
// and the join side yields the input unchanged.
//
// If the input is fully materialized, then the join uses it as it is (there is
// no join side), and the scan reads the blocks that match its join column (see
// `materializedJoinColumn`).
//
// NOTE: Both sides must be consumed from the same thread or with proper
// synchronization between the threads (as given by the lazy joins, which never
// run the producing and the consuming thread at the same time).
class RuntimeJoinFilter {
 public:
  // If `filterJoinSide` is true, then the join side skips the tables of the
  // input that can't match any block of the scan. This is only correct if the
  // join drops the rows of the join side that have no match (inner join).
  RuntimeJoinFilter(ColumnIndex joinColumn, bool filterJoinSide);

  // Set the input (the tables of the join side). Must be called exactly once,
  // before the scan or the join side is consumed.
  void setInput(Result::LazyResult input);

  // Like the above, but keep `input` alive as long as this filter exists. If
  // `input` is fully materialized, there is no join side.
  void setInput(std::shared_ptr<const Result> input);

  // For the attached scan: If the input is fully materialized, return its join
  // column, else `std::nullopt`.
  std::optional<ConstIdColumnRef> materializedJoinColumn() const;

  // Return the join side. Must be called at most once.
  static Result::LazyResult joinSide(std::shared_ptr<RuntimeJoinFilter> self);

  // Attach the scan with the given block metadata. Return false if the scan
  // can't attach, because another scan has attached or the join side has
  // already been started without a scan.
  bool tryAttachScan(Permutation::MetadataAndBlocks metaBlocks);

  // For the attached scan: Return true if the input has UNDEF values in the
  // join column (the scan then has to read all its blocks).
  bool hasUndef();

  // For the attached scan: Return the next blocks to read, or an empty vector
  // if there are no more matching blocks.
  std::vector<CompressedBlockMetadata> nextBlocksForScan();

  // For the attached scan: The total number of blocks of the scan.
  size_t numBlocksAll() const { return metaBlocks().sizeBlockMetadata_; }

 private:
  enum struct Status { Running, ScanSideExhausted, BothSidesExhausted };

  std::shared_ptr<const Result> keepInputAlive_;
  // The input if it is fully materialized.
  std::shared_ptr<const Result> materializedInput_;
  // The input that yields the tables to be joined with the index scan.
  std::optional<Result::LazyResult> generatorStorage_;
  // The column index of the join column in the tables of the input.
  ColumnIndex joinColumn_;
  // Metadata and blocks of the attached scan, `nullopt` if no scan is attached.
  std::optional<Permutation::MetadataAndBlocks> metaBlocks_;
  // See the constructor.
  bool filterJoinSide_ = true;
  // True once `joinSide()` has been consumed for the first time.
  bool joinSideStarted_ = false;
  // The iterator of the generator that is currently being consumed.
  std::optional<Result::LazyResult::iterator> iterator_ = std::nullopt;
  // Values returned by the generator that have not been re-yielded yet.
  // Typically we expect only 3 or less values to be prefetched (this is an
  // implementation detail of `BlockZipperJoinImpl`).
  using PrefetchStorage = absl::InlinedVector<Result::IdTableVocabPair, 3>;
  PrefetchStorage prefetchedValues_{};
  // Metadata of blocks that still need to be read.
  std::vector<CompressedBlockMetadata> pendingBlocks_{};
  // The join column entry in the last block that has already been fetched.
  std::optional<Id> lastEntryInBlocks_ = std::nullopt;
  // Indicates if the generator has yielded any undefined values.
  bool hasUndef_ = false;
  // Note: If the scan side is completely exhausted, we still might see
  // matching blocks from the join side that match a previously yielded block
  // from the scan side, hence the necessity of the `ScanSideExhausted` status.
  Status status_ = Status::Running;

  Result::LazyResult& generator() { return generatorStorage_.value(); }
  Permutation::MetadataAndBlocks& metaBlocks() { return metaBlocks_.value(); }
  const Permutation::MetadataAndBlocks& metaBlocks() const {
    return metaBlocks_.value();
  }

  // Advance the `iterator` to the next non-empty table. Set `hasUndef_` to true
  // if the first table is undefined. Also set `status_` to
  // `BothSidesExhausted` if the generator has been fully consumed.
  void advanceInputToNextNonEmptyTable();

  // If (in the case of the join side not being filtered), the buffer for tables
  // from the join side grows too large, add a dummy block (a block from the
  // index scan, that might match nothing on the join side) to the pending
  // blocks. This is used in `fetch()` to enforce the invariant, that it always
  // returns with nonempty next values for both the join and scan side.
  void pushDummyBlockIfBufferTooLarge();

  // Consume the next non-empty table from the generator and calculate the next
  // matching blocks from the index scan. This function guarantees that after
  // it returns, both `prefetchedValues_` and `pendingBlocks_` contain at least
  // one element, unless the respective side is exhausted.
  void fetch();
};

#endif  // QLEVER_SRC_ENGINE_OPERATION_RUNTIMEJOINFILTER_H
