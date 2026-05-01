#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>

#include <c10/macros/Export.h>

namespace c10d::fluidft {

// FluidFT recovery seam.
//
// PyTorch's NCCL watchdog takes 60-80 s to surface a collective failure
// to Python (collective timeout + flight-recorder dump + watchdog
// termination). For sub-second recovery, FluidFT installs a callback that
// fires synchronously when the watchdog detects an exception, before
// abort() and before the exception propagates out of loss.backward().
//
// HandledMode controls whether the original abort+throw path runs.
// kThrow (default, no callback registered) preserves stock behavior.
// kSwallow tells ProcessGroupNCCL to skip abort and let the caller drive
// recovery — used by the peer-broadcast path that wants survivors' GPU
// state intact.

enum class HandledMode : int32_t {
  kThrow = 0,
  kSwallow = 1,
};

using ExceptionCallback = std::function<HandledMode(
    const std::string& process_group_desc,
    uint64_t sequence_number)>;

using ReducerBucketCallback = std::function<void(
    int64_t bucket_index,
    int64_t bucket_count)>;

class TORCH_API FluidftRegistry {
 public:
  static FluidftRegistry& instance();

  void set_exception_callback(ExceptionCallback cb) noexcept;
  void clear_exception_callback() noexcept;

  void set_reducer_bucket_callback(ReducerBucketCallback cb) noexcept;
  void clear_reducer_bucket_callback() noexcept;

  HandledMode notify_exception(
      const std::string& process_group_desc,
      uint64_t sequence_number) noexcept;

  void notify_reducer_bucket(int64_t bucket_index, int64_t bucket_count) noexcept;

  bool has_exception_callback() const noexcept {
    return has_exception_cb_.load(std::memory_order_relaxed);
  }

  bool has_reducer_bucket_callback() const noexcept {
    return has_bucket_cb_.load(std::memory_order_relaxed);
  }

 private:
  FluidftRegistry() = default;
  ~FluidftRegistry() = default;
  FluidftRegistry(const FluidftRegistry&) = delete;
  FluidftRegistry& operator=(const FluidftRegistry&) = delete;

  mutable std::mutex mu_;
  ExceptionCallback exception_cb_;
  ReducerBucketCallback bucket_cb_;
  std::atomic<bool> has_exception_cb_{false};
  std::atomic<bool> has_bucket_cb_{false};
};

TORCH_API HandledMode recordNcclWorkException(
    const std::string& process_group_desc,
    uint64_t sequence_number) noexcept;

TORCH_API void recordReducerBucketIssued(
    int64_t bucket_index,
    int64_t bucket_count) noexcept;

}  // namespace c10d::fluidft
