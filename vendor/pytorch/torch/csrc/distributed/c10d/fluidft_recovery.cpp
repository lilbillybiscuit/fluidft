#include <torch/csrc/distributed/c10d/fluidft_recovery.h>

namespace c10d::fluidft {

FluidftRegistry& FluidftRegistry::instance() {
  static FluidftRegistry inst;
  return inst;
}

void FluidftRegistry::set_exception_callback(ExceptionCallback cb) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  exception_cb_ = std::move(cb);
  has_exception_cb_.store(static_cast<bool>(exception_cb_),
                           std::memory_order_release);
}

void FluidftRegistry::clear_exception_callback() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  exception_cb_ = nullptr;
  has_exception_cb_.store(false, std::memory_order_release);
}

void FluidftRegistry::set_reducer_bucket_callback(
    ReducerBucketCallback cb) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  bucket_cb_ = std::move(cb);
  has_bucket_cb_.store(static_cast<bool>(bucket_cb_),
                        std::memory_order_release);
}

void FluidftRegistry::clear_reducer_bucket_callback() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  bucket_cb_ = nullptr;
  has_bucket_cb_.store(false, std::memory_order_release);
}

HandledMode FluidftRegistry::notify_exception(
    const std::string& process_group_desc,
    uint64_t sequence_number) noexcept {
  ExceptionCallback cb;
  {
    std::lock_guard<std::mutex> lk(mu_);
    cb = exception_cb_;
  }
  if (!cb) {
    return HandledMode::kThrow;
  }
  try {
    return cb(process_group_desc, sequence_number);
  } catch (...) {
    // A throwing callback must not crash the watchdog thread. Fall back to
    // the stock abort+throw path.
    return HandledMode::kThrow;
  }
}

void FluidftRegistry::notify_reducer_bucket(
    int64_t bucket_index,
    int64_t bucket_count) noexcept {
  if (!has_bucket_cb_.load(std::memory_order_relaxed)) {
    return;
  }
  ReducerBucketCallback cb;
  {
    std::lock_guard<std::mutex> lk(mu_);
    cb = bucket_cb_;
  }
  if (!cb) {
    return;
  }
  try {
    cb(bucket_index, bucket_count);
  } catch (...) {
  }
}

HandledMode recordNcclWorkException(
    const std::string& process_group_desc,
    uint64_t sequence_number) noexcept {
  auto& reg = FluidftRegistry::instance();
  if (!reg.has_exception_callback()) {
    return HandledMode::kThrow;
  }
  return reg.notify_exception(process_group_desc, sequence_number);
}

void recordReducerBucketIssued(
    int64_t bucket_index,
    int64_t bucket_count) noexcept {
  auto& reg = FluidftRegistry::instance();
  if (!reg.has_reducer_bucket_callback()) {
    return;
  }
  reg.notify_reducer_bucket(bucket_index, bucket_count);
}

}  // namespace c10d::fluidft
