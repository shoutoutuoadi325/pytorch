// Copyright (c) Meta Platforms, Inc. and affiliates.

#ifdef USE_C10D_NCCL

#include <torch/csrc/distributed/c10d/nccl2/NCCLMemAllocator.hpp>

#include <algorithm>
#include <utility>

#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/distributed/c10d/nccl2/NcclApi.hpp>
#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

namespace c10d::nccl2 {

NCCLMemAllocator::NCCLMemAllocator(ProcessGroupNCCL& pg, bool symm)
    : CUDAPluggableAllocator(
          [this](size_t size, int device, cudaStream_t /*stream*/) {
            return allocSegment(size, device);
          },
          [this](void* ptr, size_t /*size*/, int device, cudaStream_t) {
            freeSegment(ptr, device);
          }),
      nccl_api_(std::make_shared<DefaultNcclApi>()),
      symm_(symm),
      pg_(&pg) {}

void* NCCLMemAllocator::allocSegment(size_t size, int device) {
  at::cuda::OptionalCUDAGuard gpuGuard(device);
  void* ptr = nullptr;
  auto rc = nccl_api_->memAlloc(&ptr, size);
  TORCH_CHECK(
      rc == ncclSuccess,
      "ncclMemAlloc failed: ",
      nccl_api_->getErrorString(rc));
  const auto deviceIndex = static_cast<c10::DeviceIndex>(device);
  std::lock_guard<std::mutex> lock(mutex_);
  if (pg_ != nullptr) {
    try {
      pg_->register_address(ptr, size, deviceIndex, symm_);
    } catch (...) {
      NCCL_CHECK_IGNORE(
          nccl_api_, nccl_api_->memFree(ptr), "ncclMemFree failed");
      throw;
    }
  }
  segments_.push_back({ptr, size, deviceIndex});
  return ptr;
}

void NCCLMemAllocator::freeSegment(void* ptr, int device) {
  at::cuda::OptionalCUDAGuard gpuGuard(device);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = std::ranges::find(segments_, ptr, &Segment::ptr);
    TORCH_INTERNAL_ASSERT(it != segments_.end(), "freeing an unknown segment");
    segments_.erase(it);
    if (pg_ != nullptr) {
      pg_->deregister_address(ptr);
    }
  }
  auto rc = nccl_api_->memFree(ptr);
  TORCH_CHECK(
      rc == ncclSuccess, "ncclMemFree failed: ", nccl_api_->getErrorString(rc));
}

void NCCLMemAllocator::registerSegments() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (pg_ == nullptr) {
    return;
  }
  for (const auto& segment : segments_) {
    pg_->register_address(segment.ptr, segment.size, segment.device, symm_);
  }
}

void NCCLMemAllocator::deregisterSegments() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (pg_ == nullptr) {
    return;
  }
  for (const auto& segment : segments_) {
    pg_->deregister_address(segment.ptr);
  }
}

void NCCLMemAllocator::detach() {
  std::lock_guard<std::mutex> lock(mutex_);
  // Clear first: the process group is about to be destroyed, so it must not
  // stay reachable even if a deregistration throws.
  auto* pg = std::exchange(pg_, nullptr);
  if (pg == nullptr) {
    return;
  }
  for (const auto& segment : segments_) {
    pg->deregister_address(segment.ptr);
  }
}

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
