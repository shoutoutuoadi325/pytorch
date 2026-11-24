// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// Allocator behind torch.cuda.MemPool(backend.allocator(symm)). Its segments
// come from ncclMemAlloc. They are registered with the process group that
// created the allocator when allocated, and deregistered when the pool frees
// them (empty_cache or the pool's destruction). The caching allocator calls
// raw_alloc/raw_delete without holding its own mutex, so the collective
// NCCL_WIN_COLL_SYMMETRIC (de)registration of a symm allocator can run here.
//
// The caching allocator does not tell an allocator which pool it serves, so
// each MemPool needs its own NCCLMemAllocator; getMemAllocator() returns a new
// one per call.

#pragma once

#ifdef USE_C10D_NCCL

#include <memory>
#include <mutex>
#include <vector>

#include <torch/csrc/cuda/CUDAPluggableAllocator.h>

namespace c10d::nccl2 {

class NcclApi;
class ProcessGroupNCCL;

class TORCH_API NCCLMemAllocator final
    : public torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator {
 public:
  // symm also gives every segment a collective symmetric window, so every rank
  // must allocate the pool's segments in the same order and sizes, and free
  // them together.
  NCCLMemAllocator(ProcessGroupNCCL& pg, bool symm);

  bool symm() const {
    return symm_;
  }
  // Register or deregister the live segments with the process group's current
  // communicator, as it is created or torn down.
  void registerSegments();
  void deregisterSegments();
  // Deregisters the live segments and stops registering new ones. The process
  // group calls this before it is destroyed.
  void detach();

 private:
  struct Segment {
    void* ptr;
    size_t size;
    c10::DeviceIndex device;
  };

  void* allocSegment(size_t size, int device);
  void freeSegment(void* ptr, int device);

  std::shared_ptr<NcclApi> nccl_api_;
  const bool symm_;
  // Held across the NCCL calls, which take the process group's
  // memory_registration_mutex_; ProcessGroupNCCL must not call into the
  // allocator while holding that mutex.
  std::mutex mutex_;
  // A raw pointer, cleared by detach(): a weak_intrusive_ptr would delay
  // ~ProcessGroupNCCL until the pool goes away.
  ProcessGroupNCCL* pg_;
  // In allocation order, which is the cross-rank order for collective window
  // registration.
  std::vector<Segment> segments_;
};

} // namespace c10d::nccl2

#endif // USE_C10D_NCCL
