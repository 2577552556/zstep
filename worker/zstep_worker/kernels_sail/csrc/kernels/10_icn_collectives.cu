namespace {

__global__ void icn_allreduce_bf16_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    uint64_t* __restrict__ control,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t slot_stride_bytes,
    int64_t oneshot_max_vecs,
    int64_t num_vecs,
    int rank,
    int world_size) {
    __shared__ unsigned long long s_step;
    __shared__ int s_abort;
    __shared__ char* s_peers[kMaxRanks];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gdim = gridDim.x;
    if (tid < world_size) {
        s_peers[tid] = reinterpret_cast<char*>(peer_ptrs[tid]);
    }
    if (tid == 0) {
        const unsigned long long next = static_cast<unsigned long long>(control[bid] + 1ULL);
        control[bid] = next;
        s_step = next;
        s_abort = 0;
    }
    __syncthreads();

    const unsigned long long step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & (kRingSlots - 1));
    char* my_base = s_peers[rank];

    // Ring backpressure across > kRingSlots steps
    if (step > kRingSlots) {
        const unsigned long long min_done = step - kRingSlots;
        if (tid < world_size) {
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kDoneFlagsBase, slot, bid, 0, tid),
                    min_done,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
    }

    const int64_t slot_off = kDataBaseOffset + static_cast<int64_t>(slot) * slot_stride_bytes;
    const int64_t rank_inbox_stride = slot_stride_bytes / (2 * kMaxRanks);

    if (num_vecs <= oneshot_max_vecs) {
        // One-Shot Push: contiguous 128-bit burst per peer (staggered order avoids incast).
        for (int step_p = 0; step_p < world_size; ++step_p) {
            int p = rank + step_p;
            if (p >= world_size) p -= world_size;
            uint4* __restrict__ dst = reinterpret_cast<uint4*>(
                s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
            for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
                 idx < num_vecs;
                 idx += static_cast<int64_t>(gdim) * blockDim.x) {
                dst[idx] = input[idx];
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid < world_size) {
            atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 0, rank), step);
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, tid),
                    step,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();

        for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
             idx < num_vecs;
             idx += static_cast<int64_t>(gdim) * blockDim.x) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int src = 0; src < world_size; ++src) {
                const uint4* src_buf = reinterpret_cast<const uint4*>(
                    my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                float vals[8];
                unpack_bf16x8(__ldcv(src_buf + idx), vals);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += vals[k];
            }
            output[idx] = pack_bf16x8(acc);
        }
    } else {
        // Two-Shot Staggered 128-Bit Burst Reduce-Scatter + AllGather over ICNLink.
        const int64_t chunk_vecs = (num_vecs + world_size - 1) / world_size;
        for (int step_p = 0; step_p < world_size; ++step_p) {
            int p = rank + step_p;
            if (p >= world_size) p -= world_size;
            const int64_t p_start = static_cast<int64_t>(p) * chunk_vecs;
            const int64_t p_end = min(num_vecs, p_start + chunk_vecs);
            uint4* __restrict__ dst = reinterpret_cast<uint4*>(
                s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 p_start + local_i < p_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                dst[local_i] = input[p_start + local_i];
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid < world_size) {
            atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 0, rank), step);
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, tid),
                    step,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();

        // Reduce our slice `rank` in FP32 into `output[my_start .. my_end]`
        const int64_t my_start = static_cast<int64_t>(rank) * chunk_vecs;
        const int64_t my_end = min(num_vecs, my_start + chunk_vecs);
        for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
             my_start + local_i < my_end;
             local_i += static_cast<int64_t>(gdim) * blockDim.x) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int src = 0; src < world_size; ++src) {
                const uint4* src_buf = reinterpret_cast<const uint4*>(
                    my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                float vals[8];
                unpack_bf16x8(__ldcv(src_buf + local_i), vals);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += vals[k];
            }
            output[my_start + local_i] = pack_bf16x8(acc);
        }

        // Shot 2: contiguous 128-bit burst write of reduced slice to each peer (staggered order)
        const int64_t ag_base_off = slot_off + slot_stride_bytes / 2;
        for (int step_p = 1; step_p < world_size; ++step_p) {
            int p = rank + step_p;
            if (p >= world_size) p -= world_size;
            uint4* __restrict__ ag_dst = reinterpret_cast<uint4*>(
                s_peers[p] + ag_base_off + static_cast<int64_t>(rank) * rank_inbox_stride);
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 my_start + local_i < my_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                ag_dst[local_i] = output[my_start + local_i];
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid < world_size) {
            atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 1, rank), step);
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 1, tid),
                    step,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
        __threadfence_system();

        for (int step_s = 1; step_s < world_size; ++step_s) {
            int src = rank + step_s;
            if (src >= world_size) src -= world_size;
            const int64_t s_start = static_cast<int64_t>(src) * chunk_vecs;
            const int64_t s_end = min(num_vecs, s_start + chunk_vecs);
            const uint4* ag_src = reinterpret_cast<const uint4*>(
                my_base + ag_base_off + static_cast<int64_t>(src) * rank_inbox_stride);
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 s_start + local_i < s_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                output[s_start + local_i] = __ldcv(ag_src + local_i);
            }
        }
    }

    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(flag_slot_ptr(s_peers[tid], kDoneFlagsBase, slot, bid, 0, rank), step);
    }
}

__global__ void icn_allreduce_f32_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    uint64_t* __restrict__ control,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t slot_stride_bytes,
    int64_t oneshot_max_floats,
    int64_t numel,
    int rank,
    int world_size) {
    __shared__ unsigned long long s_step;
    __shared__ int s_abort;
    __shared__ char* s_peers[kMaxRanks];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gdim = gridDim.x;
    if (tid < world_size) {
        s_peers[tid] = reinterpret_cast<char*>(peer_ptrs[tid]);
    }
    if (tid == 0) {
        const unsigned long long next = static_cast<unsigned long long>(control[bid] + 1ULL);
        control[bid] = next;
        s_step = next;
        s_abort = 0;
    }
    __syncthreads();

    const unsigned long long step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & (kRingSlots - 1));
    char* my_base = s_peers[rank];

    if (step > kRingSlots) {
        const unsigned long long min_done = step - kRingSlots;
        if (tid < world_size) {
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kDoneFlagsBase, slot, bid, 0, tid),
                    min_done,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
    }

    const int64_t slot_off = kDataBaseOffset + static_cast<int64_t>(slot) * slot_stride_bytes;
    const int64_t rank_inbox_stride = slot_stride_bytes / (2 * kMaxRanks);

    if ((numel & 3LL) == 0LL) {
        const int64_t num_vecs = numel >> 2;
        const int64_t oneshot_max_vecs = oneshot_max_floats >> 2;
        const uint4* __restrict__ in_u4 = reinterpret_cast<const uint4*>(input);
        uint4* __restrict__ out_u4 = reinterpret_cast<uint4*>(output);

        if (num_vecs <= oneshot_max_vecs) {
            for (int step_p = 0; step_p < world_size; ++step_p) {
                int p = rank + step_p;
                if (p >= world_size) p -= world_size;
                uint4* __restrict__ dst = reinterpret_cast<uint4*>(
                    s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
                     idx < num_vecs;
                     idx += static_cast<int64_t>(gdim) * blockDim.x) {
                    dst[idx] = in_u4[idx];
                }
            }
            __syncthreads();
            __threadfence_system();
            if (tid < world_size) {
                atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 0, rank), step);
                if (!spin_wait_flag(
                        flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, tid),
                        step,
                        abort_ptr)) {
                    s_abort = 1;
                }
            }
            __syncthreads();
            if (s_abort) return;
            __threadfence_system();

            for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
                 idx < num_vecs;
                 idx += static_cast<int64_t>(gdim) * blockDim.x) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (int src = 0; src < world_size; ++src) {
                    const uint4* src_buf = reinterpret_cast<const uint4*>(
                        my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                    const uint4 v = __ldcv(src_buf + idx);
                    acc0 += __uint_as_float(v.x);
                    acc1 += __uint_as_float(v.y);
                    acc2 += __uint_as_float(v.z);
                    acc3 += __uint_as_float(v.w);
                }
                uint4 packed;
                packed.x = __float_as_uint(acc0);
                packed.y = __float_as_uint(acc1);
                packed.z = __float_as_uint(acc2);
                packed.w = __float_as_uint(acc3);
                out_u4[idx] = packed;
            }
        } else {
            const int64_t chunk_vecs = (num_vecs + world_size - 1) / world_size;
            for (int step_p = 0; step_p < world_size; ++step_p) {
                int p = rank + step_p;
                if (p >= world_size) p -= world_size;
                const int64_t p_start = static_cast<int64_t>(p) * chunk_vecs;
                const int64_t p_end = min(num_vecs, p_start + chunk_vecs);
                uint4* __restrict__ dst = reinterpret_cast<uint4*>(
                    s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                     p_start + local_i < p_end;
                     local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                    dst[local_i] = in_u4[p_start + local_i];
                }
            }
            __syncthreads();
            __threadfence_system();
            if (tid < world_size) {
                atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 0, rank), step);
                if (!spin_wait_flag(
                        flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, tid),
                        step,
                        abort_ptr)) {
                    s_abort = 1;
                }
            }
            __syncthreads();
            if (s_abort) return;
            __threadfence_system();

            const int64_t my_start = static_cast<int64_t>(rank) * chunk_vecs;
            const int64_t my_end = min(num_vecs, my_start + chunk_vecs);
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 my_start + local_i < my_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (int src = 0; src < world_size; ++src) {
                    const uint4* src_buf = reinterpret_cast<const uint4*>(
                        my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                    const uint4 v = __ldcv(src_buf + local_i);
                    acc0 += __uint_as_float(v.x);
                    acc1 += __uint_as_float(v.y);
                    acc2 += __uint_as_float(v.z);
                    acc3 += __uint_as_float(v.w);
                }
                uint4 packed;
                packed.x = __float_as_uint(acc0);
                packed.y = __float_as_uint(acc1);
                packed.z = __float_as_uint(acc2);
                packed.w = __float_as_uint(acc3);
                out_u4[my_start + local_i] = packed;
            }

            const int64_t ag_base_off = slot_off + slot_stride_bytes / 2;
            for (int step_p = 1; step_p < world_size; ++step_p) {
                int p = rank + step_p;
                if (p >= world_size) p -= world_size;
                uint4* __restrict__ ag_dst = reinterpret_cast<uint4*>(
                    s_peers[p] + ag_base_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                     my_start + local_i < my_end;
                     local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                    ag_dst[local_i] = out_u4[my_start + local_i];
                }
            }
            __syncthreads();
            __threadfence_system();
            if (tid < world_size) {
                atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 1, rank), step);
                if (!spin_wait_flag(
                        flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 1, tid),
                        step,
                        abort_ptr)) {
                    s_abort = 1;
                }
            }
            __syncthreads();
            if (s_abort) return;
            __threadfence_system();

            for (int step_s = 1; step_s < world_size; ++step_s) {
                int src = rank + step_s;
                if (src >= world_size) src -= world_size;
                const int64_t s_start = static_cast<int64_t>(src) * chunk_vecs;
                const int64_t s_end = min(num_vecs, s_start + chunk_vecs);
                const uint4* ag_src = reinterpret_cast<const uint4*>(
                    my_base + ag_base_off + static_cast<int64_t>(src) * rank_inbox_stride);
                for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                     s_start + local_i < s_end;
                     local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                    out_u4[s_start + local_i] = __ldcv(ag_src + local_i);
                }
            }
        }
    } else if (numel <= oneshot_max_floats) {
        for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
             idx < numel;
             idx += static_cast<int64_t>(gdim) * blockDim.x) {
            const float v = input[idx];
            for (int p = 0; p < world_size; ++p) {
                volatile float* dst = reinterpret_cast<volatile float*>(
                    s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                dst[idx] = v;
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid < world_size) {
            atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 0, rank), step);
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, tid),
                    step,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;

        for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
             idx < numel;
             idx += static_cast<int64_t>(gdim) * blockDim.x) {
            float acc = 0.0f;
            for (int src = 0; src < world_size; ++src) {
                const volatile float* src_buf = reinterpret_cast<const volatile float*>(
                    my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                acc += src_buf[idx];
            }
            output[idx] = acc;
        }
    } else {
        const int64_t chunk = (numel + world_size - 1) / world_size;
        for (int p = 0; p < world_size; ++p) {
            const int64_t p_start = static_cast<int64_t>(p) * chunk;
            const int64_t p_end = min(numel, p_start + chunk);
            volatile float* dst = reinterpret_cast<volatile float*>(
                s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 p_start + local_i < p_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                dst[local_i] = input[p_start + local_i];
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid < world_size) {
            atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 0, rank), step);
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, tid),
                    step,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;

        const int64_t my_start = static_cast<int64_t>(rank) * chunk;
        const int64_t my_end = min(numel, my_start + chunk);
        const int64_t ag_base_off = slot_off + slot_stride_bytes / 2;
        for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
             my_start + local_i < my_end;
             local_i += static_cast<int64_t>(gdim) * blockDim.x) {
            float acc = 0.0f;
            for (int src = 0; src < world_size; ++src) {
                const volatile float* src_buf = reinterpret_cast<const volatile float*>(
                    my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
                acc += src_buf[local_i];
            }
            output[my_start + local_i] = acc;
            for (int p = 0; p < world_size; ++p) {
                if (p != rank) {
                    volatile float* ag_dst = reinterpret_cast<volatile float*>(
                        s_peers[p] + ag_base_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                    ag_dst[local_i] = acc;
                }
            }
        }
        __syncthreads();
        __threadfence_system();
        if (tid < world_size) {
            atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 1, rank), step);
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 1, tid),
                    step,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;

        for (int src = 0; src < world_size; ++src) {
            if (src == rank) continue;
            const int64_t s_start = static_cast<int64_t>(src) * chunk;
            const int64_t s_end = min(numel, s_start + chunk);
            const volatile float* ag_src = reinterpret_cast<const volatile float*>(
                my_base + ag_base_off + static_cast<int64_t>(src) * rank_inbox_stride);
            for (int64_t local_i = static_cast<int64_t>(bid) * blockDim.x + tid;
                 s_start + local_i < s_end;
                 local_i += static_cast<int64_t>(gdim) * blockDim.x) {
                output[s_start + local_i] = ag_src[local_i];
            }
        }
    }

    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(flag_slot_ptr(s_peers[tid], kDoneFlagsBase, slot, bid, 0, rank), step);
    }
}

__global__ void icn_allgather_bf16_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    uint64_t* __restrict__ control,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t slot_stride_bytes,
    int64_t outer_rows,
    int64_t vecs_per_row,
    int rank,
    int world_size) {
    __shared__ unsigned long long s_step;
    __shared__ int s_abort;
    __shared__ char* s_peers[kMaxRanks];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gdim = gridDim.x;
    if (tid < world_size) {
        s_peers[tid] = reinterpret_cast<char*>(peer_ptrs[tid]);
    }
    if (tid == 0) {
        const unsigned long long next = static_cast<unsigned long long>(control[bid] + 1ULL);
        control[bid] = next;
        s_step = next;
        s_abort = 0;
    }
    __syncthreads();

    const unsigned long long step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & (kRingSlots - 1));
    char* my_base = s_peers[rank];

    if (step > kRingSlots) {
        const unsigned long long min_done = step - kRingSlots;
        if (tid < world_size) {
            if (!spin_wait_flag(
                    flag_slot_ptr(my_base, kDoneFlagsBase, slot, bid, 0, tid),
                    min_done,
                    abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
    }

    const int64_t slot_off = kDataBaseOffset + static_cast<int64_t>(slot) * slot_stride_bytes;
    const int64_t rank_inbox_stride = slot_stride_bytes / kMaxRanks;
    const int64_t total_in_vecs = outer_rows * vecs_per_row;

    for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
         idx < total_in_vecs;
         idx += static_cast<int64_t>(gdim) * blockDim.x) {
        const uint4 v = input[idx];
        const int64_t r = idx / vecs_per_row;
        const int64_t c = idx - r * vecs_per_row;
        output[(r * world_size + rank) * vecs_per_row + c] = v;
        for (int p = 0; p < world_size; ++p) {
            if (p != rank) {
                uint4* dst = reinterpret_cast<uint4*>(
                    s_peers[p] + slot_off + static_cast<int64_t>(rank) * rank_inbox_stride);
                st_volatile_u4(dst + idx, v);
            }
        }
    }
    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(flag_slot_ptr(s_peers[tid], kReadyFlagsBase, slot, bid, 0, rank), step);
        if (!spin_wait_flag(
                flag_slot_ptr(my_base, kReadyFlagsBase, slot, bid, 0, tid),
                step,
                abort_ptr)) {
            s_abort = 1;
        }
    }
    __syncthreads();
    if (s_abort) return;

    for (int src = 0; src < world_size; ++src) {
        if (src == rank) continue;
        const uint4* src_buf = reinterpret_cast<const uint4*>(
            my_base + slot_off + static_cast<int64_t>(src) * rank_inbox_stride);
        for (int64_t idx = static_cast<int64_t>(bid) * blockDim.x + tid;
             idx < total_in_vecs;
             idx += static_cast<int64_t>(gdim) * blockDim.x) {
            const int64_t r = idx / vecs_per_row;
            const int64_t c = idx - r * vecs_per_row;
            output[(r * world_size + src) * vecs_per_row + c] = ld_volatile_u4(src_buf + idx);
        }
    }

    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(flag_slot_ptr(s_peers[tid], kDoneFlagsBase, slot, bid, 0, rank), step);
    }
}

// ---------------------------------------------------------------------------
// 2. Deterministic Local Top-2 + ICNLink P2P Top-2 Gather + Device Token Ops
// ---------------------------------------------------------------------------

struct alignas(8) ValIdxPair {
    float val;
    int32_t tok;
};

struct alignas(16) Top2Acc {
    float v1;
    int32_t i1;
    float v2;
    int32_t i2;
};

__device__ __forceinline__ void merge_candidate(Top2Acc& acc, float v, int32_t idx) {
    if (idx < 0) return;
    if (acc.i1 < 0 || v > acc.v1 || (v == acc.v1 && idx < acc.i1)) {
        acc.v2 = acc.v1;
        acc.i2 = acc.i1;
        acc.v1 = v;
        acc.i1 = idx;
    } else if (acc.i2 < 0 || v > acc.v2 || (v == acc.v2 && idx < acc.i2)) {
        acc.v2 = v;
        acc.i2 = idx;
    }
}

__device__ __forceinline__ void merge_top2(Top2Acc& acc, const Top2Acc& other) {
    merge_candidate(acc, other.v1, other.i1);
    merge_candidate(acc, other.v2, other.i2);
}

__global__ void local_top2_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ out_top2_vals,
    int32_t* __restrict__ out_top2_ids,
    int64_t stride_row,
    int vocab_per_rank) {
    __shared__ Top2Acc s_acc[256];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const __nv_bfloat16* row_ptr = logits + row * stride_row;

    Top2Acc acc{-1.0e38f, -1, -1.0e38f, -1};
    for (int col = tid; col < vocab_per_rank; col += 256) {
        const float v = __bfloat162float(row_ptr[col]);
        merge_candidate(acc, v, col);
    }
    s_acc[tid] = acc;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            merge_top2(s_acc[tid], s_acc[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_top2_vals[row * 2 + 0] = s_acc[0].v1;
        out_top2_vals[row * 2 + 1] = s_acc[0].v2;
        out_top2_ids[row * 2 + 0] = s_acc[0].i1;
        out_top2_ids[row * 2 + 1] = s_acc[0].i2;
    }
}

__global__ void icn_tp8_top2_gather_kernel(
    const float* __restrict__ local_top2_vals,
    const int32_t* __restrict__ local_top2_ids,
    int32_t* __restrict__ out_top2_tokens,
    uint32_t* __restrict__ out_top2_logit_bits,
    uint64_t* __restrict__ step_counter,
    const std::uintptr_t* __restrict__ peer_ptrs,
    const volatile uint64_t* __restrict__ abort_ptr,
    int64_t ipc_base_offset,
    int64_t num_rows,
    int64_t max_rows_per_step,
    int rank,
    int world_size,
    int vocab_per_rank) {
    // Dedicated Top-2 region at `peer_ptrs[p] + ipc_base_offset`:
    // [0..4096): ready flags (4 slots * 8 peers * 64B)
    // [4096..8192): done flags (4 slots * 8 peers * 64B)
    // [8192..): 4 slots * 8 ranks * (max_rows_per_step * 2) * sizeof(ValIdxPair)
    __shared__ unsigned long long s_step;
    __shared__ int s_abort;
    __shared__ char* s_peers[kMaxRanks];

    const int tid = threadIdx.x;
    if (tid < world_size) {
        s_peers[tid] = reinterpret_cast<char*>(peer_ptrs[tid]) + ipc_base_offset;
    }
    if (tid == 0) {
        const unsigned long long next = static_cast<unsigned long long>(step_counter[0] + 1ULL);
        step_counter[0] = next;
        s_step = next;
        s_abort = 0;
    }
    __syncthreads();

    const unsigned long long step = s_step;
    const int slot = static_cast<int>((step - 1ULL) & (kRingSlots - 1));
    char* my_top2_base = s_peers[rank];

    auto top2_ready_ptr = [](char* base, int sl, int pr) {
        return reinterpret_cast<unsigned long long*>(base + (sl * kMaxRanks + pr) * 64);
    };
    auto top2_done_ptr = [](char* base, int sl, int pr) {
        return reinterpret_cast<unsigned long long*>(base + 4096 + (sl * kMaxRanks + pr) * 64);
    };

    if (step > kRingSlots) {
        const unsigned long long min_done = step - kRingSlots;
        if (tid < world_size) {
            if (!spin_wait_flag(top2_done_ptr(my_top2_base, slot, tid), min_done, abort_ptr)) {
                s_abort = 1;
            }
        }
        __syncthreads();
        if (s_abort) return;
    }

    const int64_t pairs_per_rank = max_rows_per_step * 2;
    const int64_t slot_pair_off = static_cast<int64_t>(slot) * (kMaxRanks * pairs_per_rank);
    const int base_tok = rank * vocab_per_rank;

    for (int64_t r = tid; r < num_rows; r += blockDim.x) {
        const float v0 = local_top2_vals[r * 2 + 0];
        const int32_t t0 = base_tok + local_top2_ids[r * 2 + 0];
        const float v1 = local_top2_vals[r * 2 + 1];
        const int32_t t1 = base_tok + local_top2_ids[r * 2 + 1];
        for (int p = 0; p < world_size; ++p) {
            volatile ValIdxPair* dst =
                reinterpret_cast<volatile ValIdxPair*>(s_peers[p] + 8192) + slot_pair_off
                + static_cast<int64_t>(rank) * pairs_per_rank + r * 2;
            dst[0].val = v0;
            dst[0].tok = t0;
            dst[1].val = v1;
            dst[1].tok = t1;
        }
    }
    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(top2_ready_ptr(s_peers[tid], slot, rank), step);
        if (!spin_wait_flag(top2_ready_ptr(my_top2_base, slot, tid), step, abort_ptr)) {
            s_abort = 1;
        }
    }
    __syncthreads();
    if (s_abort) return;

    const volatile ValIdxPair* my_slot_pairs =
        reinterpret_cast<const volatile ValIdxPair*>(my_top2_base + 8192) + slot_pair_off;
    for (int64_t r = tid; r < num_rows; r += blockDim.x) {
        Top2Acc acc{-1.0e38f, -1, -1.0e38f, -1};
        for (int src = 0; src < world_size; ++src) {
            const int64_t base_idx = static_cast<int64_t>(src) * pairs_per_rank + r * 2;
            merge_candidate(acc, my_slot_pairs[base_idx + 0].val, my_slot_pairs[base_idx + 0].tok);
            merge_candidate(acc, my_slot_pairs[base_idx + 1].val, my_slot_pairs[base_idx + 1].tok);
        }
        out_top2_tokens[r * 2 + 0] = acc.i1;
        out_top2_tokens[r * 2 + 1] = acc.i2;
        out_top2_logit_bits[r * 2 + 0] = __float_as_uint(acc.v1);
        out_top2_logit_bits[r * 2 + 1] = __float_as_uint(acc.v2);
    }
    __syncthreads();
    __threadfence_system();
    if (tid < world_size) {
        atomicExch(top2_done_ptr(s_peers[tid], slot, rank), step);
    }
}

__global__ void decode_prepare_tokens_kernel(
    int32_t* __restrict__ dec_tokens,
    int32_t* __restrict__ dec_lookback,
    const int32_t* __restrict__ slot_last_tok,
    const int32_t* __restrict__ slot_lookback,
    const int32_t* __restrict__ dec_req_slots,
    const int32_t* __restrict__ dec_mode,
    int bucket,
    int max_seqs) {
    if (dec_mode[0] == 0) return;
    const int i = threadIdx.x;
    if (i < bucket) {
        const int slot = dec_req_slots[i];
        if (slot >= 0 && slot < max_seqs) {
            dec_tokens[i] = slot_last_tok[slot];
            dec_lookback[i * 3 + 0] = slot_lookback[slot * 3 + 0];
            dec_lookback[i * 3 + 1] = slot_lookback[slot * 3 + 1];
            dec_lookback[i * 3 + 2] = slot_lookback[slot * 3 + 2];
        }
    }
}

__global__ void decode_commit_tokens_kernel(
    int32_t* __restrict__ slot_last_tok,
    int32_t* __restrict__ slot_lookback,
    const int32_t* __restrict__ dec_tokens,
    const int32_t* __restrict__ dec_lookback,
    const int32_t* __restrict__ dec_req_slots,
    const int32_t* __restrict__ sampled_tokens,
    int num_active,
    int max_seqs) {
    const int i = threadIdx.x;
    if (i < num_active) {
        const int slot = dec_req_slots[i];
        if (slot >= 0 && slot < max_seqs) {
            const int32_t cur_tok = dec_tokens[i];
            const int32_t lb1 = dec_lookback[i * 3 + 1];
            const int32_t lb2 = dec_lookback[i * 3 + 2];
            slot_lookback[slot * 3 + 0] = lb1;
            slot_lookback[slot * 3 + 1] = lb2;
            slot_lookback[slot * 3 + 2] = cur_tok;
            slot_last_tok[slot] = sampled_tokens[i * 2 + 0];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. RMSNorm + Hyper-Connections (mHC) + RoPE + Inplace Quant Kernels
// ---------------------------------------------------------------------------

}  // namespace
