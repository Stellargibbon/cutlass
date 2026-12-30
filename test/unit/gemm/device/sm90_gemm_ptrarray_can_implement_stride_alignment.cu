/***************************************************************************************************
 * Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
/*! \file
    \brief can_implement() alignment tests for per-group strides of Ptr-Array GEMM
*/

#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"

#include "cute/tensor.hpp"

#include "../../common/cutlass_unit_test.h"

#if defined(CUTLASS_ARCH_MMA_MODIFIABLE_TMA_SM90_SUPPORTED)

using namespace cute;

namespace {

using ElementA = cutlass::bfloat16_t;
using LayoutA  = cutlass::layout::RowMajor;
using ElementB = cutlass::bfloat16_t;
using LayoutB  = cutlass::layout::ColumnMajor;
using ElementAccumulator = float;

using TileShape = Shape<_128, _128, _64>;
using ClusterShape = Shape<_2, _2, _1>;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
    ElementA, LayoutA *, 8,
    ElementB, LayoutB *, 8,
    ElementAccumulator,
    TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<0>,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative
  >::CollectiveOp;

using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
using StrideA = typename CollectiveMainloop::InternalStrideA;
using StrideB = typename CollectiveMainloop::InternalStrideB;

// bf16 row-major A: stride<0> = ldA (elements), stride<1> = 1
StrideA stride_a(int ld) { return StrideA{int64_t(ld), Int<1>{}, Int<0>{}}; }
StrideB stride_b(int ld) { return StrideB{int64_t(ld), Int<1>{}, Int<0>{}}; }

ProblemShape two_groups() {
  static Shape<int, int, int> host[2] = {
    make_shape(256, 256, 512), make_shape(256, 256, 512)
  };
  ProblemShape ps;
  ps.num_groups = 2;
  ps.problem_shapes = nullptr;
  ps.host_problem_shapes = host;
  return ps;
}

} // namespace

// ldA = 516 bf16 for K = 512 is 1032 B: extents are 16 B aligned, the leading
// dimension is not. The group must be rejected by can_implement().
TEST(SM90_PtrArray_Gemm_can_implement, per_group_stride_alignment_host) {
  StrideA dA[2] = { stride_a(512), stride_a(516) };
  StrideB dB[2] = { stride_b(512), stride_b(512) };
  ElementA const* ptrA[2] = { nullptr, nullptr };
  ElementB const* ptrB[2] = { nullptr, nullptr };

  typename CollectiveMainloop::Arguments args{};
  args.ptr_A = ptrA;
  args.dA = dA;
  args.ptr_B = ptrB;
  args.dB = dB;

  EXPECT_FALSE(CollectiveMainloop::can_implement(two_groups(), args));

  // control: both groups aligned (ldA = 520 bf16 = 1040 B)
  StrideA dA_ok[2] = { stride_a(512), stride_a(520) };
  args.dA = dA_ok;
  EXPECT_TRUE(CollectiveMainloop::can_implement(two_groups(), args));
}

// The stride array of a real grouped GEMM lives in device memory.
TEST(SM90_PtrArray_Gemm_can_implement, per_group_stride_alignment_device) {
  StrideA h[2] = { stride_a(512), stride_a(516) };
  StrideA* dA_dev = nullptr;
  ASSERT_EQ(cudaMalloc(&dA_dev, sizeof(h)), cudaSuccess);
  ASSERT_EQ(cudaMemcpy(dA_dev, h, sizeof(h), cudaMemcpyHostToDevice), cudaSuccess);

  StrideB dB[2] = { stride_b(512), stride_b(512) };
  ElementA const* ptrA[2] = { nullptr, nullptr };
  ElementB const* ptrB[2] = { nullptr, nullptr };

  typename CollectiveMainloop::Arguments args{};
  args.ptr_A = ptrA;
  args.dA = dA_dev;
  args.ptr_B = ptrB;
  args.dB = dB;

  EXPECT_FALSE(CollectiveMainloop::can_implement(two_groups(), args));

  StrideA h_ok[2] = { stride_a(512), stride_a(520) };
  ASSERT_EQ(cudaMemcpy(dA_dev, h_ok, sizeof(h_ok), cudaMemcpyHostToDevice), cudaSuccess);
  EXPECT_TRUE(CollectiveMainloop::can_implement(two_groups(), args));

  cudaFree(dA_dev);
}

#endif
