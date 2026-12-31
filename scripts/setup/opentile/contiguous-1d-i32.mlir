// RUN: tile-opt --npu-normalize %s | FileCheck %s

// With start = 2147483646, the third i32 addition wraps. The i64 bias
// keeps the resulting offsets nonnegative. A stride-one view constructed
// from just the first lane would address different elements.
// CHECK-LABEL: func.func @potential_i32_wrap(
// CHECK-NOT: memref.reinterpret_cast %arg0
// CHECK: scf.for
// CHECK: arith.addi {{.*}} : i32
// CHECK: memref.load %arg0
// CHECK: return
func.func @potential_i32_wrap(%src: memref<?xf16>, %dst: memref<?xf16>,
                              %start: i32) {
  %lane = npu.iota : tensor<32xi32>
  %origin = npu.broadcast %start : i32 -> tensor<32xi32>
  %relative = npu.add %origin, %lane : tensor<32xi32>, tensor<32xi32> -> tensor<32xi32>
  %wide = npu.cvt %relative : tensor<32xi32> -> tensor<32xi64> {type_fn = #npu.cast<cast_signed>}
  %bias = arith.constant 2147483648 : i64
  %tile_bias = npu.broadcast %bias : i64 -> tensor<32xi64>
  %offset = npu.add %wide, %tile_bias : tensor<32xi64>, tensor<32xi64> -> tensor<32xi64>
  %v = "npu.load"(%src, %offset) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>}> : (memref<?xf16>, tensor<32xi64>) -> tensor<32xf16>
  "npu.store"(%dst, %lane, %v) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> : (memref<?xf16>, tensor<32xi32>, tensor<32xf16>) -> ()
  return
}

// The scalar origin has a proven upper bound for all 32 lanes. The
// established conservative address analysis should keep this path tiled.
// CHECK-LABEL: func.func @proven_i32_contiguous(
// CHECK: memref.reinterpret_cast %arg0 to offset: {{.*}}, sizes: [32], strides: [1]
// CHECK-NOT: memref.load %arg0
// CHECK: return
func.func @proven_i32_contiguous(%src: memref<?xf16>, %dst: memref<?xf16>,
                                 %start: i32) {
  %last_start = arith.constant 2147483616 : i32
  %bounded_start = arith.minsi %start, %last_start : i32
  %lane = npu.iota : tensor<32xi32>
  %origin = npu.broadcast %bounded_start : i32 -> tensor<32xi32>
  %offset = npu.add %origin, %lane : tensor<32xi32>, tensor<32xi32> -> tensor<32xi32>
  %v = "npu.load"(%src, %offset) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>}> : (memref<?xf16>, tensor<32xi32>) -> tensor<32xf16>
  "npu.store"(%dst, %lane, %v) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> : (memref<?xf16>, tensor<32xi32>, tensor<32xf16>) -> ()
  return
}
