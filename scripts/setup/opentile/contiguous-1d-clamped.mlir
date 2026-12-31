// RUN: tile-opt --npu-normalize %s | FileCheck %s --check-prefix=PROVEN

// The in-IR clamp makes Vsafe - 32 safe independently of the runtime V.
// This is distinct from the ordinary i32 upper-bound case: without signed
// max range inference the subtraction can erase knowledge of the upper bound.
// BASE-LABEL: func.func @clamped_tile_extent(
// BASE-NOT: memref.reinterpret_cast %arg0
// BASE: scf.for
// BASE: memref.load %arg0
// BASE: return
// PROVEN-LABEL: func.func @clamped_tile_extent(
// PROVEN: memref.reinterpret_cast %arg0 to offset: {{.*}}, sizes: [32], strides: [1]
// PROVEN-NOT: memref.load %arg0
// PROVEN: return
func.func @clamped_tile_extent(%src: memref<?xf16>, %dst: memref<?xf16>,
                               %runtime_v: i32, %desired: i32) {
  %c0 = arith.constant 0 : i32
  %width = arith.constant 32 : i32
  %v = arith.maxsi %runtime_v, %width : i32
  %last = arith.subi %v, %width : i32
  %nonnegative_desired = arith.maxsi %desired, %c0 : i32
  %start = arith.minsi %nonnegative_desired, %last : i32
  %lane = npu.iota : tensor<32xi32>
  %origin = npu.broadcast %start : i32 -> tensor<32xi32>
  %offset = npu.add %origin, %lane : tensor<32xi32>, tensor<32xi32> -> tensor<32xi32>
  %v_tile = "npu.load"(%src, %offset) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>}> : (memref<?xf16>, tensor<32xi32>) -> tensor<32xf16>
  "npu.store"(%dst, %lane, %v_tile) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> : (memref<?xf16>, tensor<32xi32>, tensor<32xf16>) -> ()
  return
}
