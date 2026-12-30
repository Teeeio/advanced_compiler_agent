# OpenTileIR toolchain notes

> 以下是 #139 的历史工具链记录。本次复测使用同一版默认编译器，未另行叠加下述补丁。当前实现的环境和复现步骤见 [README.md](README.md)。

The candidates in this directory were compiled with the OpenTileIR toolchain
(CANN 9.2.0, Python 3.12.9, torch 2.13.0+cpu, torch_npu 2.13.0.rc1,
TileLang 0.1.15, OpenTileAS / OpenTileConverter repositories).

Three small OpenTileAS source adjustments are used for address-stride recovery
and unmasked one-dimensional tile copies; they are reproduced below.  After
rebuilding `tile-opt`, clear the Triton kernel cache (the cache key does not
include the compiler binary) so fresh kernels are generated.

An optional environment switch in the Ascend Triton backend's `compiler.py`
(`make_npubin`) can dump generated IR offline via `OT_DUMP_ONLY`; it does not
change normal compilation.

```diff
// OpenTileAS local compiler patch used for stride analysis / DMA lowering
diff --git a/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/Memory/MemoryAccess.cpp b/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/Memory/MemoryAccess.cpp
index 7758aa7..2a333d6 100644
--- a/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/Memory/MemoryAccess.cpp
+++ b/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/Memory/MemoryAccess.cpp
@@ -307,7 +307,7 @@ static bool canUseTilePitch(const MemoryAccess &access,
     return getConstantIntValue(getAsOpFoldResult(upper[axis]));
   };
   if (shape.size() == 1)
-    return extent(0) != shape[0];
+    return steps[0].is(1) || extent(0) != shape[0];
   if (!steps[0].is(1) && !steps[1].is(1))
     return false;
   unsigned inner = steps[1].is(1) ? 1 : 0;
diff --git a/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/Memory/MemoryStrides.cpp b/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/Memory/MemoryStrides.cpp
index 56c84b1..e6db63d 100644
--- a/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/Memory/MemoryStrides.cpp
+++ b/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/Memory/MemoryStrides.cpp
@@ -196,6 +196,11 @@ static std::optional<int64_t> getConstant(Value value) {
   if (matchPattern(value, m_ConstantInt(&constant)) &&
       constant.isSignedIntN(64))
     return constant.getSExtValue();
+  Attribute attr;
+  if (matchPattern(value, m_Constant(&attr)))
+    if (auto integer = dyn_cast<IntegerAttr>(attr);
+        integer && integer.getValue().isSignedIntN(64))
+      return integer.getValue().getSExtValue();
   return std::nullopt;
 }

@@ -573,7 +578,13 @@ private:
         }
         return source;
       }
-      lossyNarrowing |= width < from;
+      if (width < from && !source.uniform()) {
+        lossyNarrowing = true;
+        if (getenv("OT_DBG_STRIDES"))
+          llvm::errs() << "[lossy] from=" << from << " to=" << width
+                       << " range=[" << (long long)source.range.lo << ","
+                       << (long long)source.range.hi << "]\n";
+      }
       result.alignment = source.alignment;
       if (zeroExtend)
         result.range = {0, (Wide(1) << from) - 1};
@@ -681,10 +692,21 @@ npu::AddressLayout npu::AddressLayout::analyze(const MemoryAccess &access,
                         isa<AtomicRMWOp>(op));
   auto facts = analysis.analyze(offset);
   AddressLayout layout;
+  if (getenv("OT_DBG_STRIDES"))
+    llvm::errs() << "[stride-analyze] lossy=" << analysis.hasLossyNarrowing() << "\n";
   if (!atomic && !analysis.hasLossyNarrowing() && !shape.empty() &&
       llvm::any_of(facts.steps, [](AxisStride step) { return !step.known; })) {
     layout.tileAxes =
         LaneAnalysis(lane, shape, LaneUse::MatrixAddress).analyze(offset).steps;
+    if (getenv("OT_DBG_STRIDES")) {
+      llvm::errs() << "[stride-analyze] matrix steps size=" << layout.tileAxes.size() << " :";
+      for (auto &st : layout.tileAxes) {
+        if (!st.known) llvm::errs() << " U";
+        else if (st.dynamic) llvm::errs() << " D(" << st.dynamic << ")";
+        else llvm::errs() << " " << st.value;
+      }
+      llvm::errs() << "\n";
+    }
   }

   for (auto [axis, step] : llvm::enumerate(facts.steps)) {
@@ -745,6 +767,20 @@ void npu::inferDeferredMemoryStrides(ModuleOp module) {
     auto *yield = address.getTerminator();
     auto layout = AddressLayout::analyze(access, address.getArgument(0),
                                          yield->getOperand(0));
+    auto dumpSteps = [&](llvm::StringRef tag, ArrayRef<AxisStride> steps) {
+      if (!getenv("OT_DBG_STRIDES")) return;
+      llvm::errs() << "[strides] " << tag << " shape=";
+      for (auto ext : shape) llvm::errs() << ext << "x";
+      llvm::errs() << " steps=";
+      for (auto &st : steps) {
+        if (!st.known) llvm::errs() << "U ";
+        else if (st.dynamic) llvm::errs() << "D(" << st.dynamic << ") ";
+        else llvm::errs() << st.value << " ";
+      }
+      llvm::errs() << "\n";
+    };
+    dumpSteps("axes", layout.axes);
+    dumpSteps("tileAxes", layout.tileAxes);
     Value guard = predicate.getTerminator()->getOperand(0);
     auto condition =
         LaneAnalysis(predicate.getArgument(0), shape, LaneUse::General)
@@ -756,6 +792,7 @@ void npu::inferDeferredMemoryStrides(ModuleOp module) {
         condition.steps[i] = {};
     auto suffix = AccessPlanner::regularSuffix(access, layout, condition.steps,
                                                matchPattern(guard, m_One()));
+    dumpSteps("suffix", suffix);
     if (suffix.empty())
       return;
     OpBuilder builder(yield);
diff --git a/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/PostConversion.cpp b/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/PostConversion.cpp
index 828a915..30a3b1b 100644
--- a/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/PostConversion.cpp
+++ b/lib/Dialect/Npu/Transforms/NPUNormalize/PostConversion/PostConversion.cpp
@@ -37,8 +37,10 @@ LogicalResult prepareLogicalMemory(ModuleOp module) {
 // for access analysis, even when the backend also optimizes predicates.
 LogicalResult mlir::npu::postConvertOpenTileToNPU(ModuleOp module,
                                                   NormalizeRoute route) {
-  if (failed(prepareLogicalMemory(module)) ||
-      failed(lowerAtomicAccesses(module)))
+  if (failed(prepareLogicalMemory(module)))
+    return failure();
+  if (getenv("OT_DUMP_PREP")) module.print(llvm::errs());
+  if (failed(lowerAtomicAccesses(module)))
     return failure();
   if (failed(materializeMemoryAccesses(
           module, route == NormalizeRoute::TTIRCompatibility)))

// Converter venv modify: triton/backends/opentile/targets/ascend/compiler.py
// in make_npubin(ir_text, metadata, opt), after def line add:
//   if os.environ.get("OT_DUMP_ONLY"):
//       Path(os.environ["OT_DUMP_ONLY"]).write_text(ir_text)
//       return b"\x00"

```

Converter `compiler.py` optional hook:

```python
# at the beginning of make_npubin(ir_text, metadata, opt):
import os
from pathlib import Path
if os.environ.get("OT_DUMP_ONLY"):
    Path(os.environ["OT_DUMP_ONLY"]).write_text(ir_text)
    return b"\x00"
```
