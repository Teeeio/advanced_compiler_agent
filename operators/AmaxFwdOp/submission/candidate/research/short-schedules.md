# AmaxFwdOp · 两个 4 MiB 输入的实验调度源码

**研究材料。** R35 对照版采用其中 R19 的 BF16 调度与 R25 的 FP16 调度。完整重建和复现见 [strided](../strided/README.md)。以下是各轮为 Amax 生成的 LLVM IR 中 `@_amax` 调度函数原文，仅供审查搬运、归约和写回的依赖关系。省略向量子函数、声明、属性和启动器，不能直接编译运行。所有测量都来自相应的原始完整内核。详见[逐例结果与瓶颈分析](../../experience.md)。

- BF16 处理 `long-seq-bfloat16`，沿末轴归约。FP16 处理 `3d-multidim-float16`，沿第 0 和 2 轴归约。
- 这七个变体均返回非连续视图，步长 256 个元素。原始输出指针指向首个有效元素。未确认该布局可用于验收。
- 每节给出初筛包标识、完整 LLVM 文件摘要和设备对象摘要。能进入复测的变体同时核对全测对象。实验包在本地留档，仅摘录本算子的调度，不包含工具链、设备二进制或私库源码。

<details>
<summary>R19 BF16 · 一行完成就写回 · 32 块</summary>

`ot19a` · `new/relay.ll`

- 完整 IR SHA-256　`a9d27ca9a4abec8e6887306f52bc5878246beb97300bbbb495e5c9502e391f3b`
- 设备对象 SHA-256　`b628d628e9aaa426b988c0ab291e3550efd9d98f393804e57415466f15d279de`

```llvm
define dso_local ptc_kernel void @_amax(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) #4 {
  %6 = call i64 @llvm.hivm.GET.CTRL()
  %7 = call i64 @llvm.hivm.SBITSET0(i64 %6, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %7)
  %8 = call i64 @llvm.hivm.GET.CTRL()
  %9 = call i64 @llvm.hivm.SBITSET1(i64 %8, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %9)
  %10 = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %11 = icmp eq i64 %10, 0
  br i1 %11, label %issue, label %done
issue:
  %bid = call i64 @llvm.hivm.GET.BLOCK.IDX()
  %base = shl i64 %bid, 17
  %write = shl i64 %bid, 10
  %outcfg = add i64 0, 288230376218820640
  %outstride = add i64 0, 562949953421824
  %at0 = add i64 %base, 0
  %gm0 = getelementptr i8, ptr addrspace(1) %0, i64 %at0
  %ub0 = inttoptr i64 0 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %ub0, ptr addrspace(1) %gm0, i64 4899918593602355216, i64 72057594037993472)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  %at1 = add i64 %base, 65536
  %gm1 = getelementptr i8, ptr addrspace(1) %0, i64 %at1
  %ub1 = inttoptr i64 65536 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %ub1, ptr addrspace(1) %gm1, i64 4899918043846541328, i64 54043195528495104)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 1)
  %at2 = add i64 %base, 114688
  %gm2 = getelementptr i8, ptr addrspace(1) %0, i64 %at2
  %ub2 = inttoptr i64 114688 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %ub2, ptr addrspace(1) %gm2, i64 4899916944334913552, i64 18014398509498368)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 2)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  %dst0 = inttoptr i64 196608 to ptr addrspace(6)
  call ptc_simdvf void @ot_row(ptr addrspace(6) %ub0, ptr addrspace(6) %dst0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  %first = getelementptr i8, ptr addrspace(1) %1, i64 %write
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %first, ptr addrspace(6) %dst0, i64 288230376218820624, i64 %outstride)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 1)
  %dst1 = inttoptr i64 198656 to ptr addrspace(6)
  call ptc_simdvf void @ot_part(ptr addrspace(6) %ub1, ptr addrspace(6) %dst1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 2)
  %dst2 = inttoptr i64 197120 to ptr addrspace(6)
  call ptc_simdvf void @ot_last(ptr addrspace(6) %ub2, ptr addrspace(6) %dst2)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 1)
  %second = getelementptr i8, ptr addrspace(1) %first, i64 512
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %second, ptr addrspace(6) %dst2, i64 288230376218820624, i64 %outstride)
  call void @llvm.hivm.BARRIER(i64 6)
  br label %done
done:
  ret void
}
```

</details>

<details>
<summary>R21 FP16 · 按输出行归约四个平面 · 56 块</summary>

`ot21c` · `new/rows.ll`

- 完整 IR SHA-256　`b8611803b8b1b3542045648343b6c9096ef12cb2bd6bfcee3d05a80ae0d5ac10`
- 设备对象 SHA-256　`0d373ca66b12e0ea9638b453701a88da9e0eecc4736fa3f18b7c0ed446663327`

```llvm
define dso_local ptc_kernel void @_amax(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) #3 {
  %6 = call i64 @llvm.hivm.GET.CTRL()
  %7 = call i64 @llvm.hivm.SBITSET0(i64 %6, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %7)
  %8 = call i64 @llvm.hivm.GET.CTRL()
  %9 = call i64 @llvm.hivm.SBITSET1(i64 %8, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %9)
  %10 = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %11 = icmp eq i64 %10, 0
  br i1 %11, label %issue, label %done
issue:
  %bid = call i64 @llvm.hivm.GET.BLOCK.IDX()
  %active = icmp ult i64 %bid, 56
  br i1 %active, label %allocate, label %done
allocate:
  %base = shl i64 %bid, 13
  %write = shl i64 %bid, 9
  %extra = icmp ult i64 %bid, 16
  %off0 = add i64 %base, 0
  %gm0 = getelementptr i8, ptr addrspace(1) %0, i64 %off0
  %buf0 = inttoptr i64 0 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf0, ptr addrspace(1) %gm0, i64 4899916669457006656, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  %off1 = add i64 %base, 458752
  %gm1 = getelementptr i8, ptr addrspace(1) %0, i64 %off1
  %buf1 = inttoptr i64 32768 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf1, ptr addrspace(1) %gm1, i64 4899916669457006656, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 1)
  br i1 %extra, label %third, label %consume
third:
  %off2 = add i64 %base, 917504
  %gm2 = getelementptr i8, ptr addrspace(1) %0, i64 %off2
  %buf2 = inttoptr i64 65536 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf2, ptr addrspace(1) %gm2, i64 4899916669457006656, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 2)
  br label %consume
consume:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  %src0 = inttoptr i64 0 to ptr addrspace(6)
  %dst0 = inttoptr i64 131072 to ptr addrspace(6)
  call ptc_simdvf void @ot_row(ptr addrspace(6) %src0, ptr addrspace(6) %dst0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  %skip0 = add i64 %write, 0
  %out0 = getelementptr i8, ptr addrspace(1) %1, i64 %skip0
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out0, ptr addrspace(6) %dst0, i64 288230376218820624, i64 562949953421824)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 1)
  %src1 = inttoptr i64 32768 to ptr addrspace(6)
  %dst1 = inttoptr i64 131584 to ptr addrspace(6)
  call ptc_simdvf void @ot_row(ptr addrspace(6) %src1, ptr addrspace(6) %dst1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 1)
  %skip1 = add i64 %write, 28672
  %out1 = getelementptr i8, ptr addrspace(1) %1, i64 %skip1
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out1, ptr addrspace(6) %dst1, i64 288230376218820624, i64 562949953421824)
  br i1 %extra, label %finish3, label %drain
finish3:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 2)
  %src2 = inttoptr i64 65536 to ptr addrspace(6)
  %dst2 = inttoptr i64 132096 to ptr addrspace(6)
  call ptc_simdvf void @ot_row(ptr addrspace(6) %src2, ptr addrspace(6) %dst2)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 2)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 2)
  %skip2 = add i64 %write, 57344
  %out2 = getelementptr i8, ptr addrspace(1) %1, i64 %skip2
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out2, ptr addrspace(6) %dst2, i64 288230376218820624, i64 562949953421824)
  br label %drain
drain:
  call void @llvm.hivm.BARRIER(i64 6)
  br label %done
done:
  ret void
}
```

</details>

<details>
<summary>R25 FP16 · 第三行拆为 24 和 8 KiB · 56 块</summary>

`ot25a` · `new/tail.ll`

- 完整 IR SHA-256　`57f79acb5895cf2cd80e5a62b180ef9478d01666467bfb0ed05e1644f145c3c3`
- 设备对象 SHA-256　`840f1e4c0d4210809fd04986882b6ef67287c7301f722e2189a2358f1e0412eb`

```llvm
define dso_local ptc_kernel void @_amax(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) #3 {
  %6 = call i64 @llvm.hivm.GET.CTRL()
  %7 = call i64 @llvm.hivm.SBITSET0(i64 %6, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %7)
  %8 = call i64 @llvm.hivm.GET.CTRL()
  %9 = call i64 @llvm.hivm.SBITSET1(i64 %8, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %9)
  %10 = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %11 = icmp eq i64 %10, 0
  br i1 %11, label %issue, label %done
issue:
  %bid = call i64 @llvm.hivm.GET.BLOCK.IDX()
  %active = icmp ult i64 %bid, 56
  br i1 %active, label %allocate, label %done
allocate:
  %base = shl i64 %bid, 13
  %write = shl i64 %bid, 9
  %extra = icmp ult i64 %bid, 16
  %off0 = add i64 %base, 0
  %gm0 = getelementptr i8, ptr addrspace(1) %0, i64 %off0
  %buf0 = inttoptr i64 0 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf0, ptr addrspace(1) %gm0, i64 4899916669457006656, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  %off1 = add i64 %base, 458752
  %gm1 = getelementptr i8, ptr addrspace(1) %0, i64 %off1
  %buf1 = inttoptr i64 32768 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf1, ptr addrspace(1) %gm1, i64 4899916669457006656, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 1)
  br i1 %extra, label %third, label %consume
third:
  %off2 = add i64 %base, 917504
  %gm2 = getelementptr i8, ptr addrspace(1) %0, i64 %off2
  %buf2 = inttoptr i64 65536 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf2, ptr addrspace(1) %gm2, i64 4899916669457006640, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 2)
  %plane = getelementptr i8, ptr addrspace(1) %gm2, i64 3145728
  %tail = inttoptr i64 90112 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %tail, ptr addrspace(1) %plane, i64 4899916669457006608, i64 9007199254749184)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 3)
  br label %consume
consume:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  %src0 = inttoptr i64 0 to ptr addrspace(6)
  %dst0 = inttoptr i64 131072 to ptr addrspace(6)
  call ptc_simdvf void @ot_row(ptr addrspace(6) %src0, ptr addrspace(6) %dst0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  %skip0 = add i64 %write, 0
  %out0 = getelementptr i8, ptr addrspace(1) %1, i64 %skip0
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out0, ptr addrspace(6) %dst0, i64 288230376218820624, i64 562949953421824)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 1)
  %src1 = inttoptr i64 32768 to ptr addrspace(6)
  %dst1 = inttoptr i64 131584 to ptr addrspace(6)
  call ptc_simdvf void @ot_row(ptr addrspace(6) %src1, ptr addrspace(6) %dst1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 1)
  %skip1 = add i64 %write, 28672
  %out1 = getelementptr i8, ptr addrspace(1) %1, i64 %skip1
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out1, ptr addrspace(6) %dst1, i64 288230376218820624, i64 562949953421824)
  br i1 %extra, label %finish3, label %drain
finish3:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 2)
  %src2 = inttoptr i64 65536 to ptr addrspace(6)
  %dst2 = inttoptr i64 132096 to ptr addrspace(6)
  %carry = inttoptr i64 163840 to ptr addrspace(6)
  call ptc_simdvf void @part25(ptr addrspace(6) %src2, ptr addrspace(6) %carry)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 3)
  %final = inttoptr i64 90112 to ptr addrspace(6)
  call ptc_simdvf void @last25(ptr addrspace(6) %final, ptr addrspace(6) %dst2)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 2)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 2)
  %skip2 = add i64 %write, 57344
  %out2 = getelementptr i8, ptr addrspace(1) %1, i64 %skip2
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out2, ptr addrspace(6) %dst2, i64 288230376218820624, i64 562949953421824)
  br label %drain
drain:
  call void @llvm.hivm.BARRIER(i64 6)
  br label %done
done:
  ret void
}
```

</details>

<details>
<summary>R31 BF16 · 普通行四段轮换起读 · 56 块</summary>

`ot31a` · `new/readbf.ll`

- 完整 IR SHA-256　`8b7a67f0b077ebea46d43c8dfccc3571947985af4a42c3ee21331ee311b49f2d`
- 设备对象 SHA-256　`a980e89f2cbbe4f0e8b8a824e3cfca033fd74c72667b97ae9e4c749cabc17cd5`

```llvm
define dso_local ptc_kernel void @_amax(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) #4 {
  %6 = call i64 @llvm.hivm.GET.CTRL()
  %7 = call i64 @llvm.hivm.SBITSET0(i64 %6, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %7)
  %8 = call i64 @llvm.hivm.GET.CTRL()
  %9 = call i64 @llvm.hivm.SBITSET1(i64 %8, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %9)
  %10 = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %11 = icmp eq i64 %10, 0
  br i1 %11, label %issue, label %done
issue:
  %bid = call i64 @llvm.hivm.GET.BLOCK.IDX()
  %base = shl i64 %bid, 16
  %write = shl i64 %bid, 9
  %outcfg = add i64 0, 288230376218820640
  %outstride = add i64 0, 562949953421824
  %ub0 = inttoptr i64 0 to ptr addrspace(6)
  %step0 = add i64 %bid, 0
  %quarter0 = and i64 %step0, 3
  %offset0 = shl i64 %quarter0, 14
  %from0 = add i64 %base, %offset0
  %src0 = getelementptr i8, ptr addrspace(1) %0, i64 %from0
  %local0 = inttoptr i64 %offset0 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %local0, ptr addrspace(1) %src0, i64 4899916944334913552, i64 18014398509498368)
  %step1 = add i64 %bid, 1
  %quarter1 = and i64 %step1, 3
  %offset1 = shl i64 %quarter1, 14
  %from1 = add i64 %base, %offset1
  %src1 = getelementptr i8, ptr addrspace(1) %0, i64 %from1
  %local1 = inttoptr i64 %offset1 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %local1, ptr addrspace(1) %src1, i64 4899916944334913552, i64 18014398509498368)
  %step2 = add i64 %bid, 2
  %quarter2 = and i64 %step2, 3
  %offset2 = shl i64 %quarter2, 14
  %from2 = add i64 %base, %offset2
  %src2 = getelementptr i8, ptr addrspace(1) %0, i64 %from2
  %local2 = inttoptr i64 %offset2 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %local2, ptr addrspace(1) %src2, i64 4899916944334913552, i64 18014398509498368)
  %step3 = add i64 %bid, 3
  %quarter3 = and i64 %step3, 3
  %offset3 = shl i64 %quarter3, 14
  %from3 = add i64 %base, %offset3
  %src3 = getelementptr i8, ptr addrspace(1) %0, i64 %from3
  %local3 = inttoptr i64 %offset3 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %local3, ptr addrspace(1) %src3, i64 4899916944334913552, i64 18014398509498368)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  %phase = mul i64 %bid, 37
  %low = and i64 %phase, 255
  %extra = icmp ult i64 %low, 37
  %rank = lshr i64 %phase, 8
  %row = add i64 %rank, 56
  %tailout = shl i64 %row, 9
  %ub1 = inttoptr i64 65536 to ptr addrspace(6)
  %ub2 = inttoptr i64 114688 to ptr addrspace(6)
  br i1 %extra, label %secondread, label %consume
secondread:
  %at1 = shl i64 %row, 16
  %gm1 = getelementptr i8, ptr addrspace(1) %0, i64 %at1
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %ub1, ptr addrspace(1) %gm1, i64 4899918043846541328, i64 54043195528495104)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 1)
  %at2 = add i64 %at1, 49152
  %gm2 = getelementptr i8, ptr addrspace(1) %0, i64 %at2
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %ub2, ptr addrspace(1) %gm2, i64 4899916944334913552, i64 18014398509498368)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 2)
  br label %consume
consume:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  %dst0 = inttoptr i64 196608 to ptr addrspace(6)
  call ptc_simdvf void @ot_row(ptr addrspace(6) %ub0, ptr addrspace(6) %dst0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  %first = getelementptr i8, ptr addrspace(1) %1, i64 %write
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %first, ptr addrspace(6) %dst0, i64 288230376218820624, i64 %outstride)
  br i1 %extra, label %secondreduce, label %drain
secondreduce:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 1)
  %dst1 = inttoptr i64 198656 to ptr addrspace(6)
  call ptc_simdvf void @ot_part(ptr addrspace(6) %ub1, ptr addrspace(6) %dst1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 2)
  %dst2 = inttoptr i64 197120 to ptr addrspace(6)
  call ptc_simdvf void @ot_last(ptr addrspace(6) %ub2, ptr addrspace(6) %dst2)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 1)
  %second = getelementptr i8, ptr addrspace(1) %1, i64 %tailout
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %second, ptr addrspace(6) %dst2, i64 288230376218820624, i64 %outstride)
  br label %drain
drain:
  call void @llvm.hivm.BARRIER(i64 6)
  br label %done
done:
  ret void
}
```

</details>

<details>
<summary>R35 FP16 · 错开平面内的读取起点 · 56 块</summary>

`ot35a` · `new/lead1.ll`

- 完整 IR SHA-256　`ea93ac5ad259438cd88e42ac6d4f594e796747b239f61273ad1ce087d43b6254`
- 设备对象 SHA-256　`3353bc3d3e057cca2d98735f33dee1896fbdb57d4e6ce8cbe4671bd0e2aaee9e`

```llvm
define dso_local ptc_kernel void @_amax(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) #3 {
  %6 = call i64 @llvm.hivm.GET.CTRL()
  %7 = call i64 @llvm.hivm.SBITSET0(i64 %6, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %7)
  %8 = call i64 @llvm.hivm.GET.CTRL()
  %9 = call i64 @llvm.hivm.SBITSET1(i64 %8, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %9)
  %10 = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %11 = icmp eq i64 %10, 0
  br i1 %11, label %issue, label %done
issue:
  %bid = call i64 @llvm.hivm.GET.BLOCK.IDX()
  %active = icmp ult i64 %bid, 56
  br i1 %active, label %allocate, label %done
allocate:
  %base = shl i64 %bid, 13
  %write = shl i64 %bid, 9
  %extra = icmp ult i64 %bid, 16
  %phase = and i64 %bid, 7
  %delta = shl i64 %phase, 10
  %cut = or i64 %delta, 512
  %lenbits = shl i64 %delta, 25
  %headcfg = or i64 %lenbits, 4899916411758968896
  %tailcfg = xor i64 %headcfg, 240518168576
  %off0 = add i64 %base, 0
  %gm0 = getelementptr i8, ptr addrspace(1) %0, i64 %off0
  %buf0 = inttoptr i64 0 to ptr addrspace(6)
  %suffixGM0 = getelementptr i8, ptr addrspace(1) %gm0, i64 %cut
  %suffixUB0 = getelementptr i8, ptr addrspace(6) %buf0, i64 %cut
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %suffixUB0, ptr addrspace(1) %suffixGM0, i64 %tailcfg, i64 9007199255789568)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf0, ptr addrspace(1) %gm0, i64 %headcfg, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  %off1 = add i64 %base, 458752
  %gm1 = getelementptr i8, ptr addrspace(1) %0, i64 %off1
  %buf1 = inttoptr i64 32768 to ptr addrspace(6)
  %suffixGM1 = getelementptr i8, ptr addrspace(1) %gm1, i64 %cut
  %suffixUB1 = getelementptr i8, ptr addrspace(6) %buf1, i64 %cut
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %suffixUB1, ptr addrspace(1) %suffixGM1, i64 %tailcfg, i64 9007199255789568)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf1, ptr addrspace(1) %gm1, i64 %headcfg, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 1)
  br i1 %extra, label %third, label %consume
third:
  %off2 = add i64 %base, 917504
  %gm2 = getelementptr i8, ptr addrspace(1) %0, i64 %off2
  %buf2 = inttoptr i64 65536 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf2, ptr addrspace(1) %gm2, i64 4899916669457006640, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 2)
  %plane = getelementptr i8, ptr addrspace(1) %gm2, i64 3145728
  %tail = inttoptr i64 90112 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %tail, ptr addrspace(1) %plane, i64 4899916669457006608, i64 9007199254749184)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 3)
  br label %consume
consume:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  %src0 = inttoptr i64 0 to ptr addrspace(6)
  %dst0 = inttoptr i64 131072 to ptr addrspace(6)
  call ptc_simdvf void @ot_row(ptr addrspace(6) %src0, ptr addrspace(6) %dst0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  %skip0 = add i64 %write, 0
  %out0 = getelementptr i8, ptr addrspace(1) %1, i64 %skip0
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out0, ptr addrspace(6) %dst0, i64 288230376218820624, i64 562949953421824)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 1)
  %src1 = inttoptr i64 32768 to ptr addrspace(6)
  %dst1 = inttoptr i64 131584 to ptr addrspace(6)
  call ptc_simdvf void @ot_row(ptr addrspace(6) %src1, ptr addrspace(6) %dst1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 1)
  %skip1 = add i64 %write, 28672
  %out1 = getelementptr i8, ptr addrspace(1) %1, i64 %skip1
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out1, ptr addrspace(6) %dst1, i64 288230376218820624, i64 562949953421824)
  br i1 %extra, label %finish3, label %drain
finish3:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 2)
  %src2 = inttoptr i64 65536 to ptr addrspace(6)
  %dst2 = inttoptr i64 132096 to ptr addrspace(6)
  %carry = inttoptr i64 163840 to ptr addrspace(6)
  call ptc_simdvf void @part25(ptr addrspace(6) %src2, ptr addrspace(6) %carry)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 3)
  %final = inttoptr i64 90112 to ptr addrspace(6)
  call ptc_simdvf void @last25(ptr addrspace(6) %final, ptr addrspace(6) %dst2)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 2)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 2)
  %skip2 = add i64 %write, 57344
  %out2 = getelementptr i8, ptr addrspace(1) %1, i64 %skip2
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out2, ptr addrspace(6) %dst2, i64 288230376218820624, i64 562949953421824)
  br label %drain
drain:
  call void @llvm.hivm.BARRIER(i64 6)
  br label %done
done:
  ret void
}
```

</details>

<details>
<summary>R36 BF16 · 先归约两行前段，跨行合读尾段 · 32 块</summary>

`ot36a` · `new/lead0.ll`

- 完整 IR SHA-256　`f341684b5747d2060f48d83ba7085d343c3582f43cf0e39b9d9bfa2ec0f3102e`
- 设备对象 SHA-256　`bdb4b1695097d702629c87cd00e0b9fd7cd4acdbb1441fac89129c6db5bc8103`

```llvm
define dso_local ptc_kernel void @_amax(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) #4 {
  %6 = call i64 @llvm.hivm.GET.CTRL()
  %7 = call i64 @llvm.hivm.SBITSET0(i64 %6, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %7)
  %8 = call i64 @llvm.hivm.GET.CTRL()
  %9 = call i64 @llvm.hivm.SBITSET1(i64 %8, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %9)
  %10 = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %11 = icmp eq i64 %10, 0
  br i1 %11, label %issue, label %done
issue:
  %bid = call i64 @llvm.hivm.GET.BLOCK.IDX()
  %base = shl i64 %bid, 17
  %write = shl i64 %bid, 10
  %outcfg = add i64 0, 288230376218820640
  %outstride = add i64 0, 562949953421824
  %at0 = add i64 %base, 0
  %gm0 = getelementptr i8, ptr addrspace(1) %0, i64 %at0
  %ub0 = inttoptr i64 0 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %ub0, ptr addrspace(1) %gm0, i64 4899918043846541328, i64 54043195528495104)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  %at1 = add i64 %base, 65536
  %gm1 = getelementptr i8, ptr addrspace(1) %0, i64 %at1
  %ub1 = inttoptr i64 49152 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %ub1, ptr addrspace(1) %gm1, i64 4899918043846541328, i64 54043195528495104)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 1)
  %at2 = add i64 %base, 49152
  %gm2 = getelementptr i8, ptr addrspace(1) %0, i64 %at2
  %ub2 = inttoptr i64 98304 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %ub2, ptr addrspace(1) %gm2, i64 4899916944334913568, i64 18014398509547520)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 2)
  br label %consume
consume:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  %partial0 = inttoptr i64 198656 to ptr addrspace(6)
  call ptc_simdvf void @ot_part(ptr addrspace(6) %ub0, ptr addrspace(6) %partial0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 1)
  %partial1 = inttoptr i64 199168 to ptr addrspace(6)
  call ptc_simdvf void @ot_part(ptr addrspace(6) %ub1, ptr addrspace(6) %partial1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 2)
  %ub3 = inttoptr i64 114688 to ptr addrspace(6)
  %dst0 = inttoptr i64 196608 to ptr addrspace(6)
  call ptc_simdvf void @ot_last0(ptr addrspace(6) %ub2, ptr addrspace(6) %dst0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  %pos0 = add i64 %write, 0
  %out0 = getelementptr i8, ptr addrspace(1) %1, i64 %pos0
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out0, ptr addrspace(6) %dst0, i64 288230376218820624, i64 %outstride)
  %dst1 = inttoptr i64 197120 to ptr addrspace(6)
  call ptc_simdvf void @ot_last1(ptr addrspace(6) %ub3, ptr addrspace(6) %dst1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 1)
  %pos1 = add i64 %write, 512
  %out1 = getelementptr i8, ptr addrspace(1) %1, i64 %pos1
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out1, ptr addrspace(6) %dst1, i64 288230376218820624, i64 %outstride)
  call void @llvm.hivm.BARRIER(i64 6)
  br label %done
done:
  ret void
}
```

</details>

<details>
<summary>R36 FP16 · 先读三个平面，再合读末平面 · 56 块</summary>

`ot36a` · `new/lead1.ll`

- 完整 IR SHA-256　`21c2f60a6485c8507dcff7b0b76dd5cffdba5b6b146dbc18b97ec40d47e8eb23`
- 设备对象 SHA-256　`241f5d62281b0e979c82ed313a8a3e3f184a18cf6f741ecbf65dba85d563fbc3`

```llvm
define dso_local ptc_kernel void @_amax(ptr addrspace(1) %0, ptr addrspace(1) %1, i32 %2, i32 %3, i32 %4) #3 {
  %6 = call i64 @llvm.hivm.GET.CTRL()
  %7 = call i64 @llvm.hivm.SBITSET0(i64 %6, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %7)
  %8 = call i64 @llvm.hivm.GET.CTRL()
  %9 = call i64 @llvm.hivm.SBITSET1(i64 %8, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %9)
  %10 = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %11 = icmp eq i64 %10, 0
  br i1 %11, label %issue, label %done
issue:
  %bid = call i64 @llvm.hivm.GET.BLOCK.IDX()
  %active = icmp ult i64 %bid, 56
  br i1 %active, label %allocate, label %done
allocate:
  %base = shl i64 %bid, 13
  %write = shl i64 %bid, 9
  %extra = icmp ult i64 %bid, 16
  %off0 = add i64 %base, 0
  %gm0 = getelementptr i8, ptr addrspace(1) %0, i64 %off0
  %buf0 = inttoptr i64 0 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf0, ptr addrspace(1) %gm0, i64 4899916669457006640, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  %off1 = add i64 %base, 458752
  %gm1 = getelementptr i8, ptr addrspace(1) %0, i64 %off1
  %buf1 = inttoptr i64 32768 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf1, ptr addrspace(1) %gm1, i64 4899916669457006640, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 1)
  %plane = getelementptr i8, ptr addrspace(1) %gm0, i64 3145728
  %tails = inttoptr i64 24576 to ptr addrspace(6)
  br i1 %extra, label %third, label %pair
third:
  %off2 = add i64 %base, 917504
  %gm2 = getelementptr i8, ptr addrspace(1) %0, i64 %off2
  %buf2 = inttoptr i64 65536 to ptr addrspace(6)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %buf2, ptr addrspace(1) %gm2, i64 4899916669457006640, i64 9007199255789568)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 2)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %tails, ptr addrspace(1) %plane, i64 4899916669457006640, i64 36028797019422720)
  br label %consume
pair:
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV(ptr addrspace(6) %tails, ptr addrspace(1) %plane, i64 4899916669457006624, i64 36028797019422720)
  br label %consume
consume:
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 3)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  %src0 = inttoptr i64 0 to ptr addrspace(6)
  %carry0 = inttoptr i64 163840 to ptr addrspace(6)
  call ptc_simdvf void @part25(ptr addrspace(6) %src0, ptr addrspace(6) %carry0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 1)
  %src1 = inttoptr i64 32768 to ptr addrspace(6)
  %carry1 = inttoptr i64 164352 to ptr addrspace(6)
  call ptc_simdvf void @part25(ptr addrspace(6) %src1, ptr addrspace(6) %carry1)
  br i1 %extra, label %part3, label %finish
part3:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 2)
  %src2 = inttoptr i64 65536 to ptr addrspace(6)
  %carry2 = inttoptr i64 164864 to ptr addrspace(6)
  call ptc_simdvf void @part25(ptr addrspace(6) %src2, ptr addrspace(6) %carry2)
  br label %finish
finish:
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 3)
  %tail0 = inttoptr i64 24576 to ptr addrspace(6)
  %dst0 = inttoptr i64 131072 to ptr addrspace(6)
  call ptc_simdvf void @last0(ptr addrspace(6) %tail0, ptr addrspace(6) %dst0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  %skip0 = add i64 %write, 0
  %out0 = getelementptr i8, ptr addrspace(1) %1, i64 %skip0
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out0, ptr addrspace(6) %dst0, i64 288230376218820624, i64 562949953421824)
  %tail1 = inttoptr i64 57344 to ptr addrspace(6)
  %dst1 = inttoptr i64 131584 to ptr addrspace(6)
  call ptc_simdvf void @last1(ptr addrspace(6) %tail1, ptr addrspace(6) %dst1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 1)
  %skip1 = add i64 %write, 28672
  %out1 = getelementptr i8, ptr addrspace(1) %1, i64 %skip1
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out1, ptr addrspace(6) %dst1, i64 288230376218820624, i64 562949953421824)
  br i1 %extra, label %finish3, label %drain
finish3:
  %tail2 = inttoptr i64 90112 to ptr addrspace(6)
  %dst2 = inttoptr i64 132096 to ptr addrspace(6)
  call ptc_simdvf void @last2(ptr addrspace(6) %tail2, ptr addrspace(6) %dst2)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 2)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 2)
  %skip2 = add i64 %write, 57344
  %out2 = getelementptr i8, ptr addrspace(1) %1, i64 %skip2
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %out2, ptr addrspace(6) %dst2, i64 288230376218820624, i64 562949953421824)
  br label %drain
drain:
  call void @llvm.hivm.BARRIER(i64 6)
  br label %done
done:
  ret void
}
```

</details>
