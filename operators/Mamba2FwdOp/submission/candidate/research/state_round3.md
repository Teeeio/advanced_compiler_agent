# state_round3

研究证据与源码摘录。未采用，不属于当前计分实现。源码摘录不构成独立实测入口。

```json
{
  "schema_version": 1,
  "operator": "Mamba2FwdOp",
  "route": "OpenTileIR",
  "research_kind": "round3_state_prefetch_and_preload_paired_research",
  "date": "2026-12-31",
  "decision": "experimental_not_adopted",
  "experimental_not_adopted": true,
  "new_candidate_adopted": false,
  "formal_acceptance": false,
  "formal_score": false,
  "shared_unlocked": true,
  "exclusive": false,
  "clocks_locked": false,
  "all_samples_retained": true,
  "outliers_removed": 0,
  "canonical_published_record": {
    "published_pr": 173,
    "published_merge_commit": "21cb2703678c20546f45940eaae22a2b50cf9e24",
    "published_candidate_sha256": "1b64c694f2756a0f9bf689dd1b61b01269f1c1cc6a75d016236443511f3adda4",
    "published_results_sha256": "07e55af187d62c0a46513077ee492794160bad8866b80e0e392be68eb89ce557",
    "published_equal_case_MBU_percent": 17.37412096,
    "canonical_candidate_environment_results_preserved": true,
    "note": "已发布PR173的canonical candidate、environment与results原样保留；round3两个候选均未采用，不把负试验替换为当前生效版本。"
  },
  "source_fingerprints": {
    "repairs/pr173-20261231/optimization-card4/state_round3_cpu/mamba2_state_prefetch_pipeline.py": "30af102016417d51594ddc2168ad8335eb88e931c6cb227ce07f862e60a9791c",
    "repairs/pr173-20261231/optimization-card4/state_round3_cpu/mamba2_state_preload_decay.py": "d3483d87f51c7f2a703f9cc15a5a6a57bfc1fa0e920a249f8448055355035ff7",
    "repairs/pr173-20261231/optimization-card4/scan_chunk128_fused_round2/mamba2_scan_chunk128_fused.py": "bdaa48b3d3efaf6aedaeb3cff1a884e9cc8d66bdb53b202a777933c0551a18af",
    "repairs/pr173-20261231/optimization-card4/scan_chunk128_round2/mamba2_scan_chunk128.py": "8af7bb356eb016a0c987bcf846afe37d80325e1c4601a98c56e50f50052a5c09",
    "repairs/pr173-20261231/optimization-card4/fused_n128/mamba2_fused_n128.py": "b152fe6dd281d4532d30839de42f23c259c11e0aceedefadb42e8cb1d5d08829",
    "experiments/Mamba2FwdOp/weighted_input/delegation-20261230/candidate/dt_optimized.py": "9009ec5ad35b93debca1f64a5644ebaf3b26dd47d9af29d4969891ac2da571b4",
    "experiments/Mamba2FwdOp/weighted_input/mamba2_tiled.py": "c516ea72f84b71ea868a87a3f24d2058f3b2271871aec1c7998f981f62178aa1",
    "experiments/Mamba2FwdOp/weighted_input/official_workloads.py": "f8e98c6a0973405021464af641d5084d8323ed62be1a8e429e44d8776eec6e3a",
    "repairs/pr173-20261231/retest_full8_card4.py": "02e3fb2630538071169d32c250821f7f861420f2d59ca594555f20e48ca1b98a",
    "tasks/Mamba2FwdOp.json": "ab58eabfc321239781f7770412f9940b69cbb012c39bbaa5ce8fd3a27cd85fb4"
  },
  "correctness_summary": {
    "phase1_all8_correct_both": true,
    "note": "三个代表窗口均先完成8用例双实现正确性；下表为8用例双输出检查摘要，未删除失败或慢样本。",
    "outputs": ["y", "final_states"],
    "checks": {
      "mamba2-1p3b-float16": {"seed": 1957401413, "tolerance": {"atol": 0.01, "rtol": 0.001}, "y_checked": 33554432, "final_states_checked": 524288, "failed": 0, "finite": true, "both_passed": true},
      "mamba2-1p3b-dt-bias-float16": {"seed": 1186482335, "tolerance": {"atol": 0.01, "rtol": 0.001}, "y_checked": 33554432, "final_states_checked": 524288, "failed": 0, "finite": true, "both_passed": true},
      "mamba2-1p3b-dt-bias-init-float16": {"seed": 2145374498, "tolerance": {"atol": 0.01, "rtol": 0.001}, "y_checked": 33554432, "final_states_checked": 524288, "failed": 0, "finite": true, "both_passed": true},
      "mamba2-1p3b-init-float16": {"seed": 243695258, "tolerance": {"atol": 0.01, "rtol": 0.001}, "y_checked": 33554432, "final_states_checked": 524288, "failed": 0, "finite": true, "both_passed": true},
      "mamba2-2p7b-bfloat16": {"seed": 646435916, "tolerance": {"atol": 0.02, "rtol": 0.001}, "y_checked": 10485760, "final_states_checked": 655360, "failed": 0, "finite": true, "both_passed": true},
      "mamba2-2p7b-dt-bias-bfloat16": {"seed": 676749379, "tolerance": {"atol": 0.02, "rtol": 0.001}, "y_checked": 10485760, "final_states_checked": 655360, "failed": 0, "finite": true, "both_passed": true},
      "mamba2-2p7b-dt-bias-init-bfloat16": {"seed": 637534088, "tolerance": {"atol": 0.02, "rtol": 0.001}, "y_checked": 10485760, "final_states_checked": 655360, "failed": 0, "finite": true, "both_passed": true},
      "mamba2-2p7b-init-bfloat16": {"seed": 1081690517, "tolerance": {"atol": 0.02, "rtol": 0.001}, "y_checked": 10485760, "final_states_checked": 655360, "failed": 0, "finite": true, "both_passed": true}
    }
  },
  "windows": {
    "run-prefetch-paired": {
      "candidate": "state_prefetch_pipeline",
      "comparison": "prefetch pipeline B vs round2 internalQ128+fusedN128 A",
      "relative_results_path": "repairs/pr173-20261231/optimization-card4/state_round3_cpu/run-prefetch-paired/results.jsonl",
      "relative_summary_path": "repairs/pr173-20261231/optimization-card4/state_round3_cpu/run-prefetch-paired/summary.json",
      "all8_correct_both": true,
      "phase2_timed_case_count": 2,
      "whole8_performance_mean": null,
      "unstable_window_evidence": true,
      "source_hashes_match": true,
      "all_samples_retained": true,
      "pair_order_rule": "pair_index even: A then B; pair_index odd: B then A; all 15 paired samples retained, including extreme slow samples; no outlier removal and no averaging ratios",
      "cases": {
        "mamba2-1p3b-float16": {
          "pairs": 15, "wins": 7,
          "mean_A_ms": 33.9123836, "mean_B_ms": 26.534087800000002,
          "median_A_ms": 0.640902, "median_B_ms": 0.729925,
          "median_reduction_percent": -13.890267154728807, "mean_reduction_percent": 21.756936601766906,
          "max_A_ms": 110.871452, "max_B_ms": 139.325053,
          "samples_A_ms": [56.412108, 51.561822, 109.328127, 110.871452, 106.372598, 27.441795, 41.733274, 0.61105, 0.613707, 0.61768, 0.640902, 0.638018, 0.616257, 0.611907, 0.615057],
          "samples_B_ms": [55.530526, 56.210006, 139.325053, 106.267875, 7.090061, 27.711826, 0.611855, 0.613317, 0.610631, 0.609235, 0.729925, 0.832261, 0.609838, 0.612731, 0.646177],
          "note": "首次窗口含极端长尾，均值被拉高，中位回退；仅作不稳定证据，不以均值宣称收益，不与后续窗口混合。"
        },
        "mamba2-2p7b-bfloat16": {
          "pairs": 15, "wins": 11,
          "mean_A_ms": 0.158158, "mean_B_ms": 0.15619933333333333,
          "median_A_ms": 0.157469, "median_B_ms": 0.156318,
          "median_reduction_percent": 0.7309375178606525, "mean_reduction_percent": 1.2384240232341526,
          "max_A_ms": 0.165557, "max_B_ms": 0.161786,
          "samples_A_ms": [0.159023, 0.156808, 0.155179, 0.157453, 0.155788, 0.159151, 0.156797, 0.157469, 0.157906, 0.159133, 0.159046, 0.165557, 0.161001, 0.155619, 0.15644],
          "samples_B_ms": [0.152774, 0.153723, 0.156477, 0.161786, 0.156984, 0.154716, 0.156017, 0.155623, 0.157651, 0.156318, 0.157315, 0.153899, 0.156682, 0.154999, 0.158026]
        }
      }
    },
    "run-prefetch-repeat": {
      "candidate": "state_prefetch_pipeline",
      "comparison": "prefetch pipeline B vs round2 internalQ128+fusedN128 A repeated window",
      "relative_results_path": "repairs/pr173-20261231/optimization-card4/state_round3_cpu/run-prefetch-repeat/results.jsonl",
      "relative_summary_path": "repairs/pr173-20261231/optimization-card4/state_round3_cpu/run-prefetch-repeat/summary.json",
      "all8_correct_both": true,
      "phase2_timed_case_count": 2,
      "whole8_performance_mean": null,
      "source_hashes_match": true,
      "all_samples_retained": true,
      "pair_order_rule": "pair_index even: A then B; pair_index odd: B then A; all 15 paired samples retained, including slow samples; no outlier removal and no averaging ratios",
      "cases": {
        "mamba2-1p3b-float16": {
          "pairs": 15, "wins": 13,
          "mean_A_ms": 0.6151419333333333, "mean_B_ms": 0.5943172,
          "median_A_ms": 0.599578, "median_B_ms": 0.593784,
          "median_reduction_percent": 0.9663463302522879, "mean_reduction_percent": 3.3853542093103983,
          "max_A_ms": 0.839488, "max_B_ms": 0.610112,
          "samples_A_ms": [0.599578, 0.597118, 0.60151, 0.594235, 0.599891, 0.601777, 0.599781, 0.600356, 0.839488, 0.598529, 0.607598, 0.595285, 0.598309, 0.596074, 0.5976],
          "samples_B_ms": [0.594382, 0.592715, 0.593784, 0.589925, 0.600691, 0.592433, 0.595464, 0.594057, 0.588952, 0.588441, 0.595633, 0.591102, 0.594283, 0.592784, 0.610112]
        },
        "mamba2-2p7b-bfloat16": {
          "pairs": 15, "wins": 13,
          "mean_A_ms": 0.18054553333333334, "mean_B_ms": 0.16795953333333333,
          "median_A_ms": 0.161404, "median_B_ms": 0.158824,
          "median_reduction_percent": 1.5984733959505282, "mean_reduction_percent": 6.971094641684116,
          "max_A_ms": 0.312788, "max_B_ms": 0.292007,
          "samples_A_ms": [0.161028, 0.161529, 0.161393, 0.161358, 0.312788, 0.162336, 0.173451, 0.160956, 0.161404, 0.162707, 0.160448, 0.28596, 0.160794, 0.161408, 0.160623],
          "samples_B_ms": [0.159706, 0.159143, 0.158511, 0.158824, 0.15893, 0.158075, 0.16044, 0.157815, 0.157154, 0.159576, 0.157299, 0.158228, 0.165851, 0.292007, 0.157834]
        }
      }
    },
    "run-preload-paired": {
      "candidate": "state_preload_decay",
      "comparison": "preload decay probe B vs round2 internalQ128+fusedN128 A",
      "relative_results_path": "repairs/pr173-20261231/optimization-card4/state_round3_cpu/run-preload-paired/results.jsonl",
      "relative_summary_path": "repairs/pr173-20261231/optimization-card4/state_round3_cpu/run-preload-paired/summary.json",
      "all8_correct_both": true,
      "phase2_timed_case_count": 2,
      "whole8_performance_mean": null,
      "source_hashes_match": true,
      "all_samples_retained": true,
      "pair_order_rule": "pair_index even: A then B; pair_index odd: B then A; all 15 paired samples retained, including slow samples; no outlier removal and no averaging ratios",
      "cases": {
        "mamba2-1p3b-float16": {
          "pairs": 15, "wins": 1,
          "mean_A_ms": 0.6762552666666667, "mean_B_ms": 0.7737396666666667,
          "median_A_ms": 0.606943, "median_B_ms": 0.665948,
          "median_reduction_percent": -9.721670733495568, "mean_reduction_percent": -14.41532581040157,
          "max_A_ms": 1.146705, "max_B_ms": 1.36974,
          "samples_A_ms": [0.602191, 0.60404, 0.603963, 0.603421, 0.768521, 0.612937, 0.606943, 0.624615, 0.628913, 0.605757, 0.601058, 0.611251, 0.601384, 0.92213, 1.146705],
          "samples_B_ms": [0.661718, 0.665948, 0.668452, 0.663746, 0.907725, 0.681598, 0.665576, 0.664259, 0.668221, 0.665475, 0.667247, 0.66316, 1.330409, 1.36974, 0.662821]
        },
        "mamba2-2p7b-bfloat16": {
          "pairs": 15, "wins": 5,
          "mean_A_ms": 0.34417939999999997, "mean_B_ms": 0.29301513333333334,
          "median_A_ms": 0.161777, "median_B_ms": 0.183857,
          "median_reduction_percent": -13.648417265742353, "mean_reduction_percent": 14.86558076011133,
          "max_A_ms": 1.126218, "max_B_ms": 0.705807,
          "samples_A_ms": [0.161252, 0.159225, 0.159384, 0.161777, 0.159701, 0.407692, 0.447399, 0.305305, 0.159691, 0.68485, 1.126218, 0.160256, 0.158024, 0.212342, 0.699575],
          "samples_B_ms": [0.174036, 0.174116, 0.176145, 0.177768, 0.175764, 0.535517, 0.178373, 0.306592, 0.705807, 0.420985, 0.411541, 0.183857, 0.218774, 0.172045, 0.383907]
        }
      }
    }
  },
  "conclusion": {
    "prefetch_repeat_median_benefit_percent": {"mamba2-1p3b-float16": 0.9663463302522879, "mamba2-2p7b-bfloat16": 1.5984733959505282},
    "prefetch_decision": "重复窗口中位收益仅0.966%/1.598%，均低于3%内部原则阈值，不采用；首次窗口长尾只作不稳定证据。",
    "preload_median_regression_percent": {"mamba2-1p3b-float16": -9.721670733495568, "mamba2-2p7b-bfloat16": -13.648417265742353},
    "preload_decision": "两代表用例中位均回退，不采用。",
    "round2_combo_observation": "round2全8 median收益19.68(vs Tri128)/28.24(vs PR173)来自不同窗口，但均值长尾与回退用例未稳定，保持experimental_not_adopted，不改默认Tri128。",
    "tuple_scan_backend": {
      "status": "independently_verified_blocked",
      "fact": "当前OpenTileAS后端ScanOpLowering仅支持单输入单输出scan，且无通用register gather lowering；仅证明当前tuple-scan one-kernel方案阻塞，不宣称所有并行前缀算法不可行。"
    },
    "segmented_fallback": {
      "status": "design_only_not_implemented_not_tested",
      "fact": "2-pass/3-pass summary+carry仅记录预算与数值/流量风险，无实现代码、未编译、未测试、收益未知。"
    },
    "handoff": {
      "mamba2_phase": "S3 optimization / blocked（稳定复核与后端解锁需单独评估）",
      "user_moved_to": "TopKTopPMaskFwdOp",
      "next": "稳定窗口复核round2组合；后端tuple scan解锁需单独评估与授权；不把本轮负试验替换canonical。"
    }
  },
  "formal_gaps": [
    "GPU同输入参考三轮compare_three全输出及分布检查",
    "全量pytest",
    "独占与锁频条件",
    "正式中位数协议"
  ]
}

```
