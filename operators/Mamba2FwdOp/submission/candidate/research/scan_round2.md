# scan_round2

研究证据与源码摘录。未采用，不属于当前计分实现。源码摘录不构成独立实测入口。

```json
{
  "schema_version": 1,
  "operator": "Mamba2FwdOp",
  "route": "OpenTileIR",
  "research_kind": "round2_internal_q128_fused_n128_paired_research",
  "date": "2026-12-31",
  "decision": "experimental_not_adopted",
  "experimental_not_adopted": true,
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
    "note": "已发布PR173的canonical candidate、environment与results原样保留；本轮scan_round2组合仅为独立研究证据，不改默认Tri128回退，也不覆盖已发布记录。"
  },
  "source_fingerprints": {
    "repairs/pr173-20261231/optimization-card4/scan_chunk128_fused_round2/mamba2_scan_chunk128_fused.py": "bdaa48b3d3efaf6aedaeb3cff1a884e9cc8d66bdb53b202a777933c0551a18af",
    "repairs/pr173-20261231/optimization-card4/scan_chunk128_round2/mamba2_scan_chunk128.py": "8af7bb356eb016a0c987bcf846afe37d80325e1c4601a98c56e50f50052a5c09",
    "repairs/pr173-20261231/optimization-card4/fused_n128/mamba2_fused_n128.py": "b152fe6dd281d4532d30839de42f23c259c11e0aceedefadb42e8cb1d5d08829",
    "experiments/Mamba2FwdOp/weighted_input/delegation-20261230/candidate/mamba2_scan_tri128.py": "42810ee93361ea40537b60fb7445a104279ee5ebd40eae6b30da2e9b880288b5",
    "experiments/Mamba2FwdOp/weighted_input/delegation-20261230/candidate/mamba2_weighted_t128.py": "d25064e73f427063d77f7925bdaf5fac07c919b2beb5a71115a033fabb6e1e55",
    "experiments/Mamba2FwdOp/weighted_input/mamba2_tiled.py": "c516ea72f84b71ea868a87a3f24d2058f3b2271871aec1c7998f981f62178aa1",
    "experiments/Mamba2FwdOp/weighted_input/official_workloads.py": "f8e98c6a0973405021464af641d5084d8323ed62be1a8e429e44d8776eec6e3a",
    "repairs/pr173-20261231/retest_full8_card4.py": "02e3fb2630538071169d32c250821f7f861420f2d59ca594555f20e48ca1b98a",
    "tasks/Mamba2FwdOp.json": "ab58eabfc321239781f7770412f9940b69cbb012c39bbaa5ce8fd3a27cd85fb4"
  },
  "correctness_summary": {
    "phase1_all8_correct_both": true,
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
    "run-chunk128-fused-round2-all8-paired": {
      "comparison": "internalQ128scan+fusedN128prefix B vs retained default mamba2_scan_tri128 A",
      "relative_results_path": "repairs/pr173-20261231/optimization-card4/run-chunk128-fused-round2-all8-paired/results.jsonl",
      "relative_summary_path": "repairs/pr173-20261231/optimization-card4/run-chunk128-fused-round2-all8-paired/summary.json",
      "relative_audit_path": "repairs/pr173-20261231/optimization-card4/scan_round2_progress/combo_vs_tri128_audit.json",
      "all8_correct_both": true,
      "all8_timed": true,
      "source_hashes_match": true,
      "all_samples_retained": true,
      "pair_order_rule": "pair_index even: A then B; pair_index odd: B then A; samples_A_ms/samples_B_ms retain every paired sample in pair_index order without averaging ratios",
      "aggregates_from_source": {
        "wins_total": 105,
        "pairs_total": 120,
        "equal_case_MBU_A_percent": 14.029892941342831,
        "equal_case_MBU_B_percent": 16.749483451391203,
        "mean_of_percase_latency_reduction_percent": 15.54316175210012,
        "mean_of_percase_median_reduction_percent": 19.682828944799795,
        "mean_regression_cases": ["mamba2-2p7b-dt-bias-bfloat16", "mamba2-2p7b-init-bfloat16"],
        "note": "median收益19.68仅此窗口；均值存在长尾与2例均值回退，不构成稳定采纳或正式达标。"
      },
      "cases": {
        "mamba2-1p3b-dt-bias-float16": {
          "pairs": 15,
          "wins": 15,
          "mean_A_ms": 0.8605548666666667,
          "mean_B_ms": 0.7076432666666667,
          "median_A_ms": 0.700334,
          "median_B_ms": 0.604289,
          "mean_reduction_percent": 17.76895418560568,
          "median_reduction_percent": 13.714170667138825,
          "MBU_A_percent": 15.231140404528146,
          "MBU_B_percent": 18.522372242360536,
          "max_A_ms": 1.210922,
          "max_B_ms": 0.977913,
          "samples_A_ms": [1.179234, 1.178004, 1.17702, 1.178007, 1.210922, 0.700334, 0.697264, 0.702171, 0.698329, 0.693888, 0.702187, 0.697212, 0.696179, 0.697964, 0.699608],
          "samples_B_ms": [0.976725, 0.97662, 0.975373, 0.977913, 0.680136, 0.603186, 0.600193, 0.604416, 0.603143, 0.60222, 0.59965, 0.604289, 0.601814, 0.603174, 0.605797]
        },
        "mamba2-1p3b-dt-bias-init-float16": {
          "pairs": 15,
          "wins": 14,
          "mean_A_ms": 0.9373933333333333,
          "mean_B_ms": 0.6866434666666666,
          "median_A_ms": 0.750521,
          "median_B_ms": 0.618171,
          "mean_reduction_percent": 26.749695965407618,
          "median_reduction_percent": 17.634416625250992,
          "MBU_A_percent": 14.122464422618751,
          "MBU_B_percent": 19.2797348881302,
          "max_A_ms": 1.513488,
          "max_B_ms": 0.948168,
          "samples_A_ms": [0.692642, 0.699385, 0.696823, 1.106937, 1.289742, 0.699494, 0.688864, 1.300604, 1.315439, 0.750657, 0.747781, 0.721727, 0.750521, 1.513488, 1.086796],
          "samples_B_ms": [0.59038, 0.587621, 0.590692, 0.948168, 0.808597, 0.842157, 0.590569, 0.864005, 0.80319, 0.644979, 0.636782, 0.618171, 0.59231, 0.589002, 0.593029]
        },
        "mamba2-1p3b-float16": {
          "pairs": 15,
          "wins": 11,
          "mean_A_ms": 0.8772426,
          "mean_B_ms": 0.7516824666666667,
          "median_A_ms": 0.697381,
          "median_B_ms": 0.596283,
          "mean_reduction_percent": 14.313045596888852,
          "median_reduction_percent": 14.496810208480015,
          "MBU_A_percent": 14.941381095719702,
          "MBU_B_percent": 17.4371713871735,
          "max_A_ms": 2.093154,
          "max_B_ms": 1.582501,
          "samples_A_ms": [0.940995, 0.742423, 0.719391, 0.700724, 0.695428, 0.695109, 0.683146, 2.093154, 1.682538, 0.691143, 0.693515, 0.694856, 0.731603, 0.697381, 0.697233],
          "samples_B_ms": [0.677548, 0.585961, 1.582501, 0.594254, 0.593906, 0.587913, 0.955658, 0.826767, 0.809052, 0.828862, 0.58715, 0.586027, 0.596283, 0.874449, 0.588906]
        },
        "mamba2-1p3b-init-float16": {
          "pairs": 15,
          "wins": 14,
          "mean_A_ms": 0.7955928,
          "mean_B_ms": 0.6267382666666667,
          "median_A_ms": 0.702971,
          "median_B_ms": 0.591291,
          "mean_reduction_percent": 21.223738240634326,
          "median_reduction_percent": 15.886857352579264,
          "MBU_A_percent": 16.639527155097433,
          "MBU_B_percent": 21.122514299961896,
          "max_A_ms": 1.193177,
          "max_B_ms": 1.009022,
          "samples_A_ms": [0.693496, 0.734902, 1.106284, 0.744123, 0.720559, 0.702971, 1.193177, 0.697197, 0.68954, 0.777562, 0.692061, 0.694551, 0.689212, 0.695444, 1.102813],
          "samples_B_ms": [0.613305, 0.618201, 0.628827, 1.009022, 0.628032, 0.588023, 0.593537, 0.586261, 0.588638, 0.589485, 0.590227, 0.586703, 0.591291, 0.599629, 0.589893]
        },
        "mamba2-2p7b-bfloat16": {
          "pairs": 15,
          "wins": 13,
          "mean_A_ms": 0.3433948666666667,
          "mean_B_ms": 0.2603780666666667,
          "median_A_ms": 0.251403,
          "median_B_ms": 0.170367,
          "mean_reduction_percent": 24.17531770519574,
          "median_reduction_percent": 32.23350556675935,
          "MBU_A_percent": 12.238144503422008,
          "MBU_B_percent": 16.14005378333198,
          "max_A_ms": 0.490895,
          "max_B_ms": 0.857834,
          "samples_A_ms": [0.248727, 0.490895, 0.488081, 0.481806, 0.245701, 0.46897, 0.480807, 0.480494, 0.449345, 0.210514, 0.212819, 0.214945, 0.211972, 0.251403, 0.214444],
          "samples_B_ms": [0.306214, 0.313312, 0.302581, 0.857834, 0.161749, 0.301758, 0.208056, 0.306532, 0.163451, 0.160557, 0.169643, 0.159858, 0.160309, 0.170367, 0.16345]
        },
        "mamba2-2p7b-dt-bias-bfloat16": {
          "pairs": 15,
          "wins": 11,
          "mean_A_ms": 0.2162388,
          "mean_B_ms": 0.22548026666666668,
          "median_A_ms": 0.211947,
          "median_B_ms": 0.163674,
          "mean_reduction_percent": -4.273731942032,
          "median_reduction_percent": 22.775977013121206,
          "MBU_A_percent": 19.434699045684678,
          "MBU_B_percent": 18.63815429228988,
          "max_A_ms": 0.249523,
          "max_B_ms": 0.497937,
          "samples_A_ms": [0.204723, 0.208594, 0.211599, 0.21272, 0.207693, 0.225485, 0.249523, 0.211947, 0.210705, 0.206981, 0.234192, 0.211636, 0.215294, 0.213324, 0.219166],
          "samples_B_ms": [0.161687, 0.16215, 0.497937, 0.17261, 0.163674, 0.161211, 0.391574, 0.369427, 0.163567, 0.162785, 0.162836, 0.161449, 0.300029, 0.187346, 0.163922]
        },
        "mamba2-2p7b-dt-bias-init-bfloat16": {
          "pairs": 15,
          "wins": 14,
          "mean_A_ms": 0.5326625333333334,
          "mean_B_ms": 0.3513328,
          "median_A_ms": 0.236559,
          "median_B_ms": 0.188712,
          "mean_reduction_percent": 34.042141503475996,
          "median_reduction_percent": 20.22624377005314,
          "MBU_A_percent": 8.197265110192344,
          "MBU_B_percent": 12.428034046351494,
          "max_A_ms": 2.722982,
          "max_B_ms": 2.511396,
          "samples_A_ms": [0.239555, 0.216489, 0.236559, 0.239473, 0.502191, 0.237679, 0.230638, 0.214402, 0.217882, 2.722982, 0.22903, 0.232376, 0.231983, 1.843647, 0.395052],
          "samples_B_ms": [0.192105, 0.193902, 0.173329, 0.164671, 0.188712, 0.17217, 0.187906, 0.189387, 0.185594, 0.183385, 0.180944, 0.195232, 2.511396, 0.354637, 0.196622]
        },
        "mamba2-2p7b-init-bfloat16": {
          "pairs": 15,
          "wins": 13,
          "mean_A_ms": 0.3818573333333333,
          "mean_B_ms": 0.41872133333333333,
          "median_A_ms": 0.215061,
          "median_B_ms": 0.170985,
          "mean_reduction_percent": -9.653867238375247,
          "median_reduction_percent": 20.494650355015555,
          "MBU_A_percent": 11.43452179347959,
          "MBU_B_percent": 10.427832671530151,
          "max_A_ms": 2.007609,
          "max_B_ms": 2.339683,
          "samples_A_ms": [0.506689, 0.390296, 2.007609, 0.217375, 0.212113, 0.215061, 0.21257, 0.216264, 0.21239, 0.488221, 0.207304, 0.212228, 0.218454, 0.21098, 0.200306],
          "samples_B_ms": [2.339683, 0.332345, 1.405964, 0.182221, 0.192657, 0.193725, 0.322199, 0.166515, 0.162254, 0.162078, 0.170985, 0.163335, 0.162067, 0.1611, 0.163692]
        }
      }
    },
    "run-chunk128-fused-round2-vs-published-paired": {
      "comparison": "internalQ128scan+fusedN128prefix B vs published PR173 weightedT128 A",
      "relative_results_path": "repairs/pr173-20261231/optimization-card4/run-chunk128-fused-round2-vs-published-paired/results.jsonl",
      "relative_summary_path": "repairs/pr173-20261231/optimization-card4/run-chunk128-fused-round2-vs-published-paired/summary.json",
      "relative_audit_path": "repairs/pr173-20261231/optimization-card4/scan_round2_progress/combo_vs_published_audit.json",
      "all8_correct_both": true,
      "all8_timed": true,
      "source_hashes_match": true,
      "all_samples_retained": true,
      "pair_order_rule": "pair_index even: A then B; pair_index odd: B then A; samples_A_ms/samples_B_ms retain every paired sample in pair_index order without averaging ratios",
      "aggregates_from_source": {
        "wins_total": 114,
        "pairs_total": 120,
        "equal_case_MBU_A_percent": 15.553509266673075,
        "equal_case_MBU_B_percent": 20.527381909668357,
        "mean_of_percase_latency_reduction_percent": 22.180184093338067,
        "mean_of_percase_median_reduction_percent": 28.236457080341165,
        "mean_regression_cases": ["mamba2-1p3b-dt-bias-init-float16"],
        "note": "median收益28.24仅此窗口；均值长尾与1例均值回退，不构成稳定采纳或正式达标。"
      },
      "cases": {
        "mamba2-1p3b-dt-bias-float16": {
          "pairs": 15, "wins": 14,
          "mean_A_ms": 0.9514598666666667, "mean_B_ms": 0.7329346,
          "median_A_ms": 0.816656, "median_B_ms": 0.619949,
          "mean_reduction_percent": 22.96736565802251, "median_reduction_percent": 24.08688603279717,
          "MBU_A_percent": 13.775916840212844, "MBU_B_percent": 17.88322177722269,
          "max_A_ms": 1.393744, "max_B_ms": 1.60493,
          "samples_A_ms": [0.803568, 1.191408, 1.196526, 0.810096, 0.810728, 1.393744, 0.8885, 0.888158, 1.223595, 1.011991, 0.812143, 0.810543, 0.803834, 0.810408, 0.816656],
          "samples_B_ms": [0.601857, 0.819907, 0.838044, 0.607922, 0.598182, 0.605862, 0.678068, 0.598747, 0.74293, 0.798149, 0.678992, 1.60493, 0.598034, 0.619949, 0.602446]
        },
        "mamba2-1p3b-dt-bias-init-float16": {
          "pairs": 15, "wins": 14,
          "mean_A_ms": 0.8374066666666666, "mean_B_ms": 0.9209148,
          "median_A_ms": 0.812774, "median_B_ms": 0.603569,
          "mean_reduction_percent": -9.97223173129742, "median_reduction_percent": 25.739627497926854,
          "MBU_A_percent": 15.808691913924738, "MBU_B_percent": 14.37516695355531,
          "max_A_ms": 1.106466, "max_B_ms": 4.81731,
          "samples_A_ms": [0.814864, 0.8088, 0.812774, 0.8954, 1.106466, 0.81628, 0.80459, 0.810518, 0.814376, 0.819588, 0.810727, 0.811905, 0.815594, 0.812066, 0.807152],
          "samples_B_ms": [0.603569, 4.81731, 0.605056, 0.756534, 0.8365, 0.756218, 0.601948, 0.599292, 0.624176, 0.602868, 0.603225, 0.605112, 0.603231, 0.601163, 0.59752]
        },
        "mamba2-1p3b-float16": {
          "pairs": 15, "wins": 14,
          "mean_A_ms": 1.2214424, "mean_B_ms": 1.0059526,
          "median_A_ms": 0.80951, "median_B_ms": 0.601582,
          "mean_reduction_percent": 17.64224002703687, "median_reduction_percent": 25.685661696581885,
          "MBU_A_percent": 10.730932543360211, "MBU_B_percent": 13.029655671648941,
          "max_A_ms": 4.417079, "max_B_ms": 4.998982,
          "samples_A_ms": [0.806269, 1.5682, 4.417079, 2.183639, 1.219731, 0.80951, 0.806123, 0.80756, 0.834151, 0.802682, 0.807749, 0.809826, 0.837996, 0.806317, 0.804804],
          "samples_B_ms": [0.601582, 1.34199, 4.998982, 1.538983, 0.599243, 0.594706, 0.59754, 0.602019, 0.598064, 0.598284, 0.600441, 0.6116, 0.602078, 0.606237, 0.59754]
        },
        "mamba2-1p3b-init-float16": {
          "pairs": 15, "wins": 15,
          "mean_A_ms": 1.0361442, "mean_B_ms": 0.6364168666666666,
          "median_A_ms": 0.809772, "median_B_ms": 0.59931,
          "mean_reduction_percent": 38.578349744498254, "median_reduction_percent": 25.990278745128258,
          "MBU_A_percent": 12.776491920719144, "MBU_B_percent": 20.80128402211842,
          "max_A_ms": 2.31673, "max_B_ms": 0.887522,
          "samples_A_ms": [0.809457, 2.31673, 2.109439, 1.208127, 0.988153, 0.812996, 0.807391, 0.837543, 0.798522, 0.809772, 0.806308, 0.808946, 0.809368, 0.808969, 0.810442],
          "samples_B_ms": [0.60222, 0.603409, 0.861607, 0.887522, 0.596778, 0.598967, 0.601179, 0.597224, 0.605081, 0.595479, 0.59931, 0.597887, 0.602398, 0.598222, 0.59897]
        },
        "mamba2-2p7b-bfloat16": {
          "pairs": 15, "wins": 13,
          "mean_A_ms": 0.2391194, "mean_B_ms": 0.18848933333333334,
          "median_A_ms": 0.238445, "median_B_ms": 0.166281,
          "mean_reduction_percent": 21.17355039644072, "median_reduction_percent": 30.26442156472141,
          "MBU_A_percent": 17.574968823106783, "MBU_B_percent": 22.295776241980096,
          "max_A_ms": 0.245886, "max_B_ms": 0.330353,
          "samples_A_ms": [0.237243, 0.242176, 0.235109, 0.237074, 0.237971, 0.239389, 0.239073, 0.240123, 0.237703, 0.2458, 0.238445, 0.236492, 0.245886, 0.240091, 0.234216],
          "samples_B_ms": [0.323733, 0.170082, 0.165841, 0.163995, 0.172834, 0.165648, 0.164511, 0.174282, 0.164465, 0.330353, 0.167861, 0.165286, 0.166317, 0.165851, 0.166281]
        },
        "mamba2-2p7b-dt-bias-bfloat16": {
          "pairs": 15, "wins": 15,
          "mean_A_ms": 0.23705326666666668, "mean_B_ms": 0.16689973333333333,
          "median_A_ms": 0.236022, "median_B_ms": 0.16292,
          "mean_reduction_percent": 29.593995611113012, "median_reduction_percent": 30.97253645846574,
          "MBU_A_percent": 17.728234919915327, "MBU_B_percent": 25.180004282012035,
          "max_A_ms": 0.246874, "max_B_ms": 0.217667,
          "samples_A_ms": [0.238318, 0.235951, 0.237184, 0.233133, 0.235307, 0.235824, 0.246059, 0.23811, 0.232275, 0.239042, 0.246874, 0.233034, 0.231446, 0.236022, 0.23722],
          "samples_B_ms": [0.162279, 0.159625, 0.16292, 0.161166, 0.164119, 0.217667, 0.166902, 0.16009, 0.160001, 0.167499, 0.163374, 0.15934, 0.160271, 0.168695, 0.169548]
        },
        "mamba2-2p7b-dt-bias-init-bfloat16": {
          "pairs": 15, "wins": 15,
          "mean_A_ms": 0.24340473333333335, "mean_B_ms": 0.16552753333333334,
          "median_A_ms": 0.242814, "median_B_ms": 0.166386,
          "mean_reduction_percent": 31.994940662616532, "median_reduction_percent": 31.475944550149492,
          "MBU_A_percent": 17.938747288124496, "MBU_B_percent": 26.37854810055769,
          "max_A_ms": 0.253506, "max_B_ms": 0.171226,
          "samples_A_ms": [0.236375, 0.238333, 0.241105, 0.246462, 0.252829, 0.237979, 0.253506, 0.241498, 0.242814, 0.24814, 0.246471, 0.244832, 0.23576, 0.2437, 0.241267],
          "samples_B_ms": [0.161713, 0.16137, 0.167238, 0.168651, 0.166756, 0.16427, 0.166386, 0.15941, 0.164953, 0.163549, 0.167247, 0.165249, 0.167141, 0.167754, 0.171226]
        },
        "mamba2-2p7b-init-bfloat16": {
          "pairs": 15, "wins": 14,
          "mean_A_ms": 0.24131393333333334, "mean_B_ms": 0.17986753333333333,
          "median_A_ms": 0.240309, "median_B_ms": 0.164188,
          "mean_reduction_percent": 25.463262378274052, "median_reduction_percent": 31.6763000969585,
          "MBU_A_percent": 18.094089884021063, "MBU_B_percent": 24.275398228251678,
          "max_A_ms": 0.249621, "max_B_ms": 0.377115,
          "samples_A_ms": [0.249288, 0.238934, 0.234229, 0.239908, 0.249621, 0.239365, 0.232373, 0.24284, 0.245988, 0.240859, 0.244505, 0.239205, 0.239471, 0.240309, 0.242814],
          "samples_B_ms": [0.377115, 0.163472, 0.164188, 0.159908, 0.163613, 0.166717, 0.162018, 0.172728, 0.167091, 0.163971, 0.171297, 0.16677, 0.163439, 0.172288, 0.163398]
        }
      }
    }
  },
  "trial_context_from_final_facts": {
    "unique_executed_candidate_variants": 9,
    "total_paired_cases_windows": 570,
    "failed_trials": ["history2", "dt_hoist"],
    "best_new_experimental": "internalQ128scan+fusedN128prefix",
    "retained_default_development": "mamba2_scan_tri128",
    "decision": "结构性典型延迟收益在两个独立全8窗口复现，但均值长尾与回退用例仍在；新组合保持实验状态，不 adopt、不替换已发布PR173记录、不代表S4或正式验收。"
  },
  "formal_gaps": [
    "GPU同输入参考三轮compare_three全输出及分布检查",
    "全量pytest",
    "独占与锁频条件",
    "正式中位数协议"
  ]
}

```
