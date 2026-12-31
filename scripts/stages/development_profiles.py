"""Development-only case sets pinned to old delivery evidence.

RoPE FLOPs follow the original manifest's three operations per rotated value.
Its timed benchmark excludes position-cache traffic from declared bytes and
warms up one child process before the first single-invocation capture. The old
report measures MBU. MFU uses the team peak for the secondary metric.

SSDChunkCumsum uses the raw old Event samples' operation and byte counts, and
its recorded MFU peak. Its seeds follow the repository's existing formula.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = json.loads((HERE / "cases.json").read_bytes())

PROFILES = {
    'RoPEFwdOp': {
        'id': 'rope-round11',
        'seed': 0,
        'protocol': {
            'metric': 'msopprof_task_duration_ms',
            'repeats': 5,
            'warmup': 1,
            'flush_bytes': 0,
            'case_reduce': 'median',
        },
        'peaks': {
            'mbu': 1.6e+12,
            'mfu': 3.784704e+14,
        },
        'source': {
            'repo': 'https://github.com/xiaolv-667/advanced_compiler_agent',
            'revision': '7140715b152c6b15487b228c8cbc5f7314d53d07',
            'evidence': {
                'path': '03-算子交付/RoPEFwdOp/perf/local_20261231/final_snapshot_5rep.json',
                'sha256': '319ac9f2b0f114196efa9b341628a3907e96354aec9d7dd69f3b2134c7a61cbe',
            },
            'manifest': 'tilelang-mlir-ascend-950/examples/TileOPs/tileops/manifest/rope.yaml',
            'runner': 'tilelang-mlir-ascend-950/examples/rope_perf11/perf_opt/experiments/measure_all.py',
        },
        'cases': {
            'llama3-8b-decode-b64-bfloat16': {
                'params': {
                    'positions_shape': [64],
                    'query_shape': [64, 4096],
                    'key_shape': [64, 1024],
                    'head_size': 128,
                    'rotary_dim': 128,
                    'max_position_embeddings': 8192,
                    'base': 500000.0,
                    'is_neox_style': True,
                    'dtype': 'bfloat16',
                    'position_dtype': 'int64',
                },
                'outputs': {
                    'query_out': [[64, 4096], 'bfloat16'],
                    'key_out': [[64, 1024], 'bfloat16'],
                },
                'flops': 983040,
                'declared_bytes': 1311232,
            },
            'llama3-8b-prefill-4k-bfloat16': {
                'params': {
                    'positions_shape': [4096],
                    'query_shape': [4096, 4096],
                    'key_shape': [4096, 1024],
                    'head_size': 128,
                    'rotary_dim': 128,
                    'max_position_embeddings': 8192,
                    'base': 500000.0,
                    'is_neox_style': True,
                    'dtype': 'bfloat16',
                    'position_dtype': 'int64',
                },
                'outputs': {
                    'query_out': [[4096, 4096], 'bfloat16'],
                    'key_out': [[4096, 1024], 'bfloat16'],
                },
                'flops': 62914560,
                'declared_bytes': 83918848,
            },
            'llama3-8b-prefill-4k-float16': {
                'params': {
                    'positions_shape': [4096],
                    'query_shape': [4096, 4096],
                    'key_shape': [4096, 1024],
                    'head_size': 128,
                    'rotary_dim': 128,
                    'max_position_embeddings': 8192,
                    'base': 500000.0,
                    'is_neox_style': True,
                    'dtype': 'float16',
                    'position_dtype': 'int64',
                },
                'outputs': {
                    'query_out': [[4096, 4096], 'float16'],
                    'key_out': [[4096, 1024], 'float16'],
                },
                'flops': 62914560,
                'declared_bytes': 83918848,
            },
            'llama3-8b-b2-2k-float32': {
                'params': {
                    'positions_shape': [2, 2048],
                    'query_shape': [2, 2048, 4096],
                    'key_shape': [2, 2048, 1024],
                    'head_size': 128,
                    'rotary_dim': 128,
                    'max_position_embeddings': 8192,
                    'base': 500000.0,
                    'is_neox_style': True,
                    'dtype': 'float32',
                    'position_dtype': 'int64',
                },
                'outputs': {
                    'query_out': [[2, 2048, 4096], 'float32'],
                    'key_out': [[2, 2048, 1024], 'float32'],
                },
                'flops': 62914560,
                'declared_bytes': 167804928,
            },
            'gptj-6b-prefill-float16': {
                'params': {
                    'positions_shape': [2048],
                    'query_shape': [2048, 4096],
                    'key_shape': [2048, 4096],
                    'head_size': 256,
                    'rotary_dim': 64,
                    'max_position_embeddings': 2048,
                    'base': 10000.0,
                    'is_neox_style': False,
                    'dtype': 'float16',
                    'position_dtype': 'int64',
                },
                'outputs': {
                    'query_out': [[2048, 4096], 'float16'],
                    'key_out': [[2048, 4096], 'float16'],
                },
                'flops': 12582912,
                'declared_bytes': 67125248,
            },
            'gptj-6b-decode-b32-float16': {
                'params': {
                    'positions_shape': [32],
                    'query_shape': [32, 4096],
                    'key_shape': [32, 4096],
                    'head_size': 256,
                    'rotary_dim': 64,
                    'max_position_embeddings': 2048,
                    'base': 10000.0,
                    'is_neox_style': False,
                    'dtype': 'float16',
                    'position_dtype': 'int64',
                },
                'outputs': {
                    'query_out': [[32, 4096], 'float16'],
                    'key_out': [[32, 4096], 'float16'],
                },
                'flops': 196608,
                'declared_bytes': 1048832,
            },
            'phi-2-query-only-bfloat16': {
                'params': {
                    'positions_shape': [1000],
                    'query_shape': [1000, 2560],
                    'key_shape': None,
                    'head_size': 80,
                    'rotary_dim': 32,
                    'max_position_embeddings': 2048,
                    'base': 10000.0,
                    'is_neox_style': True,
                    'dtype': 'bfloat16',
                    'position_dtype': 'int32',
                },
                'outputs': {
                    'query_out': [[1000, 2560], 'bfloat16'],
                },
                'flops': 3072000,
                'declared_bytes': 10244000,
            },
        },
    },
    'SSDChunkCumsumFwdOp': {
        'id': 'ssd-cumsum-event-03',
        'seed': None,
        'protocol': {
            'metric': 'median_device_elapsed_ms',
            'repeats': 15,
            'warmup': 3,
            'flush_bytes': 1073741824,
            'case_reduce': 'median',
        },
        'peaks': {
            'mbu': 1.6e+12,
            'mfu': 2.3e+13,
        },
        'source': {
            'repo': 'https://github.com/xiaolv-667/advanced_compiler_agent',
            'revision': 'ef3b39fd2ecb132f1a3d0c3c29afb64248439135',
            'evidence': {
                'path': '03-算子交付/SSDChunkCumsumFwdOp/perf/raw_samples.json',
                'sha256': 'cf7dcef3e3fcede7c4732cdfdafb7999cdf6251fd2482d4d5aa004924067bf3c',
            },
            'runner': '03-算子交付/SSDChunkCumsumFwdOp/perf/run.py',
        },
        'cases': {
            'mamba2-780m-float16': {
                'params': {
                    'dt': [[1, 4096, 48], 'float32'],
                    'A': [[48], 'float32'],
                    'dt_out': [[1, 48, 16, 256], 'float16'],
                    'dA_cumsum': [[1, 48, 16, 256], 'float32'],
                    'chunk_len': 256,
                    'out_dtype': 'float16',
                    'dt_softplus': True,
                    'dt_min': 0.0,
                    'dt_max': 'Infinity',
                },
                'outputs': {
                    'dt_out': [[1, 48, 16, 256], 'float16'],
                    'dA_cumsum': [[1, 48, 16, 256], 'float32'],
                },
                'flops': 1376256,
                'declared_bytes': 1966272,
            },
            'mamba2-1p3b-bfloat16': {
                'params': {
                    'dt': [[8, 2048, 64], 'float32'],
                    'A': [[64], 'float32'],
                    'dt_out': [[8, 64, 8, 256], 'bfloat16'],
                    'dA_cumsum': [[8, 64, 8, 256], 'float32'],
                    'chunk_len': 256,
                    'out_dtype': 'bfloat16',
                    'dt_softplus': True,
                    'dt_min': 0.0,
                    'dt_max': 'Infinity',
                },
                'outputs': {
                    'dt_out': [[8, 64, 8, 256], 'bfloat16'],
                    'dA_cumsum': [[8, 64, 8, 256], 'float32'],
                },
                'flops': 7340032,
                'declared_bytes': 10486016,
            },
            'mamba2-780m-dt-bias-float16': {
                'params': {
                    'dt': [[1, 4096, 48], 'float32'],
                    'A': [[48], 'float32'],
                    'dt_bias': [[48], 'float32'],
                    'dt_out': [[1, 48, 16, 256], 'float16'],
                    'dA_cumsum': [[1, 48, 16, 256], 'float32'],
                    'chunk_len': 256,
                    'out_dtype': 'float16',
                    'dt_softplus': True,
                    'dt_min': 0.0,
                    'dt_max': 'Infinity',
                },
                'outputs': {
                    'dt_out': [[1, 48, 16, 256], 'float16'],
                    'dA_cumsum': [[1, 48, 16, 256], 'float32'],
                },
                'flops': 1572864,
                'declared_bytes': 1966464,
            },
            'mamba2-1p3b-dt-bias-bfloat16': {
                'params': {
                    'dt': [[8, 2048, 64], 'float32'],
                    'A': [[64], 'float32'],
                    'dt_bias': [[64], 'float32'],
                    'dt_out': [[8, 64, 8, 256], 'bfloat16'],
                    'dA_cumsum': [[8, 64, 8, 256], 'float32'],
                    'chunk_len': 256,
                    'out_dtype': 'bfloat16',
                    'dt_softplus': True,
                    'dt_min': 0.0,
                    'dt_max': 'Infinity',
                },
                'outputs': {
                    'dt_out': [[8, 64, 8, 256], 'bfloat16'],
                    'dA_cumsum': [[8, 64, 8, 256], 'float32'],
                },
                'flops': 8388608,
                'declared_bytes': 10486272,
            },
            'mamba2-2p7b-float16': {
                'params': {
                    'dt': [[2, 32768, 80], 'float32'],
                    'A': [[80], 'float32'],
                    'dt_bias': [[80], 'float32'],
                    'dt_out': [[2, 80, 128, 256], 'float16'],
                    'dA_cumsum': [[2, 80, 128, 256], 'float32'],
                    'chunk_len': 256,
                    'out_dtype': 'float16',
                    'dt_softplus': True,
                    'dt_min': 0.0,
                    'dt_max': 'Infinity',
                },
                'outputs': {
                    'dt_out': [[2, 80, 128, 256], 'float16'],
                    'dA_cumsum': [[2, 80, 128, 256], 'float32'],
                },
                'flops': 41943040,
                'declared_bytes': 52429440,
            },
        },
    },
}


# These old runs used subsets of the frozen bundled manifests. Keep a single
# definition for the input shapes while pinning each run's timing separately.
for operator, profile in json.loads((HERE / "legacy_manifest_profiles.json").read_bytes()).items():
    ids = profile.pop("case_ids")
    overrides = profile.pop("case_overrides", {})
    PROFILES[operator] = dict(profile, cases={cid: CASES[operator][cid] | overrides.get(cid, {}) for cid in ids})
