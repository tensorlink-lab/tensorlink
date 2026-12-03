"""
Test the distribution of models across workers to visually analyze distribution methods
and ensure different distribution techniques are working accordingly.

Two strategies are covered:

* The pipeline planner (``ModelPartitioner``), the default strategy. These tests make
  real assertions about how a model is split.
* The legacy ``ModelParser``, kept as a fallback. These tests only print tables so the
  fallback's behaviour can be inspected.
"""

import pandas as pd
import pytest

from tensorlink.ml.partition.partitioner import ModelPartitioner
from tensorlink.ml.partition.plan import ModelParser
from tensorlink.ml.utils.utils import format_memory_size

MODELS = [
    # "Qwen/Qwen2.5-7B-Instruct",
    # "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen3-0.6B",
    # "Qwen/Qwen3-8B",
    # "Qwen/Qwen3-14B",
]

# Pinned so memory estimates do not depend on the machine running the test
PIPELINE_MODEL = "Qwen/Qwen3-0.6B"
PIPELINE_DTYPE = "float16"


def _workers(*memory_bytes):
    """Build a validator-style worker dict from a list of memory sizes (bytes)."""
    workers = {}
    for i, mem in enumerate(memory_bytes):
        wid = f"{i:064x}"
        workers[wid] = {
            'id': wid,
            'gpu_memory': mem,
            'total_gpu_memory': mem,
            'role': 'W',
            'training': False,
        }
    return workers


# Two small workers (1GB each)
WORKERS = _workers(1e9, 1e9)

# Two workers with a 24GB and 16GB GPU capacity
WORKERS2 = _workers(24e9, 16e9)


# --------------------------------------------------------------------------------------
# Pipeline planner (default strategy)
# --------------------------------------------------------------------------------------


def _plan(workers, **kw):
    kw.setdefault("dtype", PIPELINE_DTYPE)
    kw.setdefault("max_seq_len", 1024)
    return ModelPartitioner().create_pipeline_config_for_name(
        PIPELINE_MODEL, workers, model_type="causal", **kw
    )


def _segments(result):
    """Segments of a plan in pipeline order."""
    return sorted(result["config"].values(), key=lambda s: s["index"])


def test_pipeline_places_model_on_workers():
    """With no host involvement, every segment lands on a worker."""
    result = _plan(WORKERS2)

    assert result["success"], result["error"]
    segments = _segments(result)
    assert segments, "a successful plan must contain segments"
    assert all(s["kind"] == "worker" for s in segments)

    for s in segments:
        assert len(s["assigned_workers"]) == 1
        assert s["assigned_workers"][0] in WORKERS2

    # Segment sizes add up to the model's total
    assert sum(s["memory"] for s in segments) == result["model_memory"]
    assert result["host_memory_used"] == 0


def test_pipeline_splits_across_workers_when_one_is_too_small():
    """A model that does not fit on one worker is spread over several."""
    result = _plan(_workers(1e9, 1e9, 1e9))

    assert result["success"], result["error"]
    used = {w for s in _segments(result) for w in s["assigned_workers"]}
    assert len(used) > 1


def test_pipeline_privacy_floor_keeps_ends_on_host():
    """host_pre_units / host_post_units keep the first and last units on the host."""
    result = _plan(
        WORKERS2,
        host_pre_units=1,
        host_post_units=1,
        host_max_memory_bytes=int(10e9),
    )

    assert result["success"], result["error"]
    segments = _segments(result)
    assert segments[0]["kind"] == "pre"
    assert segments[-1]["kind"] == "post"
    assert segments[0]["assigned_workers"] == []
    assert segments[-1]["assigned_workers"] == []

    # The middle is still on workers
    assert any(s["kind"] == "worker" for s in segments)
    assert result["host_memory_used"] > 0


def test_pipeline_host_fill_moves_more_onto_host_but_keeps_a_worker():
    """host_fill spends spare host memory on extra units, never taking the last worker unit."""
    common = dict(host_pre_units=1, host_post_units=1, host_max_memory_bytes=int(2e9))

    floor_only = _plan(WORKERS2, host_fill=False, **common)
    filled = _plan(WORKERS2, host_fill=True, **common)

    assert floor_only["success"], floor_only["error"]
    assert filled["success"], filled["error"]

    assert filled["host_memory_used"] > floor_only["host_memory_used"]
    assert any(s["kind"] == "worker" for s in _segments(filled))
    # Fill never exceeds the budget it was given
    assert filled["host_memory_used"] <= common["host_max_memory_bytes"]


def test_pipeline_fails_cleanly_when_capacity_is_too_small():
    """Not enough memory anywhere gives success=False and a reason, not an exception."""
    result = _plan(_workers(1e6, 1e6))

    assert result["success"] is False
    assert result["error"]
    assert result["config"] == {}


def test_pipeline_memory_estimate_depends_on_dtype():
    """float32 needs about twice the memory of float16.

    This is why dtype must be pinned in tests that size worker memory: if the dtype is
    chosen automatically, the same test can pass or fail depending on the machine.
    """
    fp16 = _plan(WORKERS2, dtype="float16")
    fp32 = _plan(WORKERS2, dtype="float32")

    assert fp16["success"], fp16["error"]
    assert fp32["success"], fp32["error"]
    assert fp32["model_memory"] > 1.5 * fp16["model_memory"]


def test_pipeline_distributions():
    """
    Print how the pipeline planner splits each model across a few worker sets, with and
    without the host. Inspection only: no assertions.
    """
    scenarios = {
        "2 small workers": (WORKERS, {}),
        "24GB + 16GB workers": (WORKERS2, {}),
        "privacy floor 1/1": (
            WORKERS2,
            dict(host_pre_units=1, host_post_units=1, host_max_memory_bytes=int(2e9)),
        ),
        "privacy floor 1/1 + fill": (
            WORKERS2,
            dict(
                host_pre_units=1,
                host_post_units=1,
                host_max_memory_bytes=int(2e9),
                host_fill=True,
            ),
        ),
    }

    rows = []
    for model_name in MODELS:
        for label, (workers, kw) in scenarios.items():
            result = ModelPartitioner().create_pipeline_config_for_name(
                model_name,
                workers,
                model_type="causal",
                dtype=PIPELINE_DTYPE,
                max_seq_len=1024,
                **kw,
            )
            segments = _segments(result) if result["success"] else []
            rows.append(
                {
                    "model": model_name,
                    "scenario": label,
                    "success": result["success"],
                    "model_memory": format_memory_size(result["model_memory"]),
                    "host_memory": format_memory_size(result["host_memory_used"]),
                    "segments": " | ".join(
                        f"{s['kind']}:{format_memory_size(s['memory'])}"
                        for s in segments
                    ),
                    "error": result["error"] or None,
                }
            )

    pd.set_option('display.max_colwidth', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_rows', None)

    print("\n\n========== PIPELINE PLANNER RESULTS ==========\n")
    print(pd.DataFrame(rows).to_string(index=False))


# --------------------------------------------------------------------------------------
# Legacy ModelParser (fallback strategy): inspection only
# --------------------------------------------------------------------------------------


def test_legacy_model_distributions():
    """
    Print out model distributions for a variety of different models to inspect their memory
    estimates and how they are distributed among the default workers using the legacy
    parser.

    No actual assertion statements are made in this function.
    """
    batch_sizes = [1]
    seq_lengths = [1024, 4096, 8196]

    # Collect rows for the final DataFrame
    rows = []

    for model_name in MODELS:
        for bs in batch_sizes:
            for seqlen in seq_lengths:
                parser = ModelParser(verbose=False)

                try:
                    config = parser.create_distributed_config(
                        model_name,
                        WORKERS,
                        training=False,
                        trusted=False,
                        input_obfuscation=False,
                        host_max_memory_bytes=int(10e9),
                        host_max_module_bytes=int(5e8),
                        max_seq_len=seqlen,
                        batch_size=bs,
                        optimizer_type="adam",
                        force_tied_to_host=True,
                        max_offload_depth=3,
                        host_max_depth=1,
                    )

                    success = config.get("success", False)
                    model_memory = (
                        format_memory_size(config["model_memory"]) if success else 0
                    )
                    components_memory = {
                        k: {n['type']: n['memory']} for k, n in config["config"].items()
                    }
                    total_components_memory = sum(
                        [list(v.values())[-1] for v in components_memory.values()]
                    )
                    memory_breakdown = {
                        k: {k2: format_memory_size(v2) for k2, v2 in v.items()}
                        for k, v in components_memory.items()
                    }
                    components_memory = {
                        k: {n['type']: format_memory_size(n['memory'])}
                        for k, n in config["config"].items()
                    }

                    # Append to rows
                    rows.append(
                        {
                            "model": model_name,
                            "batch_size": bs,
                            "seq_length": seqlen,
                            "model_memory": model_memory,
                            "components_sum": format_memory_size(
                                total_components_memory
                            ),
                            "success": success,
                            "error": None if success else config.get("error", None),
                            "memory_breakdown": memory_breakdown,
                        }
                    )

                except Exception as e:
                    rows.append(
                        {
                            "model": model_name,
                            "batch_size": bs,
                            "seq_length": seqlen,
                            "success": False,
                            "error": str(e),
                        }
                    )

    # Create a pandas DataFrame
    df = pd.DataFrame(rows)

    # Configure pandas to display multi-line cells
    pd.set_option('display.max_colwidth', None)  # No truncation
    pd.set_option('display.width', None)  # Auto-detect terminal width
    pd.set_option('display.max_rows', None)  # Show all rows

    print("\n\n========== LEGACY PARSER RESULTS TABLE ==========\n")
    print(df.to_string(index=False))


def test_legacy_config_combinations():
    """
    Test various combinations of configuration parameters to see how they affect
    model distribution and memory allocation with the legacy parser. Results shown as a
    simple DataFrame.
    """
    # Base test parameters
    test_model = "Qwen/Qwen3-14B"
    batch_size = 1
    seq_length = 4096

    # Define test configurations to explore
    test_configs = [
        {
            "input_obfuscation": False,
            "host_max_memory_bytes": 0,
            "host_max_module_bytes": 1e8,
            "host_max_depth": 1,
        },
        # {
        #     "input_obfuscation": False,
        #     "host_max_memory_bytes": 4e8,
        #     "host_max_module_bytes": 1e8,
        #     "host_max_depth": 1,
        # },
    ]

    results = []

    for test_config in test_configs:
        parser = ModelParser(verbose=False)

        try:
            config = parser.create_distributed_config(
                test_model,
                WORKERS,
                training=False,
                trusted=False,
                optimizer_type="adam",
                max_seq_len=seq_length,
                batch_size=batch_size,
                **test_config,
            )

            success = config.get("success", False)

            if success:
                components_memory = {
                    k: {n['type']: n['memory']} for k, n in config["config"].items()
                }
                total_components_memory = sum(
                    [list(v.values())[-1] for v in components_memory.values()]
                )
                components_memory = {
                    k: {n['type']: format_memory_size(n['memory'])}
                    for k, n in config["config"].items()
                }
            else:
                components_memory = {}
                total_components_memory = 0

            results.append(
                {
                    "input_obfuscation": test_config["input_obfuscation"],
                    "success": success,
                    "model_memory": (
                        format_memory_size(config["model_memory"]) if success else "N/A"
                    ),
                    "components_sum": (
                        format_memory_size(total_components_memory)
                        if success
                        else "N/A"
                    ),
                    "component_breakdown": components_memory,
                    "error": None if success else config.get("error", "Unknown error"),
                }
            )

        except Exception as e:
            results.append(
                {
                    "input_obfuscation": test_config["input_obfuscation"],
                    "success": False,
                    "model_memory": "N/A",
                    "components_sum": "N/A",
                    "num_components": 0,
                    "component_breakdown": "N/A",
                    "error": str(e),
                }
            )

    # Create DataFrame
    df = pd.DataFrame(results)

    # Set display options
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)

    print("\n\n========== LEGACY CONFIGURATION COMPARISON ==========\n")
    print(f"Test Model: {test_model}")
    print(f"Batch Size: {batch_size}, Seq Length: {seq_length}\n")
    print(df.to_string(index=False))
