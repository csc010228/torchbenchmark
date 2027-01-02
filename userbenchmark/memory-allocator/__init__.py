"""Memory reporting shared by the single-process and distributed allocator runs."""

import argparse
import json
import sys
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import torch

DEFAULT_MAX_ENTRIES = 100_000
_MIB = 1024**2


def _positive_entries(value):
    entries = int(value)
    if entries < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return entries


def add_memory_args(parser):
    parser.add_argument(
        "--memory-consume-output",
        type=Path,
        metavar="PATH",
        help="Write memory metrics to this JSON file and a CUDA snapshot alongside it.",
    )
    parser.add_argument(
        "--no-snapshot",
        action="store_true",
        help="Collect memory metrics without recording CUDA allocation history.",
    )
    parser.add_argument(
        "--max-snapshot-entries",
        type=_positive_entries,
        default=DEFAULT_MAX_ENTRIES,
        help="Maximum allocation history entries per GPU (default: %(default)s).",
    )


def _peak_rss_mb():
    import resource

    # ru_maxrss is reported in bytes on macOS and KiB on Linux.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (_MIB if sys.platform == "darwin" else 1024)


@contextmanager
def memory_report(
    output: Path,
    model: str,
    batch_size: int,
    iterations: int,
    *,
    test="train",
    device="cuda",
    metadata=None,
    save_snapshot=True,
    max_entries=DEFAULT_MAX_ENTRIES,
):
    """Sample the existing measured loop, after warmup and before profiling."""
    output = output.with_suffix(".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    cuda = torch.device(device).type == "cuda"
    stats_enabled = cuda
    recording = False
    timeline = []
    stats = None

    if cuda:
        torch.cuda.synchronize(device)
        # Keep the warmed-up pool intact. A pluggable allocator may not
        # implement resetPeakStats or getDeviceStats.
        try:
            torch.cuda.reset_peak_memory_stats(device)
        except (RuntimeError, AttributeError) as exc:
            warnings.warn(f"Skipping CUDA memory statistics and snapshot: {exc}")
            stats_enabled = False

    def sample():
        nonlocal stats, stats_enabled
        if cuda:
            torch.cuda.synchronize(device)
        if stats_enabled:
            try:
                stats = torch.cuda.memory_stats(device)
                timeline.append(round(stats["allocated_bytes.all.current"] / _MIB, 2))
            except (RuntimeError, AttributeError, KeyError) as exc:
                warnings.warn(f"Skipping CUDA memory statistics and snapshot: {exc}")
                stats_enabled = False
                stats = None
                timeline.clear()

    snapshot_path = None
    try:
        if stats_enabled and save_snapshot:
            try:
                torch.cuda.memory._record_memory_history(
                    enabled="all", context="all", stacks="all", max_entries=max_entries
                )
                recording = True
            except (AttributeError, RuntimeError, TypeError) as exc:
                warnings.warn(f"Skipping CUDA memory snapshot: {exc}")

        rss_before = _peak_rss_mb()
        start = time.perf_counter()
        yield sample
        elapsed = time.perf_counter() - start
        peak_cpu_mb = max(_peak_rss_mb() - rss_before, 0.0)

        if recording and stats_enabled:
            path = output.with_suffix(".pickle")
            try:
                torch.cuda.memory._dump_snapshot(str(path))
                snapshot_path = str(path)
            except (AttributeError, RuntimeError, OSError) as exc:
                warnings.warn(f"Failed to save CUDA memory snapshot: {exc}")
    finally:
        if recording:
            try:
                torch.cuda.memory._record_memory_history(enabled=None)
            except RuntimeError as exc:
                warnings.warn(f"Failed to stop CUDA memory recording: {exc}")

    def peak_mb(key):
        if stats is not None and key in stats:
            return round(stats[key] / _MIB, 2)
        return None

    report = {
        "model": model,
        "test": test,
        "device": str(device),
        "batch_size": batch_size,
        "iterations": iterations,
        **(metadata or {}),
        "latency_ms": round(elapsed * 1000 / iterations, 3),
        "throughput_samples_s": round(batch_size * iterations / elapsed, 3),
        "peak_cpu_mb": round(peak_cpu_mb, 2),
        "peak_gpu_mb": peak_mb("allocated_bytes.all.peak"),
        "reserved_gpu_mb": peak_mb("reserved_bytes.all.peak"),
        "memory_timeline_mb": timeline,
        "snapshot_path": snapshot_path,
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
