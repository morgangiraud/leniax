"""Shared timing and verification for the Leniax benchmarks."""

import os
import platform
import time

import jax
import jaxlib
import numpy as np


def environment(device, *others):
    """Process high water marks include compilation and earlier cases in this process."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() != "Darwin":
            peak *= 1024
    except ImportError:
        peak = None

    devices = [
        {"id": d.id, "kind": d.device_kind, "peak_device_bytes": (d.memory_stats() or {}).get("peak_bytes_in_use")}
        for d in (device, *others)
    ]
    return {
        "backend": device.platform,
        "device": device.device_kind,
        "device_count": len(devices),
        "devices": devices,
        "platform": platform.platform(),
        "logical_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "peak_rss_bytes": peak,
        "peak_device_bytes": devices[0]["peak_device_bytes"],
    }


def assert_consistent(reference, actual):
    """Compare output trees including shape, so broadcasting cannot hide a wrong workload."""
    ref_values, ref_structure = jax.tree_util.tree_flatten(reference)
    values, structure = jax.tree_util.tree_flatten(actual)
    if ref_structure != structure or not values:
        raise AssertionError("Benchmark returned missing or incompatible outputs")
    for expected, observed in zip(ref_values, values):
        if np.shape(expected) != np.shape(observed) or not np.isfinite(observed).all():
            raise AssertionError("Benchmark returned different shapes or non-finite outputs")
        np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=1e-6, equal_nan=False)


def measure(run, repetitions, burnin=0):
    """Time completed JAX work, then verify results outside the timed region."""
    if burnin < 0 or (repetitions is not None and repetitions < 1):
        raise ValueError("Expected non-negative burnin and positive repetitions")

    def timed():
        start = time.perf_counter()
        result = jax.block_until_ready(run())
        return time.perf_counter() - start, result

    first_seconds, first = timed()
    reference = jax.device_get(first)
    del first
    for _ in range(burnin):
        timed()
    if repetitions is None:
        estimate = timed()[0]
        repetitions = min(1000, max(3, round(1.0 / estimate)))

    samples = []
    for _ in range(repetitions):
        elapsed, actual = timed()
        samples.append(elapsed)
        assert_consistent(reference, jax.device_get(actual))
        del actual

    return {
        "first_seconds": first_seconds,
        "burnin": burnin,
        "warm_seconds": samples,
        "median_seconds": float(np.median(samples)),
    }, reference
