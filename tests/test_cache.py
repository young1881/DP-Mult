from __future__ import annotations

from dpmult.cache import DiskCache, stable_hash


def test_stable_hash_is_order_independent():
    a = {"data": {"dataset": "cifar10", "radius_s": 1.25}, "sparsity": 0.05, "rng_seed": 0}
    b = {"rng_seed": 0, "sparsity": 0.05, "data": {"radius_s": 1.25, "dataset": "cifar10"}}
    assert stable_hash(a) == stable_hash(b)


def test_stable_hash_distinguishes_keys():
    a = {"rng_seed": 0, "sparsity": 0.05}
    b = {"rng_seed": 1, "sparsity": 0.05}
    assert stable_hash(a) != stable_hash(b)


def test_disk_cache_computes_once_then_hits(tmp_path):
    cache = DiskCache(tmp_path, enabled=True)
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return {"sigma_grid": [0.1, 0.2], "f_quantiles": [0.5, 0.7], "max_possible_f": 1.0}

    key = {"data": {"dataset": "cifar10"}, "sparsity": 0.05}
    value1, hit1 = cache.get_or_compute("f_curve", key, compute)
    value2, hit2 = cache.get_or_compute("f_curve", key, compute)
    assert hit1 is False and hit2 is True
    assert calls["n"] == 1
    assert value1 == value2


def test_disk_cache_disabled_always_recomputes(tmp_path):
    cache = DiskCache(tmp_path, enabled=False)
    calls = {"n": 0}

    def compute():
        calls["n"] += 1
        return 42

    key = {"x": 1}
    _, hit1 = cache.get_or_compute("k", key, compute)
    _, hit2 = cache.get_or_compute("k", key, compute)
    assert hit1 is False and hit2 is False
    assert calls["n"] == 2


def test_disk_cache_recovers_from_corrupt_file(tmp_path):
    cache = DiskCache(tmp_path, enabled=True)
    key = {"x": 1}
    cache.put("k", key, {"v": 1})
    # Corrupt the stored file; the cache should treat it as a miss and recompute.
    path = cache._path("k", key)
    path.write_text("{not valid json", encoding="utf-8")
    value, hit = cache.get_or_compute("k", key, lambda: {"v": 2})
    assert hit is False
    assert value == {"v": 2}
