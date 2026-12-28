"""Searchable index of random-number streams.

For every second stream position we store a fingerprint of the five draws that start there. The
fingerprint does not change when the draws are shifted and scaled (value = a + b * draw), so a
column of reported numbers can be looked up without knowing a or b. Five draws and a step of two
mean that any run of six generated values contains an indexed window.

Fingerprint: the four differences to the first draw, scaled to unit length, each coordinate cut
into 4096 steps. The index is sorted by the coarse part (128 steps per coordinate) so that a
lookup is a binary search; the fine part then rejects almost every chance neighbour.

The streams themselves are stored next to the index in single precision, so that candidate
matches can be screened with plain array reads; exact double-precision streams are regenerated
only for the few candidates that survive.
"""

from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .generators import FAMILIES

W = 5  # draws per fingerprint
NDIM = W - 1
STRIDE = 2  # index every second stream position; data windows are queried at every position
INDEX_VERSION = 3
COARSE_BITS, FINE_BITS = 7, 5  # each 12-bit coordinate = 7 coarse bits (index cell) + 5 fine bits
KEY_SHIFT = np.uint64(NDIM * FINE_BITS)  # a packed fingerprint is (cell key << KEY_SHIFT) | fine part
_C, _F = np.uint64(COARSE_BITS), np.uint64(FINE_BITS)
_COARSE_MASK, _FINE_MASK = np.uint64((1 << COARSE_BITS) - 1), np.uint64((1 << FINE_BITS) - 1)

COMMON_SEEDS = [
    42, 0, 1, 123, 2025, 2026, 2024, 2023, 2022, 2021, 2020, 2019, 1234, 12345, 123456, 1234567, 12345678,
    123456789, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 20, 21, 50, 99, 100, 101, 111, 200, 321, 500, 520, 555,
    666, 777, 888, 999, 1000, 1001, 1314, 1337, 2000, 3407, 4242, 5050, 9001, 31415, 314159, 54321, 8675309,
    5489, 19937, 65535,
]
SMALL_SEEDS = list(range(0, 2101))


def date_seeds(first_year: int = 2019, last_year: int = 2026) -> list[int]:
    """Calendar dates written as YYYYMMDD, a common way to pick a seed."""
    out, d = [], date(first_year, 1, 1)
    while d.year <= last_year:
        out.append(d.year * 10000 + d.month * 100 + d.day)
        d += timedelta(days=1)
    return out


def profile_tiers(profile: str) -> dict[str, list[tuple[list[int], int]]]:
    """Which seeds are indexed, and how many draws deep, per stream family."""
    matlab_common = [s for s in COMMON_SEEDS if s != 5489]  # rng(5489) is the default stream, listed as seed 0
    if profile == "tiny":  # for tests
        tier = [([0, 1, 2, 3, 7, 42, 123], 3000)]
        return {name: tier for name in FAMILIES}
    if profile == "standard":
        dates = date_seeds()
        numpy_tiers = lambda heroes, depth: [(heroes, depth), (COMMON_SEEDS, 100_000), (SMALL_SEEDS, 4_000), (dates, 1_500)]  # noqa: E731
        other = lambda heroes: [(heroes, 500_000), (COMMON_SEEDS, 50_000), (SMALL_SEEDS, 3_000)]  # noqa: E731
        return {
            "numpy_legacy_normal": numpy_tiers([42], 1_000_000),
            "mt_uniform": numpy_tiers([42, 5489], 1_000_000),
            "numpy_pcg64_normal": numpy_tiers([42], 500_000),
            "numpy_pcg64_uniform": numpy_tiers([42], 500_000),
            "matlab_randn": [([0], 1_000_000), (matlab_common, 50_000), (SMALL_SEEDS, 2_000)],
            "r_rnorm": other([123, 42, 1, 1234]),
            "r_runif": other([123, 42, 1, 1234]),
            "python_random": other([42]),
            "python_gauss": other([42]),
            "numpy_legacy_normal_after_uniform": [([42], 100_000), (COMMON_SEEDS, 20_000), (SMALL_SEEDS, 2_000)],
        }
    if profile == "deep":
        dates = date_seeds()
        numpy_tiers = lambda heroes: [(heroes, 3_000_000), (COMMON_SEEDS, 400_000), (SMALL_SEEDS, 6_000), (dates, 3_000)]  # noqa: E731
        other = lambda heroes: [(heroes, 2_000_000), (COMMON_SEEDS, 200_000), (SMALL_SEEDS, 6_000)]  # noqa: E731
        return {
            "numpy_legacy_normal": numpy_tiers([42]),
            "mt_uniform": numpy_tiers([42, 5489]),
            "numpy_pcg64_normal": numpy_tiers([42]),
            "numpy_pcg64_uniform": numpy_tiers([42]),
            "matlab_randn": [([0], 3_000_000), (matlab_common, 200_000), (SMALL_SEEDS, 6_000)],
            "r_rnorm": other([123, 42, 1, 1234]),
            "r_runif": other([123, 42, 1, 1234]),
            "python_random": other([42]),
            "python_gauss": other([42]),
            "numpy_legacy_normal_after_uniform": [([42], 400_000), (COMMON_SEEDS, 50_000), (SMALL_SEEDS, 4_000)],
        }
    raise ValueError(f"unknown index profile {profile!r} (use tiny, standard or deep)")


def cache_dir() -> Path:
    return Path(os.environ.get("PAPERSCAN_CACHE", Path.home() / ".cache" / "paperscan"))


def index_dir(profile: str, root: Path | None = None) -> Path:
    return (root or cache_dir()) / "prng" / f"{profile}-v{INDEX_VERSION}"


# ---------------------------------------------------------------- fingerprints


def window_features(x: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantised unit vector (int64, shape (m, 5), values 0..4095) and its pre-scaling length."""
    d = x[starts[:, None] + np.arange(1, W)] - x[starts][:, None]
    norm = np.sqrt((d * d).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        u = d / norm[:, None]
    q = np.clip(np.floor((np.nan_to_num(u) + 1.0) * 2048.0), 0, 4095).astype(np.int64)
    return q, norm


def pack_features(q: np.ndarray) -> np.ndarray:
    """uint64: the coarse parts of the coordinates (the cell key) followed by their fine parts."""
    qu = q.astype(np.uint64)
    coarse = np.zeros(q.shape[0], dtype=np.uint64)
    fine = np.zeros(q.shape[0], dtype=np.uint64)
    for k in range(NDIM):
        coarse = (coarse << _C) | (qu[:, k] >> _F)
        fine = (fine << _F) | (qu[:, k] & _FINE_MASK)
    return (coarse << KEY_SHIFT) | fine


def unpack_features(feat: np.ndarray) -> np.ndarray:
    """Inverse of pack_features: int64 array (m, NDIM) of 12-bit coordinates."""
    out = np.empty((feat.size, NDIM), dtype=np.int64)
    for k in range(NDIM):
        rank = np.uint64(NDIM - 1 - k)
        coarse = (feat >> (KEY_SHIFT + rank * _C)) & _COARSE_MASK
        fine = (feat >> (rank * _F)) & _FINE_MASK
        out[:, k] = ((coarse << _F) | fine).astype(np.int64)
    return out


# ---------------------------------------------------------------- build


def _resolve(tiers: list[tuple[list[int], int]]) -> list[tuple[int, int]]:
    """(seed, depth) pairs; a seed listed in several tiers keeps its deepest one."""
    depth_of: dict[int, int] = {}
    for seeds, depth in tiers:
        for s in seeds:
            depth_of[s] = max(depth, depth_of.get(s, 0))
    return sorted(depth_of.items(), key=lambda kv: (-kv[1], kv[0]))


def build_index(profile: str = "standard", root: Path | None = None, families: list[str] | None = None, log=print) -> Path:
    out = index_dir(profile, root)
    out.mkdir(parents=True, exist_ok=True)
    tiers = profile_tiers(profile)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"profile": profile, "version": INDEX_VERSION, "window": W, "stride": STRIDE, "numpy": np.__version__})
    meta.setdefault("families", {})
    for name in families or list(tiers):
        fam, t0 = FAMILIES[name], time.time()
        feats, poss, segs, streams, base = [], [], [], [], 0
        for seed, depth in _resolve(tiers[name]):
            z = fam.gen(seed, depth)
            streams.append(z.astype(np.float32))
            starts = np.arange(0, depth - W + 1, STRIDE)
            q, norm = window_features(z, starts)
            good = norm > 0
            feats.append(pack_features(q[good]))
            poss.append((starts[good] + base).astype(np.uint32))
            segs.append((seed, base, depth))
            base += depth
        feat, pos = np.concatenate(feats), np.concatenate(poss)
        order = np.argsort(feat, kind="stable")
        np.save(out / f"{name}.feat.npy", feat[order])
        np.save(out / f"{name}.pos.npy", pos[order])
        np.save(out / f"{name}.segs.npy", np.array(segs, dtype=np.int64))
        np.save(out / f"{name}.z32.npy", np.concatenate(streams))
        meta["families"][name] = {"entries": int(feat.size), "positions": int(base), "seeds": len(segs)}
        log(f"  {name:<36} {len(segs):>5} seeds  {base:>11,} draws  {feat.size:>10,} entries  {time.time() - t0:5.1f}s")
        meta_path.write_text(json.dumps(meta, indent=1))
    return out


# ---------------------------------------------------------------- load / query


class StreamIndex:
    """Read access to a built index, plus a cache of regenerated streams for verification."""

    def __init__(self, profile: str = "standard", root: Path | None = None, cache_bytes: int = 400_000_000):
        self.dir = index_dir(profile, root)
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"stream index {self.dir} is not built; run: paperscan index build --profile {profile}")
        self.meta = json.loads(meta_path.read_text())
        self.profile = profile
        self.families = [n for n in self.meta["families"] if (self.dir / f"{n}.feat.npy").exists()]
        self._arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._streams: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._cache_bytes = cache_bytes
        self._cached = 0

    @property
    def total_positions(self) -> int:
        return sum(self.meta["families"][n]["positions"] for n in self.families)

    @property
    def total_streams(self) -> int:
        return sum(self.meta["families"][n]["seeds"] for n in self.families)

    def arrays(self, family: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sorted fingerprints, their stream positions, the (seed, start, depth) table and the streams (float32)."""
        if family not in self._arrays:
            self._arrays[family] = (
                np.load(self.dir / f"{family}.feat.npy", mmap_mode="r"),
                np.load(self.dir / f"{family}.pos.npy", mmap_mode="r"),
                np.load(self.dir / f"{family}.segs.npy"),
                np.load(self.dir / f"{family}.z32.npy", mmap_mode="r"),
            )
        return self._arrays[family]

    def locate(self, family: str, pos: int) -> tuple[int, int, int]:
        """(seed, offset within that seed's stream, indexed depth) for a global position."""
        segs = self.arrays(family)[2]
        i = int(np.searchsorted(segs[:, 1], pos, side="right")) - 1
        return int(segs[i, 0]), int(pos - segs[i, 1]), int(segs[i, 2])

    def stream(self, family: str, seed: int, n: int) -> np.ndarray:
        """At least the first n draws of a stream (regenerated on demand and cached)."""
        key = (family, seed)
        z = self._streams.get(key)
        if z is None or z.size < n:
            old = z.nbytes if z is not None else 0
            z = FAMILIES[family].gen(seed, max(n, 2 * z.size if z is not None else n))
            self._streams[key] = z
            self._cached += z.nbytes - old
        self._streams.move_to_end(key)
        while len(self._streams) > 1 and self._cached > self._cache_bytes:
            self._cached -= self._streams.popitem(last=False)[1].nbytes
        return z
