"""Deterministic random-number streams of common scientific software.

Every function returns the first ``n`` draws that the named software produces after seeding,
as float64. The streams are used to test whether numbers reported as measurements are in
fact generator output (the same seed always gives the same stream).

Sources of the algorithms:
- Mersenne Twister MT19937 (Matsumoto & Nishimura 1998), via NumPy's implementation.
- MATLAB ``randn``: ziggurat method (Marsaglia & Tsang 2000) with 256 strips on top of MT19937,
  as described by Moler ("The Ziggurat Random Normal Generator", 2015). Checked against
  MATLAB's documented output (``rng default; randn`` = 0.5377, 1.8339, -2.2588, ...).
- R: ``set.seed`` scrambling, ``runif`` and inversion ``rnorm`` as documented in ``?Random``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

MATLAB_DEFAULT_SEED = 5489  # ``rng default`` and ``rng(0)`` seed the twister with 5489


def mt_raw_from_key(key: np.ndarray, n: int) -> np.ndarray:
    """First ``n`` raw 32-bit outputs of MT19937 started from the 624-word state ``key``."""
    bg = np.random.MT19937()
    bg.state = {"bit_generator": "MT19937", "state": {"key": np.asarray(key, dtype=np.uint32), "pos": 624}}
    return bg.random_raw(n)


def mt_raw(seed: int, n: int) -> np.ndarray:
    """Raw MT19937 outputs after the reference ``init_genrand(seed)`` seeding."""
    return mt_raw_from_key(np.random.RandomState(seed).get_state()[1], n)


# ---------------------------------------------------------------- NumPy


def numpy_legacy_normal(seed: int, n: int) -> np.ndarray:
    return np.random.RandomState(seed).standard_normal(n)


def numpy_legacy_normal_after_uniform(seed: int, n: int) -> np.ndarray:
    """Normal draws after one uniform draw, which shifts the pairing of the underlying words."""
    rs = np.random.RandomState(seed)
    rs.random_sample()
    return rs.standard_normal(n)


def mt_uniform(seed: int, n: int) -> np.ndarray:
    """53-bit uniform doubles: NumPy ``np.random.seed(s); rand()`` and MATLAB ``rng(s); rand``."""
    return np.random.RandomState(seed).random_sample(n)


def numpy_pcg64_normal(seed: int, n: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n)


def numpy_pcg64_uniform(seed: int, n: int) -> np.ndarray:
    return np.random.default_rng(seed).random(n)


# ---------------------------------------------------------------- MATLAB randn

_ZIG_R = 3.6541528853610088


def _zig_tables() -> tuple[np.ndarray, np.ndarray]:
    r = _ZIG_R
    f_r = math.exp(-0.5 * r * r)
    v = r * f_r + math.sqrt(math.pi / 2.0) * math.erfc(r / math.sqrt(2.0))  # area of every strip
    x = np.zeros(257)
    x[256] = v / f_r
    x[255] = r
    for i in range(255, 1, -1):
        x[i - 1] = math.sqrt(-2.0 * math.log(v / x[i] + math.exp(-0.5 * x[i] * x[i])))
    fx = np.exp(-0.5 * x * x)
    fx[0] = 1.0
    return x, fx


_ZIG_X, _ZIG_F = _zig_tables()


def _matlab_ziggurat(w0: np.ndarray, w1: np.ndarray) -> np.ndarray:
    """Turn consecutive word pairs (w0, w1) into normal draws.

    Each proposal uses one pair: 8 bits pick the strip, 53 bits give a point in [-1, 1) times the
    strip width. About 1% of proposals need extra uniform draws; those consume further pairs.
    """
    x_tab, f_tab = _ZIG_X, _ZIG_F
    strip = (w1 >> np.uint64(24)).astype(np.int64) + 1
    mant = (w0 >> np.uint64(3)) * np.uint64(16777216) + (w1 & np.uint64(16777215))
    r = (mant.astype(np.float64) * 2.220446049250313e-16 - 1.0) * x_tab[strip]
    fast = np.abs(r) <= x_tab[strip - 1]
    emit = np.ones(r.size, dtype=bool)
    slow = np.flatnonzero(~fast)
    if slow.size == 0:
        return r
    # the same pair read as a uniform double, for when it is consumed as an auxiliary draw
    u = ((w0 >> np.uint64(5)).astype(np.float64) * 67108864.0 + (w1 >> np.uint64(6)).astype(np.float64)) / 9007199254740992.0
    npairs = r.size
    nxt = 0
    for p in slow.tolist():
        if p < nxt:
            continue  # already consumed as an auxiliary draw
        ii = int(strip[p])
        if ii < 256:  # wedge between two strips: one extra uniform decides
            q = p + 1
            if q >= npairs:
                emit[p:] = False
                break
            emit[q] = False
            rp = float(r[p])
            if not (f_tab[ii] + u[q] * (f_tab[ii - 1] - f_tab[ii]) < math.exp(-0.5 * rp * rp)):
                emit[p] = False
            nxt = q + 1
        else:  # tail beyond the last strip
            q = p + 1
            x = 0.0
            done = False
            while q + 1 < npairs:
                x = math.log(u[q]) / _ZIG_R
                accept = -2.0 * math.log(u[q + 1]) > x * x
                emit[q] = emit[q + 1] = False
                q += 2
                if accept:
                    done = True
                    break
            if not done:
                emit[p:] = False
                break
            r[p] = x - _ZIG_R if r[p] < 0.0 else _ZIG_R - x
            nxt = q
    return r[emit]


def matlab_randn(seed: int, n: int) -> np.ndarray:
    """MATLAB ``rng(seed); randn(n, 1)``; seed 0 is the start-up default (``rng default``)."""
    s = MATLAB_DEFAULT_SEED if seed == 0 else seed
    pairs = int(n * 1.02) + 64
    while True:
        raw = mt_raw(s, 2 * pairs)
        out = _matlab_ziggurat(raw[0::2], raw[1::2])
        if out.size >= n:
            return out[:n]
        pairs = int(pairs * 1.05) + 256


# ---------------------------------------------------------------- R

_R_I2_32M1 = 2.328306437080797e-10


def _r_mt_key(seed: int) -> np.ndarray:
    s = int(seed) & 0xFFFFFFFF
    for _ in range(50):
        s = (69069 * s + 1) & 0xFFFFFFFF
    key = np.empty(625, dtype=np.uint32)
    for j in range(625):
        s = (69069 * s + 1) & 0xFFFFFFFF
        key[j] = s
    return key[1:]  # slot 0 is the position counter, which R resets


def r_runif(seed: int, n: int) -> np.ndarray:
    """R ``set.seed(seed); runif(n)`` with the default Mersenne-Twister generator."""
    u = mt_raw_from_key(_r_mt_key(seed), n).astype(np.float64) * 2.3283064365386963e-10
    u[u <= 0.0] = 0.5 * _R_I2_32M1
    u[(1.0 - u) <= 0.0] = 1.0 - 0.5 * _R_I2_32M1
    return u


def r_rnorm(seed: int, n: int) -> np.ndarray:
    """R ``set.seed(seed); rnorm(n)`` (default inversion method: two uniforms per draw)."""
    u = r_runif(seed, 2 * n)
    big = 134217728.0
    return ndtri((np.floor(big * u[0::2]) + u[1::2]) / big)


# ---------------------------------------------------------------- Python standard library


def python_random(seed: int, n: int) -> np.ndarray:
    f = random.Random(seed).random
    return np.fromiter((f() for _ in range(n)), dtype=np.float64, count=n)


def python_gauss(seed: int, n: int) -> np.ndarray:
    g = random.Random(seed).gauss
    return np.fromiter((g(0.0, 1.0) for _ in range(n)), dtype=np.float64, count=n)


# ---------------------------------------------------------------- registry


@dataclass(frozen=True)
class Family:
    name: str
    kind: str  # "normal" or "uniform"
    gen: Callable[[int, int], np.ndarray]
    describe: Callable[[int], str]
    symbol: str  # letter used for a draw in recipes: z (normal) or u (uniform)


def _d_mt_uniform(seed: int) -> str:
    if seed == MATLAB_DEFAULT_SEED:
        return "MATLAB default generator (rng default, Mersenne Twister), uniform draws rand(); NumPy np.random.seed(5489) gives the same stream"
    return f"NumPy legacy generator, np.random.seed({seed}), uniform draws (np.random.rand / uniform); MATLAB rng({seed}); rand() gives the same stream"


def _d_matlab_randn(seed: int) -> str:
    if seed == 0:
        return "MATLAB default generator (rng default, Mersenne Twister), standard normal draws randn()"
    return f"MATLAB rng({seed}) (Mersenne Twister), standard normal draws randn()"


FAMILIES: dict[str, Family] = {
    f.name: f
    for f in [
        Family("numpy_legacy_normal", "normal", numpy_legacy_normal,
               lambda s: f"NumPy legacy generator, np.random.seed({s}), standard normal draws (np.random.randn / np.random.normal)", "z"),
        Family("numpy_legacy_normal_after_uniform", "normal", numpy_legacy_normal_after_uniform,
               lambda s: f"NumPy legacy generator, np.random.seed({s}), standard normal draws taken after one uniform draw", "z"),
        Family("mt_uniform", "uniform", mt_uniform, _d_mt_uniform, "u"),
        Family("numpy_pcg64_normal", "normal", numpy_pcg64_normal,
               lambda s: f"NumPy np.random.default_rng({s}) (PCG64), standard normal draws", "z"),
        Family("numpy_pcg64_uniform", "uniform", numpy_pcg64_uniform,
               lambda s: f"NumPy np.random.default_rng({s}) (PCG64), uniform draws random()", "u"),
        Family("matlab_randn", "normal", matlab_randn, _d_matlab_randn, "z"),
        Family("r_rnorm", "normal", r_rnorm,
               lambda s: f"R default generator (Mersenne Twister), set.seed({s}), standard normal draws rnorm()", "z"),
        Family("r_runif", "uniform", r_runif,
               lambda s: f"R default generator (Mersenne Twister), set.seed({s}), uniform draws runif()", "u"),
        Family("python_random", "uniform", python_random,
               lambda s: f"Python random module, random.seed({s}), uniform draws random()", "u"),
        Family("python_gauss", "normal", python_gauss,
               lambda s: f"Python random module, random.seed({s}), normal draws random.gauss()", "z"),
    ]
}
