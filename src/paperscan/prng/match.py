"""Find runs of reported numbers that equal a + b * (consecutive draws of a seeded generator).

Steps for every run of numbers (a column, a row, or a block read row by row):
1. fingerprint each window of five consecutive values and look it up in the stream index;
2. for every hit, fit a and b on the five values and check that they reproduce them;
3. extend the run in both directions for as long as the stream keeps reproducing the values
   (a few replaced values in between are tolerated);
4. keep the run if such agreement is next to impossible by chance.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..intake.tables import Series
from .generators import FAMILIES
from .index import COARSE_BITS, FINE_BITS, KEY_SHIFT, NDIM, StreamIndex, W, unpack_features, window_features

TAU_MAX = 0.01  # largest fingerprint noise the lookup tolerates
MAX_GAP = 2  # consecutive non-matching values allowed inside a run
LOG10_P_REPORT = -9.0  # report runs less likely than 1 in 10^9 to arise by chance
LOG10_P_WEAK = -4.0  # runs this unlikely on one given stream are kept as candidates for joint evidence
_CHUNK = 100_000
_ORIENT_RANK = {"column": 0, "row": 1, "block": 2}


@dataclass
class Match:
    series: Series
    transform: str  # "identity" or "log"
    family: str
    seed: int
    start: int  # first and last element of the run within the series (inclusive)
    end: int
    offset: int  # index (from 0) of the stream draw aligned with element `start`
    a: float
    b: float
    n_match: int
    n_exact: int
    misses: list[int]  # element indices inside the run that the stream does not reproduce
    log10_p: float
    nice: tuple[float, float] | None  # round parameters that reproduce every matched value exactly
    decimals: int  # decimals most of the matched values carry
    residual_units: float  # largest deviation of a matched value, in units of its rounding step
    rows: list[dict] = field(default_factory=list)  # one per reproduced value: k, cell, stored, generated, draw, exact
    drift: tuple[float, float] | None = None  # range of `a` when a run was reproduced piece by piece
    log10_local: float = 0.0  # chance of the run on its own stream only
    joint: bool = False  # accepted because several runs follow the same stream, not on its own
    hidden_step: float = 0.0  # > 0 when the values are whole multiples of this step despite many stored decimals
    sig_figs: int = 0  # > 0 when the values are rounded to this many significant figures rather than to fixed decimals

    @property
    def n_span(self) -> int:
        return self.end - self.start + 1

    @property
    def draws(self) -> tuple[int, int]:
        return self.offset, self.offset + self.n_span - 1

    @property
    def spread_fraction(self) -> float | None:
        """c when the values are a (1 + c z) with a round c: a spread set as a percentage of the centre."""
        if not self.nice or self.transform != "identity" or self.nice[0] == 0:
            return None
        c = self.nice[1] / self.nice[0]
        digits = lambda v: len(f"{abs(v):.12g}".replace(".", "").strip("0"))  # noqa: E731
        # only when the fraction is the simpler number: 11.48 = 0.4 x 28.7, but not 2 = 0.04 x 50
        simpler = digits(self.nice[1]) > digits(round(c, 2))
        return round(c, 2) if simpler and abs(c - round(c, 2)) <= 1e-4 and 0.01 <= abs(round(c, 2)) <= 2 else None

    @property
    def cell_range(self) -> str:
        return self.series.ref(self.start, self.end)

    @property
    def generator(self) -> str:
        return FAMILIES[self.family].describe(self.seed)

    def formula(self) -> str:
        sym = FAMILIES[self.family].symbol
        a, b = self.nice if self.nice else (self.a, self.b)
        fmt = (lambda v: f"{v:.12g}") if self.nice else (lambda v: f"{v:.8g}")
        core = f"{fmt(a)} {'-' if b < 0 else '+'} {fmt(abs(b))} {sym}"
        if self.transform == "log":
            core = f"exp({core})"
        if self.spread_fraction is not None:
            c = self.spread_fraction
            core = f"{fmt(a)} (1 {'-' if c < 0 else '+'} {abs(c):g} {sym})"
        if self.hidden_step and not self.drift:
            return f"value ≈ {core}, rounded to multiples of {self.hidden_step:.6g} (values were rounded before a later conversion)"
        if self.drift:
            return f"value ≈ {core}, with the constant drifting from {self.drift[0]:.8g} to {self.drift[1]:.8g} along the run"
        if self.nice and self.sig_figs:
            return f"value = {core}, rounded to {self.sig_figs} significant figures"
        if self.nice and self.decimals < 12:
            return f"value = round({core}, {self.decimals})"
        return f"value {'=' if self.nice else '≈'} {core}"

    def code(self) -> str:
        """Lines a reader can paste into the named software to regenerate the values."""
        off, n = self.offset, self.n_span
        a, b = self.nice if self.nice else (self.a, self.b)
        expr = f"{a:.12g} + {b:.12g} * {{z}}"
        if self.transform == "log":
            expr = f"exp({expr})"
        dec = self.decimals if self.decimals < 12 else None
        fam, s = self.family, self.seed

        def rounded(body: str, lang: str) -> str:
            if self.sig_figs:
                n_sig = self.sig_figs
                return {"matlab": f"round({body}, {n_sig}, 'significant')", "r": f"signif({body}, {n_sig})",
                        "python": f"float(format({body}, '.{n_sig}g'))",
                        "numpy": f"np.array([float(format(v, '.{n_sig}g')) for v in {body}])"}[lang]
            if dec is None:
                return body
            return f"{'np.round' if lang == 'numpy' else 'round'}({body}, {dec})"

        if fam in ("matlab_randn", "mt_uniform") and (fam == "matlab_randn" or s == 5489):
            fn = "randn" if fam == "matlab_randn" else "rand"
            seed_line = "rng default" if s in (0, 5489) else f"rng({s})"
            body = expr.format(z=f"{fn}({n}, 1)")
            skip = f"{fn}({off}, 1);   % {off} earlier draws\n" if off else ""
            return f"{seed_line}\n{skip}x = {rounded(body, 'matlab')};"
        if fam.startswith("r_"):
            fn = "rnorm" if fam == "r_rnorm" else "runif"
            body = expr.format(z=f"z[{off + 1}:{off + n}]")
            return f"set.seed({s})\nz <- {fn}({off + n})\nx <- {rounded(body, 'r')}"
        if fam.startswith("python_"):
            fn = "random.gauss(0, 1)" if fam == "python_gauss" else "random.random()"
            body = expr.format(z="v")
            return (f"import random, math\nrandom.seed({s})\nz = [{fn} for _ in range({off + n})]\n"
                    f"x = [{rounded(body, 'python')} for v in z[{off}:]]").replace("exp(", "math.exp(")
        call = {
            "numpy_legacy_normal": f"np.random.seed({s}); z = np.random.randn({off + n})",
            "numpy_legacy_normal_after_uniform": f"np.random.seed({s}); np.random.rand(); z = np.random.randn({off + n})",
            "mt_uniform": f"np.random.seed({s}); z = np.random.rand({off + n})",
            "numpy_pcg64_normal": f"z = np.random.default_rng({s}).standard_normal({off + n})",
            "numpy_pcg64_uniform": f"z = np.random.default_rng({s}).random({off + n})",
        }[fam]
        body = expr.format(z=f"z[{off}:]").replace("exp(", "np.exp(")
        return f"import numpy as np\n{call}\nx = {rounded(body, 'numpy')}"


# ---------------------------------------------------------------- lookup


def _cells(q: np.ndarray, tolbins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index cells to probe for each window: (cell keys, window number of each key).

    A stream fingerprint within the tolerance can sit in a neighbouring cell only when ours is
    close to that cell border, so most windows need a single probe.
    """
    top, last = (1 << COARSE_BITS) - 1, (1 << FINE_BITS) - 1
    coarse, fine = q >> FINE_BITS, q & last
    tol = tolbins[:, None]
    below = (fine < tol) & (coarse > 0)
    above = (last - fine < tol) & (coarse < top)
    pattern = ((below + 2 * above) << (2 * np.arange(NDIM))).sum(axis=1)
    key_parts, win_parts = [], []
    for pat in np.unique(pattern).tolist():
        rows = np.flatnonzero(pattern == pat)
        choices = [[0] + ([-1] if pat >> (2 * d) & 1 else []) + ([1] if pat >> (2 * d) & 2 else []) for d in range(NDIM)]
        for steps in itertools.product(*choices):
            k = np.zeros(rows.size, dtype=np.uint64)
            for dim in range(NDIM):
                k = (k << np.uint64(COARSE_BITS)) | (coarse[rows, dim] + steps[dim]).astype(np.uint64)
            key_parts.append(k)
            win_parts.append(rows)
    return np.concatenate(key_parts), np.concatenate(win_parts)


def _probe(index: StreamIndex, family: str, keys: np.ndarray, key_win: np.ndarray, q: np.ndarray, tolbins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Window numbers and stream positions whose fingerprints agree within the tolerance."""
    feat, pos = index.arrays(family)[:2]
    lo = np.searchsorted(feat, keys << KEY_SHIFT, side="left")
    hi = np.searchsorted(feat, (keys + np.uint64(1)) << KEY_SHIFT, side="left")
    cnt = hi - lo
    nz = np.flatnonzero(cnt)
    if nz.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    cnts = cnt[nz]
    total = int(cnts.sum())
    win = np.repeat(key_win[nz], cnts)
    entry = np.repeat(lo[nz], cnts) + (np.arange(total) - np.repeat(np.cumsum(cnts) - cnts, cnts))
    close = (np.abs(unpack_features(np.asarray(feat[entry])) - q[win]) <= tolbins[win][:, None]).all(axis=1)
    win, entry = win[close], entry[close]
    if win.size == 0:
        return win, entry
    both = np.unique(win.astype(np.int64) << np.int64(32) | entry.astype(np.int64))
    win, entry = both >> np.int64(32), both & np.int64(0xFFFFFFFF)
    return win, np.asarray(pos[entry]).astype(np.int64)


def _smooth_residual(x: np.ndarray) -> np.ndarray:
    """Largest deviation of each window from the parabola fitted through it."""
    k = np.arange(W, dtype=np.float64)
    design = np.stack([np.ones(W), k, k * k], axis=1)
    off = np.eye(W) - design @ np.linalg.solve(design.T @ design, design.T)
    return np.abs(sliding_window_view(x, W) @ off).max(axis=1)


def _fit(x: np.ndarray, z: np.ndarray) -> tuple[float, float] | None:
    zc = z - z.mean()
    denom = float((zc * zc).sum())
    if denom <= 0.0:
        return None
    b = float((zc * (x - x.mean())).sum() / denom)
    return float(x.mean() - b * z.mean()), b


def _grow(ok: np.ndarray, s: int, e: int) -> tuple[int, int]:
    n = ok.size
    k, gap = e + 1, 0
    while k < n and gap <= MAX_GAP:
        if ok[k]:
            e, gap = k, 0
        else:
            gap += 1
        k += 1
    k, gap = s - 1, 0
    while k >= 0 and gap <= MAX_GAP:
        if ok[k]:
            s, gap = k, 0
        else:
            gap += 1
        k -= 1
    return s, e


def _round_sig(v: float, sig: int) -> float:
    if v == 0.0 or not math.isfinite(v):
        return 0.0
    return round(v, sig - 1 - int(math.floor(math.log10(abs(v)))))


def _nice_parameters(x: np.ndarray, z: np.ndarray, rho: np.ndarray, b: float, slack: float) -> tuple[float, float] | None:
    """Short decimal a and b such that a + b*z rounds to every x; None if there are none."""
    for sig in range(1, 9):
        bc = _round_sig(b, sig)
        if bc == 0.0:
            continue
        rest = x - bc * z
        centre = float(np.median(rest))
        for dec in range(0, 10):
            ac = round(centre, dec)
            if np.all(np.abs(rest - ac) <= rho * (1.0 + 1e-9) + slack):
                return ac, bc
    return None


# ---------------------------------------------------------------- verification


def _verify(x, rho, i, offset, family, seed, index, slack, local_trials, dens, snap=True):
    """Grow and score the run around window i aligned with stream draw `offset`.

    `local_trials` (log10) counts the alignments tried on this one stream. `snap` looks for short
    decimal a and b that reproduce every value (pointless when the rounding step is a hidden one).
    """
    n = x.size
    delta = offset - i
    first = max(0, -delta)  # earliest element that still has a stream draw
    half = 64
    while True:
        lo, hi = max(first, i - half), min(n, i + W + half)
        xx, rr, zz = x[lo:hi], rho[lo:hi], index.stream(family, seed, delta + hi)[lo + delta : hi + delta]
        j = i - lo
        fit = _fit(xx[j : j + W], zz[j : j + W])
        if fit is None:
            return None
        a, b = fit
        s = e = j
        ok = np.zeros(xx.size, dtype=bool)
        for factor in (2.5, 1.6, 1.6):
            if b == 0.0:
                return None
            ok = np.abs(xx - (a + b * zz)) <= factor * rr + slack
            if int(ok[j : j + W].sum()) < W - 1:
                return None
            s, e = _grow(ok, j, j + W - 1)
            sel = np.flatnonzero(ok[s : e + 1]) + s
            fit = _fit(xx[sel], zz[sel])
            if fit is None:
                return None
            a, b = fit
        reaches_edge = (s <= MAX_GAP and lo > first) or (e >= xx.size - 1 - MAX_GAP and hi < n)
        if not reaches_edge:
            break
        half *= 4
    sel = np.flatnonzero(ok[s : e + 1]) + s
    if sel.size < W or b == 0.0:
        return None
    s, e = int(sel[0]), int(sel[-1])
    tol = rr[sel]
    curve = np.polynomial.polynomial.polyfit(sel - sel.mean(), xx[sel], 2)
    if np.max(np.abs(xx[sel] - np.polynomial.polynomial.polyval(sel - sel.mean(), curve))) <= 3.0 * float(tol.max()) + slack:
        return None
    resid = np.abs(xx[sel] - (a + b * zz[sel]))
    p = np.sort(np.minimum(1.0, 2.0 * (1.6 * tol + slack) / abs(b) * dens))[: sel.size - 2]  # two points fix a and b
    n_span, n_miss = e - s + 1, e - s + 1 - sel.size
    raw = float(np.log10(p).sum()) + math.log10(math.comb(n_span, n_miss))
    if raw + local_trials > LOG10_P_WEAK:
        return None
    nice = _nice_parameters(xx[sel], zz[sel], rr[sel], b, slack) if snap else None
    exact = np.ones(sel.size, dtype=bool) if nice else resid <= tol * (1.0 + 1e-9) + slack
    return dict(
        start=lo + s, end=lo + e, offset=lo + s + delta, a=a, b=b, n_match=int(sel.size), n_exact=int(exact.sum()),
        misses=[int(lo + k) for k in range(s, e + 1) if not ok[k]], log10_raw=raw, log10_local=raw + local_trials, nice=nice,
        residual_units=float(np.max(resid / (tol + slack))), sel=sel + lo, exact=exact,
        pred=(nice[0] + nice[1] * zz[sel]) if nice else (a + b * zz[sel]),
    )


def _merge_pieces(pieces: list[Match]) -> Match:
    """Join overlapping runs of one alignment (same stream position for every element) into one run."""
    if len(pieces) == 1:
        return pieces[0]
    main = max(pieces, key=lambda m: m.n_match)
    rows: dict[int, dict] = {}
    for m in sorted(pieces, key=lambda m: m.n_match):
        for r in m.rows:
            if r["k"] not in rows or r["exact"] or not rows[r["k"]]["exact"]:
                rows[r["k"]] = r
    start, end = min(m.start for m in pieces), max(m.end for m in pieces)
    same = len({m.nice for m in pieces}) == 1 and main.nice is not None
    a_values = [m.a for m in pieces]
    return Match(
        series=main.series, transform=main.transform, family=main.family, seed=main.seed, start=start, end=end,
        offset=main.offset - (main.start - start), a=main.a, b=main.b, n_match=len(rows),
        n_exact=sum(1 for r in rows.values() if r["exact"]), misses=[k for k in range(start, end + 1) if k not in rows],
        log10_p=min(m.log10_p for m in pieces), nice=main.nice if same else None, decimals=main.decimals,
        residual_units=max(m.residual_units for m in pieces), rows=[rows[k] for k in sorted(rows)],
        drift=None if same else (min(a_values), max(a_values)),
        log10_local=min(m.log10_local for m in pieces), hidden_step=main.hidden_step, sig_figs=main.sig_figs if same else 0,
    )


def hidden_step(values: np.ndarray, decimals: np.ndarray) -> float:
    """Step q such that every value is a whole multiple of q although far more decimals are stored.

    Values rounded before a later conversion (seconds to minutes, counts divided by a baseline) look
    like full-precision numbers but only carry the precision of the hidden step. Returns 0 if none.
    """
    u = np.unique(values)
    if u.size < 8:
        return 0.0
    gap, span = float(np.diff(u).min()), float(u[-1] - u[0])
    stored = 10.0 ** (-float(decimals.max()))
    for k in range(1, 13):
        q = gap / k
        if q < 1e3 * stored or span / q > 1e6:
            break
        r = (u - u[0]) / q
        if np.all(np.abs(r - np.round(r)) <= 1e-5 + 1e-9 * np.abs(r)):
            return q
    return 0.0


class _Job:
    """One series under one transform, with its usable windows."""

    def __init__(self, series: Series, transform: str, x: np.ndarray, rho: np.ndarray, step: float = 0.0):
        self.series, self.transform, self.x, self.rho, self.step = series, transform, x, rho, step
        self.slack = 1e-11 * float(np.max(np.abs(x)))
        m = x.size - W + 1
        q, norm = window_features(x, np.arange(m))
        self.rho_w = sliding_window_view(rho, W).max(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            tau = 2.5 * self.rho_w / norm + 1e-9
        # A window that a smooth curve explains to within rounding carries no random signature.
        usable = np.isfinite(norm) & (norm > 0) & (tau <= TAU_MAX) & (_smooth_residual(x) > 3.0 * self.rho_w + self.slack)
        self.n_windows = int(m)
        self.win = np.flatnonzero(usable)
        self.q = q[self.win]
        self.tolbins = np.ceil(tau[self.win] * 2048.0).astype(np.int64) + 1
        self.explained: dict[tuple[str, int, int], list[tuple[int, int]]] = {}
        self.found: list[Match] = []

    def record(self, family: str, seed: int, r: dict, log10_trials: float) -> None:
        sel, pred, exact = r.pop("sel"), r.pop("pred"), r.pop("exact")
        r["log10_p"] = r.pop("log10_raw") + log10_trials
        if self.transform == "log":
            pred = np.exp(pred)
        series = self.series
        match = Match(series=series, transform=self.transform, family=family, seed=seed, hidden_step=self.step,
                      decimals=int(np.bincount(series.decimals[sel]).argmax()), **r)
        match.rows = [
            {"k": int(k), "cell": series.ref(int(k), int(k)).split(" ")[0], "stored": float(series.values[k]),
             "generated": float(pv), "draw": int(match.offset + (k - match.start)), "exact": bool(ex),
             "decimals": int(series.decimals[k])}
            for k, pv, ex in zip(sel.tolist(), pred.tolist(), exact.tolist(), strict=True)
        ]
        stored = series.values[sel]
        d_max = int(series.decimals[sel].max())
        pairs = list(zip(pred.tolist(), stored.tolist(), strict=True))
        if match.nice and np.ptp(series.decimals[sel]) > 0 and not all(round(pv, d_max) == xv for pv, xv in pairs):
            # not fixed decimals (which would only drop trailing zeros): a fixed number of significant figures?
            for n_sig in range(2, 9):
                if all(float(f"{pv:.{n_sig}g}") == xv for pv, xv in pairs):
                    match.sig_figs = n_sig
                    break
        self.found.append(match)

    def merged(self) -> list[Match]:
        """Runs of this job, with pieces that continue each other on one alignment joined."""
        groups: dict[tuple[str, int, int], list[Match]] = {}
        for m in self.found:
            groups.setdefault((m.family, m.seed, m.offset - m.start), []).append(m)
        out = []
        for pieces in groups.values():
            pieces.sort(key=lambda m: m.start)
            chain = [pieces[0]]
            for m in pieces[1:]:
                if m.start <= max(c.end for c in chain) + MAX_GAP + 1:
                    chain.append(m)
                else:
                    out.append(_merge_pieces(chain))
                    chain = [m]
            out.append(_merge_pieces(chain))
        return out


def find_matches(series_list: list[Series], index: StreamIndex, families: list[str] | None = None) -> tuple[list[Match], dict]:
    """All generator-reproduced runs in the given series, best explanation per group of cells."""
    families = families or index.families
    stats = {"series": 0, "windows": 0, "windows_tested": 0, "candidates": 0, "verified": 0}
    jobs: list[_Job] = []
    for s in series_list:
        if len(s) < W:
            continue
        stats["series"] += 1
        rho = 0.5 * 10.0 ** (-s.decimals.astype(np.float64))
        step = hidden_step(s.values, s.decimals)
        jobs.append(_Job(s, "identity", s.values, np.maximum(rho, 0.5 * step), step))
        if np.all(s.values > 0) and not np.all(s.decimals == 0):
            jobs.append(_Job(s, "log", np.log(s.values), rho / s.values))
    stats["windows"] = sum(j.n_windows for j in jobs)
    stats["windows_tested"] = sum(j.win.size for j in jobs)
    if stats["windows_tested"] == 0:
        return [], stats
    log10_trials = math.log10(2 * stats["windows"] * max(1, index.total_positions))

    # all usable windows of all jobs side by side, so that each stream family is probed in one go
    q_all = np.concatenate([j.q for j in jobs])
    tol_all = np.concatenate([j.tolbins for j in jobs])
    job_of = np.concatenate([np.full(j.win.size, i) for i, j in enumerate(jobs)])
    win_of = np.concatenate([j.win for j in jobs])
    x_base = np.concatenate([[0], np.cumsum([j.x.size for j in jobs])])[:-1]
    x_cat = np.concatenate([j.x for j in jobs])
    rho_w_all = np.concatenate([j.rho_w[j.win] for j in jobs])
    slack_all = np.concatenate([np.full(j.win.size, j.slack) for j in jobs])
    n_job = np.array([j.x.size for j in jobs])
    steps = np.arange(W)

    for sign in (1, -1):
        for c0 in range(0, q_all.shape[0], _CHUNK):
            sl = slice(c0, c0 + _CHUNK)
            q = q_all[sl] if sign == 1 else 4095 - q_all[sl]
            keys, key_win = _cells(q, tol_all[sl])
            for family in families:
                win, pos = _probe(index, family, keys, key_win, q, tol_all[sl])
                stats["candidates"] += int(win.size)
                if win.size == 0:
                    continue
                dens = 0.3989422804 if FAMILIES[family].kind == "normal" else 1.0
                segs, z32 = index.arrays(family)[2:]
                gi = win + c0
                jb, wi = job_of[gi], win_of[gi]
                start = x_base[jb] + wi
                seg = np.searchsorted(segs[:, 1], pos, side="right") - 1
                offs, depth = pos - segs[seg, 1], segs[seg, 2]
                # screen on the stored single-precision streams: fit a and b on the window ...
                zz = z32[pos[:, None] + steps].astype(np.float64)
                xw = x_cat[start[:, None] + steps]
                zc = zz - zz.mean(axis=1, keepdims=True)
                with np.errstate(divide="ignore", invalid="ignore"):
                    b = (zc * (xw - xw.mean(axis=1, keepdims=True))).sum(axis=1) / (zc * zc).sum(axis=1)
                    a = xw.mean(axis=1) - b * zz.mean(axis=1)
                    res = np.abs(xw - (a[:, None] + b[:, None] * zz)).max(axis=1)
                ab = np.abs(np.nan_to_num(b))
                single = 1e-6 * ab * (1.0 + np.abs(zz).max(axis=1))  # what single precision can hide
                tol = rho_w_all[gi] + slack_all[gi] + single
                fits = np.isfinite(res) & (res <= 2.5 * tol)
                # ... then ask that the value before or after the window follows the stream too. A window
                # may stand alone only when its own agreement is already beyond chance (many decimals).
                has_next = (wi + W < n_job[jb]) & (offs + W < depth)
                has_prev = (wi > 0) & (offs > 0)
                nxt = np.abs(x_cat[np.where(has_next, start + W, start)] - (a + b * z32[np.where(has_next, pos + W, pos)])) <= 1.6 * tol
                prv = np.abs(x_cat[np.where(has_prev, start - 1, start)] - (a + b * z32[np.where(has_prev, pos - 1, pos)])) <= 1.6 * tol
                with np.errstate(divide="ignore", invalid="ignore"):
                    alone = (2.0 * 2.5 * tol / ab * dens) ** (W - 2) <= 1e-12
                keep = fits & ((has_next & nxt) | (has_prev & prv) | alone | ~(has_next | has_prev))
                for t in np.flatnonzero(keep).tolist():
                    job, i, off = jobs[int(jb[t])], int(wi[t]), int(offs[t])
                    seed = int(segs[seg[t], 0])
                    key = (family, seed, off - i)
                    if any(lo <= i and i + W - 1 <= hi for lo, hi in job.explained.get(key, [])):
                        continue
                    stats["verified"] += 1
                    local = math.log10(2 * job.n_windows * int(depth[t]))
                    r = _verify(job.x, job.rho, i, off, family, seed, index, job.slack, local, dens, snap=not job.step)
                    if r is not None:
                        job.explained.setdefault(key, []).append((r["start"], r["end"]))
                        job.record(family, seed, r, log10_trials)

    matches = [m for j in jobs for m in j.merged()]
    # A run is reported when it is convincing alone, or when it sits on a stream that is already
    # established, or when several runs on one stream are convincing together.
    by_stream: dict[tuple[str, int], list[Match]] = {}
    for m in matches:
        by_stream.setdefault((m.family, m.seed), []).append(m)
    accepted: list[Match] = []
    for group in by_stream.values():
        group = _best_per_cells(group)
        strong = [m for m in group if m.log10_p <= LOG10_P_REPORT]
        weak = [m for m in group if m.log10_p > LOG10_P_REPORT]
        if not strong:
            # Similar-looking rows can all match one stretch of a stream; that is one piece of evidence, not many.
            distinct: list[Match] = []
            for m in sorted(weak, key=lambda m: m.log10_local):
                if all(m.draws[1] < d.draws[0] or m.draws[0] > d.draws[1] for d in distinct):
                    distinct.append(m)
            weak = distinct
        if not strong and len(weak) >= 2:
            joint = sum(m.log10_local for m in weak) + math.log10(math.comb(max(stats["series"], len(weak)), len(weak))) + math.log10(index.total_streams)
            if joint > LOG10_P_REPORT:
                continue
            for m in weak:
                m.log10_p = joint
        elif not strong:
            continue
        for m in weak:
            m.joint = True
        accepted += strong + weak
    kept = _best_per_cells(accepted)
    kept.sort(key=lambda mt: (mt.series.file, mt.series.sheet, int(mt.series.cols[mt.start]), int(mt.series.rows[mt.start])))
    return kept, stats


def _best_per_cells(matches: list[Match]) -> list[Match]:
    """Several series can cover the same cells (a column and the block it belongs to): keep the best."""
    ranked = sorted(matches, key=lambda mt: (_ORIENT_RANK[mt.series.orient], mt.transform != "identity", -mt.n_match, mt.log10_p))
    kept: list[Match] = []
    covered: set[tuple[str, str, int, int]] = set()
    for mt in ranked:
        cells = {(mt.series.file, mt.series.sheet, int(mt.series.rows[r["k"]]), int(mt.series.cols[r["k"]])) for r in mt.rows}
        if len(cells & covered) * 2 > len(cells):
            continue
        covered |= cells
        kept.append(mt)
    return kept
