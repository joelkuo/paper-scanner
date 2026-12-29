"""Planted flaws and clean twins for the seed-matching check."""

import hashlib

import numpy as np
import pytest
from scipy.special import ndtri

from paperscan.intake.tables import Series
from paperscan.prng import generators as g
from paperscan.prng.match import find_matches, hidden_step


def series(values, decimals=None, orient="column", first_row=2, col=2) -> Series:
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    dec = np.full(n, 15) if decimals is None else np.broadcast_to(np.asarray(decimals), (n,)).copy()
    return Series(file="t.xlsx", sheet="S", orient=orient, rows=np.arange(first_row, first_row + n),
                  cols=np.full(n, col), values=values, decimals=dec)


def unrelated_normals(n: int, salt: str = "x") -> np.ndarray:
    """Normal-looking numbers that come from no indexed generator (SHA-256 of a counter)."""
    u = [(int.from_bytes(hashlib.sha256(f"{salt}{i}".encode()).digest()[:7], "big") + 0.5) / 2**56 for i in range(n)]
    return ndtri(np.array(u))


def test_numpy_seed_42_at_full_precision(tiny_index):
    # the example on Blacklight's page: VO2 = 3.58 + 0.25 * np.random.randn(15) with seed 42
    x = 3.58 + 0.25 * g.numpy_legacy_normal(42, 15)
    matches, stats = find_matches([series(x)], tiny_index)
    assert len(matches) == 1
    m = matches[0]
    assert (m.family, m.seed, m.offset, m.start, m.end) == ("numpy_legacy_normal", 42, 0, 0, 14)
    assert m.n_match == 15 and m.misses == [] and m.nice == (3.58, 0.25) and m.log10_p < -100
    assert m.spread_fraction is None and m.formula() == "value = 3.58 + 0.25 z"
    assert m.cell_range == "B2:B16" and "np.random.seed(42)" in m.code()
    assert stats["windows"] == 22 and stats["windows_tested"] == 22  # identity and log transform


def test_matlab_default_run_embedded_in_measured_data(tiny_index):
    # same shape as eLife 43920 Fig. 6A: 19 generated values (6 decimals) followed by 39 others (4 decimals)
    z = g.matlab_randn(0, 224)[205:224]
    x = np.concatenate([np.round(1.055 + 0.01 * z, 6), np.round(1.05 + 0.01 * unrelated_normals(39), 4)])
    dec = np.array([6] * 19 + [4] * 39)
    matches, _ = find_matches([series(x, dec, first_row=7, col=4)], tiny_index)
    assert len(matches) == 1
    m = matches[0]
    assert (m.family, m.seed, m.draws, m.cell_range) == ("matlab_randn", 0, (205, 223), "D7:D25")
    assert m.n_match == m.n_exact == 19 and m.nice == (1.055, 0.01) and m.decimals == 6
    assert m.formula() == "value = round(1.055 + 0.01 z, 6)"
    assert "rng default" in m.code() and "randn(205, 1)" in m.code()
    assert [r["cell"] for r in m.rows][:2] == ["D7", "D8"] and m.rows[0]["draw"] == 205


def test_r_rnorm_two_decimals_with_replaced_values(tiny_index):
    z = g.r_rnorm(123, 400)[100:190]
    x = np.round(23.4 + 4.1 * z, 2)
    x[[30, 31, 60]] = [99.0, 0.0, 50.0]  # e.g. out-of-range values that were overwritten
    matches, _ = find_matches([series(x, 2)], tiny_index)
    assert len(matches) == 1
    m = matches[0]
    assert (m.family, m.seed, m.draws) == ("r_rnorm", 123, (100, 189))
    assert m.n_match == 87 and m.misses == [30, 31, 60] and m.nice == (23.4, 4.1)
    assert "set.seed(123)" in m.code()


@pytest.mark.parametrize(
    "family,seed", [("mt_uniform", 1), ("numpy_pcg64_normal", 7), ("numpy_pcg64_uniform", 2), ("r_runif", 42),
                    ("python_random", 3), ("python_gauss", 123), ("numpy_legacy_normal_after_uniform", 0)],
)
def test_every_family_is_found(tiny_index, family, seed):
    z = g.FAMILIES[family].gen(seed, 600)[500:540]
    matches, _ = find_matches([series(np.round(-12.0 - 3.5 * z, 3), 3)], tiny_index)  # negative slope
    assert [(m.family, m.seed, m.draws) for m in matches] == [(family, seed, (500, 539))]
    assert matches[0].nice == (-12.0, -3.5)


def test_lognormal_values_are_found_on_the_log_scale(tiny_index):
    x = np.exp(1.2 + 0.4 * g.numpy_legacy_normal(7, 60))
    matches, _ = find_matches([series(x)], tiny_index)
    assert len(matches) == 1 and matches[0].transform == "log" and matches[0].seed == 7
    assert matches[0].formula().startswith("value = exp(1.2 + 0.4 z")


def test_block_read_row_by_row(tiny_index):
    z = g.numpy_legacy_normal(3, 90)  # np.random.normal(30, 1, size=(30, 3)) fills row by row
    values = np.round(30 + 1.0 * z, 2)
    rows, cols = np.repeat(np.arange(2, 32), 3), np.tile(np.arange(2, 5), 30)
    block = Series(file="t.xlsx", sheet="S", orient="block", rows=rows, cols=cols, values=values, decimals=np.full(90, 2))
    columns = [Series(file="t.xlsx", sheet="S", orient="column", rows=np.arange(2, 32), cols=np.full(30, c),
                      values=values[c - 2 :: 3], decimals=np.full(30, 2)) for c in (2, 3, 4)]
    matches, _ = find_matches(columns + [block], tiny_index)
    assert len(matches) == 1 and matches[0].series.orient == "block" and matches[0].n_match == 90


def test_clean_twins_raise_nothing(tiny_index):
    clean = [
        series(np.round(1.055 + 0.01 * unrelated_normals(58, "a"), 6), 6),
        series(3.58 + 0.25 * unrelated_normals(200, "b")),
        series(np.round(23.4 + 4.1 * unrelated_normals(500, "c"), 2), 2),
        series(np.arange(6.25, 80, 1.25), 2),  # a time axis
        series(np.round(np.linspace(0, 1, 300) ** 2, 5), 5),  # a smooth curve
        series(np.full(40, 2.5), 1),
    ]
    matches, stats = find_matches(clean, tiny_index)
    assert matches == [] and stats["windows_tested"] > 800


def test_coarsely_rounded_values_are_not_tested(tiny_index):
    x = np.round(3.0 + 1.0 * g.numpy_legacy_normal(42, 80), 0)  # integers: too little information per value
    matches, stats = find_matches([series(x, 0)], tiny_index)
    assert matches == [] and stats["windows_tested"] == 0


def test_long_series_and_piecewise_runs_are_joined(tiny_index):
    # 600 generated values whose baseline shifts slightly half-way, inside a 5,000-value column
    z = g.numpy_legacy_normal(1, 2000)[1000:1600]
    gen = np.round(np.where(np.arange(600) < 300, 50.0, 50.3) + 2.0 * z, 3)
    x = np.concatenate([np.round(50 + 2 * unrelated_normals(2200, "p"), 3), gen, np.round(50 + 2 * unrelated_normals(2200, "q"), 3)])
    matches, _ = find_matches([series(x, 3)], tiny_index)
    assert [(m.family, m.seed) for m in matches] == [("numpy_legacy_normal", 1)]
    m = matches[0]
    assert (m.start, m.end, m.draws) == (2200, 2799, (1000, 1599)) and m.n_match >= 598
    assert m.drift is not None and "drifting" in m.formula()


def _short_columns(scales, start=220):
    """Ten-value columns at two decimals, each taking the next ten draws of MATLAB's default stream."""
    z = g.matlab_randn(0, 1200)
    return [series(np.round(1.0 + b * z[start + 10 * k : start + 10 * k + 10], 2), 2, col=2 + k) for k, b in enumerate(scales)]


def test_short_runs_are_reported_when_several_follow_one_stream(tiny_index):
    clean = [series(np.round(1.0 + 0.8 * unrelated_normals(10, f"c{k}"), 2), 2, col=40 + k) for k in range(20)]
    one, _ = find_matches(_short_columns([0.6]) + clean, tiny_index)
    assert one == []  # ten values at two decimals are not convincing alone
    matches, _ = find_matches(_short_columns([0.6, 0.55, 0.7, 0.65, 0.6, 0.75]) + clean, tiny_index)
    assert len(matches) == 6 and all(m.joint and (m.family, m.seed) == ("matlab_randn", 0) for m in matches)
    assert [m.draws for m in matches] == [(220 + 10 * k, 229 + 10 * k) for k in range(6)]
    assert all(m.log10_p <= -9 for m in matches)


def test_short_rows_at_full_precision(tiny_index):
    # seven mice per time point, each time point with its own mean and SD, one stream read in order
    z = g.numpy_legacy_normal(42, 35)
    rows = [Series(file="t.xlsx", sheet="S", orient="row", rows=np.full(7, 2 + t), cols=np.arange(2, 9),
                   values=(85.2 + 40 * t) + (13.8 + 20 * t) * z[7 * t : 7 * t + 7], decimals=np.full(7, 13)) for t in range(5)]
    matches, _ = find_matches(rows, tiny_index)
    assert [(m.seed, m.draws, m.n_match) for m in matches] == [(42, (7 * t, 7 * t + 6), 7) for t in range(5)]


def test_values_rounded_before_a_conversion(tiny_index):
    # seconds rounded to the nearest 0.05, then stored as minutes: many decimals, hidden rounding step
    z = g.numpy_legacy_normal(0, 60)[30:60]
    minutes = np.round((80.5 + 10.5 * z) / 0.05) * 0.05 / 60
    matches, _ = find_matches([series(minutes, 14)], tiny_index)
    assert len(matches) == 1
    m = matches[0]
    assert (m.family, m.seed, m.draws, m.n_match) == ("numpy_legacy_normal", 0, (30, 59), 30)
    assert abs(m.hidden_step - 0.05 / 60) < 1e-12 and m.nice is None and "rounded before a later conversion" in m.formula()


def test_many_short_clean_columns_raise_nothing(tiny_index):
    clean = [series(np.round(5.0 + 1.3 * unrelated_normals(12, f"s{k}"), 2), 2, col=2 + k) for k in range(150)]
    clean += [series(20.0 + 3.0 * unrelated_normals(8, f"f{k}")) for k in range(150)]
    matches, stats = find_matches(clean, tiny_index)
    assert matches == [] and stats["windows_tested"] > 1500


def test_hidden_step_is_found_only_when_it_exists():
    dec = np.full(40, 15)
    assert hidden_step(np.round(unrelated_normals(40) * 200) * 0.05 / 60, dec) == pytest.approx(0.05 / 60)
    assert hidden_step(unrelated_normals(40), dec) == 0.0  # full-precision numbers have no step
    assert hidden_step(np.round(unrelated_normals(40), 2), np.full(40, 2)) == 0.0  # plain decimals are not hidden


def test_values_rounded_to_significant_figures(tiny_index):
    # like an instrument export with four significant figures: 9.072, 22.7, 135.4
    z = g.matlab_randn(0, 1200)[1100:1112]
    x = np.array([float(f"{v:.4g}") for v in 28.7 * (1 + 0.4 * z)])
    dec = np.array([len(repr(float(v)).split(".")[1]) for v in x])
    assert dec.min() < dec.max()  # the decimals differ from value to value
    matches, _ = find_matches([series(x, dec)], tiny_index)
    assert len(matches) == 1
    m = matches[0]
    assert (m.family, m.seed, m.draws, m.n_match, m.nice, m.sig_figs) == ("matlab_randn", 0, (1100, 1111), 12, (28.7, 11.48), 4)
    assert m.spread_fraction == 0.4 and m.formula() == "value = 28.7 (1 + 0.4 z), rounded to 4 significant figures"
    assert "round(28.7 + 11.48 * randn(12, 1), 4, 'significant')" in m.code()
    assert {r["decimals"] for r in m.rows} == set(dec.tolist())
