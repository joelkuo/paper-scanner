"""Known-answer tests: each stream must reproduce what the real software prints."""

import math

import numpy as np
import pytest

from paperscan.prng import generators as g

# Values deposited as Fig. 6A source data of eLife 2019;8:e43920 (rows 7-25), reported by Blacklight
# to equal round(1.055 + 0.01*z, 6) for MATLAB default randn draws 205-223.
ELIFE_43920_FIG6A = [
    1.060152, 1.057614, 1.045585, 1.053377, 1.053539, 1.049680, 1.071821, 1.046243, 1.050162, 1.047880,
    1.043258, 1.053078, 1.052259, 1.070301, 1.052510, 1.044358, 1.071035, 1.067347, 1.052704,
]


def _matlab_randn_reference(seed: int, count: int) -> np.ndarray:
    """Plain scalar implementation, kept as an independent check of the vectorised one."""
    raw = g.mt_raw(g.MATLAB_DEFAULT_SEED if seed == 0 else seed, count * 3 + 4000).tolist()
    x_tab, f_tab, big_r = g._ZIG_X, g._ZIG_F, g._ZIG_R
    pos = 0

    def word() -> int:
        nonlocal pos
        pos += 1
        return raw[pos - 1]

    def uniform() -> float:
        a, b = word() >> 5, word() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0

    out = []
    while len(out) < count:
        w0, w1 = word(), word()
        i = (w1 >> 24) + 1
        r = (((w0 >> 3) * 16777216 + (w1 & 16777215)) * 2.220446049250313e-16 - 1.0) * x_tab[i]
        if abs(r) <= x_tab[i - 1]:
            out.append(r)
        elif i < 256:
            if f_tab[i] + uniform() * (f_tab[i - 1] - f_tab[i]) < math.exp(-0.5 * r * r):
                out.append(r)
        else:
            while True:
                x = math.log(uniform()) / big_r
                if -2.0 * math.log(uniform()) > x * x:
                    break
            out.append(x - big_r if r < 0.0 else big_r - x)
    return np.array(out)


def test_mersenne_twister_reference_output():
    assert g.mt_raw(5489, 5).tolist() == [3499211612, 581869302, 3890346734, 3586334585, 545404204]


def test_matlab_rand_default_and_seeded():
    np.testing.assert_allclose(g.mt_uniform(g.MATLAB_DEFAULT_SEED, 5), [0.8147, 0.9058, 0.1270, 0.9134, 0.6324], atol=5e-5)
    np.testing.assert_allclose(g.mt_uniform(1, 5), [0.4170, 0.7203, 0.0001, 0.3023, 0.1468], atol=5e-5)


def test_matlab_randn_documented_values():
    np.testing.assert_allclose(
        g.matlab_randn(0, 10), [0.5377, 1.8339, -2.2588, 0.8622, 0.3188, -1.3077, -0.4336, 0.3426, 3.5784, 2.7694], atol=5e-5
    )


def test_matlab_randn_reproduces_elife_43920_source_data():
    z = g.matlab_randn(0, 224)[205:224]
    assert np.round(1.055 + 0.01 * z, 6).tolist() == ELIFE_43920_FIG6A


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_matlab_randn_vectorised_equals_scalar_reference(seed):
    n = 60000
    np.testing.assert_array_equal(g.matlab_randn(seed, n), _matlab_randn_reference(seed, n))


def test_matlab_ziggurat_tables():
    assert g._ZIG_X[1] == pytest.approx(0.215241895984875, abs=1e-13)
    assert g._ZIG_X[256] == pytest.approx(3.91075795952492, abs=1e-13)
    assert g._ZIG_F[1] == pytest.approx(0.977101701267673, abs=1e-13)


def test_r_runif_known_values():
    np.testing.assert_allclose(g.r_runif(42, 3), [0.9148060, 0.9370754, 0.2861395], atol=5e-8)
    np.testing.assert_allclose(g.r_runif(123, 3), [0.2875775, 0.7883051, 0.4089769], atol=5e-8)
    np.testing.assert_allclose(g.r_runif(1, 3), [0.2655087, 0.3721239, 0.5728534], atol=5e-8)


def test_r_rnorm_known_values():
    np.testing.assert_allclose(g.r_rnorm(123, 6), [-0.56047565, -0.23017749, 1.55870831, 0.07050839, 0.12928774, 1.71506499], atol=5e-9)
    np.testing.assert_allclose(g.r_rnorm(42, 6), [1.37095845, -0.56469817, 0.36312841, 0.63286260, 0.40426832, -0.10612452], atol=5e-9)
    np.testing.assert_allclose(g.r_rnorm(1, 6), [-0.6264538, 0.1836433, -0.8356286, 1.5952808, 0.3295078, -0.8204684], atol=5e-8)


def test_numpy_streams_known_values():
    np.testing.assert_allclose(g.numpy_legacy_normal(42, 5), [0.49671415, -0.1382643, 0.64768854, 1.52302986, -0.23415337], atol=5e-9)
    np.testing.assert_allclose(g.mt_uniform(42, 5), [0.37454012, 0.95071431, 0.73199394, 0.59865848, 0.15601864], atol=5e-9)
    np.testing.assert_allclose(g.numpy_pcg64_normal(42, 5), [0.30471708, -1.03998411, 0.7504512, 0.94056472, -1.95103519], atol=5e-9)
    np.testing.assert_allclose(g.numpy_pcg64_uniform(42, 5), [0.77395605, 0.43887844, 0.85859792, 0.69736803, 0.09417735], atol=5e-9)


def test_python_random_known_values():
    np.testing.assert_allclose(g.python_random(42, 3), [0.6394267984578837, 0.025010755222666936, 0.27502931836911926], rtol=0, atol=1e-16)
    assert g.python_gauss(42, 1)[0] == pytest.approx(-0.14409032957792836, abs=1e-15)


def test_every_family_is_deterministic_and_finite():
    for fam in g.FAMILIES.values():
        a, b = fam.gen(7, 500), fam.gen(7, 500)
        assert a.shape == (500,) and np.array_equal(a, b) and np.all(np.isfinite(a)), fam.name
        assert fam.describe(7)
