import numpy as np

from explore_to_improve.stats import interval, over_seeds, wilson


def test_wilson_gives_the_known_interval():
    assert np.allclose(wilson(27, 83), (0.2342, 0.4319), atol=1e-4)
    assert np.allclose(wilson(0, 10), (0, 0.2775), atol=1e-4)
    assert wilson(0, 0) == (0, 1)


def test_the_bootstrap_covers_the_mean():
    mean, low, high = interval(np.random.default_rng(1).normal(0.3, 1, 400))
    assert low < mean < high
    assert np.isclose(high - low, 2 * 1.96 / 20, rtol=0.1)


def test_few_seeds_have_a_wide_interval():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    mean, low, high = over_seeds(values)
    assert mean == 5.5
    assert np.isclose(high - mean, 2.2622 * values.std(ddof=1) / np.sqrt(10), rtol=1e-3)
