# ----------------------------------------------------------------------------
# Copyright (C) 2021-2023 Deepchecks (https://www.deepchecks.com)
#
# This file is part of Deepchecks.
# Deepchecks is distributed under the terms of the GNU Affero General
# Public License (version 3 or later).
# You should have received a copy of the GNU Affero General Public License
# along with Deepchecks.  If not, see <http://www.gnu.org/licenses/>.
# ----------------------------------------------------------------------------
#
"""Test drift utils"""
import numpy as np
import pandas as pd
from hamcrest import assert_that, calling, close_to, equal_to, raises

from deepchecks.core.errors import DeepchecksValueError
from deepchecks.utils.distribution.drift import (calc_drift_and_plot, cramers_v, earth_movers_distance,
                                                kolmogorov_smirnov, psi)


def test_emd():
    dist1 = np.ones(100)
    dist2 = np.zeros(100)
    res = earth_movers_distance(dist1=dist1, dist2=dist2, margin_quantile_filter=0)
    assert_that(res, equal_to(1))


def test_real_input():
    # Move half of the dirt (0-50) to 2/3 of the distance (100-150) with the middle (50-100) staying unmoved.
    # Therefore, result should be 1/2 * 2/3 = 1/3
    dist1 = np.array(range(100))
    dist2 = np.array(range(50, 150))
    res = earth_movers_distance(dist1=dist1, dist2=dist2, margin_quantile_filter=0)
    assert_that(res, close_to(0.33, 0.01))


def test_emd_scaling():
    dist1 = np.ones(100) * 10
    dist2 = np.zeros(100)
    res = earth_movers_distance(dist1=dist1, dist2=dist2, margin_quantile_filter=0)
    assert_that(res, equal_to(1))


def test_emd_margin_filter():
    dist1 = np.concatenate([np.ones(99) * 10, np.ones(1) * 100])
    dist2 = np.concatenate([np.zeros(99), np.ones(1)])
    res = earth_movers_distance(dist1=dist1, dist2=dist2, margin_quantile_filter=0.01)
    assert_that(res, equal_to(1))


def test_emd_raises_exception():
    dist1 = np.ones(100)
    dist2 = np.zeros(100)
    assert_that(
        calling(earth_movers_distance).with_args(dist1, dist2, -1),
        raises(DeepchecksValueError, r'margin_quantile_filter expected a value in range \[0, 0.5\), instead got -1')
    )


def test_cramers_v_sampling():
    dist1 = np.array(['a'] * 2000 + ['b'] * 8000)
    dist2 = np.array(['a'] * 4000 + ['b'] * 6000)
    res = cramers_v(dist1=dist1, dist2=dist2)

    dist2 = np.array(['a'] * 400 + ['b'] * 600)
    res_sampled = cramers_v(dist1=dist1, dist2=dist2)

    dist1 = np.array(['a'] * 200 + ['b'] * 800)
    res_double_sampled = cramers_v(dist1=dist1, dist2=dist2)

    assert_that(res, close_to(res_sampled, 0.01))
    assert_that(res_sampled, close_to(res_double_sampled, 0.0001))


def test_cramers_v():
    dist1 = np.array(['a'] * 200 + ['b'] * 800)
    dist2 = np.array(['a'] * 400 + ['b'] * 600)
    res = cramers_v(dist1=dist1, dist2=dist2)
    assert_that(res, close_to(0.21, 0.01))


def test_cramers_v_from_freqs():
    dist1 = np.array([200, 800])
    dist2 = np.array([400, 600])
    res = cramers_v(dist1=dist1, dist2=dist2, from_freqs=True)
    assert_that(res, close_to(0.21, 0.01))


def test_cramers_v_completely_diff_columns():
    dist1 = np.array(['a'] * 1000)
    dist2 = np.array(['b'] * 1000)
    res = cramers_v(dist1=dist1, dist2=dist2)
    assert_that(res, close_to(1, 0.01))


def test_cramers_v_single_value_columns():
    dist1 = np.array(['a'] * 1000)
    dist2 = np.array(['a'] * 1000)
    res = cramers_v(dist1=dist1, dist2=dist2)
    assert_that(res, equal_to(0))


def test_cramers_v_with_nones():
    dist1 = np.array(['a'] * 200 + ['b'] * 800 + [None] * 100)
    dist2 = np.array(['a'] * 400 + ['b'] * 600)
    res = cramers_v(dist1=dist1, dist2=dist2)
    assert_that(res, close_to(0.3, 0.01))


def test_cramers_v_min_category_ratio():
    dist1 = np.array(['a'] * 200 + ['b'] * 800 + ['c'] * 10 + ['d'] * 10)
    dist2 = np.array(['a'] * 400 + ['b'] * 620)
    res = cramers_v(dist1=dist1, dist2=dist2, min_category_size_ratio=0)
    assert_that(res, close_to(0.228, 0.01))
    res_min_cat_ratio = cramers_v(dist1=dist1, dist2=dist2, min_category_size_ratio=0.1)
    assert_that(res_min_cat_ratio, close_to(0.208, 0.01))


def test_cramers_v_imbalanced_big_goes_to_0():
    dist1 = np.array([0] * 9900 + [1] * 100)
    dist2 = np.array([0] * 10000)
    dist2_small = np.array([0] * 1000)
    dist2_very_small = np.array([0] * 100)

    res = cramers_v(dist1=dist1, dist2=dist2, balance_classes=True)
    res_small = cramers_v(dist1=dist1, dist2=dist2_small, balance_classes=True)
    res_very_small = cramers_v(dist1=dist1, dist2=dist2_very_small, balance_classes=True)

    assert_that(res, close_to(0.56, 0.01))
    assert_that(res_small, close_to(0.45, 0.01))
    assert_that(res_very_small, close_to(0.14, 0.01))


def test_cramers_v_imbalanced_medium_goes_to_0():
    dist1 = np.array([0] * 99900 + [1] * 100)
    dist2 = np.array([0] * 10000)
    dist2_small = np.array([0] * 1000)

    res = cramers_v(dist1=dist1, dist2=dist2, balance_classes=True)
    res_small = cramers_v(dist1=dist1, dist2=dist2_small, balance_classes=True)

    assert_that(res, close_to(0.45, 0.01))
    assert_that(res_small, close_to(0.16, 0.01))


def test_cramers_v_imbalanced_very_small_goes_to_0():
    dist1 = np.array([0] * 9999900 + [1] * 100)
    dist2 = np.array([0] * 10000)
    dist2_small = np.array([0] * 1000)

    res = cramers_v(dist1=dist1, dist2=dist2, balance_classes=True)
    res_small = cramers_v(dist1=dist1, dist2=dist2_small, balance_classes=True)

    assert_that(res, close_to(0.02, 0.01))
    assert_that(res_small, close_to(0.0, 0.01))


def test_cramers_v_imbalanced_medium_goes_to_big():
    dist1 = np.array([0] * 99900 + [1] * 100)
    dist2 = np.array([0] * 99000 + [1] * 1000)
    dist2_small = np.array([0] * 990 + [1] * 10)

    res = cramers_v(dist1=dist1, dist2=dist2, balance_classes=True)
    res_small = cramers_v(dist1=dist1, dist2=dist2_small, balance_classes=True)

    assert_that(res, close_to(0.45, 0.01))
    assert_that(res_small, close_to(0.36, 0.01))


def test_cramers_v_imbalanced_big_goes_to_medium():
    dist1 = np.array([0] * 99000 + [1] * 1000)
    dist2 = np.array([0] * 99900 + [1] * 100)
    dist2_small = np.array([0] * 999 + [1] * 1)

    res = cramers_v(dist1=dist1, dist2=dist2, balance_classes=True)
    res_small = cramers_v(dist1=dist1, dist2=dist2_small, balance_classes=True)

    assert_that(res, close_to(0.45, 0.01))
    assert_that(res_small, close_to(0.37, 0.01))


def test_cramers_v_imbalanced_three_classes():
    dist1 = np.array([0] * 4900 + [1] * 100 + [2] * 5000)
    dist2 = np.array([0] * 4950 + [1] * 50 + [2] * 5000)
    res = cramers_v(dist1=dist1, dist2=dist2, balance_classes=True)
    assert_that(res, close_to(0.15, 0.01))


def test_cramers_v_imbalanced():
    dist1 = np.array([0] * 9900 + [1] * 100)
    dist2 = np.array([0] * 9950 + [1] * 50)
    res = cramers_v(dist1=dist1, dist2=dist2, balance_classes=True)
    assert_that(res, close_to(0.17, 0.01))


def test_cramers_v_imbalanced_ignore_min_category_size():
    dist1 = np.array([0] * 9900 + [1] * 100)
    dist2 = np.array([0] * 9950 + [1] * 50)
    res = cramers_v(dist1=dist1, dist2=dist2, balance_classes=True, min_category_size_ratio=0.1)
    assert_that(res, close_to(0.17, 0.01))


def test_ks_no_drift():
    dist1 = np.zeros(100)
    dist2 = np.zeros(100)
    res = kolmogorov_smirnov(dist1=dist1, dist2=dist2)
    assert_that(res, equal_to(0))


def test_ks_max_drift():
    dist1 = np.ones(100)
    dist2 = np.zeros(100)
    res = kolmogorov_smirnov(dist1=dist1, dist2=dist2)
    assert_that(res, equal_to(1))


def test_ks_regular_drift():
    np.random.seed(42)
    # 2 normal distributions where std is the same but the mean is within 1 std from each other. this means that when
    # dist1 is at mean+0.5std, its cdf is 0.5+19.1=69.1. At that point, dist2 is at mean-0.5std, which is 0.5-19.1=30.9.
    # This is the point of max difference, which is 38.2.
    dist1 = np.random.normal(0, 1, 10000)
    dist2 = np.random.normal(1, 1, 10000)
    res = kolmogorov_smirnov(dist1=dist1, dist2=dist2)
    assert_that(res, close_to(0.382, 0.01))


def test_ks_regular_drift_scaled():
    # Scaling (changes in actual y values) should not affect KS, only the distribution of the values:
    dist1 = np.random.normal(0, 1, 10000) * 100
    dist2 = np.random.normal(1, 1, 10000) * 100
    res = kolmogorov_smirnov(dist1=dist1, dist2=dist2)
    assert_that(res, close_to(0.382, 0.01))


def test_cramers_v_tiny_disjoint_distributions_is_not_nan():
    # With a single sample in the smaller distribution, downsizing leaves a
    # 2-sample contingency table where the bias correction denominator is 0.
    # The score used to be NaN; at this sample size there is no evidence of
    # drift, consistent with the 2-vs-2 disjoint case which already returns 0.
    assert_that(cramers_v(dist1=np.array(['a']), dist2=np.array(['b'])), equal_to(0))
    assert_that(cramers_v(dist1=np.array(['a']), dist2=np.array(['b'] * 10)), equal_to(0))


def test_cramers_v_downsizing_to_empty_distribution_does_not_crash():
    # Downsizing dist2 (100 samples split evenly) to dist1's single sample
    # rounds both category counts to 0, which used to crash inside scipy's
    # chi2_contingency with a zero expected frequency.
    res = cramers_v(dist1=np.array(['a']), dist2=np.array(['a', 'b'] * 50))
    assert_that(res, equal_to(0))


def test_cramers_v_from_freqs_single_category():
    # Same single-category case the non-freqs path already returns 0 for.
    res = cramers_v(dist1=np.array([10]), dist2=np.array([10]), from_freqs=True)
    assert_that(res, equal_to(0))


def test_cramers_v_empty_distribution_raises():
    assert_that(
        calling(cramers_v).with_args(np.array([]), np.array(['a', 'b'])),
        raises(DeepchecksValueError, 'Data must not be empty')
    )


def test_psi_empty_distribution_raises():
    # Used to return 0 for two empty distributions and NaN for one empty.
    assert_that(
        calling(psi).with_args(np.array([]), np.array([])),
        raises(DeepchecksValueError, 'Data must not be empty')
    )
    assert_that(
        calling(psi).with_args(np.array([]), np.array(['a', 'b'])),
        raises(DeepchecksValueError, 'Data must not be empty')
    )


def test_emd_nan_margin_quantile_filter_raises():
    # NaN slipped past the range validation (all comparisons are False) and
    # crashed later inside np.quantile with an unrelated error.
    assert_that(
        calling(earth_movers_distance).with_args(np.ones(100), np.zeros(100), float('nan')),
        raises(DeepchecksValueError, r'margin_quantile_filter expected a value in range \[0, 0.5\)')
    )


def test_calc_drift_nan_min_category_size_ratio_raises():
    # NaN slipped past the [0, 1] validation and the drift score silently
    # came back as 0.0.
    assert_that(
        calling(calc_drift_and_plot).with_args(
            pd.Series(['a', 'b'] * 20), pd.Series(['a', 'b'] * 20), 'x', 'categorical',
            min_category_size_ratio=float('nan'), with_display=False),
        raises(DeepchecksValueError, r'min_category_size_ratio expected a value in range \[0, 1\]')
    )
