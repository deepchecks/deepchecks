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

import pandas as pd
from hamcrest import assert_that, close_to

from deepchecks.utils import correlation_methods

df = pd.DataFrame({'fName': ['Noam', 'Nir', 'Nadav', 'Sol', 'Noam'],
                   'Age': [1, 5, 2, 3, 4],
                   'Size': [310, 900, 1000, 300, 290],
                   'lName': ['Shir', 'Matan', 'Matan', 'Shir', 'Shir'],
                   'sName': ['JKL', 'JKL', 'JKL', 'JKL', 'JKL'],
                   })


def test_conditional_entropy():
    s_fname_lname = correlation_methods.conditional_entropy(df['fName'], df['lName'])
    assert_that(s_fname_lname, close_to(0.659, 0.01))
    s_lname_fname = correlation_methods.conditional_entropy(df['lName'], df['fName'])
    assert_that(s_lname_fname, close_to(0, 0.00001))  # if we know the first names we can deduce last names
    s_fname_sname = correlation_methods.conditional_entropy(df['fName'], df['sName'])
    assert_that(s_fname_sname, close_to(1.3322, 0.01))  # JKL gives no information - s(x|y) = s(x)


def test_theil_u():
    s_fname_lname = correlation_methods.theil_u_correlation(df['fName'], df['lName'])
    assert_that(s_fname_lname, close_to(0.50519, 0.01))
    s_lname_fname = correlation_methods.theil_u_correlation(df['lName'], df['fName'])
    assert_that(s_lname_fname, close_to(1, 0.00001))  # if we know the first names we can deduce last names
    s_fname_sname = correlation_methods.theil_u_correlation(df['fName'], df['sName'])
    assert_that(s_fname_sname, close_to(0, 0.00001))  # JKL gives no information
    s_fname_fname = correlation_methods.theil_u_correlation(df['fName'], df['fName'])
    assert_that(s_fname_fname, close_to(1, 0.00001))  # full correlation


def test_symmetric_theil_u():
    s_fname_lname = correlation_methods.symmetric_theil_u_correlation(df['fName'], df['lName'])
    assert_that(s_fname_lname, close_to(0.6713, 0.01))
    s_lname_fname = correlation_methods.symmetric_theil_u_correlation(df['lName'], df['fName'])
    assert_that(s_lname_fname, close_to(0.6713, 0.01))  # symmetric
    s_fname_sname = correlation_methods.symmetric_theil_u_correlation(df['fName'], df['sName'])
    assert_that(s_fname_sname, close_to(0, 0.00001))  # JKL gives no information
    s_fname_fname = correlation_methods.symmetric_theil_u_correlation(df['fName'], df['fName'])
    assert_that(s_fname_fname, close_to(1, 0.00001))  # full correlation


def test_correlation_ratio():
    cat_features = ['fName', 'lName', 'sName']
    df.loc[:, cat_features] = df.loc[:, cat_features].apply(lambda x: pd.factorize(x)[0])
    c_lname_age = correlation_methods.correlation_ratio(df['lName'], df['Age'])
    c_lname_size = correlation_methods.correlation_ratio(df['lName'], df['Size'])
    assert_that(c_lname_age, close_to(0.28867, 0.001))
    assert_that(c_lname_size, close_to(0.995, 0.001))

    c_lname_age = correlation_methods.correlation_ratio(df['lName'], df['Age'], [False, True, True, False, False])
    assert_that(c_lname_age, close_to(0, 0.001))

    c_sname_age = correlation_methods.correlation_ratio(df['sName'], df['Age'])
    c_sname_size = correlation_methods.correlation_ratio(df['sName'], df['Size'])
    assert_that(c_sname_age, close_to(0, 0.00001))  # sName groups all age values to a single group
    assert_that(c_sname_size, close_to(0, 0.00001))  # sName groups all size values to a single group


def test_symmetric_theil_u_both_constant():
    """Two constant variables perfectly predict each other.

    theil_u_correlation returns 1 when the entropy is 0, but the
    symmetric version divided by h_x + h_y = 0 and returned NaN,
    which showed up as NaN in FeatureFeatureCorrelation for a pair
    of constant categorical features.
    """
    result = correlation_methods.symmetric_theil_u_correlation(
        ['x', 'x', 'x'], ['y', 'y', 'y'])
    assert_that(result, close_to(1, 0.00001))


def test_correlation_ratio_absent_category():
    """Codes with a gap must not poison the result with NaN.

    This happens when a category's rows are dropped pairwise (nulls
    in the numerical column), leaving codes like {0, 2}. The empty
    group for code 1 used to average to NaN.
    """
    import numpy as np

    result = correlation_methods.correlation_ratio(
        np.array([0, 0, 2, 2]), np.array([1.0, 1.0, 3.0, 3.0]))
    assert_that(result, close_to(1, 0.00001))


def test_correlation_ratio_numpy_ignore_mask():
    """ignore_mask is documented as List[bool] or np.ndarray.

    A numpy array mask used to raise ValueError from the truthiness
    check `if ignore_mask:`.
    """
    import numpy as np

    result = correlation_methods.correlation_ratio(
        np.array([0, 1, 1, 0]), np.array([1.0, 3.0, 3.0, 1.0]),
        ignore_mask=np.array([False, False, True, False]))
    assert_that(result, close_to(1, 0.00001))
