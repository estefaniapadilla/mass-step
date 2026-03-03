import numpy as np


def estimate_num_points_within_1sigma(xdata, ydata, xerr, yerr,
                                      bestfit_popt, bestfit_pcov):
    """
    This function will estimate the number of data points within
    +- 1-sigma errors of the provided best fit curve.
    The expectation for data points whose distribution is Gaussian is
    that for a best fit line with correctly estimated errors on the
    fit, there should be about 68% of the points WITHIN the errors
    and about 32% OUTSIDE. Assumed that the errors on the fit are
    1-sigma.
    """

    print('Fraction of data points within +- 1-sigma error of best fit:',
          '{:.2f}'.format(one_sigma_fraction))

    return one_sigma_fraction
