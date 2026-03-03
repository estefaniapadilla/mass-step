import numpy as np
import sys

from prospect.models.sedmodel import SedModel
from prospect.models.transforms import zred_to_agebins
from prospect.models.templates import TemplateLibrary

from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
from astropy.cosmology import WMAP9 as cosmo
astropy_cosmo = FlatLambdaCDM(H0=70 * u.km / u.s / u.Mpc,
                              Tcmb0=2.725 * u.K, Om0=0.3)


if __name__ == '__main__':
    """
    This code will test out the functionality of non-parametric
    agebins in Prospector:
    (i) what are the default agebins?
    (ii) hwo to change the number of bins?
    (iii) how to add redshift dependence to the agebins?

    The agebins are an array of shape (Nbins, 2) with each
    element being the lower and upper lookback time in
    log(yr).

    See docs here: https://prospect.readthedocs.io/en/latest/sfhs.html
    Also check out the issues on GitHub for more notes.
    """

    # Build the continuity flex SFH model with default params
    model_params = TemplateLibrary['continuity_flex_sfh']
    model = SedModel(model_params)

    # Default agebins
    default_agebins = model.params['agebins']
    print('\nDefault agebins for continuity flex SFH:\n',
          default_agebins)

    print('Note that default agebins assume galaxy is at z=0.')
    print('Bin edges are LOOKBACK TIME in log(years)!')
    print('-------------\n')

    # Define more bins
    new_agebins = np.array([[0., 7.5],
                            [7.5, 8.5],
                            [8.5, 9.0],
                            [9.0, 9.5],
                            [9.5, 9.7],
                            [9.7, 9.9],
                            [9.9, 10.136]])

    print('Defining new agebins (increased number of bins):\n',
          new_agebins)
    print('New agebins shape:', new_agebins.shape)
    # convert to gyr
    new_agebins_gyr = np.power(10, new_agebins) / 1e9

    with np.printoptions(precision=4, suppress=True):
        print('New agebins in Gyr:\n', new_agebins_gyr)

    print('This is still relative to z=0.')
    print('-------------\n')

    # Now update according to redshift
    redshift = 1.0
    print('Adjusting agebins to redshift:', redshift)

    age_at_z = cosmo.age(redshift).value
    print('Age of the Universe at given redshift [Gyr]:',
          '{:.4f}'.format(age_at_z))

    agebins = zred_to_agebins(zred=redshift, agebins=new_agebins)
    agebins_gyr = np.power(10, agebins) / 1e9

    # zred_to_agebins will provide new agebins for the given z
    # The last bin size is always 15% of the furthest lookback
    # time. So the two prints below should give exactly the
    # same number, which they do.
    # print(agebins_gyr[-1, 1] - agebins_gyr[-1, 0])
    # print(0.15 * agebins_gyr[-1, 1])

    with np.printoptions(precision=4, suppress=True):
        print('New agebins according to redshift in log(years):\n',
              agebins)
        print('New agebins according to redshift in Gyr:\n',
              agebins_gyr)

    agecheck = agebins_gyr[-1, 1] >= age_at_z
    print('Check if the furthest lookback time given by prospector',
          'is older or equal to the age of the universe:', agecheck)
    print('Should be False. However because prospector employs',
          'WMAP9 cosmology this may have a small diff and fail.',
          'Change the astropy cosmo to WMAP9 instead of FlatLCDM and check.')

    # Now set the model's agebins to these new bins
    model.params['agebins'] = agebins

    sys.exit(0)
