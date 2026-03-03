import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from scipy.stats import gaussian_kde

home = os.getenv('HOME')
massstep_dir = home + '/Documents/GitHub/mass-step/'
sys.path.append(massstep_dir)
from plot_mass_step import get_pantheon_data, get_field_arrays  # noqa

datadir = '/Volumes/Joshi_external_HDD/mass-step-data/SDSS_Stripe82/'
analysisdir = datadir + "analysis/"
figdir = datadir + 'figures/'


def make_comparison_figure():
    """
    Given a supernova ID, this function will plot
    the host photometry, best-fit SED with errors, and
    add Pantheon vs our inferred quantities to the
    plot.
    The goal here is to be able to see what might have
    led to some of the large differences between the
    stellar masses from Pantheon vs our work.
    """

    return None


def pantheon_diff(prospector_masses, pantheon_masses):
    """
    This function will through a list of Pantheon
    inferred stellar masses vs our inferred stellar
    masses and print the ones with large diff.
    It needs the two lists of masses. They're matched
    outside this function by the func in the plot_mass_step
    code.
    If needed it can call the function to make the
    comparison figure (defined above).
    """

    for i in range(len(prospector_masses)):

        diff = pantheon_masses[i] - prospector_masses[i]
        if np.abs(diff) >= 0.5:
            print(i, prospector_masses[i], pantheon_masses[i])

    return None


def plot_pantheon_s82_masses(pantheon_mass, pantheon_idsurvey, matched_masses):

    sdss_s82_idx = np.where(pantheon_idsurvey == 1)[0]

    s82_masses = pantheon_mass[sdss_s82_idx]

    # Plot hist
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ax.hist(s82_masses, 72, color='gray',
            range=(5.0, 12.2), label='Pantheon SDSS S82')

    ax.hist(matched_masses, 72, color='k', lw=1.5,
            range=(5.0, 12.2), histtype='step',
            label='Pantheon SDSS S82 after phot matches')

    ax.legend(loc=0, frameon=False, fontsize=13)

    #
    counts1, binedges1 = np.histogram(s82_masses, 72, range=(5.0, 12.2))
    counts2, binedges2 = np.histogram(matched_masses, 72, range=(5.0, 12.2))

    bincen = (binedges1[1:] + binedges1[:-1]) / 2

    for j in range(len(bincen)):
        print('{:5.2f}'.format(bincen[j]), '  ',
              '{:2d}'.format(counts1[j]), '  ',
              '{:2d}'.format(counts2[j]))

    plt.show()

    return None


if __name__ == '__main__':

    # Read in the stellar masses for the run you want
    # This array is previously saved when the tabulate_fit_results
    # code is run.
    stellarmass_arr = np.load(analysisdir + 'S82_stellarmasses.npy')

    # Also get the Pantheon masses
    pantheon_mass, pantheon_masserr, snname_fitres, pantheon_idsurvey =\
        get_pantheon_data()
    # print(np.min(pantheon_mass))
    # print(np.max(pantheon_mass))

    # Get the masses and dist. moduli just for S82
    (prospector_s82_mass, prospector_s82_mass_le, prospector_s82_mass_he,
     pantheon_s82_mass_matched, pantheon_s82_masserr_matched,
     pantheon_s82_mu, pantheon_s82_muerr, mumodel) = get_field_arrays('S82')

    plot_pantheon_s82_masses(pantheon_mass, pantheon_idsurvey,
                             pantheon_s82_mass_matched)

    sys.exit(0)

    # pantheon_diff(prospector_masses=prospector_s82_mass,
    #               pantheon_masses=pantheon_s82_mass_matched)

    # Reassign to plot only for the chosen field
    pantheon_mass = pantheon_s82_mass_matched
    stellarmass_arr = prospector_s82_mass

    # Plot hist
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ax.set_xlabel(r'$\mathrm{log(M_s/M_\odot)}$', fontsize=13)
    ax.set_ylabel(r'$\mathrm{Normalized\ counts}$', fontsize=13)

    # Pantheon mass distribution
    # Normalize both histograms so we can compare
    ax.hist(pantheon_mass, 72, color='gray',
            range=(5.0, 12.2), label='Pantheon', density=True)

    idx = np.where(pantheon_mass <= 7)[0]
    print(idx)
    print(len(idx))

    # Masses from our work
    ax.hist(stellarmass_arr, 25, lw=1.8,
            color='cornflowerblue', density=True,
            range=(9.5, 12.0), histtype='step',
            label='This work')

    # Fit KDE
    pantheon_mass_kde = gaussian_kde(pantheon_mass)
    stellarmass_kde = gaussian_kde(stellarmass_arr)

    xarr = np.arange(5.0, 12.3, 0.01)
    ax.plot(xarr, pantheon_mass_kde(xarr),
            color='k', lw=2.1)
    ax.plot(xarr, stellarmass_kde(xarr),
            color='blue', lw=2.1)

    # Legend
    ax.legend(loc=0, frameon=False, fontsize=13)

    fig.savefig(figdir + 'mass_dist.pdf', dpi=200,
                bbox_inches='tight')

    sys.exit(0)
