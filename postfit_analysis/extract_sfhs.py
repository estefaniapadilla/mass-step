import numpy as np
import os
import sys
import matplotlib.pyplot as plt

import corner
import prospect.io.read_results as reader
from prospect.models.transforms import logsfr_ratios_to_masses_flex as lm

home = os.getenv('HOME')
massstep_dir = home + '/Documents/GitHub/mass-step/'
sys.path.append(massstep_dir + 'fitting/')
from fit_s82_prospector import build_model  # noqa

datadir = '/Volumes/Joshi_external_HDD/mass-step-data/SDSS_Stripe82/'
analysisdir = datadir + 'analysis/'
sfhdir = datadir + 'sfhs/'

if not os.path.isdir(sfhdir):
    os.mkdir(sfhdir)


if __name__ == '__main__':

    results_type = "emcee"
    plot_indiv_sfh = False
    plot_all_sfh = True
    verbose = True

    xlab = r'$\mathrm{Lookback\ Time\, [Years]}$'
    ylab = r'$\mathrm{SFR\, [M_\odot/yr]}$'

    # Read in the S82 photometry catalog
    s82_catname = datadir + 'S82_all_host_photometry.csv'
    s82_cat = np.genfromtxt(s82_catname, dtype=None, delimiter=',',
                            names=True, encoding='ascii')

    if plot_all_sfh:
        fig1 = plt.figure(figsize=(8, 5))
        ax1 = fig1.add_subplot(111)

        ax1.set_xlabel(xlab, fontsize=15)
        ax1.set_ylabel(ylab, fontsize=15)

    # Loop over all processed SNe hosts
    for i in range(len(s82_cat)):

        snname = s82_cat['Name'][i]

        # Final file name
        # We've already run Prospector on the full S82 sample
        # so skip anything that doesn't already have the h5 file
        hfile = (analysisdir + "prospector_S82_SN"
                 + str(snname) + "_emcee.h5")
        if not os.path.isfile(hfile):
            continue

        # Now get redshift
        idx = int(np.where(s82_cat['Name'] == snname)[0])
        redshift = s82_cat['zCMB'][idx]

        print('\n# SN:', snname)
        print('# Redshift:', '{:.4f}'.format(redshift))

        # Read in results
        res, obs, _ = reader.results_from(hfile)
        if verbose:
            print('Read in results from:', hfile)

        model = build_model(obs, redshift)
        agebins = model.params['agebins']

        # Get params for SFH
        if results_type == 'dynesty':
            # Get chain for corner plot
            samples = res['chain']

        elif results_type == 'emcee':
            # Get chain for corner plot
            trace = res['chain']
            samples = trace.reshape(trace.shape[0] * trace.shape[1],
                                    trace.shape[2])

        if verbose:
            print('Samples array shape:', samples.shape)

        # Get stellar mass and errors
        # logmass is the third param (index 2)
        cq_mass = corner.quantile(x=samples[:, 2], q=[0.16, 0.5, 0.84])
        cq_lsfr_young = corner.quantile(x=samples[:, 3], q=[0.16, 0.5, 0.84])
        cq_lsfr_old = corner.quantile(x=samples[:, 4], q=[0.16, 0.5, 0.84])

        # The number of log sfr ratios depend on the number of sfh bins
        cq_lsfr_ratio1 = corner.quantile(x=samples[:, 5], q=[0.16, 0.5, 0.84])
        cq_lsfr_ratio2 = corner.quantile(x=samples[:, 6], q=[0.16, 0.5, 0.84])
        cq_lsfr_ratio3 = corner.quantile(x=samples[:, 7], q=[0.16, 0.5, 0.84])
        cq_lsfr_ratio4 = corner.quantile(x=samples[:, 8], q=[0.16, 0.5, 0.84])

        logm = cq_mass[1]
        lsfr_rat = np.asarray([cq_lsfr_ratio1[1],
                               cq_lsfr_ratio2[1],
                               cq_lsfr_ratio3[1],
                               cq_lsfr_ratio4[1]])
        lsfr_young = np.asarray([cq_lsfr_young[1]])
        lsfr_old = np.asarray([cq_lsfr_old[1]])

        # Get SFH
        # First need the masses formed in each bin
        masses_in_agebins = lm(logmass=logm,
                               logsfr_ratios=lsfr_rat,
                               logsfr_ratio_young=lsfr_young,
                               logsfr_ratio_old=lsfr_old,
                               agebins=agebins)

        if verbose:
            print('Masses in agebins:\n', masses_in_agebins)
            print('Total mass [solar masses]:',
                  '{:.3e}'.format(np.sum(masses_in_agebins)))
            print('log(Ms):',
                  '{:.3f}'.format(np.log10(np.sum(masses_in_agebins))),
                  '{:.3f}'.format(logm))

        # now convert to piecewise SFR vs time
        bin_years = np.power(10, agebins)
        bintimes = bin_years[:, 1] - bin_years[:, 0]

        sfr_in_agebins = masses_in_agebins / bintimes

        # Save to file
        sfhfile = sfhdir + snname + '_sfh.txt'
        with open(sfhfile, 'w') as fh:
            fh.write('#  LookbackTime_Gyr  SFR')
            fh.write('\n')
            for j in range(len(agebins)):
                upper_lbt = np.power(10, agebins[j][1])
                lower_lbt = np.power(10, agebins[j][0])
                lookbacktime_gyr = (upper_lbt + lower_lbt) / 2 / 1e9
                sfr = sfr_in_agebins[j]
                fh.write('{:.3f}'.format(lookbacktime_gyr))
                fh.write('   ')
                fh.write('{:.3f}'.format(sfr))
                fh.write('\n')
                # print(lookbacktime_gyr, sfr)

        if verbose:
            print('\nAgebin [log(yr)] \t Avg lookback time [Gyr]',
                  ' \t SFR [Msol/yr]')
            with np.printoptions(precision=3):
                for k in range(len(agebins)):
                    upper_lbt = np.power(10, agebins[k][1])
                    lower_lbt = np.power(10, agebins[k][0])
                    lookbacktime_gyr = (upper_lbt + lower_lbt) / 2 / 1e9
                    print(agebins[k], '      \t',
                          '{:.3f}'.format(lookbacktime_gyr), '\t\t\t\t',
                          '{:.3f}'.format(sfr_in_agebins[k]))

        # PLot
        if plot_all_sfh:
            # Format for plotting
            sfr_reformat = np.array([sfr_in_agebins, sfr_in_agebins])
            sfr_reformat = (sfr_reformat.T).flatten()

            agebins_reformat = (np.power(10, agebins)).flatten()

            ax1.step(agebins_reformat, sfr_reformat,
                     color='k', lw=2.5, alpha=0.2)

        if plot_indiv_sfh:
            fig = plt.figure(figsize=(8, 5))
            ax = fig.add_subplot(111)

            ax.set_xlabel(xlab, fontsize=15)
            ax.set_ylabel(ylab, fontsize=15)

            # Format for plotting
            sfr_reformat = np.array([sfr_in_agebins, sfr_in_agebins])
            sfr_reformat = (sfr_reformat.T).flatten()

            agebins_reformat = (np.power(10, agebins)).flatten()

            ax.step(agebins_reformat, sfr_reformat,
                    color='k', lw=2.5)

            ax.set_xscale('log')
            ax.set_xlim(1e6, 10**agebins[-1, -1])

            ax.tick_params(axis='both', labelsize=14)

            plt.show()

            fig.clear()
            plt.close(fig)

    # for all SFHs plot
    if plot_all_sfh:
        ax1.set_xscale('log')
        ax1.set_xlim(1e6, 10**agebins[-1, -1])

        ax1.set_yscale('log')
        ax1.tick_params(axis='both', labelsize=14)

        plt.show()

    sys.exit(0)
