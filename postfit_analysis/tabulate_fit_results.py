import numpy as np
import sys
import os
import time
from tqdm import tqdm

import corner
import prospect.io.read_results as reader

datadir = '/Volumes/Joshi_external_HDD/mass-step-data/SDSS_Stripe82/'
analysisdir = datadir + "analysis/"
start = time.time()


if __name__ == '__main__':

    results_type = "emcee"

    # Read in the S82 photometry catalog
    s82_catname = datadir + 'S82_all_host_photometry.csv'
    s82_cat = np.genfromtxt(s82_catname, dtype=None, delimiter=',',
                            names=True, encoding='ascii')

    snname_arr = []
    stellarmass_arr = []
    count = 0

    # Loop over all processed SNe hosts
    for i in tqdm(range(len(s82_cat))):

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

        # Read in results
        res, obs, _ = reader.results_from(hfile)

        if results_type == 'dynesty':
            # Get chain for corner plot
            samples = res['chain']

        elif results_type == 'emcee':
            # Get chain for corner plot
            trace = res['chain']
            samples = trace.reshape(trace.shape[0] * trace.shape[1],
                                    trace.shape[2])

        # Get stellar mass and errors
        # mass is the third param (index 2)
        cq = corner.quantile(x=samples[:, 2], q=[0.16, 0.5, 0.84])

        low_err = cq[1] - cq[0]
        up_err = cq[2] - cq[1]

        pn = '{:2.3e}'.format(cq[1])
        pnu = '{:2.3e}'.format(up_err)
        pnl = '{:2.3e}'.format(low_err)
        stellarmass_arr.append(cq[1])

        # print("Stellar mass:  ", pn, "+", pnu, "-", pnl)
        # print(snname, '{:.4f}'.format(redshift), pn, pnl, pnu)

        count += 1

        # to check for repeats
        snname_arr.append(snname)

    # Save stellarmass array
    stellarmass_arr = np.array(stellarmass_arr)
    np.save(analysisdir + 'S82_stellarmasses.npy', stellarmass_arr)

    # Make sure all Sne are unique
    snname_arr = np.array(snname_arr)
    print(count, len(np.unique(snname_arr)))  # should be the same number

    sys.exit(0)
