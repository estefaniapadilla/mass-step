import numpy as np
import sys
import os
import time

import prospect.io.read_results as reader

datadir = '/Volumes/Joshi_external_HDD/mass-step-data/SDSS_Stripe82/'
analysisdir = datadir + "analysis/"
home = os.getenv('HOME')
massstep_dir = home + '/Documents/GitHub/mass-step/'

sys.path.append(massstep_dir + 'fitting/')
from fit_s82_prospector import get_sps, build_model  # noqa

start = time.time()


def get_band_diff(band, obs, mphot_map):

    if band == 'Y':
        wav = 10304
    elif band == 'J':
        wav = 12483
    elif band == 'H':
        wav = 16308
    elif band == 'K':
        wav = 22009

    idx = np.argmin(abs(wphot - wav))

    # Get obs maggies and err
    mag = obs['maggies'][idx]
    unc = obs['maggies_unc'][idx]

    # Model maggies
    modelmag = mphot_map[idx]
    diff = (modelmag - mag) / unc

    mm = -2.5 * np.log10(modelmag * 3631 * 1e-23) - 48.6
    mo = -2.5 * np.log10(mag * 3631 * 1e-23) - 48.6

    diff_mag = mm - mo

    return diff, diff_mag


if __name__ == '__main__':

    results_type = "emcee"

    all_filters = ['SDSS_u',
                   'SDSS_g',
                   'SDSS_r',
                   'SDSS_i',
                   'SDSS_z',
                   'UKIDSS_LAS_Y',
                   'UKIDSS_LAS_J',
                   'UKIDSS_LAS_H',
                   'UKIDSS_LAS_K',
                   ]

    # Read in the S82 photometry catalog
    s82_catname = datadir + 'S82_all_host_photometry.csv'
    s82_cat = np.genfromtxt(s82_catname, dtype=None, delimiter=',',
                            names=True, encoding='ascii')

    yresid_arr = []
    jresid_arr = []
    hresid_arr = []
    kresid_arr = []

    ydiff_mag_arr = []
    jdiff_mag_arr = []
    hdiff_mag_arr = []
    kdiff_mag_arr = []

    count = 0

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

        # ------------- Get obs data
        fluxes = []
        fluxes_unc = []
        useable_filters = []

        for ft in range(len(all_filters)):

            filter_name = all_filters[ft]

            # Fluxes
            flux = s82_cat[filter_name + '_fnu'][i]
            fluxerr = s82_cat[filter_name + '_fnuerr'][i]

            if np.isnan(flux) or (flux <= 0.0):
                continue

            if (fluxerr < 0) or np.isnan(fluxerr):
                fluxerr = 0.25 * flux

            fluxes.append(flux)
            fluxes_unc.append(fluxerr)
            useable_filters.append(filter_name)

        # Read in results
        res, obs, _ = reader.results_from(hfile)

        # Get sps
        sps = get_sps(parametric=False)

        # Build model
        model = build_model(obs, redshift)

        # Get theta max
        pmax = np.argmax(res['lnprobability'])
        if results_type == "emcee":
            p, q = np.unravel_index(pmax, res['lnprobability'].shape)
            theta_max = res['chain'][p, q, :].copy()
        else:
            theta_max = res["chain"][pmax, :]

        mspec_map, mphot_map, _ = model.mean_model(theta_max, obs, sps=sps)

        wphot = obs["phot_wave"]

        # Now compute diff
        if 'UKIDSS_LAS_Y' in useable_filters:
            ydiff, ydiff_mag = get_band_diff('Y', obs, mphot_map)
            yresid_arr.append(ydiff)
            ydiff_mag_arr.append(ydiff_mag)

        if 'UKIDSS_LAS_J' in useable_filters:
            jdiff, jdiff_mag = get_band_diff('J', obs, mphot_map)
            jresid_arr.append(jdiff)
            jdiff_mag_arr.append(jdiff_mag)

        if 'UKIDSS_LAS_H' in useable_filters:
            hdiff, hdiff_mag = get_band_diff('H', obs, mphot_map)
            hresid_arr.append(hdiff)
            hdiff_mag_arr.append(hdiff_mag)

        if 'UKIDSS_LAS_K' in useable_filters:
            kdiff, kdiff_mag = get_band_diff('K', obs, mphot_map)
            kresid_arr.append(kdiff)
            kdiff_mag_arr.append(kdiff_mag)

        # Update counter
        count += 1

        time_taken = "{:.2f}".format(time.time() - start)
        print(count, '   SN:', snname,
              '   ', time_taken, 'seconds')

        # save regularly
        if (count > 0) and (count % 50 == 0):
            np.save(analysisdir + 'Y_fit_residuals.npy',
                    np.asarray(yresid_arr))
            np.save(analysisdir + 'J_fit_residuals.npy',
                    np.asarray(jresid_arr))
            np.save(analysisdir + 'H_fit_residuals.npy',
                    np.asarray(hresid_arr))
            np.save(analysisdir + 'K_fit_residuals.npy',
                    np.asarray(kresid_arr))

            np.save(analysisdir + 'Y_fit_diff_mag.npy',
                    np.asarray(ydiff_mag_arr))
            np.save(analysisdir + 'J_fit_diff_mag.npy',
                    np.asarray(jdiff_mag_arr))
            np.save(analysisdir + 'H_fit_diff_mag.npy',
                    np.asarray(hdiff_mag_arr))
            np.save(analysisdir + 'K_fit_diff_mag.npy',
                    np.asarray(kdiff_mag_arr))

    # Save as npy file so we don't have to repeat the
    # model calcs too many times
    yresid_arr = np.array(yresid_arr)
    jresid_arr = np.array(jresid_arr)
    hresid_arr = np.array(hresid_arr)
    kresid_arr = np.array(kresid_arr)

    np.save(analysisdir + 'Y_fit_residuals.npy', yresid_arr)
    np.save(analysisdir + 'J_fit_residuals.npy', jresid_arr)
    np.save(analysisdir + 'H_fit_residuals.npy', hresid_arr)
    np.save(analysisdir + 'K_fit_residuals.npy', kresid_arr)

    np.save(analysisdir + 'Y_fit_diff_mag.npy', np.asarray(ydiff_mag_arr))
    np.save(analysisdir + 'J_fit_diff_mag.npy', np.asarray(jdiff_mag_arr))
    np.save(analysisdir + 'H_fit_diff_mag.npy', np.asarray(hdiff_mag_arr))
    np.save(analysisdir + 'K_fit_diff_mag.npy', np.asarray(kdiff_mag_arr))

    sys.exit(0)
