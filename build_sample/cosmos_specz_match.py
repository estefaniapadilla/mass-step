import numpy as np
from astropy.io import fits
import astropy.units as u
from astropy.coordinates import SkyCoord
import time
import eazy

import sys
import os


def match_with_id():

    specz_idclassic = cosmos_specz[1].data['Id Classic']
    cosmos_cat_idclassic = cosmos_cat[1].data['ID']

    # First build a dict as a hashtable
    cosmos_id_hashtable = {}
    for count, cosmos_id in enumerate(cosmos_cat_idclassic):
        cosmos_id_hashtable[cosmos_id] = count

    # Now search this hashtable
    specz_idx = []
    for i in specz_idclassic:
        # some IDs are -999 which results in a KeyError with the dict
        if i == -999:
            specz_idx.append(i)
        else:
            specz_idx.append(cosmos_id_hashtable[i])

    return specz_idx


def getkeys_hack(hdr):
    """
    Have to use this function temporarily because
    the astropy.io.fits.header.Header keys() method
    isn't working as expected. It yields a generator
    function but iterating over that function does not
    give the expected header keywords.
    """
    hdrkeys = []
    for card in hdr._cards:
        kw = card.keyword
        if 'TYPE' in kw:
            hdrkeys.append(card.value)
    return hdrkeys


if __name__ == '__main__':

    print('\nNOTE: this code will generate the large csv catalog and',
          'translate files to be passed to EAZY for fitting.')
    print('Run cosmos_solve_offsets.py after this.\n')

    # Define empty lists for EAZY CSV file
    allid = []
    allra = []
    alldec = []
    allzspec = []
    fnu = []
    efnu = []
    ok_data = []

    # From trial and error these seem like the most
    # common bands with data.
    # I associated the f_numbers according to the closest
    # central wavelength to the bandpass avg wave (from synphot;
    # see below).
    """
    Code block for getting avg wav:
    >> from synphot import SpectralElement
    >> bp = SpectralElement.from_file('path_to_bandpass_file')
    >> bp.avgwave()

    Number in parentheses below is the f_number to be given to EAZY.
    * CFHT_ustar (113): looks like this is what EAZY has NOT the bluer CFHT_u
    ---- it could potentially also be filter 408. Check both.
    * HSC_g (314)
    * HSC_r (315)
    * HSC_i (316)
    * HSC_z (317)
    * HSC_y (318)

    All the following narrow bands are listed as IB* in EAZY
    * SC_IB427 (181)
    * SC_IB464 (183)
    * SC_IA484 (184)
    * SC_IB505 (185)
    * SC_IA527 (186)
    * SC_IB574 (188)
    * SC_IA624 (190)
    * SC_IA679 (192)
    * SC_IB709 (193)
    * SC_IA738 (194)
    * SC_IA767 (195) - although EAZY has this as IB768 I think it is the same
    * SC_IB827 (197)

    * SC_NB711 (322)
    * SC_NB816 (319)
    * UVISTA_NB118 (321)

    * SC_B (78)
    * SC_gp (80)
    * SC_V (79)
    * SC_rp (81)
    * SC_ip (82)
    * SC_zp (83)

    * UVISTA_Y (256)
    * UVISTA_J (257)
    * UVISTA_H (258)
    * UVISTA_Ks (259)

    * IRAC_CH1 (18)
    * IRAC_CH2 (19)
    """
    allbands = ['CFHT_ustar', 'HSC_g', 'HSC_r', 'HSC_i', 'HSC_z', 'HSC_y',
                'SC_IB427', 'SC_IB464', 'SC_IA484', 'SC_IB505',
                'SC_IA527', 'SC_IB574', 'SC_IA624', 'SC_IA679',
                'SC_IB709', 'SC_IA738', 'SC_IA767', 'SC_IB827',
                'SC_NB711', 'SC_NB816', 'UVISTA_NB118',
                'SC_B', 'SC_gp', 'SC_V', 'SC_rp', 'SC_ip', 'SC_zp',
                'UVISTA_Y', 'UVISTA_J', 'UVISTA_H', 'UVISTA_Ks',
                'IRAC_CH1', 'IRAC_CH2']

    zp = np.ones(len(allbands))
    f_numbers = np.array([113, 314, 315, 316, 317, 318,
                          181, 183, 184, 185, 186, 188,
                          190, 192, 193, 194, 195, 197,
                          322, 319, 321,
                          78, 80, 79, 81, 82, 83,
                          256, 257, 258, 259,
                          18, 19])
    flux_columns = []
    err_columns = []
    for bpass in allbands:
        flux_columns.append('fnu_' + bpass)
        err_columns.append('err_' + bpass)

    # ----------------
    sep_tolerance = 0.1
    #cosmos_data = '/Users/epadilla/OneDrive/STScI/mass-step/external_files/'
    cosmos_data = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/external_files/'

    # Read in COSMOS spectroscopic redshift
    # catalog from Mara Salvato
    cosmos_specz_file = 'specz_compilation_COSMOS_October23_v1.02_public.fits'
    cosmos_specz = fits.open(cosmos_data + cosmos_specz_file)
    spec_hdr = cosmos_specz[1].header

    # Read in cosmos catalog
    cattype = 'CLASSIC'
    #cosmos_catpath = (cosmos_data + 'COSMOS2020_' + cattype + '_R1_v2.1_p3.fits')
    cosmos_catpath = (cosmos_data + 'COSMOS2020_' + cattype + '_R1_v2.2_p3.fits')
    cosmos_cat = fits.open(cosmos_catpath)

    cosmoscat_hdr = cosmos_cat[1].header
    cosmoscat_hdr_keys = getkeys_hack(cosmoscat_hdr)

    # Find the header keywords we will need to extract
    # the photometry and errors
    cosmoscat_hdr_photometry_keys = []
    for key in cosmoscat_hdr_keys:
        if 'FLUX_AUTO' in key:
            cosmoscat_hdr_photometry_keys.append(key)

    # Save cosmos coords to npy files
    # this allows for WAY faster matching
    cosmos_ra_file = cosmos_data + 'cosmos_' + cattype + '_ra.npy'
    cosmos_dec_file = cosmos_data + 'cosmos_' + cattype + '_dec.npy'
    
    if not os.path.isfile(cosmos_ra_file):
        cosmos_ra = cosmos_cat[1].data['ALPHA_J2000']
        cosmos_dec = cosmos_cat[1].data['DELTA_J2000']
        print('Saving RA DEC...')
        np.save(cosmos_ra_file, cosmos_ra)
        np.save(cosmos_dec_file, cosmos_dec)
        print('Saved separate RA DEC arrays.')

    cosmos_ra = np.load(cosmos_ra_file)
    cosmos_dec = np.load(cosmos_dec_file)

    # Try matching with IDs first
    # These are the indices with respect to the full COSMOS cat
    print('Matching by CLASSIC ID...')
    match_start = time.time()
    specz_cosmoscat_idx = match_with_id()
    match_end = time.time()
    matching_time = '{:.1f}'.format(match_end - match_start)
    print('Matching done. Time taken:', matching_time, 'seconds.')

    # Check distance between matches to be sure
    # and then proceed to getting photometry.
    for i in range(len(specz_cosmoscat_idx)):
        idx = specz_cosmoscat_idx[i]
        if idx == -999:
            continue
        else:
            # Two types of coords given in the specz catalog
            # 'i' is the index in the specz catalog
            # The corrected coordinate is astrometry corrected
            # Will rerun a full run with the corr coord later.
            spec_ra_orig = cosmos_specz[1].data['ra original'][i]
            spec_dec_orig = cosmos_specz[1].data['dec original'][i]
            spec_ra_corr = cosmos_specz[1].data['ra corrected'][i]
            spec_dec_corr = cosmos_specz[1].data['dec corrected'][i]
            # Coordinates from full COSMOS catalog
            cosmos_ra_val = cosmos_ra[idx]
            cosmos_dec_val = cosmos_dec[idx]

            # Seperation
            c1 = SkyCoord(cosmos_ra_val*u.deg, cosmos_dec_val*u.deg,
                          frame='fk5')
            c2 = SkyCoord(spec_ra_orig*u.deg, spec_dec_orig*u.deg, frame='fk5')
            c3 = SkyCoord(spec_ra_corr*u.deg, spec_dec_corr*u.deg, frame='fk5')

            c1c2_sep = c1.separation(c2).arcsecond
            c1c3_sep = c1.separation(c3).arcsecond

            # Will proceed with the orig specz coordinates from now
            # Proceed to other checks if separation is okay
            if c1c2_sep <= sep_tolerance:
                specz = cosmos_specz[1].data['spec-z'][i]
                specz_flag = cosmos_specz[1].data['flag'][i]
                specz_conflvl = cosmos_specz[1].data['Confidence level'][i]

                # Check confidence level and flag
                # lookup email from Mara if you change this
                # There are some objects with flag=14 -- I'm
                # not sure what this means so I'm sticking with the
                # highest confidence level flag.
                if specz_flag == 4:

                    # Discard if specz is exactly zero
                    if specz == 0.0:
                        continue

                    # print('\n=======')
                    # print(i, idx, '{:.3f}'.format(c1c2_sep), end='  ')
                    # print(specz, specz_flag, specz_conflvl)

                    # Now get the photometry
                    num_validbands = 0
                    validbands = []
                    fnu_object = []
                    efnu_object = []
                    for band in allbands:
                        if 'IRAC' in band:
                            photkey = band + '_FLUX'
                        else:
                            photkey = band + '_FLUX_AUTO'

                        flux = cosmos_cat[1].data[photkey][idx]
                        errkey = photkey.replace('FLUX', 'FLUXERR')
                        fluxerr = cosmos_cat[1].data[errkey][idx]

                        if idx >485000 and idx < 485750:
                            print(idx, type(idx))
                            print(photkey, flux, fluxerr)
                        
                        #print(photkey, flux, fluxerr)

                        # if idx==485734:
                        #     print(band, flux, fluxerr)
                        #     break

                        # print(band, flux, fluxerr)
                        if not np.isnan(flux):
                            num_validbands += 1
                            validbands.append(band)

                        fnu_object.append(flux)
                        efnu_object.append(fluxerr)

                    # print(i, specz, specz_flag,
                    #       "Valid photometry in", num_validbands, "bands.",
                    #       validbands)

                    # Append
                    allid.append(cosmos_cat[1].data['ID'][idx])
                    allra.append(cosmos_ra_val)
                    alldec.append(cosmos_dec_val)
                    allzspec.append(specz)

                    fnu.append(fnu_object)
                    efnu.append(efnu_object)

                    valid_data = ~np.isnan(np.array(fnu_object))
                    ok_data.append(valid_data)

    # convert all inputs to numpy arrays
    allid = np.array(allid)
    allra = np.array(allra)
    alldec = np.array(alldec)
    allzspec = np.array(allzspec)
    fnu = np.array(fnu)
    efnu = np.array(efnu)
    ok_data = np.array(ok_data)

    print('Num galaxies for EAZY:', len(allid))

    # Save EAZY CSV and translate files
    # This func will by default write fluxes and errors with only
    # 3 significant digits. You can make a quick temporary edit in
    # the source code to get more digits.
    tab, tr = eazy.photoz.PhotoZ._csv_from_arrays(allid, allra, alldec,
                                                  allzspec, fnu, efnu, ok_data,
                                                  flux_columns, err_columns,
                                                  zp, f_numbers)

    # WRite to a csv that we will pass into params
    cat_name = 'cosmos_hostphot_uncorrected_EAZY_new.csv'
    tab.write(cat_name, overwrite=True)

    trans_name = 'cosmos_eazy_translatefile_new.csv'
    tr.write(trans_name, overwrite=True)

    print('CSV files saved. Time taken so far:',
          '{:.2f}'.format(time.time() - match_start), 'seconds.')

    sys.exit(0)
