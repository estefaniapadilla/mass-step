import os
import eazy
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from astropy.io import fits
from tqdm import tqdm
from matplotlib.gridspec import GridSpec
from scipy.stats import trim_mean, skew
import pickle
from scipy import stats
import re
import json


def binmode(data, bins=None):
    data = np.array(data)
    data = data[~np.isnan(data)]
    if bins is None:
        step_size = 1 / 100.
        splits = np.arange(0, 1 + step_size, step_size)
        bin_edges = stats.mstats.mquantiles(data, splits)
        bins = np.sort(list(set(bin_edges)))
        if (max(bins[:-1]) - min(bins[1:])) * step_size != 0.0:
            rebins = np.arange(min(bins[1:]), max(bins[:-1]), (max(bins[:-1]) - min(bins[1:])) * step_size)
            m, mbins = np.histogram(data, bins=rebins)
        else:
            m, mbins = np.zeros(1), np.zeros(2)
    else:
        m, mbins = np.histogram(data, bins=bins)

    mdx = np.where(m == max(m))
    mbin = 0.5 * (mbins[mdx[0][0] + 1] + mbins[mdx[0][0]])
    return mbin, np.array(list(zip(m, mbins[:-1])))


def initialize_eazy_params(cat_name, trans_name, eazy_outfile, survey=None):
    if survey == 'CSP':
        return {
        'FILTERS_RES': '/opt/miniconda3/envs/mass_step_env/lib/python3.8/site-packages/eazy/filters/FILTER.RES.newcsp',
        'CATALOG_FILE': cat_name,
        'CATALOG_FORMAT': 'csv',
        'FIX_ZSPEC': 'y',
        'MAIN_OUTPUT_FILE': eazy_outfile}
    
    else:

        return {
            'FILTERS_RES': '/opt/miniconda3/envs/mass_step_env/lib/python3.8/site-packages/eazy/data/FILTER.RES.latest',
            'CATALOG_FILE': cat_name,
            'CATALOG_FORMAT': 'csv',
            'FIX_ZSPEC': 'y',
            'MAIN_OUTPUT_FILE': eazy_outfile
        }

def fit_and_save_photoz(params, trans_name, clobber=False, pickle_file='tmp.pkl'):
    #eazy_outfile = params['MAIN_OUTPUT_FILE']
    outfile = params['MAIN_OUTPUT_FILE']
    zout_filename = f"{outfile}.zout.fits"
    data_filename = f"{outfile}.data.fits"

    # zp = eazy.photoz.PhotoZ(param_file=None, translate_file=trans_name, zeropoint_file=None, params=params, load_products=False)
    # print('Fitting...')
    # zp.fit_catalog(idx=None, verbose=True)
    # zout, hdu = zp.standard_output(save_fits=2)
    # pickle.dump(zp, open('tmp.pkl', 'wb'))

    print(zout_filename)
    if not os.path.isfile(pickle_file) or clobber:
        # Run the fitting if either:
        # 1. pickle_file doesn't exist OR
        # 2. clobber=True (force rerun)
        zp = eazy.photoz.PhotoZ(param_file=None, translate_file=trans_name, zeropoint_file=None, params=params, load_products=False)
        print('Fitting...')
        zp.fit_catalog(idx=None, verbose=True)
        zout, hdu = zp.standard_output(save_fits=2)
        with open(pickle_file, 'wb') as f:
            pickle.dump(zp, f)
    else:
        with open(pickle_file, 'rb') as f:
            zp = pickle.load(f)
    # if not os.path.isfile(zout_filename):
    #     print('goes in')
    #     zout, hdu = zp.standard_output(save_fits=2)
    # else:
    #     print('already exists')
     
    return zp, zout_filename, data_filename

def load_data_files(eazy_outfile,  cat_name):
    print(eazy_outfile, 'eazy_outfile')
    data_name = eazy_outfile[0:-9]
    out_tbl = Table.read(eazy_outfile)
    #data_out = fits.open(eazy_outfile)
    data_out = fits.open(data_name + 'data.fits')
    cat = np.genfromtxt(cat_name, dtype=None, names=True, delimiter=',', encoding='ascii')
    
    return out_tbl, data_out, cat


def fnu_to_abmag(fnu):
    return -2.5 * np.log10(fnu * 1e-29) - 48.6

def abmag_to_fnu(abmag):
    return 1e29* (10 ** ((abmag + 48.6) / -2.5))


def filter_data(zp, out_tbl, data_out, cat, all_cosmos_ids, filt_min=30, resid_numbands_cutoff=3, resid_sigma_cutoff=5, survey='cosmos'):
    """
    Filters data based on quality criteria.
    """
    filtered_ids = []
    out_tbl_id = out_tbl['id']#.data
    zbest = data_out[1].data
    nusefilt = out_tbl['nusefilt'].data

    resid_count = 0
    for galid in tqdm(all_cosmos_ids):
        outidx = int(np.where(out_tbl_id == galid)[0][0]) #added the extra [0] to get the first element of the array
        filt_used = nusefilt[outidx]
        if filt_used < filt_min:
            continue
        catidx = int(np.where(cat['id'] == galid)[0][0]) #added the extra [0] to get the first element of the array

        
        # Check redshift consistency
        zbest_obj = zbest[outidx]
        z_spec_obj = cat['z_spec'][catidx]

        #check that redshift is not nan on catalog otherwise skip 
        if np.isnan(z_spec_obj) or z_spec_obj <0:
            continue

        #check that redshift is not nan on catalog otherwise skip 
        if  zbest_obj < 0.9*z_spec_obj  or zbest_obj >1.1*z_spec_obj:
            continue 
        

        obs_fnu = zp.fnu[outidx]

        temp_fnu = zp.fmodel[outidx]
        temp_efnu = zp.efmodel[outidx]
        best_coeffs = zp.coeffs_best[outidx]
        obs_fnu = zp.fnu[outidx]
        obs_efnu = zp.efnu[outidx]
        diff = temp_fnu - obs_fnu

       
        resid = diff / np.sqrt(obs_efnu ** 2 + temp_efnu ** 2)

        if len(np.where(resid > resid_sigma_cutoff)[0]) > resid_numbands_cutoff:
                resid_count += 1
                continue
        
        if survey == 'cosmos':
            # # Check magnitude (only if uvista_y_idx is specified)
            uvista_y_idx = 27
            #abmags = -2.5 * np.log10(obs_fnu * 1e-29) - 48.6
            abmags = fnu_to_abmag(obs_fnu)
            if abmags[uvista_y_idx] > 22.0:
                    continue
        
        filtered_ids.append(galid)


    print(f"Number of galaxies after residual cut: {resid_count}")
    print(f"Number of galaxies after filtering: {len(filtered_ids)}")
    

    return filtered_ids


def compute_residuals(zp, out_tbl, data_out, filtered_ids):
    """
    Computes residuals for filtered data.
    """
    all_diffs = []
    bad_fnu = []
    out_tbl_id = out_tbl['id']#.data

    for galid in tqdm(filtered_ids):
        outidx = int(np.where(out_tbl_id == galid)[0][0]) #added the extra [0] to get the first element of the array

        # extract data from zp object
       
        temp_fnu, temp_mag = zp.fmodel[outidx], fnu_to_abmag(zp.fmodel[outidx])
        obs_fnu, obs_mag = zp.fnu[outidx], fnu_to_abmag(zp.fnu[outidx])


        #cout the number of bad fnu that are -99
        
        obs_fnu_int = obs_fnu.astype(int)
        fnu_99 = np.sum(obs_fnu_int == -99)
        if fnu_99 :
            bad_fnu.append(fnu_99)
 
        temp_efnu, temp_emag = zp.efmodel[outidx], fnu_to_abmag(zp.efmodel[outidx])
        obs_efnu, obs_emag = zp.efnu[outidx], fnu_to_abmag(zp.efnu[outidx])

        '''
        #this is for fluxes
        diff = temp_fnu - obs_fnu 
        resid = diff / np.sqrt(obs_efnu ** 2 + temp_efnu ** 2)
        '''
        
        #this is for magnitudes
        diff = temp_mag - obs_mag
        resid = diff / np.sqrt(obs_emag ** 2 + temp_emag ** 2)
        
        # if sum(np.isnan(diff))< len(diff):
        #     print('diff is nan')
        
        all_diffs.append(diff)

    print("Residuals calculated for filtered data.")
    return np.asarray(all_diffs)

def calculate_offsets(all_diffs, bands_to_plot, allbands):
    """
    Calculates median offset per filter based on residuals.
    """
    bandoffsets = {}
    #for bandname in bands_to_plot:
    for bandname in allbands:
        allbands = np.array(allbands)
        bandidx = int(np.where(allbands == bandname)[0])
        banddiff = all_diffs[:, bandidx]
        bandoffsets[bandname] = np.nanmedian(banddiff)  # or use trim_mean if desired
        #bandoffsets[bandname] = trim_mean(banddiff, proportiontocut=0.15)

    print("Offsets calculated for each filter.")
    return bandoffsets

def apply_photometry_correction(cat, filtered_ids, bandoffsets, bands_to_plot, new_catname):
    """
    Applies photometry correction to filtered data and saves new catalog.
    """
    with open(new_catname, 'w') as fh:
        # Write header
        header = 'id, ra, dec, z_spec, ' + ', '.join([f'fnu_{b}, err_{b}' for b in bands_to_plot])
        fh.write(header + '\n')

        # # Write header new
        # header = ['id', 'ra', 'dec', 'z_spec'] + [f'fnu_{b}' for b in bands_to_plot] + [f'err_{b}' for b in bands_to_plot]
        # fh.write(','.join(header) + '\n')  # Use ',' without extra spaces

        # Apply correction and save corrected data
        for gal in cat[np.isin(cat['id'], filtered_ids)]:
            row = [
                f"{gal['id']}", 
                f"{gal['ra']:.8f}", 
                f"{gal['dec']:.8f}", 
                f"{gal['z_spec']:.4f}"
            ]
            for band in bands_to_plot:
                #corrected_phot = gal[f'fnu_{band}'] + bandoffsets[band]
                corrected_mag = fnu_to_abmag(gal[f'fnu_{band}']) + bandoffsets[band]
                corrected_phot = abmag_to_fnu(corrected_mag)
                row.append(f"{corrected_phot:.4f}")
                row.append(f"{gal[f'err_{band}']:.8f}")
            
            fh.write(','.join(row) + '\n')

def sigma_clip(data, sigma=3, max_iter=5):
    """Iteratively remove outliers beyond sigma*std"""
    data_clean = data[~np.isnan(data)].copy()
    
    for i in range(max_iter):
        median = np.median(data_clean)
        std = np.std(data_clean)
        mask = np.abs(data_clean - median) < sigma * std
        n_removed = np.sum(~mask)
        
        if n_removed == 0:
            break
            
        data_clean = data_clean[mask]
        print(f"  Iteration {i+1}: removed {n_removed} outliers, median={median:.4f}, std={std:.4f}")
    
    return data_clean

def plot_residual_histograms(all_diffs, bands_to_plot, allbands, subset_data=False, name='hist', survey='cosmos',bandoffsets=None, diffs_previous=None):
    """
    Plot histograms of residuals for each band.
    
    Parameters:
    -----------
    all_diffs : numpy.ndarray
        Array of residuals with shape (n_objects, n_bands)
    bands_to_plot : list
        List of band names to plot
    allbands : list
        List of all band names
    subset_data : bool, optional
        If True, bands_to_plot is a subset of allbands
    name : str, optional
        Base name for the output plot file
    survey : str, optional
        Survey name ('cosmos' or 'sdss')
    """
    print(f"Number of bands to plot: {len(bands_to_plot)}")
    print(f"Shape of all_diffs: {all_diffs.shape}")
    print(f"Survey: {survey}")
    
    try:
        # Set up the grid based on survey
        if survey == 'cosmos':
            gs = GridSpec(nrows=15, ncols=12, wspace=0.0, hspace=0.53, 
                         top=0.96, bottom=0.1, left=0.05, right=0.95)
            fig = plt.figure(figsize=(12, 12))
            axes = [fig.add_subplot(gs[i//4*3:(i//4+1)*3, (i%4)*3:(i%4+1)*3]) 
                   for i in range(len(bands_to_plot))]
        else:
            # Calculate needed rows for sdss (assuming 3 columns)
            n_cols = 3
            n_rows = (len(bands_to_plot) + n_cols - 1) // n_cols  # Ceiling division
            
            gs = GridSpec(nrows=n_rows, ncols=n_cols, 
                         wspace=0.0, hspace=0.2, 
                         top=0.93, bottom=0.1, 
                         left=0.1, right=0.95)
            fig = plt.figure(figsize=(10, 3*n_rows))  # Adjust figure size based on rows
            
            # Create subplot for each band
            axes = []
            for i in range(len(bands_to_plot)):
                row = i // n_cols
                col = i % n_cols
                axes.append(fig.add_subplot(gs[row, col]))

        print(f"Created {len(axes)} subplot axes")
        
        # Plot each band
        for i, bandname in enumerate(bands_to_plot):
            #print(f"\nProcessing band {i}: {bandname}")
            
            # Get band index
            if not subset_data:
                bandidx = int(np.where(allbands == bandname)[0][0])
                #print(f"Found band index: {bandidx}")
            else:
                bandidx = i
            
            # Get and clean data for this band
            banddiff = all_diffs[:, bandidx]
            print(f"Initial banddiff shape: {banddiff.shape}")

            # this is to get the previous residuals and clean them
            if diffs_previous is not None:      ##here changed
                banddiff_previous = diffs_previous[:, bandidx]
                banddiff_previous = banddiff_previous[~np.isnan(banddiff_previous)]
                banddiff_previous = banddiff_previous[~np.isinf(banddiff_previous)]

            # Print number of valid measurements
            n_valid = np.sum(~np.isnan(banddiff) & ~np.isinf(banddiff))

            
            banddiff = banddiff[~np.isnan(banddiff)]
            banddiff = banddiff[~np.isinf(banddiff)]
            banddiff = sigma_clip(banddiff, sigma = 4.0, max_iter =2)
            print(f"Cleaned banddiff shape: {banddiff.shape}")

            if banddiff.shape[0] == 0 or np.all(np.isnan(banddiff)):
                print(f"No valid data for band {bandname}")
                continue

            if len(banddiff) <= 1:
                print(f"Warning: Not enough data points for filter {bandname} (length={len(banddiff)}), skipping...")
                continue

            if bandoffsets is not None:
                banddiff = banddiff + bandoffsets[bandname]

            # Adjust bins based on data spread
            data_range = np.percentile(banddiff, [1, 99])
            bin_width = 2 * (data_range[1] - data_range[0]) / (n_valid ** (1/3))  # Scott's rule
            n_bins = int(np.ceil((data_range[1] - data_range[0]) / bin_width))
            n_bins = min(max(n_bins, 20), 180)  # Keep bins between 20 and 180
                
            
            # Calculate statistics
            band_offset_mode = binmode(banddiff, n_bins)[0]
            band_offset = np.nanmedian(banddiff)
            band_sigma = np.nanstd(banddiff)
            #print(f"Statistics - mode: {band_offset_mode:.3f}, median: {band_offset:.3f}, std: {band_sigma:.3f}")
            
            # Create histogram
            try:
                axes[i].hist(banddiff, bins=n_bins, range=data_range, 
                           histtype='bar', lw=1.5, label='zp corrected')
                print('nbins', n_bins)
                print('data_range', data_range)
                if diffs_previous is not None: ##here changed 
                    axes[i].hist(banddiff_previous, bins=n_bins, range=data_range, 
                           histtype='bar', lw=1.5,  color='grey', alpha=0.75, label = 'original data' )
                    
                    #print the meean of the original data for each band in the plot
                    axes[i].text(0.15, 0.5, f'Δ={np.nanmedian(banddiff_previous):.3f}', va='top', 
                           ha='left', transform=axes[i].transAxes, fontsize=16)
                
                # Add vertical lines for mode and median
                axes[i].axvline(band_offset_mode, color='C1', 
                              linewidth=3, linestyle='--')
                axes[i].axvline(band_offset, color='C3', linewidth=3)
                
                # Add text annotations
                axes[i].text(0.15, 0.9, bandname, va='top', ha='left', 
                           transform=axes[i].transAxes, fontsize=16)
                axes[i].text(0.15, 0.77, f'μ={band_offset:.3f}', va='top', 
                           ha='left', transform=axes[i].transAxes, fontsize=16)
                axes[i].text(0.15, 0.64, f'σ={band_sigma:.3f}', va='top', 
                           ha='left', transform=axes[i].transAxes, fontsize=16)
                
                
                # Set x-axis limits based on data spread with padding
                padding = (data_range[1] - data_range[0]) * 0.1
                axes[i].set_xlim(data_range[0], data_range[1])

                #remove the y axis labels
                if i % 3 != 0:
                    axes[i].tick_params(labelleft=False)
                
                
                
                # Handle axis labels
                if survey == 'cosmos' and i % 4 != 0:
                    axes[i].tick_params(labelleft=False)
                
                if survey == 'sdss' and i % 3 != 0:
                    axes[i].tick_params(labelleft=False)
                # if survey == 'sdss':
                #     axes[i].set_xlabel('Residual')
                    
                print(f"Successfully plotted band {bandname}")
                
            except Exception as e:
                print(f"Error plotting band {bandname}: {e}")

        # Add legend outside the plot
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5,1.005), fontsize=16, ncol=2)


        # Add x and y labels for the entire plot
        fig.text(0.5, 0.04, 'Residuals', ha='center', fontsize=26)
        fig.text(0.0, 0.5, 'Counts', va='center', rotation='vertical', fontsize=26)
        
        # Finalize and save plot
        #fig.suptitle(f'{survey} residuals', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'{name}.pdf', dpi=300, bbox_inches='tight')
        plt.show()
        print("Plot completed successfully")
        
    except Exception as e:
        print(f"Error in plotting: {e}")
        raise

def filters(filename):
    t = Table.read(filename)
    fnu = [f for f in t.colnames if f.startswith('fnu')]
    allbands = [f[4:] for f in fnu]

    if 'cosmos' in filename:
        bands_to_plot = ['CFHT_ustar', 'HSC_g', 'HSC_r', 'HSC_i', 'HSC_z', 'HSC_y', 'SC_NB816', 'SC_B', 'SC_gp', 'SC_V', 'SC_rp', 'SC_ip', 'SC_zp', 'UVISTA_Y', 'UVISTA_J', 'UVISTA_H', 'UVISTA_Ks', 'IRAC_CH1', 'IRAC_CH2']
    else:
        bands_to_plot= allbands

    return bands_to_plot, allbands

def rename(filename, survey):
    base, ext = os.path.splitext(filename)
    if 'uncorrected' in base:
        new_base = base.replace('uncorrected', 'corrected')
        cat_new_name = new_base + ext

    #x =base.split('_')  
    x = re.split(r'[_/]', base) 
    eazy_outfile = 'temp_files/'+survey+'_specz_eazyfits'
    eazy_outfile_corr1 = 'temp_files/'+survey+'_specz_eazyfits_corrected'
    #eazy_outfile = 'temp_files/'+x[0]+'_specz_eazyfits'
    #eazy_outfile_corr1 = 'temp_files/'+x[0]+'_specz_eazyfits_corrected'

    return cat_new_name , eazy_outfile, eazy_outfile_corr1

def generate_translate_file(filename):
    print('generating translate file')
    # read csv file
    data = Table.read(filename, format='ascii.csv')
    #

def remove_galax_2mass_filts(catname, transfile):
    #read the translate file
    cat = Table.read(catname, format='ascii.csv')
    #get the 2mass filts
    twomass_filts = [f for f in cat.colnames if '2MASS' in f]
    uv_filts = [f for f in cat.colnames if 'UV' in f]
    #remove the 2mass filts from the cat
    cat.remove_columns(twomass_filts)
    cat.remove_columns(uv_filts)

    filts_to_remove = uv_filts + twomass_filts

    #read the translate file
    trans = Table.read(transfile, format='ascii.csv')
    #remove the filts from the translate file
    mask = np.array([x in np.array(filts_to_remove) for x in trans['column']])
    trans = trans[~mask]
    
    # the nir filts are Y, J, H, K
    nir_filts = ['fnu_Y', 'fnu_J', 'fnu_H', 'fnu_K']
  
    #count the number of rows that have more than 1 fnu value that is not -99 in the nir filts
    mask = np.array([
    any(cat[nir][i] != -99.0 for nir in nir_filts)
    for i in range(len(cat))])

    # Apply the mask
    cat = cat[mask]

    #get the brightest galaxies in g band
    fnu_g = cat['fnu_g']
    mag_g = fnu_to_abmag(fnu_g)
    #get the 80th percentile
    mag_g_20 = np.percentile(mag_g, 30)
    #get the galaxies that are brighter than the 80th percentile
    mask = mag_g < mag_g_20
    cat = cat[mask]


    #create the new cat and trans files
    cat_new = catname[:-4]+'_no2mass_galex.csv'
    trans_new = transfile[:-4]+'_no2mass_galex.csv'
    #write the new cat and trans files
    cat.write(cat_new, format='ascii.csv', overwrite=True)
    trans.write(trans_new, format='ascii.csv', overwrite=True)
    return cat_new, trans_new

    # now remove the 2mass & galex filts from the translate file

def main():
    survey = 'cosmos'
    cat_name = 'DATA_PROCESSING/EAZY_input/cosmos_hostphot_uncorrected_EAZY_new.csv' #my output file from specz match code
    trans_name = 'DATA_PROCESSING/EAZY_input/cosmos_eazy_translatefile_new.csv' #my output file from specz match code
    cat_new_name , eazy_outfile_test, eazy_outfile_corr1 = rename(cat_name, survey)
    filt_min =30


    #survey = 'sdss' #this is from the catalog I built
    #cat_name = 'external_files/sdss_hostphot_uncorrected_EAZY.csv' #my output file from specz match code
    #trans_name = 'external_files/sdss_eazy_translatefile.csv' #my output file from specz match code
    # cat_name = 'external_files/lowz_hostphot_uncorrected_EAZY.csv' #my output file from specz match code #final
    # trans_name = 'external_files/lowz_eazy_translatefile.csv'
    # cat_new_name, eazy_outfile_test, eazy_outfile_corr1 = rename(cat_name)
    # filt_min = 5

    #bundy et. al 2015 #used for paper
    # survey = 'bundy'
    # cat_name = 'DATA_PROCESSING/EAZY_input/pcatd_pantheon_S82_hostphot_uncorrected_EAZY.csv' #from the create_trans_files.py code
    # trans_name = 'DATA_PROCESSING/EAZY_input/pcatd_pantheon_S82_eazy_translatefile.csv' #from the create_trans_files.py code
    # cat_new_name, eazy_outfile_test, eazy_outfile_corr1 = rename(cat_name)
    # filt_min = 5

    #lowz et. al 2016
    # survey = 'lowz_sdss_ukirt'
    # cat_name = 'external_files/lowz_hostphot_uncorrected_EAZY.csv' #my output file from specz match code #final
    # trans_name = 'external_files/lowz_eazy_translatefile.csv'
    # cat_new_name, eazy_outfile_test, eazy_outfile_corr1 = rename(cat_name)
    # filt_min = 5

    #csp et. al 2021
    # survey = 'CSP'
    # cat_name = 'DATA_PROCESSING/EAZY_input/csp_hostphot_uncorrected_EAZY.csv'
    # trans_name = 'DATA_PROCESSING/EAZY_input/csp_eazy_translatefile.csv'
    # cat_new_name, eazy_outfile_test, eazy_outfile_corr1 = rename(cat_name)
    # filt_min = 5

    #sdss+hst data i collected this summer 
    # survey = 'sdss_hst'
    # cat_name = 'DATA_PROCESSING/EAZY_input/sdss_hst_hostphot_uncorrected_EAZY.csv'
    # trans_name = 'DATA_PROCESSING/EAZY_input/sdss_hst_eazy_translatefile.csv'
    # cat_new_name, eazy_outfile_test, eazy_outfile_corr1 = rename(cat_name, survey)
    # filt_min = 5




   
    #get the bands to plot and all bands
    bands_to_plot, allbands = filters(cat_name)

    if survey == 'lowz_sdss_ukirt':
        cat_name, trans_name = remove_galax_2mass_filts(cat_name, trans_name)
        bands_to_plot, allbands = filters(cat_name)
        cat_new_name, eazy_outfile_test, eazy_outfile_corr1 = rename(cat_name)
    
    
    # Initialize EAZY parameters and load data
    params = initialize_eazy_params(cat_name, trans_name, eazy_outfile_test, survey=survey)
    zp, eazy_outfile_test , data_file = fit_and_save_photoz(params, trans_name, clobber=False, pickle_file='temp_files/'+survey+'_tmp.pkl')
    #zp, eazy_outfile_test , data_file = fit_and_save_photoz(params, trans_name, clobber=False, pickle_file= 'DATA_PROCESSING/ZP_OUTPUT/'+survey+'_tmp.pkl') #force rerun
    #zp, eazy_outfile_test , data_file = fit_and_save_photoz(params, trans_name, clobber=True, pickle_file='temp_files/'+survey+'_tmp.pkl') #force rerun
    out_tbl, data_out, cat = load_data_files(eazy_outfile_test, cat_name)

    # Identify required indices
    all_cosmos_ids = cat['id']
    # filter out the bad data and keep the good quality data
    filtered_ids = filter_data(zp, out_tbl, data_out, cat, all_cosmos_ids, filt_min=filt_min, survey=survey)
    #compute residuals for the filtered data
    all_diffs = compute_residuals(zp, out_tbl, data_out, filtered_ids)

    # Calculate offsets from residuals
    bandoffsets = calculate_offsets(all_diffs, bands_to_plot, allbands)
    #plot_residual_histograms(all_diffs, bands_to_plot, np.asarray(allbands),name='images/'+survey+'_'+'hist_uncorrected', survey=survey)
    plot_residual_histograms(all_diffs, bands_to_plot, np.asarray(allbands),name='DATA_PROCESSING/ZP_OUTPUT/images/'+survey+'_'+'hist_uncorrected', survey=survey)
    ## Convert numpy.float32 values to native Python float
    bandoffsets_converted = {k: float(v) for k, v in bandoffsets.items()}

    #create a json correction file with the band offsets
    with open('DATA_PROCESSING/ZP_OUTPUT/zero_points/'+survey+'_zp_correction.json', 'w') as f:
    #with open('DATA_PROCESSING/ZP_OUTPUT/'+survey+'_zp_correction.json', 'w') as f:
        json.dump(bandoffsets_converted, f, indent=4)
    

    #iterate until the residuals approach zero and Apply photometry correction
    bandoffsets_new = bandoffsets
    bandoffsets_accumulated = bandoffsets.copy()  # Initialize accumulated offsets
    cat_new = cat
    i=0
  
    while np.nanmean(list(bandoffsets_new.values())) <= np.nanmean(list(bandoffsets.values())) and i<1:
        #apply_photometry_correction(cat_new, filtered_ids, bandoffsets_new, bands_to_plot, cat_new_name)
        print(f"\n=== Iteration {i+1} ===")

        # Apply corrections using accumulated offsets
        apply_photometry_correction(cat_new, filtered_ids, bandoffsets_new, allbands, cat_new_name)

         # EAZY fitting code
        new_params = initialize_eazy_params(cat_new_name, trans_name, eazy_outfile_corr1, survey=survey)
        #zp_corrected , eazy_outfile_corr1 , data_file = fit_and_save_photoz(new_params, trans_name, clobber=True, pickle_file='temp_files/'+survey+'_tmp_corr.pkl') #force rerun
        zp_corrected , eazy_outfile_corr1 , data_file = fit_and_save_photoz(new_params, trans_name, clobber=False, pickle_file='temp_files/'+survey+'_tmp_corr.pkl')
        #print(eazy_outfile_corr1, 'file that is being read')
        out_tbl_new, data_out_new, cat_new = load_data_files(eazy_outfile_corr1, cat_new_name)          
        all_diffs_corrected = compute_residuals(zp_corrected, out_tbl_new, data_out_new, filtered_ids)

        # Calculate offsets from residuals
        bandoffsets = bandoffsets_new
        #bandoffsets_new = calculate_offsets(all_diffs_corrected, bands_to_plot, bands_to_plot)
        bandoffsets_new = calculate_offsets(all_diffs_corrected, bands_to_plot, allbands)
        plot_residual_histograms(all_diffs_corrected, bands_to_plot, np.asarray(allbands), subset_data=True, name='images/'+survey+'_'+'hist_corrected', survey=survey)
       
        #band offsets + band offsets new'
        zp_new = {k: bandoffsets[k] + bandoffsets_new[k] for k in bandoffsets}
        #print(zp_new)

        # Add debugging prints
        print("Original bandoffsets:")
        for key in sorted(bandoffsets.keys()):
            print(f"{key}: {bandoffsets[key]}")

        print("\nNew bandoffsets:")
        for key in sorted(bandoffsets_new.keys()):
            print(f"{key}: {bandoffsets_new[key]}")

        # Update accumulated offsets
        combined = {}
        for key in bandoffsets_accumulated.keys() & bandoffsets_new.keys():
            val1 = bandoffsets_accumulated[key]
            val2 = bandoffsets_new[key]
            combined[key] = val1 + val2
            print(f"\nCombining {key}:")
            print(f"  Accumulated value: {val1}")
            print(f"  New correction: {val2}")
            print(f"  New total: {combined[key]}")
    
       
        # Update accumulated offsets inside the loop
        bandoffsets_accumulated = combined.copy()
        i+=1

    print(bandoffsets_accumulated)
    # Plot histograms of residuals
    #plot_residual_histograms(all_diffs_corrected, bands_to_plot, np.asarray(allbands), subset_data=True, name='DATA_PROCESSING/ZP_OUTPUT/images/'+survey+'_'+'hist_corrected', survey=survey)
   
   # plot the original residuals and apply the accumulated offsets in the dictionary
    #plot_residual_histograms(all_diffs, bands_to_plot, np.asarray(allbands), subset_data=True, survey=survey,bandoffsets=bandoffsets_accumulated)

    #plot the original residuals and the corrected residuals
    plot_residual_histograms(all_diffs_corrected, bands_to_plot, np.asarray(allbands), subset_data=True, survey=survey, diffs_previous=all_diffs, name='DATA_PROCESSING/ZP_OUTPUT/images/'+survey+'_'+'hist_corrected_previous')

  





    print('done')
    
if __name__ == '__main__':
    main()
