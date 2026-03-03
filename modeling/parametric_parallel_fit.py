#!/usr/bin/env python
"""
parametric_parallel_fit.py

A script that processes individual galaxy fits for parallel execution via bash script.
Based on the original prospector_gal_fit_mpi.py but modified for batch processing.
"""

import os
import filelock
os.environ["SPS_HOME"] = '/home/epadill/test_mass/fsps'

# Add this check
if not os.path.exists(os.environ["SPS_HOME"]):
    raise ValueError(f"FSPS directory not found at {os.environ['SPS_HOME']}")

import sys
import fsps
import time
import warnings
import traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
from astropy.table import Table
from prospect.utils.obsutils import fix_obs
from prospect.models.templates import TemplateLibrary, adjust_continuity_agebins
from prospect.models import SpecModel
from prospect.sources import CSPSpecBasis, FastStepBasis
from prospect.fitting import lnprobfn, fit_model
from prospect.io import write_results as writer, read_results as reader
from prospect.plotting import corner
from prospect.plotting.utils import best_sample
from prospect.models import priors


# Suppress masked array warnings
warnings.filterwarnings('ignore', category=np.ma.core.MaskedArrayFutureWarning)

# global variables
# survey = 'lowz'
# model_type = 'parametric_sfh'
# data_type = 'cleaned'

def load_data(survey, num_galaxies=None, data_type='cleaned'):
    """Load filters and catalog data based on the selected survey."""
    from sedpy import observate
    
    if survey == 'cosmos':
        cosmosbands = observate.load_filters([
            'cfht_megacam_us_9301','hsc_g','hsc_r','hsc_i','hsc_z','hsc_y',
            'subaru_suprimecam_ia484','subaru_suprimecam_ia527','subaru_suprimecam_ia624',
            'subaru_suprimecam_ia679','subaru_suprimecam_ia738','subaru_suprimecam_ia767',
            'subaru_suprimecam_B','subaru_suprimecam_V', 'subaru_suprimecam_rp', 
            'subaru_suprimecam_ip','subaru_suprimecam_zp','vista_vircam_Y',
            'vista_vircam_J','vista_vircam_H', 'vista_vircam_Ks','spitzer_irac_ch1',
            'spitzer_irac_ch2'
        ])
        if data_type == 'cleaned':
            cat_file = 'cosmos_crossmatch_zp_correction.csv' #for crossmatched data
            cat_file_original = 'cosmos_crossmatch_data.csv' #for crossmatched data
            #cat_file = 'cosmos_zp_mags.csv' #for zp corrected data on high quality data
            #cat_file_original = 'cosmos_mags.csv' #on high quality data
        else:
            cat_file = 'cosmos_crossmatch_data.csv'
            cat_file_original = 'cosmos_crossmatch_data.csv'
            #cat_file = 'cosmos_mags.csv' #on high quality data
            #cat_file_original = 'cosmos_mags.csv' #on high quality data
    
    elif survey == 'lowz':
        cosmosbands = observate.load_filters([
            'sdss_u0', 'sdss_g0', 'sdss_r0', 'sdss_i0', 'sdss_z0',
            'twomass_J', 'twomass_H', 'twomass_Ks',
            'galex_FUV', 'galex_NUV', 'ukirt_wfcam_J', 'ukirt_wfcam_H','ukirt_wfcam_K'
        ])
        if data_type == 'cleaned':
            #cat_file = 'merged_lowz_zp_correction.csv' # high quality data
            #cat_file_original = 'merged_lowz_mag.csv'
            cat_file = 's82_crossmatch_zp_corrected.csv' # crossmatched data
            cat_file_original = 's82_crossmatch_mag.csv'
        else:
            #cat_file = 'merged_lowz_mag.csv' # high quality data
            #cat_file_original = 'merged_lowz_mag.csv'
            cat_file = 's82_crossmatch_mag.csv' # crossmatched data
            cat_file_original = 's82_crossmatch_mag.csv'
    
    elif survey == 'ukwide':
        cosmosbands = observate.load_filters([
            'sdss_u0', 'sdss_g0', 'sdss_r0', 'sdss_i0', 'sdss_z0',
              'ukirt_wfcam_J', 'ukirt_wfcam_H','ukirt_wfcam_K'
        ])
        if data_type == 'cleaned':
            # cat_file = 'ukwide_s82_crossmatch_data_zp_corrected.csv' # crossmatched data
            # cat_file_original = 'ukwide_s82_crossmatch_data.csv' # crossmatched data
            #cat_file ='ukwide_s82_data_zp_corrected.csv' # all good data cleaned
            #cat_file_original = 'ukwide_s82_data.csv' # all good data original
            cat_file = 'pcatd_pantheon_S82_mag_crossmatched_zp_corrected.csv' #full + crossmatched data
            cat_file_original = 'pcatd_pantheon_S82_mag.csv' #full + crossmatched data

        else:
            # cat_file = 'ukwide_s82_crossmatch_data.csv' # crossmatched data
            # cat_file_original = 'ukwide_s82_crossmatch_data.csv'
            # cat_file = 'ukwide_s82_data.csv' # all good data cleaned
            # cat_file_original = 'ukwide_s82_data.csv' # all good data original
            cat_file = 'pcatd_pantheon_S82_mag.csv' #full + crossmatched data
            cat_file_original = 'pcatd_pantheon_S82_mag.csv' #full + crossmatched data

    # Read catalogs
    cat = Table.read(cat_file)
    cat_original = Table.read(cat_file_original)
    
    nfilts_cut = 5
    if survey != 'cosmos':
        # Filter processing for non-COSMOS data
        n_filters = [x for x in cat.colnames if "mag" in x and not x.startswith('e_')]
        # Convert "--" to NaN and create values array
        values = np.array([[float(v) if v != "--" else np.nan for v in row] for row in cat[n_filters]])

        # Filter 1: Must have at least nfil_cut valid filters
        mask_filters = np.count_nonzero(~np.isnan(values), axis=1) >= nfilts_cut
        
        #Filter 2: Must have at least one valid nir filter
        optical_filts =5
        nir_filts = len(n_filters) - optical_filts

        nir_part = values[:, -nir_filts:]
        mask_nir = np.count_nonzero(~np.isnan(nir_part), axis=1) > 0

        # Combine both filters
        mask_total = mask_filters & mask_nir 

        # Apply the mask
        cat = cat[mask_total]
        cat_original = cat_original[mask_total]
        #cat = cat[mask_filters]
        #cat_original = cat_original[mask_filters]

        # Random sampling if fraction < 1
        if num_galaxies:
            np.random.seed(42)
            n_samples = min(num_galaxies, len(cat))
            indices = np.random.choice(len(cat), size=n_samples, replace=False)
            indices = np.sort(indices)
            cat = cat[indices]
            cat_original = cat_original[indices]
    
    return cosmosbands, cat, cat_original

def prepare_obs(galaxy_row, cosmosbands):
    """Convert galaxy photometry into fluxes and create observation dictionary."""
    nfilts_cut = 5
    local_bands = cosmosbands.copy()

    filters = [col[:-3] for col in galaxy_row.colnames if "mag" in col and not col.startswith("e_")]
    
    # Remove unwanted filters
    not_in_cosmobands = ['SC_IB427','SC_IB464','SC_IB505','SC_IB574', 
                         'SC_IB709','SC_IB827','SC_NB711','SC_NB816',
                         'SC_gp','UVISTA_NB118','Y']
    filters = [f for f in filters if f not in not_in_cosmobands]
    
    # Convert magnitudes to maggies and get errors
    maggies = np.array([10**(-0.4 * galaxy_row[f"{b}mag"]) for b in filters])
    #magerr = np.array([galaxy_row[f"e_{b}mag"] for b in filters])
    magerr = np.array([galaxy_row[f"e_{b}mag"] if f"e_{b}mag" in galaxy_row.colnames 
        else galaxy_row[f"err_{b}"] for b in filters])
    magerr = (magerr * maggies / 1.086)
    
    # Flatten and create mask
    maggies = maggies.flatten()
    magerr = magerr.flatten()
    mean_val = np.nanmean(np.log10(maggies))
    std_val = np.nanstd(np.log10(maggies))
    mask = np.isnan(maggies) | (np.log10(maggies) < mean_val - 4*std_val) | (np.log10(maggies) > mean_val + 4*std_val)
    
    if (~mask).sum() < nfilts_cut:
        return None
    
    # Apply mask to BOTH maggies and magerr
    maggies = maggies[~mask]
    magerr = magerr[~mask]  # Apply same mask to errors
    local_bands = [b for i, b in enumerate(local_bands) if i < len(mask) and not mask[i]]
    
    #check if we have a redshift if valid
    
    z = galaxy_row["zsp"]
    
    #checks that z is valid otherwise uses zCMB or skips galaxy
    if z < 0:
        try:
            z = galaxy_row["zCMB"]
        except:
            print(f"No redshift found for galaxy {galaxy_row['id']}")
            #skip this galaxy
            return None

    
    obs = dict(
        wavelength=None, spectrum=None, unc=None,
        redshift=z, maggies=maggies,
        maggies_unc=magerr,  # Convert mag errors to flux errors
        filters=local_bands
    )
    obs = fix_obs(obs)
    return obs, filters, mask

def initialize_model_and_sps(obs, model_type):
    if model_type == 'parametric_sfh':
        """Initialize the model parameters and SPS object."""
        model_params = TemplateLibrary["parametric_sfh"]
        model_params.update(TemplateLibrary["nebular"])
        model_params["zred"]["init"] = obs["redshift"]
        model_params["mass"]["init"] = 1e10
        model_params["mass"]["prior"] = priors.LogUniform(mini=1e6, maxi=1e13) #new
        model_params["logzsol"]["init"] = -0.5
        model_params["logzsol"]["prior"] = priors.TopHat(mini=-2, maxi=0.8) #new
        model = SpecModel(model_params)
        sps = CSPSpecBasis(zcontinuous=1, compute_vega_mags=False)
    else:
        nbins_sfh = 5 #reduced it since we dont have too much data #10
        tuniv = 13.7
        model_params = TemplateLibrary["continuity_sfh"]
        model_params["zred"]["init"] = obs["redshift"]
        model_params["zred"]['isfree'] = False
        model_params = adjust_continuity_agebins(model_params, nbins=nbins_sfh, tuniv=tuniv)
        model_params.update(TemplateLibrary["nebular"])
        model_params["mass"]["prior"] = priors.TopHat(mini=1e8, maxi=1e12)
        model_params["logzsol"]["prior"] = priors.TopHat(mini=-2.0, maxi=0.5)
        model = SpecModel(model_params)
        sps = FastStepBasis(zcontinuous=1, compute_vega_mags=False, add_neb_emission=False) # for nonparametric SFH
        
        # # Print the structure of model_params for debugging
        # print("\nModel Parameters Configuration:")
        # for key in model_params:
        #     if isinstance(model_params[key], dict):
        #         print(f"{key}:")
        #         print(f"  isfree: {model_params[key].get('isfree', 'Not specified')}")
        #         print(f"  init: {model_params[key].get('init', 'Not specified')}")
        #         print(f"  prior: {model_params[key].get('prior', 'Not specified')}")
    
    return model, sps

def run_fit(galaxy_id, obs, model, sps, survey, data_type, model_type):
    """Run the model fitting for a single galaxy."""
    if model_type == 'parametric_sfh':
        fitting_kwargs = dict(
            nlive_init=400,
            nested_method="rwalk",
            nested_target_n_effective=8000,
            maxcall=500000,
            nested_dlogz_init=0.05,
            verbose=False,
            print_progress=False,
            print_nested_verbose=False,
            print_nested_progress=False
        )
    else:
        #code for emcee
        # nwalkers = 400 # increase from 200 for the ones that are not converging
        # niter = 1000
        # fitting_kwargs = dict(
        #     nwalkers = nwalkers,
        #     niter = niter
        # )

        #code on my laptop for nonparametric
        fitting_kwargs = dict(nlive_init=400, nested_method="rwalk", nested_target_n_effective=1000, nested_dlogz_init=0.05,
                              print_progress=False, print_nested_verbose=False, print_nested_progress=False, verbose=False)

        #simplified
        #  fitting_kwargs = dict(
        #     nlive_init=300, #400
        #     nested_method="rwalk",
        #     dynesty_bound='multi', # Use 'multi' instead of 'ellipsoid'
        #     nested_target_n_effective=2000, #8000
        #     maxcall=50000, #500000
        #     nested_dlogz_init=0.05, #0.05
        #     nested_walks=20, #48         # Increase for better sampling
        #     nested_slices=3, #5         # Add slicing for better performance
        #     verbose=True,
        #     print_progress=True,
        #     print_nested_verbose=False,
        #     print_nested_progress=False,
        # )
         

        #for testing not this will not give out out['chain']
    #     fitting_kwargs = dict(
    #     # Skip nested sampling completely
    #     do_sampling=False,  
    #     # Just do a quick optimization
    #     do_optimize=True,
    #     min_method='lm',
    #     nmin=2,  # Minimal optimization steps
    #     verbose=False
    # )
        
    try:
        output = fit_model(
            obs, model, sps,
            optimize=False, #True
            dynesty= True, #True
            lnprobfn=lnprobfn,
            noise=(None, None),
            **fitting_kwargs
        )


        #using emcee
        # output = fit_model(
        #     obs, model, sps,
        #     emcee=True,
        #     dynesty=False, #True
        #     lnprobfn=lnprobfn,
        #     noise=(None, None),
        #     **fitting_kwargs
        # )

        model_dir = os.path.join(survey, model_type, data_type, 'models')
        os.makedirs(model_dir, exist_ok=True)
        
        hfile = os.path.join(model_dir, f"mcmc_gal{str(galaxy_id)}_fit_{data_type}_{model_type}.h5")
        writer.write_hdf5(
            hfile, {},
            model, obs,
            output["sampling"][0], None,
            sps=sps,
            tsample=output["sampling"][1],
            toptimize=0.0
        )
        # writer.write_hdf5(
        #     hfile, {},
        #     model, obs,
        #     output["sampling"][0], output["optimization"][0],
        #     sps=sps,
        #     tsample=output["sampling"][1],toptimize=output["optimization"][1]
        # )
        return hfile

    # except RuntimeError as e:
    #     if "Maximum number of function calls" in str(e):
    #         print(f"Warning: MaxCall ({fitting_kwargs['maxcall']}) reached without convergence for galaxy {int(galaxy_id)}")
    #         # Handle the error (e.g., log it, skip this galaxy, etc.)
    #         return Non
    except Exception as e:
        print(f"Error in file operations for galaxy {galaxy_id}:")
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        import traceback
        traceback.print_exc()
        return None    
    

def plot_results(survey, id_gal, cat_galaxy_original, filters, mask, obs, out, out_obs, model, data_type, model_type):
    """
    Generate corner plots and SED plots. Save the figure with the galaxy ID.
    
    Returns:
        mass_median (float): Median stellar mass.
        delta_mass_unc (float): Uncertainty on the stellar mass.
        reduced_chi (float): Reduced chi-square.
    """
    if 'chain' in out:
        # nsamples, ndim = out["chain"].shape
        # cfig, axes = plt.subplots(ndim, ndim, figsize=(10, 9))
        # axes = corner.allcorner(out["chain"].T, out["theta_labels"], axes,
        #                         weights=out["weights"], color="royalblue", show_titles=True)
        # pbest = best_sample(out)
        if len(out["chain"].shape) == 3:
            # For emcee: reshape the chain for corner plot
            nwalkers, niter, ndim = out["chain"].shape
            # Use second half of chain (discard burn-in)
            flat_chain = out["chain"][:, niter//2:, :].reshape((-1, ndim))
            cfig, axes = plt.subplots(ndim, ndim, figsize=(10, 9))
            axes = corner.allcorner(flat_chain.T, out["theta_labels"], axes,
                                    color="royalblue", show_titles=True)
            # Use median as best sample
            pbest = np.median(flat_chain, axis=0)
        else:
            # Original code for dynesty
            nsamples, ndim = out["chain"].shape
            cfig, axes = plt.subplots(ndim, ndim, figsize=(10, 9))
            axes = corner.allcorner(out["chain"].T, out["theta_labels"], axes,
                                    weights=out["weights"], color="royalblue", show_titles=True)
            pbest = best_sample(out)

        corner.scatter(pbest[:, None], axes, color="firebrick", marker="o")

        
    original_data = cat_galaxy_original
    original_data_maggies = np.array([10**(-0.4 * original_data[f"{b}mag"]) for b in filters])
    original_data_magerr = np.array([
        original_data[f"e_{b}mag"] if f"e_{b}mag" in original_data.colnames 
        else original_data[f"err_{b}"] for b in filters])
    maggies_original = original_data_maggies[~mask].flatten()
    magerr_original = original_data_magerr[~mask].flatten()
    
    sfig, saxes = plt.subplots(2, 1, gridspec_kw=dict(height_ratios=[1, 4]), sharex=True)
    ax = saxes[1]
    pwave = np.array([f.wave_effective for f in out_obs["filters"]])
    
    for i, filter_obj in enumerate(out_obs["filters"]):
        color = ("b" if filter_obj.name.startswith('cfht') or filter_obj.name.startswith('sdss')
                else "m" if filter_obj.name.startswith('hsc') or filter_obj.name.startswith('ukirt')
                else "r" if filter_obj.name.startswith('subaru') or filter_obj.name.startswith('twomass')
                else "g" if filter_obj.name.startswith('vista') or filter_obj.name.startswith('galex')
                else "c" if filter_obj.name.startswith('spitzer') else "k")
        
        # Calculate uncertainties for original data
        #maggies_unc = magerr_original[i] * maggies_original[i] / 1.086
        
        # Plot the model results with their uncertainties
        # ax.errorbar(pwave[i], out_obs["maggies"][i], out_obs["maggies_unc"][i],
        #            linestyle="", marker="o", color=color)
        
        ax.errorbar(pwave[i], out_obs["maggies"][i], out_obs["maggies_unc"][i],
                   linestyle="", marker="o", color=color)
        
        # Plot the points
        ax.plot(pwave[i], out_obs["maggies"][i], linestyle="", marker="o",
                color=color, label=filter_obj.name.split("_")[0])
        
        #plot the chi by filter
        ax0 = saxes[0]
        bsed = out["bestfit"]
        chi = (out_obs["maggies"][i] - bsed["photometry"][i]) / out_obs["maggies_unc"][i]
        # n_data = len(out_obs["maggies"])
        # n_params = len(model.free_params)
        # dof = n_data - n_params
        # reduced_chi = chi2 / dof
        ax0.plot(pwave[i], chi, linestyle="", marker="o", color=color)
        
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys())
    ax.set_ylabel(r"$f_\nu$ (maggies)")
    ax.set_xlabel(r"$\lambda$ (AA)")
    ax.set_xlim(3e3, 3.6e4)
    ax.set_ylim(out_obs["maggies"].min() * 0.1, out_obs["maggies"].max() * 5)
    ax.set_yscale("log")
    
    # mass_percentiles = np.percentile(out["chain"][:, 0], [16, 50, 84])
    # mass_median = mass_percentiles[1]
    # mass_unc_minus = mass_median - mass_percentiles[0]
    # mass_unc_plus = mass_percentiles[2] - mass_median
    # delta_mass_unc = (mass_unc_plus + mass_unc_minus) / 2
    # ax.text(0.65, 0.95, f"Mass = {mass_median:.2e} M$\\odot$\n(+{mass_unc_plus:.2e}, -{mass_unc_minus:.2e})",
    #         transform=ax.transAxes, ha="left", va="top")

    # Calculate mass statistics with support for both 2D and 3D chains
    if 'chain' in out:
        if len(out["chain"].shape) == 3:
            # For emcee chains
            nwalkers, niter, ndim = out["chain"].shape
            flat_chain = out["chain"][:, niter//2:, :].reshape((-1, ndim))
            mass_percentiles = np.percentile(flat_chain[:, 0], [16, 50, 84])
        else:
            # Original code for dynesty
            mass_percentiles = np.percentile(out["chain"][:, 0], [16, 50, 84])
        
        mass_median = mass_percentiles[1]
        mass_unc_minus = mass_median - mass_percentiles[0]
        mass_unc_plus = mass_percentiles[2] - mass_median
        delta_mass_unc = (mass_unc_plus + mass_unc_minus) / 2
        ax.text(0.65, 0.95, f"Mass = {mass_median:.2e} M$\\odot$\n(+{mass_unc_plus:.2e}, -{mass_unc_minus:.2e})",
                transform=ax.transAxes, ha="left", va="top")
    
    bsed = out["bestfit"]
    chi_square = np.sum(((out_obs["maggies"] - bsed["photometry"])**2) / (out_obs["maggies_unc"]**2))
    n_data = len(out_obs["maggies"])
    n_params = len(model.free_params)
    dof = n_data - n_params
    reduced_chi = chi_square / dof
    ax.text(0.65, 0.81, f"$\\chi^2$ = {reduced_chi:.2f}", transform=ax.transAxes, ha="left", va="top")
    ax.plot(bsed["restframe_wavelengths"] * (1 + out_obs["redshift"]), bsed["spectrum"],
            color="firebrick", label="MAP sample")
    #ax.errorbar(pwave, maggies_original, magerr_original, linestyle="", marker="D",
    #            color="k", label="Original data", markersize=4)
    maggies_unc_original = magerr_original * maggies_original / 1.086
    ax.errorbar(pwave, maggies_original, maggies_unc_original, linestyle="", marker="D",
                color="k", label="Original data", markersize=4)
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys())
    ax.set_xlabel(r"$\lambda$ (AA)")
    
    ax = saxes[0]
    #chi = (out_obs["maggies"] - bsed["photometry"]) / out_obs["maggies_unc"]
    #ax.plot(pwave, chi, linestyle="", marker="o", color="k")
    ax.axhline(0, color="k", linestyle=":")
    ax.set_ylim(-2, 2)
    ax.set_ylabel(r"$\chi_{\rm best}$")
    
    plot_dir = os.path.join(survey, model_type, data_type, 'images')
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)
    sfig.savefig(os.path.join(plot_dir, f"mcmc_gal{str(id_gal)}_fit_{data_type}_{model_type}.png"), dpi=300)
    plt.close(cfig)
    plt.close(sfig)
    
    return mass_median, delta_mass_unc, reduced_chi

def save_results_safely(file_name, results_dict):
    """Save results to CSV with file locking to prevent race conditions"""
    results_df = pd.DataFrame([results_dict])
    
    # Create a lock file
    lock_file = f"{file_name}.lock"
    
    # Use file locking to safely update the CSV
    with filelock.FileLock(lock_file, timeout=60):
        if os.path.exists(file_name):
            try:
                existing_df = pd.read_csv(file_name)
                # Check if this galaxy is already in the results
                if 'objID' in existing_df.columns and results_dict['objID'] in existing_df['objID'].values:
                    # Update the existing row
                    existing_df.loc[existing_df['objID'] == results_dict['objID']] = results_df.iloc[0]
                else:
                    # Append the new row
                    existing_df = pd.concat([existing_df, results_df], ignore_index=True)
                existing_df.to_csv(file_name, index=False)
            except Exception as e:
                print(f"Error updating results file: {e}")
                # Save to a backup file if the main file is corrupted
                results_df.to_csv(f"{file_name}.{str(results_dict['objID'])}.backup", index=False)
        else:
            # Create new file
            results_df.to_csv(file_name, index=False)

# Then in your process_single_galaxy function:
# Replace the results saving code with:
def process_single_galaxy(galaxy_index, survey, model_type, data_type, cosmosbands, cat_galaxy, cat_galaxy_original):
    """Process a single galaxy given its index and data"""
    if not os.path.exists(os.path.join(survey, model_type, data_type)):
        os.makedirs(os.path.join(survey, model_type, data_type))
    try:
        galaxy_row = cat_galaxy
        if survey == 'lowz' or survey == 'ukwide':
            id_col = 'objID'
        elif survey == 'cosmos':
            id_col = '# objID'

        id_gal = galaxy_row[id_col]
        
        # Skip if already processed
        file_name = f"{survey}/{model_type}/{data_type}/gal_fits_{model_type}_{data_type}.csv"
        if os.path.exists(file_name):
            existing_df = pd.read_csv(file_name)
            if str(id_gal) in existing_df['objID'].values:
                print(f"Galaxy {str(id_gal)} already processed, skipping.")
                return 'skipped'
        
        # Process galaxy
        prepared = prepare_obs(galaxy_row, cosmosbands)
        if prepared is None:
            print(f"Skipping galaxy {str(id_gal)}: no valid photometric data")
            return None
            
        obs, filters, mask = prepared
        model, sps = initialize_model_and_sps(obs, model_type)
        
        # Run fitting
        hfile = run_fit(id_gal, obs, model, sps, survey, data_type, model_type)
        
        
        # Process results
        out, out_obs, out_model = reader.results_from(hfile)
        mass_median, delta_mass_unc, reduced_chi = plot_results(
            survey, id_gal, cat_galaxy_original, filters, mask, obs, out, out_obs, model, data_type, model_type
        )
        
        # Save results
        results_dict = {
            'objID': str(id_gal),
            'mass': mass_median,
            'delta_mass': delta_mass_unc,
            'reduced_chi': reduced_chi
        }
        save_results_safely(file_name, results_dict)
        
        print(f"Completed galaxy {str(id_gal)}")
        return results_dict
        
    except Exception as e:
        print(f"Error processing galaxy index {str(galaxy_index)}: {e}")
        print(traceback.format_exc())
        return None

def main():

    if len(sys.argv) != 2:
        print("Usage: python parametric_parallel_fit.py <galaxy_index>")
        sys.exit(1)
    
    galaxy_index = int(sys.argv[1])
    process_single_galaxy(galaxy_index)

if __name__ == "__main__":
    main()
