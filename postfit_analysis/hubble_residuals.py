import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import curve_fit
from astropy.cosmology import FlatLambdaCDM
from math import e
from scipy.special import expit
import seaborn as sns
from astropy.cosmology import Planck13
import ast
import re
from scipy import stats
import statsmodels.api as sm
from astropy.cosmology import WMAP9 as cosmo
from astropy import units as u
from scipy.integrate import quad

# Global color palette for metallicity bins
palette = {'Low Z': 'purple', 'Mid Z': 'green', 'High Z': 'orange'}
#palette = {'Low sSFR': 'purple', 'Mid sSFR': 'green', 'High sSFR': 'orange'}

# Set the default font family and size
plt.rcParams['font.family'] = 'serif'  # or 'sans-serif', 'monospace', 'fantasy', 'cursive'
plt.rcParams['font.serif'] = ['Times New Roman'] # Specify preferred serif fonts
plt.rcParams['font.size'] = 12

def merge_mass_residual_data(mass_df, residual_df):
    """
    Read and merge mass data and residual data based on name_gal and CID.
    
    Parameters
    ----------
    mass_file_path : str
        Path to the mass data file
    residual_file_path : str
        Path to the residual data file
        
    Returns
    -------
    pandas.DataFrame
        Merged DataFrame containing both mass and residual data
    """
    # # Read both datasets
    # mass_df = read_snana_data(mass_file_path)
    # residual_df = read_snana_data(residual_file_path)
    
    # Ensure the columns exist
    if 'name_gal' not in mass_df.columns:
        raise ValueError("Mass data does not contain 'name_gal' column")
    if 'CID' not in residual_df.columns:
        raise ValueError("Residual data does not contain 'CID' column")
    
    # Convert CID to string in both dataframes to ensure consistent matching
    mass_df['name_gal'] = mass_df['name_gal'].astype(str)
    residual_df['CID'] = residual_df['CID'].astype(str)

    othernames_data = pd.read_csv('external_files/all_redshifts_PVs.csv')
    othernames_data = othernames_data.rename(columns= {'SNID': 'name_gal'})
    # Merge mass_df with othernames_data to get the IAUC values
    mass_df_0 = pd.merge(
        mass_df,
        othernames_data[['IAUC', 'name_gal']],  # Select only the columns you need
        on='name_gal',  # or whatever column you're matching on
        how='left'  # 'left' keeps all rows from mass_df, even if there's no match
    )
    
    # First merge on name_gal
    merge1 = pd.merge(
        mass_df_0,
        residual_df,
        left_on='name_gal',
        right_on='CID',
        how='inner',
        suffixes=('_mass', '_residual')
    )

    # Second merge on IAUC
    merge2 = pd.merge(
        mass_df_0,
        residual_df,
        left_on='IAUC',
        right_on='CID',
        how='inner',
        suffixes=('_mass', '_residual')
    )

    # Combine the results and remove any duplicates
    merged_df = pd.concat([merge1, merge2]).drop_duplicates()
    mask = merged_df['name_gal'].duplicated()
    merged_df = merged_df[~mask]
    #column of sn_names that do not overlap 
    left_sn=mass_df[~mass_df['name_gal'].isin(merged_df['name_gal'])]
    
    # Filter HR based on the specified range
    #condition = (merged_df['HR'] > -0.25) & (merged_df['HR'] < 0.25)
    #merged_df = merged_df[condition].copy() # Use .copy() to avoid SettingWithCopyWarning
    
    return merged_df

def bin_and_calculate_stats(x_data, y_data, x_error_data, y_error_data, num_bins=None, x_range=None, ten_to_10=False, mass_cutoff=10.5, std_error=False):
    """
    Bins data by x_data such that each bin has approximately equal number of points.
    Calculates the weighted mean of x_data and the simple mean and standard error of
    the mean for y_data within each bin.

    Parameters
    ----------
    x_data : array-like
        The data to bin along (e.g., mass).
    y_data : array-like
        The data to calculate statistics for (e.g., HR).
    x_error_data : array-like
        The uncertainties for x_data, used for weighted mean of x.
    num_bins : int, optional
        Number of bins to use. The default is 4.
    x_range : tuple, optional
        (min, max) for the x-axis range. If provided, overrides min/max of x_data
        for percentile calculation, ensuring bins span a specific range.
    ten_to_10 : bool, optional
        If True, create two bins: one for x < mass_cutoff and one for x >= mass_cutoff.
    mass_cutoff : float, optional
        The cutoff value for mass when ten_to_10 is True. Default is 10.5.

    Returns
    -------
    x_means_weighted : array
        Weighted mean of x_data in each bin.
    y_means : array
        Simple mean of y_data in each bin.
    x_errs_weighted : array
        Uncertainty on the weighted mean of x_data in each bin.
    y_sems : array
        Standard Error of the Mean of y_data in each bin.
    """
    # Filter out NaNs from x_data, y_data, x_error_data to avoid issues with binning
    valid_indices = ~np.isnan(x_data) & ~np.isnan(y_data) & ~np.isnan(x_error_data)
    x_data_valid = x_data[valid_indices]
    y_data_valid = y_data[valid_indices]
    x_error_data_valid = x_error_data[valid_indices]
    y_error_data_valid = y_error_data[valid_indices]

    if len(x_data_valid) == 0:
        return np.array([]), np.array([]), np.array([]), np.array([])

    if ten_to_10:
        # Create two bins based on the mass_cutoff
        # Bin 1: x_data < mass_cutoff
        mask_lower = x_data_valid < mass_cutoff
        
        # Bin 2: x_data >= mass_cutoff
        mask_upper = x_data_valid >= mass_cutoff

        x_means_weighted = []
        y_means = []
        x_errs_weighted = []
        y_sems = []

        # Process lower bin
        if np.sum(mask_lower) > 1:
            x_in_bin = x_data_valid[mask_lower]
            y_in_bin = y_data_valid[mask_lower]
            x_error_in_bin = x_error_data_valid[mask_lower]
            y_error_in_bin = y_error_data_valid[mask_lower]

            weights = 1 / (x_error_in_bin**2+ y_error_in_bin**2)
            weights[~np.isfinite(weights)] = 0 
            
            if np.sum(weights) > 0:
                x_mean_w = np.sum(x_in_bin * weights) / np.sum(weights)
                x_err_w = 1 / np.sqrt(np.sum(weights))
            else:
                x_mean_w = np.mean(x_in_bin)
                x_err_w = np.std(x_in_bin) / np.sqrt(len(x_in_bin)) if len(x_in_bin) > 1 else np.nan

            y_mean = np.mean(y_in_bin)
            y_std = np.std(y_in_bin)
            y_sem = y_std / np.sqrt(np.sum(mask_lower))

            x_means_weighted.append(x_mean_w)
            y_means.append(y_mean)
            x_errs_weighted.append(x_err_w)
            y_sems.append(y_sem)
        else:
            x_means_weighted.append(np.nan)
            y_means.append(np.nan)
            x_errs_weighted.append(np.nan)
            y_sems.append(np.nan)
        
        # Process upper bin
        if np.sum(mask_upper) > 1:
            x_in_bin = x_data_valid[mask_upper]
            y_in_bin = y_data_valid[mask_upper]
            x_error_in_bin = x_error_data_valid[mask_upper]
            y_error_in_bin = y_error_data_valid[mask_upper]

            weights = 1 / (x_error_in_bin**2+ y_error_in_bin**2)
            weights[~np.isfinite(weights)] = 0 
            
            if np.sum(weights) > 0:
                x_mean_w = np.sum(x_in_bin * weights) / np.sum(weights)
                x_err_w = 1 / np.sqrt(np.sum(weights))
            else:
                x_mean_w = np.mean(x_in_bin)
                x_err_w = np.std(x_in_bin) / np.sqrt(len(x_in_bin)) if len(x_in_bin) > 1 else np.nan

            y_mean = np.mean(y_in_bin)
            y_std = np.std(y_in_bin)
            y_sem = y_std / np.sqrt(np.sum(mask_upper))

            x_means_weighted.append(x_mean_w)
            y_means.append(y_mean)
            x_errs_weighted.append(x_err_w)
            y_sems.append(y_sem)
        else:
            x_means_weighted.append(np.nan)
            y_means.append(np.nan)
            x_errs_weighted.append(np.nan)
            y_sems.append(np.nan)
            
        return np.array(x_means_weighted), np.array(y_means), np.array(x_errs_weighted), np.array(y_sems)

    else:
        # Determine bin edges based on quantiles of x_data
        percentiles = np.linspace(0, 100, num_bins + 1)
        if x_range is not None:
            x_data_for_bins = x_data_valid[(x_data_valid >= x_range[0]) & (x_data_valid <= x_range[1])]
            if len(x_data_for_bins) == 0:
                return np.array([]), np.array([]), np.array([]), np.array([])
            bins = np.percentile(x_data_for_bins, percentiles)
            bins[0] = x_range[0]
            bins[-1] = x_range[1]
        else:
            bins = np.percentile(x_data_valid, percentiles)
        
        # Ensure unique bins, as np.percentile can return duplicates for sparse data
        bins = np.unique(bins)
        num_bins_actual = len(bins) - 1
        if num_bins_actual <= 0:
            return np.array([]), np.array([]), np.array([]), np.array([])

        x_means_weighted = []
        y_means = []
        x_errs_weighted = []
        y_sems = []

        for i in range(num_bins_actual):
            # Get indices of data points falling into the current bin
            if i == num_bins_actual - 1: # Last bin includes the max edge
                mask = (x_data_valid >= bins[i]) & (x_data_valid <= bins[i+1])
            else:
                mask = (x_data_valid >= bins[i]) & (x_data_valid < bins[i+1])

            if np.sum(mask) > 1: # Need at least 2 points for std dev and SEM
                x_in_bin = x_data_valid[mask]
                y_in_bin = y_data_valid[mask]
                x_error_in_bin = x_error_data_valid[mask]
                y_error_in_bin = y_error_data_valid[mask]

                # Calculate weighted mean for x-data
                # Weights are 1 / (uncertainty^2)
                x_weights=  1 / (x_error_in_bin ** 2)
                y_weights = 1 / (y_error_in_bin**2)
                # Handle cases where weights might be inf if uncertainty is 0
                x_weights[~np.isfinite(x_weights)] = 0 
                y_weights[~np.isfinite(y_weights)] = 0 
                
                # Only calculate if there are finite weights
                if np.sum(x_weights) > 0:
                    x_mean_w = np.sum(x_in_bin * x_weights) / np.sum(x_weights)
                    # Uncertainty of the weighted mean is 1 / sqrt(sum of weights)
                    x_err_w = 1 / np.sqrt(np.sum(x_weights))
                else:
                    x_mean_w = np.mean(x_in_bin) # Fallback to simple mean if no valid weights
                    x_err_w = np.std(x_in_bin) / np.sqrt(len(x_in_bin)) if len(x_in_bin) > 1 else np.nan
                
                if np.sum(y_weights) > 0:
                    y_mean_w = np.sum(y_in_bin * y_weights) / np.sum(y_weights)
                    y_err_w = 1 / np.sqrt(np.sum(y_weights))
                else:
                    y_mean_w = np.mean(y_in_bin)
                    y_err_w = np.std(y_in_bin) / np.sqrt(len(y_in_bin)) if len(y_in_bin) > 1 else np.nan


                x_means_weighted.append(x_mean_w)
                y_means.append(y_mean_w)
                
                if std_error == True:
                    y_sems.append(np.std(y_in_bin) / np.sqrt(len(y_in_bin)))
                    x_errs_weighted.append(np.std(x_in_bin) / np.sqrt(len(x_in_bin)))
                else:
                    y_sems.append(y_err_w)
                    x_errs_weighted.append(x_err_w)
            else:
                # If no data or only one point in bin, append NaN
                x_means_weighted.append(np.nan)
                y_means.append(np.nan)
                x_errs_weighted.append(np.nan)
                y_sems.append(np.nan)
                
        return np.array(x_means_weighted), np.array(y_means), np.array(x_errs_weighted), np.array(y_sems)

def mu_theory(z):
        #cosmo = FlatLambdaCDM(H0=73.3, Om0=0.27)
        cosmo = FlatLambdaCDM(H0=73.5, Om0=0.334)
        #cosmo = FlatLambdaCDM(H0=70, Om0=0.334)
        dL = cosmo.luminosity_distance(z) # in Mpc
        return 5 * np.log10(dL * 1e6) - 5

def line_fit(x,m,b):
    y= m*x +b
    return y 

def line_fit_fixed_intercept(x, m):
    """Line that passes through (10.5, 0) with slope m"""
    x0 = 10.5
    y0 = 0.0  # You can change this if you want a different y-intercept
    return m*(x-x0) + y0

# def delta_mu(master_table, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, sigma_cut_error=None, model =None, subplots=False, three_d= False, z_cut_l = None, z_cut_g = None, x1_cut_l=None , x1_cut_g =None, linear_fit =True, 
#              color_cut_l = None, color_cut_g = None , sigma_cut_mean =None, Z_bin = None, sSFR_bin = None, dust2_bin = None, x1_bin = None):
def delta_mu_comparison(master_table, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, model =None, subplots=False, three_d= False, linear_fit =False, save_fig = False, show_bin_size=False):
    
    
    #only correct the low_Z sample
    #bias_mass_corrected_plot(master_table, HR, HR_unc, mass_nonparam, low_Z=False)

    
    num_bins =5        
    #rcParams['font.size']=16.0                                            

    line_fit_method = line_fit #line_fit_fixed_intercept
    p0=[0.0, 0.0]
    fig = plt.figure(figsize=(10, 6)) # Adjust figure size for side histograms
    gs = gridspec.GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], wspace=0.0, hspace=0.0) # 2x2 grid

    ax_main = fig.add_subplot(gs[1, 0]) # Main plot is now bottom-left
    ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_main) # Top histogram shares x-axis
    #ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_main) # Side histogram shares y-axis
    legend_size =18
    label_size =24
    
    
    # Main scatter plots with error bars
    ax_main.errorbar(mass_pantheon, HR, xerr=mass_pantheon_unc ,yerr=HR_unc , marker='o', color="#d73027", markersize=3, linestyle='None', alpha=0.05)
    ax_main.errorbar(mass_nonparam, HR, xerr=mass_nonparam_error,yerr= HR_unc, marker='o', color='royalblue', markersize=3, linestyle='None', alpha=0.05)

    ax_main.scatter(mass_pantheon, HR, color="#d73027", label='Pantheon+ masses', alpha=0.10)
    ax_main.scatter(mass_nonparam, HR, color='black', label='This work masses (nonparam SFH)', alpha=0.10)

    
    # Binning and overplotting mean values for Pantheon+ masses (using custom two-bin approach)
    bin_x_pantheon, bin_y_pantheon, bin_xerr_pantheon, bin_yerr_pantheon = bin_and_calculate_stats(
        mass_pantheon, HR, mass_pantheon_unc, HR_unc, ten_to_10=False, mass_cutoff=10.0, num_bins=num_bins
    )
    ax_main.errorbar(
        bin_x_pantheon, bin_y_pantheon, xerr=bin_xerr_pantheon, yerr=bin_yerr_pantheon, fmt='s', 
        color='orange', markersize=9, markeredgecolor='black', capsize=6, label='Pantheon+ binned mean'
    )

    # Binning and overplotting mean values for Prospector masses (using custom two-bin approach)
    bin_x_nonparam, bin_y_nonparam, bin_xerr_nonparam, bin_yerr_nonparam = bin_and_calculate_stats(
        mass_nonparam, HR, mass_nonparam_error, HR_unc, ten_to_10=False, mass_cutoff=10.0,num_bins=num_bins
    )
    ax_main.errorbar(
        bin_x_nonparam, bin_y_nonparam, xerr=bin_xerr_nonparam, yerr=bin_yerr_nonparam, fmt='D', 
        color='teal',markeredgecolor='black', markersize=9, capsize=6, label='This work binned mean'
    )

    if show_bin_size == True:
        percentiles = np.linspace(0, 100, num_bins + 1)
        bins = np.percentile(mass_nonparam, percentiles)
        #plot the bin edges as vertical lines
         #plot horizontal lines showing bin width at each binned y-value
        for i in range(len(bin_x_nonparam)):
            # For each bin, draw a horizontal line from left edge to right edge
            if i < len(bins) - 1:
                left_edge = bins[i]
                right_edge = bins[i+1]
                y_pos = bin_y_nonparam[i]
                ax_main.hlines(bin_y_nonparam[i], bins[i], bins[i+1],
                            color='k', alpha=0.8, linewidth=2, label='Bin width' if i == 0 else None)

                # Draw vertical caps at both ends
                cap_height = 0.01  # Adjust this to change cap size
                ax_main.vlines(left_edge, y_pos - cap_height, y_pos + cap_height,
                            color='k', alpha=0.8, linewidth=2)
                ax_main.vlines(right_edge, y_pos - cap_height, y_pos + cap_height,
                            color='k', alpha=0.8, linewidth=2)


     #fit a line through the data 
    #x = np.linspace(min(mass_nonparam), max(mass_nonparam), 100)
    x = np.linspace(8.5, 12.2, 100)

    if linear_fit == True:
        # Fit with fixed intercept at x0=10.5
        popt, pcov = curve_fit(line_fit_method, mass_pantheon, HR, sigma=HR_unc, p0=p0)
        popt1, pcov1 = curve_fit(line_fit_method, mass_nonparam, HR, sigma=HR_unc, p0=p0)
        
        # Debug: Print the data being fitted
        print(f"\n=== DELTA_MU FITTING DEBUG ===")
        print(f"Mass_pantheon length: {len(mass_pantheon)}")
        print(f"Mass_nonparam length: {len(mass_nonparam)}")
        print(f"HR length: {len(HR)}")
        print(f"Mass_pantheon range: {mass_pantheon.min():.3f} to {mass_pantheon.max():.3f}")
        print(f"Mass_nonparam range: {mass_nonparam.min():.3f} to {mass_nonparam.max():.3f}")
        print(f"HR range: {HR.min():.3f} to {HR.max():.3f}")
        print(f"Pantheon slope: {popt[0]:.6f}")
        print(f"Prospector slope: {popt1[0]:.6f}")
        
        # More detailed comparison
        print(f"\nDetailed comparison:")
        print(f"Mass_nonparam mean: {mass_nonparam.mean():.6f}")
        print(f"HR mean: {HR.mean():.6f}")
        print(f"Mass_nonparam std: {mass_nonparam.std():.6f}")
        print(f"HR std: {HR.std():.6f}")
        
        # Check for any NaN values
        print(f"NaN in mass_nonparam: {np.isnan(mass_nonparam).sum()}")
        print(f"NaN in HR: {np.isnan(HR).sum()}")
        
        print(f"Data sample (first 5):")
        for j in range(min(5, len(mass_nonparam))):
            print(f"  Mass: {mass_nonparam.iloc[j]:.3f}, HR: {HR.iloc[j]:.3f}")
        
        perr = np.sqrt(np.diag(np.array(pcov)))
        perr1 = np.sqrt(np.diag(np.array(pcov1)))
        ax_main.plot(x, line_fit_method(x, *popt), color='orange')
        ax_main.plot(x, line_fit_method(x, *popt1), color='green')
        #popt, pcov = curve_fit(line_fit, bin_x_pantheon, bin_y_pantheon, sigma= np.sqrt( bin_yerr_pantheon**2), p0=[1.0, 0.0])
        #popt1, pcov1 = curve_fit(line_fit, bin_x_nonparam, bin_y_nonparam, sigma = np.sqrt(bin_y_nonparam**2), p0=[0.0, -0.05])
         # Fill in the error
        ps1 = np.random.multivariate_normal(popt, pcov, 100) #increase t0 1000
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps1])
        lower = np.percentile(ysample,15.9,axis=0)
        upper = np.percentile(ysample,84.1,axis=0)
        ax_main.fill_between(x, upper, lower, color='orange', alpha=0.2)

        ps2 = np.random.multivariate_normal(popt1, pcov1, 100)
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps2])
        lower = np.percentile(ysample,15.9,axis=0)
        upper = np.percentile(ysample,84.1,axis=0)
        ax_main.fill_between(x, upper, lower, color='green', alpha=0.1)

        ax_main.text(8.2, -0.3, f"Pantheon+ slope: {popt[0]:.3f} $\pm$ {perr[0]:.3f}", fontsize=legend_size, verticalalignment='bottom')
        ax_main.text(8.2, -0.35, f"This work slope: {popt1[0]:.3f} $\pm$ {perr1[0]:.3f}", fontsize=legend_size, verticalalignment='bottom')
    
    else:
    
        #popt, pcov = curve_fit(delta_m, bin_x_pantheon, bin_y_pantheon, sigma= np.sqrt( bin_yerr_pantheon**2), p0= [-0.019, 10.2] )
        #popt1, pcov1 = curve_fit(delta_m, bin_x_nonparam, bin_y_nonparam, sigma = np.sqrt(bin_y_nonparam**2), p0= [-0.019, 10.0] )
        popt, pcov = curve_fit(delta_m, mass_pantheon, HR, sigma= HR_unc, p0= [-0.019, 10.2] )
        popt1, pcov1 = curve_fit(delta_m, mass_nonparam, HR, sigma = HR_unc, p0= [-0.019, 10.0] )
        perr = np.sqrt(np.diag(np.array(pcov)))
        perr1 = np.sqrt(np.diag(np.array(pcov1)))
        #ax_main.plot(x, delta_m(x, *popt), color ='white', linewidth=6, zorder=5)
        ax_main.plot(x, delta_m(x, *popt), color ='darkorange', linewidth=3, zorder=6)

        #ax_main.plot(x, delta_m(x, *popt1), color = 'white', linewidth=6, zorder= 3)
        ax_main.plot(x, delta_m(x, *popt1), color = 'green',linewidth=6, zorder= 4)

        ax_main.text(8.2, -0.3, f"Pantheon+ $\gamma$: {popt[0]:.3f} $\pm$ {perr[0]:.3f}", fontsize=legend_size, verticalalignment='bottom')
        ax_main.text(8.2, -0.35, f"This work $\gamma$: {popt1[0]:.3f} $\pm$ {perr1[0]:.3f}", fontsize=legend_size, verticalalignment='bottom')


        #print the fitted parameters
        print(f'pantheon fitted parameters: gamma: {popt[0]}, mstep: {popt[1]}')
        print(f'prospector fitted parameters: gamma: {popt1[0]}, mstep: {popt1[1]}')
        print(f'pantheon fitted parameters: gamma: {popt[0]}, mstep: {popt[1]}')
        print(f'prospector fitted parameters: gamma: {popt1[0]}, mstep: {popt1[1]}')



        # ps1 = np.random.multivariate_normal(popt, pcov, 100)
        # ysample = np.asarray([delta_m(x,*pie) for pie in ps1])
        # lower = np.percentile(ysample,15.9,axis=0)
        # upper = np.percentile(ysample,84.1,axis=0)
        # ax_main.fill_between(x, upper, lower, color='orange', alpha=0.2)

        # ps2 = np.random.multivariate_normal(popt1, pcov1, 100)
        # ysample = np.asarray([delta_m(x,*pie) for pie in ps2])
        # lower = np.percentile(ysample,15.9,axis=0)
        # upper = np.percentile(ysample,84.1,axis=0)
        # ax_main.fill_between(x, upper, lower, color='green', alpha=0.2)


    #print the slope and intercept of the best fits in the figuere
    #ax_main.text(8.2, -0.3, f"Pantheon+ slope: {popt[0]:.3f} $\pm$ {perr[0]:.3f}", fontsize=12, verticalalignment='bottom')
    #ax_main.text(8.2, -0.35, f"This work slope: {popt1[0]:.3f} $\pm$ {perr1[0]:.3f}", fontsize=12, verticalalignment='bottom')
    ax_main.axhline(0, color='darkgray', linestyle='--')
    

    # Set main plot labels and legend
    ax_main.set_xlabel(r'logM$_{host}$ [M$_{\odot}$]', fontsize=label_size)
    ax_main.set_ylabel(r'$\mu_{obs}$ -$\mu_{model}$ ', fontsize=label_size)
    ax_main.tick_params(axis='both', which='major', labelsize=18)
    ax_main.tick_params(axis='both', which='minor', labelsize=18)
    #put the liuttle ticks on the x-axis
    ax_main.minorticks_on()
    ax_main.set_xlim(8, 12.2) # Set x-limits as seen in the figure
    ax_main.set_ylim(-0.4, 0.4) # Set y-limits as seen in the figure
    ax_main.legend(fontsize=12,  loc='upper left' )



    # Top Histogram for Mass
    mass_hist_bins = np.linspace(ax_main.get_xlim()[0], ax_main.get_xlim()[1], 20) # 20 bins for example

    # Attempt to split mass for histograms based on non-NaN mass values
    mass_pantheon_hist = master_table['HOST_LOGMASS'][~np.isnan(master_table['HOST_LOGMASS'])]
    mass_nonparam_hist = np.log10(master_table['mass'][~np.isnan(master_table['mass'])])

    ax_histx.hist(mass_nonparam_hist, bins=mass_hist_bins, density=True, color='grey', alpha=0.7, histtype='stepfilled', linestyle='--', label='This work')
    ax_histx.hist(mass_pantheon_hist, bins=mass_hist_bins, density=True, color='black', alpha=0.9, histtype='step', linestyle='--',label='Pantheon +')


    print(f'mean mass for this work: {mass_nonparam_hist.mean():.3f}')
    print(f'mean mass for pantheon +: {mass_pantheon_hist.mean():.3f}')
    # Set histogram properties
    ax_histx.legend(fontsize=legend_size)
    #plt.setp(ax_histx.get_xticklabels(), visible=False)
    ax_histx.set_ylabel('Relative number', fontsize=18, labelpad=30)
    ax_histx.tick_params(axis='y', labelsize=legend_size, labelleft=False)
    ax_histx.tick_params(axis='x', bottom=False, labelbottom=False) # Remove x-axis ticks and labels
    ax_histx.set_ylim(bottom=0) # Ensure y-axis starts at 0 for relative number
    #ax_histx.set_title(r'LOG host galaxy Mass (M${\odot}$)') # Adjust this if you need sSFR

    # Side Histogram for HR
    plt.tight_layout(rect=[0, 0, 1, 0.95]) # Adjust layout to prevent overlap, leaving space for savefig

    # if sigma_cut is not None:
    #     plt.savefig(f'images/hubble_residual_plot_sigma_cut_{sigma_cut}_{model}.pdf')
    if save_fig == True:
        plt.savefig(f'POSTFIT_ANALYSIS/images/hubble_residual_plot_{model}_step.pdf')
    #plt.savefig('POSTFIT_ANALYSIS/images/mass_hist_plot.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    
    
    if subplots == True:
        fig = plt.figure(figsize=(7.5, 6)) # Adjust figure size for side histograms
        gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1], wspace=0.0, hspace=0.0) # 2x2 grid

        ax_1 = fig.add_subplot(gs[1, 0]) # Main plot is now bottom-left
        ax_2 = fig.add_subplot(gs[0, 0], sharex=ax_1) # Top histogram shares x-axis
        #ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_main) # Side histogram shares y-axis
        
        
        # Main scatter plots with error bars
        ax_1.errorbar(mass_pantheon, master_table['x1'], xerr=mass_pantheon_unc ,yerr= master_table['x1ERR'] , marker='o', color="#d73027", markersize=3, linestyle='None', alpha=0.05)
        ax_1.errorbar(mass_nonparam,  master_table['x1'], xerr=mass_nonparam_error,yerr=master_table['x1ERR'], marker='o', color='royalblue', markersize=3, linestyle='None', alpha=0.05)

        ax_1.scatter(mass_pantheon, master_table['x1'], color="#d73027", label='Pantheon+ masses', alpha=0.20)
        ax_1.scatter(mass_nonparam, master_table['x1'], color='royalblue', label='Prospector masses (param SFH)', alpha=0.20)

        ax_2.errorbar(mass_pantheon, master_table['c'], xerr=mass_pantheon_unc ,yerr= master_table['cERR'] , marker='o', color="#d73027", markersize=3, linestyle='None', alpha=0.05)
        ax_2.errorbar(mass_nonparam,  master_table['c'], xerr=mass_nonparam_error,yerr=master_table['cERR'], marker='o', color='royalblue', markersize=3, linestyle='None', alpha=0.05)

        ax_2.scatter(mass_pantheon, master_table['c'], color="#d73027", label='Pantheon +', alpha=0.20)
        ax_2.scatter(mass_nonparam, master_table['c'], color='royalblue', label='This work', alpha=0.20)

        
        # Binning and overplotting mean values for Pantheon+ masses (using custom two-bin approach)
        bin_x_pantheon, bin_y_pantheon, bin_xerr_pantheon, bin_yerr_pantheon = bin_and_calculate_stats(
            mass_pantheon, master_table['x1'], mass_pantheon_unc, master_table['x1ERR'], ten_to_10=False, mass_cutoff=10.0,
              num_bins=num_bins
        )
        ax_1.errorbar(
            bin_x_pantheon, bin_y_pantheon, xerr=bin_xerr_pantheon, yerr=bin_yerr_pantheon, fmt='s', 
            color='orange', markersize=9, markeredgecolor='black', capsize=6, label='Pantheon+ binned mean'
        )

        # Binning and overplotting mean values for Prospector masses (using custom two-bin approach)
        bin_x_nonparam, bin_y_nonparam, bin_xerr_nonparam, bin_yerr_nonparam = bin_and_calculate_stats(
            mass_nonparam,master_table['x1'], mass_nonparam_error, master_table['x1ERR'], ten_to_10=False, mass_cutoff=10.0,
            num_bins=num_bins
        )
        ax_1.errorbar(
            bin_x_nonparam, bin_y_nonparam, xerr=bin_xerr_nonparam, yerr=bin_yerr_nonparam, fmt='D', 
            color='green',markeredgecolor='blue', markersize=9, capsize=6, label='This work binned mean'
        )


         # Binning and overplotting mean values for Pantheon+ masses (using custom two-bin approach)
        bin_cx_pantheon, bin_cy_pantheon, bin_cxerr_pantheon, bin_cyerr_pantheon = bin_and_calculate_stats(
            mass_pantheon, master_table['c'], mass_pantheon_unc, master_table['cERR'], ten_to_10=False, mass_cutoff=10.0,
            num_bins=num_bins
        )
        ax_2.errorbar(
            bin_cx_pantheon, bin_cy_pantheon, xerr=bin_cxerr_pantheon, yerr=bin_cyerr_pantheon, fmt='s', 
            color='orange', markersize=9, markeredgecolor='black', capsize=6, label='Pantheon+ binned mean'
        )

        # Binning and overplotting mean values for Prospector masses (using custom two-bin approach)
        bin_cx_nonparam, bin_cy_nonparam, bin_cxerr_nonparam, bin_cyerr_nonparam = bin_and_calculate_stats(
            mass_nonparam,master_table['c'], mass_nonparam_error, master_table['cERR'], ten_to_10=False, mass_cutoff=10.0,
            num_bins=num_bins
        )
        ax_2.errorbar(
            bin_cx_nonparam, bin_cy_nonparam, xerr=bin_cxerr_nonparam, yerr=bin_cyerr_nonparam, fmt='D', 
            color='green',markeredgecolor='blue', markersize=9, capsize=6, label='This work binned mean'
        )


        #fit a line through the data 
        x = np.linspace(8.5, 12.5, 100)
        popt_c_pantheon, pcov_c_pantheon = curve_fit(line_fit_method, mass_pantheon,  master_table['c'], sigma= master_table['cERR'], p0=p0)
        popt_c_nonparm, pcov_c_noparam = curve_fit(line_fit_method, mass_nonparam,  master_table['c'],  sigma = master_table['cERR'], p0=p0)
        #popt, pcov = curve_fit(line_fit, bin_x_pantheon, bin_y_pantheon, sigma= np.sqrt( bin_yerr_pantheon**2), p0=[1.0, 0.0])
        #popt1, pcov1 = curve_fit(line_fit, bin_x_nonparam, bin_y_nonparam, sigma = np.sqrt(bin_y_nonparam**2), p0=[0.0, -0.05])
        perr_c_pantheon = np.sqrt(np.diag(np.array(pcov_c_pantheon)))
        perr_c_nonparam = np.sqrt(np.diag(np.array(pcov_c_noparam)))

        # poptc, pcovc = curve_fit(line_fit, bin_cx_pantheon, bin_cy_pantheon, sigma= np.sqrt( bin_cyerr_pantheon**2), p0=[1.0, 0.0])
        # popt1c, pcov1c = curve_fit(line_fit, bin_cx_nonparam, bin_cy_nonparam, sigma = np.sqrt(bin_cy_nonparam**2), p0=[0.0, -0.05])
        popt_x_pantheon, pcov_x_pantheon = curve_fit(line_fit_method, mass_pantheon,  master_table['x1'], sigma= master_table['cERR'], p0=p0)
        popt_x_nonparm, pcov_x_noparam = curve_fit(line_fit_method, mass_nonparam,  master_table['x1'],  sigma = master_table['cERR'], p0=p0)

        perr_x_pantheon = np.sqrt(np.diag(np.array(pcov_x_pantheon)))
        perr_x_nonparam = np.sqrt(np.diag(np.array(pcov_x_noparam)))

        #plot the best fits
        ax_1.plot(x, line_fit_method(x, *popt_x_pantheon), color= 'orange')
        ax_1.plot(x, line_fit_method(x, *popt_x_nonparm), color='green')
        ax_2.plot(x, line_fit_method(x, *popt_c_pantheon), color= 'orange')
        ax_2.plot(x, line_fit_method(x, *popt_c_nonparm), color='green')
        
        #plot the sigmoid function 
        #ax_main.plot(x, delta_m(x), color = 'green')
       

        #print the slope and intercept of the best fits in the figuere
        ax_1.text(8.2, -2.2, f"Pantheon+ slope: {popt_x_pantheon[0]:.3f} $\pm$ {perr_x_pantheon[0]:.3f}", fontsize=12, verticalalignment='bottom')
        ax_1.text(8.2, -2.8, f"This work slope: {popt_x_nonparm[0]:.3f} $\pm$ {perr_x_nonparam[0]:.3f}", fontsize=12, verticalalignment='bottom')
        ax_2.text(8.2, -0.1, f"Pantheon+ slope: {popt_c_pantheon[0]:.3f} $\pm$ {perr_c_pantheon[0]:.3f}", fontsize=12, verticalalignment='bottom')
        ax_2.text(8.2, -0.2, f"This work slope: {popt_c_nonparm[0]:.3f} $\pm$ {perr_c_nonparam[0]:.3f}", fontsize=12, verticalalignment='bottom')

        # Horizontal line at 0
        ax_1.axhline(0, color='darkgray', linestyle='--')
        ax_2.axhline(0, color='darkgray', linestyle='--')

        # Set main plot labels and legend
        ax_1.set_xlabel(r'log$_{10}$ M$_{host}$ [M$_{\odot}$]', fontsize=14)
        ax_1.set_ylabel(r'x1', fontsize=14)
        ax_1.tick_params(axis='both', which='major', labelsize=12)
        ax_1.set_xlim(8, 12.5) # Set x-limits as seen in the figure
        #ax_1.set_ylim(-0.4, 0.4) # Set y-limits as seen in the figure
        #ax_1.legend(fontsize=10,  loc='upper left' )

        ax_2.set_ylabel(r'Color', fontsize=14)
        ax_2.legend(bbox_to_anchor = (0.85, 1.27), ncol=2)
        ax_2.set_xticklabels([])  



        # Fill in the error
        ps_x_pantheon = np.random.multivariate_normal(popt_x_pantheon, pcov_x_pantheon, 100)
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps_x_pantheon])
        lower_x_pantheon = np.percentile(ysample,15.9,axis=0)
        upper_x_pantheon = np.percentile(ysample,84.1,axis=0)
        ax_1.fill_between(x, upper_x_pantheon, lower_x_pantheon, color='maroon', alpha=0.2)

        ps_x_nonparam = np.random.multivariate_normal(popt_x_nonparm, pcov_x_noparam, 100)
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps_x_nonparam])
        lower_x_nonparam = np.percentile(ysample,15.9,axis=0)
        upper_x_nonparam = np.percentile(ysample,84.1,axis=0)
        ax_1.fill_between(x, upper_x_nonparam, lower_x_nonparam, color='black', alpha=0.2)

        ps_c_pantheon = np.random.multivariate_normal(popt_c_pantheon, pcov_c_pantheon, 100)
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps_c_pantheon])
        lower_c_pantheon = np.percentile(ysample,15.9,axis=0)
        upper_c_pantheon = np.percentile(ysample,84.1,axis=0)
        ax_2.fill_between(x, upper_c_pantheon, lower_c_pantheon, color='maroon', alpha=0.2)

        ps_c_nonparam = np.random.multivariate_normal(popt_c_nonparm, pcov_c_noparam, 100)
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps_c_nonparam])
        lower_c_nonparam = np.percentile(ysample,15.9,axis=0)
        upper_c_nonparam = np.percentile(ysample,84.1,axis=0)
        ax_2.fill_between(x, upper_c_nonparam, lower_c_nonparam, color='black', alpha=0.2)


        # Side Histogram for HR
        #plt.tight_layout(rect=[0, 0, 1, 0.95])
        if save_fig == True:
            plt.savefig(f'POSTFIT_ANALYSIS/images/c_x1_relation.pdf', dpi=300, bbox_inches='tight')
            plt.show()
            plt.close()
        else:
            plt.show()
            plt.close()


    if three_d == True:
        
        mb = master_table['mB']
        z = master_table['zHD']
        abs_magnitude = abs_mag(mb,z)
        # Create jointplot with rectangular proportions
        g = sns.JointGrid(height=5, ratio=3, space=0.15)
        
        # Don't plot histograms yet - will be added after scatter plot
        # This ensures proper axis sharing 
        
        # Enable all spines for clear borders
        for spine in g.ax_joint.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
            spine.set_edgecolor('black')
        
        for spine in g.ax_marg_x.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
            spine.set_edgecolor('black')
            
        for spine in g.ax_marg_y.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
            spine.set_edgecolor('black')
        
        threshold = -19.2  # choose your threshold for absolute magnitude
        colors = np.where(abs_magnitude > threshold, "#9B59B6", "#48C9B0")  # Purple and teal
        sc = g.ax_joint.scatter(
            master_table['zHD'],
            np.log10(master_table['mass']),
            c= colors,
            s=25,             # marker size
            alpha=0.6,
            edgecolors='black',
            linewidths=0.3

        )

        # Add colorbar
        #plt.colorbar(sc, ax=g.ax_joint, label=r'$M_{B}$')
        
        mass = mass_nonparam.to_numpy()
        mass_err = mass_nonparam_error.to_numpy()
        # define bins
        bins = np.linspace(z.min(), z.max(), 10)
        digitized = np.digitize(z, bins)
        bin_centers = 0.5*(bins[1:]+bins[:-1])

        # weighted average in each bin
        bin_means = []
        bin_errors = []
        for i in range(1, len(bins)):
            mask = digitized == i
            if np.any(mask):
                w = 1/mass_err[mask]**2 if 'mass_err' in master_table else np.ones(np.sum(mask))
                mean = np.average(mass[mask], weights=w)
                err = np.sqrt(1/np.sum(w))
                bin_means.append(mean)
                bin_errors.append(err)
            else:
                bin_means.append(np.nan)
                bin_errors.append(np.nan)

        g.ax_joint.errorbar(bin_centers, bin_means, yerr=bin_errors, fmt='D', 
                           color='black', markersize=8, markeredgecolor='white', 
                           markeredgewidth=1.5, label='Binned mean', zorder=5)
        
        g.ax_joint.set_xlabel('Redshift', fontsize=16, fontweight='normal')
        g.ax_joint.set_ylabel(r'$\log_{10}(M_\mathrm{host})$', fontsize=16, fontweight='normal')
        
        # Increase tick label size
        g.ax_joint.tick_params(axis='both', which='major', labelsize=13)
        g.ax_marg_x.tick_params(axis='both', which='major', labelsize=11)
        g.ax_marg_y.tick_params(axis='both', which='major', labelsize=11)
        
        import statsmodels.api as sm
        z_cosmo, logd, coefficients_cosmo, pcov, upper, lower, z_values, log_M_typical = fit_stelar_mass_density('/Users/epadilla/OneDrive/STScI/mass-step/DATA/evol_cos_mass.txt', x_range=(z.min(), z.max()))
       
        logmass = log_M_typical

        X = sm.add_constant(z)
        wls_model = sm.WLS(mass, X, weights=1/(mass_err**2))  # weighted by inverse variance
        results = wls_model.fit()
        print(results.summary())

        # predicted line
        z_fit = np.linspace(z.min(), z.max(), 100)
        pred = results.get_prediction(sm.add_constant(z_fit))
        pred_ci = pred.conf_int(alpha=0.05)  # 95% CI
        
        mass_fit = results.predict(sm.add_constant(z_fit))

        # g.ax_joint.plot(z_fit, mass_fit, color='#2C3E50', linewidth=2.5, 
        #                label='Weighted fit', zorder=4)
        # g.ax_joint.fill_between(z_fit, pred_ci[:,0], pred_ci[:,1], 
        #                        color='#2C3E50', alpha=0.25, zorder=3)

        #do contours
        # cs = g.ax_joint.contour(master_table['zHD'], np.log10(master_table['mass']),  levels=[0.5, 0.9, 0.95], colors=['#2C3E50', '#2C3E50', '#2C3E50'], linewidths=2.5)
        # g.ax_joint.clabel(cs, inline=True, fontsize=12, fmt='%.2f')
        sns.kdeplot(
            x=master_table['zHD'], 
            y=np.log10(master_table['mass']),
            ax=g.ax_joint,
            levels=8,
            color='#696969',    # Darker gray
            linewidths=1.5,     # Thicker lines
            alpha=0.5,          # More transparent
            zorder=0, # Background
            fill=True,
            thresh=0.05,
            cmap='Greys',

        )
        
        # Add literature comparison line with different color
        # g.ax_joint.plot(z_values, np.poly1d(coefficients_cosmo)(z_values), 
        #                color='#F39C12', linewidth=2.5, linestyle='--', 
        #                label='Literature', zorder=4)
        
        # Plot literature data points on correct axes
        # g.ax_joint.scatter(z_cosmo, logd, color='#F39C12', marker='D', s=80, 
        #                   edgecolors='black', linewidths=1, alpha=0.8, zorder=4, label='Literature Data')

        # g.ax_joint.scatter(z_cosmo, logmass, color='#F39C12', marker='D', s=80, 
        #                   edgecolors='black', linewidths=1, alpha=0.8, zorder=4, label='Literature Data')
        
        # Now add marginal histograms after all main plotting is done
        g.ax_marg_x.hist(master_table['zHD'], bins=25, alpha=0.5, 
                        edgecolor='black', linewidth=1.2, color='skyblue')
        g.ax_marg_y.hist(np.log10(master_table['mass']), bins=25, alpha=0.5,
                        edgecolor='black', linewidth=1.2, orientation='horizontal', color='skyblue')
        
        # Better legend positioning and styling
        g.ax_joint.legend(loc='lower left', fontsize=12, frameon=True, 
                         fancybox=True, shadow=False, framealpha=0.95,
                         edgecolor='black', facecolor='white')
        
        # Adjust layout to prevent label cutoff and make more rectangular
        g.figure.set_size_inches(8, 6)  # Width x Height - makes it more rectangular
        plt.subplots_adjust(bottom=0.11, left=0.15, top=0.97, right=0.97)
        
        # Ensure aspect ratio is auto for rectangular plot
        g.ax_joint.set_aspect('auto')
        
        #set axis limits
        g.ax_joint.set_xlim(0,0.7)
        g.ax_joint.set_ylim(8.2,12.2)
        plt.show()
        plt.close()


        # plt.plot(z_values, np.poly1d(coefficients_cosmo)(z_values))
        # plt.fill_between(z_values, upper, lower, color='orange', alpha=0.2)

        #plt.legend()
        #plt.show()
        

    return popt, pcov, popt1, pcov1


def delta_mu(master_table, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, model =None, subplots=False, three_d= False, linear_fit =True, save_fig = False, show_bin_size=False, popt0=None, pcov0 = None):
    
    
    #only correct the low_Z sample
    #bias_mass_corrected_plot(master_table, HR, HR_unc, mass_nonparam, low_Z=False)

    
    num_bins =5        
    #rcParams['font.size']=16.0                                            

    line_fit_method = line_fit #line_fit_fixed_intercept
    p0=[0.0, 0.0]
    fig = plt.figure(figsize=(11, 6)) # Adjust figure size for side histograms
    gs = gridspec.GridSpec(2, 2, width_ratios=[4, 1], height_ratios=[1, 4], wspace=0.0, hspace=0.0) # 2x2 grid

    ax_main = fig.add_subplot(gs[1, 0]) # Main plot is now bottom-left
    ax_histx = fig.add_subplot(gs[0, 0], sharex=ax_main) # Top histogram shares x-axis
    #ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_main) # Side histogram shares y-axis
    
    
    # Main scatter plots with error bars
    #ax_main.errorbar(mass_pantheon, HR, xerr=mass_pantheon_unc ,yerr=HR_unc , marker='o', color="#d73027", markersize=3, linestyle='None', alpha=0.05)
    ax_main.errorbar(mass_nonparam, HR, xerr=mass_nonparam_error,yerr= HR_unc, marker='o', color='royalblue', markersize=3, linestyle='None', alpha=0.05)

    #ax_main.scatter(mass_pantheon, HR, color="#d73027", label='Pantheon+ masses', alpha=0.10)
    ax_main.scatter(mass_nonparam, HR, color='black', label='This work masses (nonparam SFH)', alpha=0.10, s=100)

    
    # Binning and overplotting mean values for Pantheon+ masses (using custom two-bin approach)
    bin_x_pantheon, bin_y_pantheon, bin_xerr_pantheon, bin_yerr_pantheon = bin_and_calculate_stats(
        mass_pantheon, HR, mass_pantheon_unc, HR_unc, ten_to_10=False, mass_cutoff=10.0, num_bins=num_bins
    )
    # ax_main.errorbar(
    #     bin_x_pantheon, bin_y_pantheon, xerr=bin_xerr_pantheon, yerr=bin_yerr_pantheon, fmt='s', 
    #     color='orange', markersize=9, markeredgecolor='black', capsize=6, label='Pantheon+ binned mean'
    # )

    # Binning and overplotting mean values for Prospector masses (using custom two-bin approach)
    bin_x_nonparam, bin_y_nonparam, bin_xerr_nonparam, bin_yerr_nonparam = bin_and_calculate_stats(
        mass_nonparam, HR, mass_nonparam_error, HR_unc, ten_to_10=False, mass_cutoff=10.0,num_bins=num_bins
    )
    ax_main.errorbar(
        bin_x_nonparam, bin_y_nonparam, xerr=bin_xerr_nonparam, yerr=bin_yerr_nonparam, fmt='D', 
        color='teal',markeredgecolor='black', markersize=9, capsize=6, label='This work binned mean'
    )

    if show_bin_size == True:
        percentiles = np.linspace(0, 100, num_bins + 1)
        bins = np.percentile(mass_nonparam, percentiles)
        #plot the bin edges as vertical lines
         #plot horizontal lines showing bin width at each binned y-value
        for i in range(len(bin_x_nonparam)):
            # For each bin, draw a horizontal line from left edge to right edge
            if i < len(bins) - 1:
                left_edge = bins[i]
                right_edge = bins[i+1]
                y_pos = bin_y_nonparam[i]
                ax_main.hlines(bin_y_nonparam[i], bins[i], bins[i+1],
                            color='k', alpha=0.8, linewidth=2, label='Bin width' if i == 0 else None)

                # Draw vertical caps at both ends
                cap_height = 0.01  # Adjust this to change cap size
                ax_main.vlines(left_edge, y_pos - cap_height, y_pos + cap_height,
                            color='k', alpha=0.8, linewidth=2)
                ax_main.vlines(right_edge, y_pos - cap_height, y_pos + cap_height,
                            color='k', alpha=0.8, linewidth=2)


     #fit a line through the data 
    x = np.linspace(min(mass_nonparam), max(mass_nonparam), 100)
    if linear_fit == linear_fit:
        # Fit with fixed intercept at x0=10.5
        popt, pcov = curve_fit(line_fit_method, mass_pantheon, HR, sigma=HR_unc, p0=p0)
        popt1, pcov1 = curve_fit(line_fit_method, mass_nonparam, HR, sigma=HR_unc, p0=p0)
        
        # Debug: Print the data being fitted
        print(f"\n=== DELTA_MU FITTING DEBUG ===")
        print(f"Mass_pantheon length: {len(mass_pantheon)}")
        print(f"Mass_nonparam length: {len(mass_nonparam)}")
        print(f"HR length: {len(HR)}")
        print(f"Mass_pantheon range: {mass_pantheon.min():.3f} to {mass_pantheon.max():.3f}")
        print(f"Mass_nonparam range: {mass_nonparam.min():.3f} to {mass_nonparam.max():.3f}")
        print(f"HR range: {HR.min():.3f} to {HR.max():.3f}")
        print(f"Pantheon slope: {popt[0]:.6f}")
        print(f"Prospector slope: {popt1[0]:.6f}")
        
        # More detailed comparison
        print(f"\nDetailed comparison:")
        print(f"Mass_nonparam mean: {mass_nonparam.mean():.6f}")
        print(f"HR mean: {HR.mean():.6f}")
        print(f"Mass_nonparam std: {mass_nonparam.std():.6f}")
        print(f"HR std: {HR.std():.6f}")
        
        # Check for any NaN values
        print(f"NaN in mass_nonparam: {np.isnan(mass_nonparam).sum()}")
        print(f"NaN in HR: {np.isnan(HR).sum()}")
        
        print(f"Data sample (first 5):")
        for j in range(min(5, len(mass_nonparam))):
            print(f"  Mass: {mass_nonparam.iloc[j]:.3f}, HR: {HR.iloc[j]:.3f}")
        
        perr = np.sqrt(np.diag(np.array(pcov)))
        perr1 = np.sqrt(np.diag(np.array(pcov1)))
        #ax_main.plot(x, line_fit_method(x, *popt), color='orange')
        ax_main.plot(x, line_fit_method(x, *popt1), color='green')
        #popt, pcov = curve_fit(line_fit, bin_x_pantheon, bin_y_pantheon, sigma= np.sqrt( bin_yerr_pantheon**2), p0=[1.0, 0.0])
        #popt1, pcov1 = curve_fit(line_fit, bin_x_nonparam, bin_y_nonparam, sigma = np.sqrt(bin_y_nonparam**2), p0=[0.0, -0.05])
         # Fill in the error
        ps1 = np.random.multivariate_normal(popt, pcov, 1000) #increase t0 1000
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps1])
        lower = np.percentile(ysample,15.9,axis=0)
        upper = np.percentile(ysample,84.1,axis=0)
        #ax_main.fill_between(x, upper, lower, color='orange', alpha=0.2)

        ps2 = np.random.multivariate_normal(popt1, pcov1, 100)
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps2])
        lower = np.percentile(ysample,15.9,axis=0)
        upper = np.percentile(ysample,84.1,axis=0)
        ax_main.fill_between(x, upper, lower, color='green', alpha=0.1)

        if popt0 is not None and pcov0 is not None:
            print("Fitting non lowZ sample...")
            ps2_nonlowZ = np.random.multivariate_normal(popt0, pcov0, 100)
            ysample_nonlowZ = np.asarray([line_fit_method(x,*pie) for pie in ps2_nonlowZ])
            lower_nonlowZ = np.percentile(ysample_nonlowZ,15.9,axis=0)
            upper_nonlowZ = np.percentile(ysample_nonlowZ,84.1,axis=0)
            ax_main.plot(x, line_fit_method(x, *popt0), color='orange', linewidth=3, label = r'Non lowZ (Z < -1 Z$_{\odot}$) fit')
            ax_main.fill_between(x, upper_nonlowZ, lower_nonlowZ, color='red', alpha=0.2)
            perr0 = np.sqrt(np.diag(np.array(pcov0)))
            ax_main.text(7.2, -0.35, f"Mass-step with non-low metallicity (Z < -1 $\mathrm{{Z}}_\odot$) fit: {popt0[0]:.3f} $\pm$ {perr0[0]:.3f}", 
            fontsize=14, verticalalignment='bottom', color='k')

        #ax_main.text(8.2, -0.3, f"Pantheon+ slope: {popt[0]:.3f} $\pm$ {perr[0]:.3f}", fontsize=12, verticalalignment='bottom')
        ax_main.text(7.2, -0.25, f"Mass-step slope: {popt1[0]:.3f} $\pm$ {perr1[0]:.3f}", fontsize=14, verticalalignment='bottom')
    
    else:
    
        #popt, pcov = curve_fit(delta_m, bin_x_pantheon, bin_y_pantheon, sigma= np.sqrt( bin_yerr_pantheon**2), p0= [-0.019, 10.2] )
        #popt1, pcov1 = curve_fit(delta_m, bin_x_nonparam, bin_y_nonparam, sigma = np.sqrt(bin_y_nonparam**2), p0= [-0.019, 10.0] )
        popt, pcov = curve_fit(delta_m, mass_pantheon, HR, sigma= HR_unc, p0= [-0.019, 10.2] )
        popt1, pcov1 = curve_fit(delta_m, mass_nonparam, HR, sigma = HR_unc, p0= [-0.019, 10.0] )
        perr = np.sqrt(np.diag(np.array(pcov)))
        perr1 = np.sqrt(np.diag(np.array(pcov1)))
        #ax_main.plot(x, delta_m(x, *popt), color ='white', linewidth=6, zorder=5)
        ax_main.plot(x, delta_m(x, *popt), color ='darkorange', linewidth=3, zorder=6)

        #ax_main.plot(x, delta_m(x, *popt1), color = 'white', linewidth=6, zorder= 3)
        ax_main.plot(x, delta_m(x, *popt1), color = 'green',linewidth=6, zorder= 4)

        ax_main.text(8.2, -0.3, f"Pantheon+ $\gamma$: {popt[0]:.3f} $\pm$ {perr[0]:.3f}", fontsize=12, verticalalignment='bottom')
        ax_main.text(8.2, -0.35, f"This work $\gamma$: {popt1[0]:.3f} $\pm$ {perr1[0]:.3f}", fontsize=12, verticalalignment='bottom')


        #print the fitted parameters
        print(f'pantheon fitted parameters: gamma: {popt[0]}, mstep: {popt[1]}')
        print(f'prospector fitted parameters: gamma: {popt1[0]}, mstep: {popt1[1]}')
        print(f'pantheon fitted parameters: gamma: {popt[0]}, mstep: {popt[1]}')
        print(f'prospector fitted parameters: gamma: {popt1[0]}, mstep: {popt1[1]}')



        # ps1 = np.random.multivariate_normal(popt, pcov, 100)
        # ysample = np.asarray([delta_m(x,*pie) for pie in ps1])
        # lower = np.percentile(ysample,15.9,axis=0)
        # upper = np.percentile(ysample,84.1,axis=0)
        # ax_main.fill_between(x, upper, lower, color='orange', alpha=0.2)

        # ps2 = np.random.multivariate_normal(popt1, pcov1, 100)
        # ysample = np.asarray([delta_m(x,*pie) for pie in ps2])
        # lower = np.percentile(ysample,15.9,axis=0)
        # upper = np.percentile(ysample,84.1,axis=0)
        # ax_main.fill_between(x, upper, lower, color='green', alpha=0.2)


    #print the slope and intercept of the best fits in the figuere
    #ax_main.text(8.2, -0.3, f"Pantheon+ slope: {popt[0]:.3f} $\pm$ {perr[0]:.3f}", fontsize=12, verticalalignment='bottom')
    #ax_main.text(8.2, -0.35, f"This work slope: {popt1[0]:.3f} $\pm$ {perr1[0]:.3f}", fontsize=12, verticalalignment='bottom')
    ax_main.axhline(0, color='darkgray', linestyle='--')
    

    # Set main plot labels and legend
    ax_main.set_xlabel(r'logM$_{host}$ [M$_{\odot}$]', fontsize=18)
    ax_main.set_ylabel(r'$\mu_{obs}$ -$\mu_{model}$ ', fontsize=18)
    ax_main.tick_params(axis='both', which='major', labelsize=12)
    ax_main.tick_params(axis='both', which='minor', labelsize=10)
    #put the liuttle ticks on the x-axis
    ax_main.minorticks_on()
    ax_main.set_xlim(7, 12.2) # Set x-limits as seen in the figure
    ax_main.set_ylim(-0.4, 0.4) # Set y-limits as seen in the figure
    ax_main.legend(fontsize=12,  loc='upper left' )



    # Top Histogram for Mass
    mass_hist_bins = np.linspace(ax_main.get_xlim()[0], ax_main.get_xlim()[1], 20) # 20 bins for example

    # Attempt to split mass for histograms based on non-NaN mass values
    mass_pantheon_hist = master_table['HOST_LOGMASS'][~np.isnan(master_table['HOST_LOGMASS'])]
    mass_nonparam_hist = np.log10(master_table['mass'][~np.isnan(master_table['mass'])])

    ax_histx.hist(mass_nonparam_hist, bins=mass_hist_bins, density=True, color='grey', alpha=0.7, histtype='stepfilled', linestyle='--', label='This work')
    #ax_histx.hist(mass_pantheon_hist, bins=mass_hist_bins, density=True, color='black', alpha=0.9, histtype='step', linestyle='--',label='Pantheon +')


    print(f'mean mass for this work: {mass_nonparam_hist.mean():.3f}')
    print(f'mean mass for pantheon +: {mass_pantheon_hist.mean():.3f}')
    # Set histogram properties
    ax_histx.legend()
    #plt.setp(ax_histx.get_xticklabels(), visible=False)
    ax_histx.set_ylabel('Number', fontsize=16, labelpad=30)
    ax_histx.tick_params(axis='y', labelsize=10, labelleft=False)
    ax_histx.tick_params(axis='x', bottom=False, labelbottom=False) # Remove x-axis ticks and labels
    ax_histx.set_ylim(bottom=0) # Ensure y-axis starts at 0 for relative number
    #ax_histx.set_title(r'LOG host galaxy Mass (M${\odot}$)') # Adjust this if you need sSFR

    # Side Histogram for HR
    plt.tight_layout(rect=[0, 0, 1, 0.95]) # Adjust layout to prevent overlap, leaving space for savefig

    # if sigma_cut is not None:
    #     plt.savefig(f'images/hubble_residual_plot_sigma_cut_{sigma_cut}_{model}.pdf')
    if save_fig == True:
        #plt.savefig(f'POSTFIT_ANALYSIS/images/hubble_residual_plot_{model}.pdf')
        plt.savefig(f'POSTFIT_ANALYSIS/images/hr_minus_lowz_nonpantheon.pdf', dpi=300, bbox_inches='tight')

    #plt.savefig('POSTFIT_ANALYSIS/images/mass_hist_plot.png', dpi=300, bbox_inches='tight')
    plt.show()
    plt.close()
    
    
    
    if subplots == True:
        fig = plt.figure(figsize=(7.5, 6)) # Adjust figure size for side histograms
        gs = gridspec.GridSpec(2, 1, height_ratios=[1, 1], wspace=0.0, hspace=0.0) # 2x2 grid

        ax_1 = fig.add_subplot(gs[1, 0]) # Main plot is now bottom-left
        ax_2 = fig.add_subplot(gs[0, 0], sharex=ax_1) # Top histogram shares x-axis
        #ax_histy = fig.add_subplot(gs[1, 1], sharey=ax_main) # Side histogram shares y-axis
        
        
        # Main scatter plots with error bars
        ax_1.errorbar(mass_pantheon, master_table['x1'], xerr=mass_pantheon_unc ,yerr= master_table['x1ERR'] , marker='o', color="#d73027", markersize=3, linestyle='None', alpha=0.05)
        ax_1.errorbar(mass_nonparam,  master_table['x1'], xerr=mass_nonparam_error,yerr=master_table['x1ERR'], marker='o', color='royalblue', markersize=3, linestyle='None', alpha=0.05)

        ax_1.scatter(mass_pantheon, master_table['x1'], color="#d73027", label='Pantheon+ masses', alpha=0.20)
        ax_1.scatter(mass_nonparam, master_table['x1'], color='royalblue', label='Prospector masses (param SFH)', alpha=0.20)

        ax_2.errorbar(mass_pantheon, master_table['c'], xerr=mass_pantheon_unc ,yerr= master_table['cERR'] , marker='o', color="#d73027", markersize=3, linestyle='None', alpha=0.05)
        ax_2.errorbar(mass_nonparam,  master_table['c'], xerr=mass_nonparam_error,yerr=master_table['cERR'], marker='o', color='royalblue', markersize=3, linestyle='None', alpha=0.05)

        ax_2.scatter(mass_pantheon, master_table['c'], color="#d73027", label='Pantheon +', alpha=0.20)
        ax_2.scatter(mass_nonparam, master_table['c'], color='royalblue', label='This work', alpha=0.20)

        
        # Binning and overplotting mean values for Pantheon+ masses (using custom two-bin approach)
        bin_x_pantheon, bin_y_pantheon, bin_xerr_pantheon, bin_yerr_pantheon = bin_and_calculate_stats(
            mass_pantheon, master_table['x1'], mass_pantheon_unc, master_table['x1ERR'], ten_to_10=False, mass_cutoff=10.0,
              num_bins=num_bins
        )
        ax_1.errorbar(
            bin_x_pantheon, bin_y_pantheon, xerr=bin_xerr_pantheon, yerr=bin_yerr_pantheon, fmt='s', 
            color='orange', markersize=9, markeredgecolor='black', capsize=6, label='Pantheon+ binned mean'
        )

        # Binning and overplotting mean values for Prospector masses (using custom two-bin approach)
        bin_x_nonparam, bin_y_nonparam, bin_xerr_nonparam, bin_yerr_nonparam = bin_and_calculate_stats(
            mass_nonparam,master_table['x1'], mass_nonparam_error, master_table['x1ERR'], ten_to_10=False, mass_cutoff=10.0,
            num_bins=num_bins
        )
        ax_1.errorbar(
            bin_x_nonparam, bin_y_nonparam, xerr=bin_xerr_nonparam, yerr=bin_yerr_nonparam, fmt='D', 
            color='green',markeredgecolor='blue', markersize=9, capsize=6, label='This work binned mean'
        )


         # Binning and overplotting mean values for Pantheon+ masses (using custom two-bin approach)
        bin_cx_pantheon, bin_cy_pantheon, bin_cxerr_pantheon, bin_cyerr_pantheon = bin_and_calculate_stats(
            mass_pantheon, master_table['c'], mass_pantheon_unc, master_table['cERR'], ten_to_10=False, mass_cutoff=10.0,
            num_bins=num_bins
        )
        ax_2.errorbar(
            bin_cx_pantheon, bin_cy_pantheon, xerr=bin_cxerr_pantheon, yerr=bin_cyerr_pantheon, fmt='s', 
            color='orange', markersize=9, markeredgecolor='black', capsize=6, label='Pantheon+ binned mean'
        )

        # Binning and overplotting mean values for Prospector masses (using custom two-bin approach)
        bin_cx_nonparam, bin_cy_nonparam, bin_cxerr_nonparam, bin_cyerr_nonparam = bin_and_calculate_stats(
            mass_nonparam,master_table['c'], mass_nonparam_error, master_table['cERR'], ten_to_10=False, mass_cutoff=10.0,
            num_bins=num_bins
        )
        ax_2.errorbar(
            bin_cx_nonparam, bin_cy_nonparam, xerr=bin_cxerr_nonparam, yerr=bin_cyerr_nonparam, fmt='D', 
            color='green',markeredgecolor='blue', markersize=9, capsize=6, label='This work binned mean'
        )


        #fit a line through the data 
        x = np.linspace(8.5, 12.5, 100)
        popt_c_pantheon, pcov_c_pantheon = curve_fit(line_fit_method, mass_pantheon,  master_table['c'], sigma= master_table['cERR'], p0=p0)
        popt_c_nonparm, pcov_c_noparam = curve_fit(line_fit_method, mass_nonparam,  master_table['c'],  sigma = master_table['cERR'], p0=p0)
        #popt, pcov = curve_fit(line_fit, bin_x_pantheon, bin_y_pantheon, sigma= np.sqrt( bin_yerr_pantheon**2), p0=[1.0, 0.0])
        #popt1, pcov1 = curve_fit(line_fit, bin_x_nonparam, bin_y_nonparam, sigma = np.sqrt(bin_y_nonparam**2), p0=[0.0, -0.05])
        perr_c_pantheon = np.sqrt(np.diag(np.array(pcov_c_pantheon)))
        perr_c_nonparam = np.sqrt(np.diag(np.array(pcov_c_noparam)))

        # poptc, pcovc = curve_fit(line_fit, bin_cx_pantheon, bin_cy_pantheon, sigma= np.sqrt( bin_cyerr_pantheon**2), p0=[1.0, 0.0])
        # popt1c, pcov1c = curve_fit(line_fit, bin_cx_nonparam, bin_cy_nonparam, sigma = np.sqrt(bin_cy_nonparam**2), p0=[0.0, -0.05])
        popt_x_pantheon, pcov_x_pantheon = curve_fit(line_fit_method, mass_pantheon,  master_table['x1'], sigma= master_table['cERR'], p0=p0)
        popt_x_nonparm, pcov_x_noparam = curve_fit(line_fit_method, mass_nonparam,  master_table['x1'],  sigma = master_table['cERR'], p0=p0)

        perr_x_pantheon = np.sqrt(np.diag(np.array(pcov_x_pantheon)))
        perr_x_nonparam = np.sqrt(np.diag(np.array(pcov_x_noparam)))

        #plot the best fits
        ax_1.plot(x, line_fit_method(x, *popt_x_pantheon), color= 'orange')
        ax_1.plot(x, line_fit_method(x, *popt_x_nonparm), color='green')
        ax_2.plot(x, line_fit_method(x, *popt_c_pantheon), color= 'orange')
        ax_2.plot(x, line_fit_method(x, *popt_c_nonparm), color='green')
        
        #plot the sigmoid function 
        #ax_main.plot(x, delta_m(x), color = 'green')
       

        #print the slope and intercept of the best fits in the figuere
        ax_1.text(8.2, -2.2, f"Pantheon+ slope: {popt_x_pantheon[0]:.3f} $\pm$ {perr_x_pantheon[0]:.3f}", fontsize=12, verticalalignment='bottom')
        ax_1.text(8.2, -2.8, f"This work slope: {popt_x_nonparm[0]:.3f} $\pm$ {perr_x_nonparam[0]:.3f}", fontsize=12, verticalalignment='bottom')
        ax_2.text(8.2, -0.1, f"Pantheon+ slope: {popt_c_pantheon[0]:.3f} $\pm$ {perr_c_pantheon[0]:.3f}", fontsize=12, verticalalignment='bottom')
        ax_2.text(8.2, -0.2, f"This work slope: {popt_c_nonparm[0]:.3f} $\pm$ {perr_c_nonparam[0]:.3f}", fontsize=12, verticalalignment='bottom')

        # Horizontal line at 0
        ax_1.axhline(0, color='darkgray', linestyle='--')
        ax_2.axhline(0, color='darkgray', linestyle='--')

        # Set main plot labels and legend
        ax_1.set_xlabel(r'log$_{10}$ M$_{host}$ [M$_{\odot}$]', fontsize=14)
        ax_1.set_ylabel(r'x1', fontsize=14)
        ax_1.tick_params(axis='both', which='major', labelsize=12)
        ax_1.set_xlim(8, 12.5) # Set x-limits as seen in the figure
        #ax_1.set_ylim(-0.4, 0.4) # Set y-limits as seen in the figure
        #ax_1.legend(fontsize=10,  loc='upper left' )

        ax_2.set_ylabel(r'Color', fontsize=14)
        ax_2.legend(bbox_to_anchor = (0.85, 1.27), ncol=2)
        ax_2.set_xticklabels([])  



        # Fill in the error
        ps_x_pantheon = np.random.multivariate_normal(popt_x_pantheon, pcov_x_pantheon, 100)
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps_x_pantheon])
        lower_x_pantheon = np.percentile(ysample,15.9,axis=0)
        upper_x_pantheon = np.percentile(ysample,84.1,axis=0)
        ax_1.fill_between(x, upper_x_pantheon, lower_x_pantheon, color='maroon', alpha=0.2)

        ps_x_nonparam = np.random.multivariate_normal(popt_x_nonparm, pcov_x_noparam, 100)
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps_x_nonparam])
        lower_x_nonparam = np.percentile(ysample,15.9,axis=0)
        upper_x_nonparam = np.percentile(ysample,84.1,axis=0)
        ax_1.fill_between(x, upper_x_nonparam, lower_x_nonparam, color='black', alpha=0.2)

        ps_c_pantheon = np.random.multivariate_normal(popt_c_pantheon, pcov_c_pantheon, 100)
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps_c_pantheon])
        lower_c_pantheon = np.percentile(ysample,15.9,axis=0)
        upper_c_pantheon = np.percentile(ysample,84.1,axis=0)
        ax_2.fill_between(x, upper_c_pantheon, lower_c_pantheon, color='maroon', alpha=0.2)

        ps_c_nonparam = np.random.multivariate_normal(popt_c_nonparm, pcov_c_noparam, 100)
        ysample = np.asarray([line_fit_method(x,*pie) for pie in ps_c_nonparam])
        lower_c_nonparam = np.percentile(ysample,15.9,axis=0)
        upper_c_nonparam = np.percentile(ysample,84.1,axis=0)
        ax_2.fill_between(x, upper_c_nonparam, lower_c_nonparam, color='black', alpha=0.2)


        # Side Histogram for HR
        #plt.tight_layout(rect=[0, 0, 1, 0.95])
        if save_fig == True:
            plt.savefig(f'POSTFIT_ANALYSIS/images/c_x1_relation.pdf', dpi=300, bbox_inches='tight')
            plt.show()
            plt.close()
        else:
            plt.show()
            plt.close()


    if three_d == True:
        
        mb = master_table['mB']
        z = master_table['zHD']
        abs_magnitude = abs_mag(mb,z)
        # Create jointplot with rectangular proportions
        g = sns.JointGrid(height=5, ratio=3, space=0.15)
        
        # Don't plot histograms yet - will be added after scatter plot
        # This ensures proper axis sharing 
        
        # Enable all spines for clear borders
        for spine in g.ax_joint.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
            spine.set_edgecolor('black')
        
        for spine in g.ax_marg_x.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
            spine.set_edgecolor('black')
            
        for spine in g.ax_marg_y.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.2)
            spine.set_edgecolor('black')
        
        threshold = -19.2  # choose your threshold for absolute magnitude
        colors = np.where(abs_magnitude > threshold, "#9B59B6", "#48C9B0")  # Purple and teal
        sc = g.ax_joint.scatter(
            master_table['zHD'],
            np.log10(master_table['mass']),
            c= colors,
            s=25,             # marker size
            alpha=0.6,
            edgecolors='black',
            linewidths=0.3

        )

        # Add colorbar
        #plt.colorbar(sc, ax=g.ax_joint, label=r'$M_{B}$')
        
        mass = mass_nonparam.to_numpy()
        mass_err = mass_nonparam_error.to_numpy()
        # define bins
        bins = np.linspace(z.min(), z.max(), 10)
        digitized = np.digitize(z, bins)
        bin_centers = 0.5*(bins[1:]+bins[:-1])

        # weighted average in each bin
        bin_means = []
        bin_errors = []
        for i in range(1, len(bins)):
            mask = digitized == i
            if np.any(mask):
                w = 1/mass_err[mask]**2 if 'mass_err' in master_table else np.ones(np.sum(mask))
                mean = np.average(mass[mask], weights=w)
                err = np.sqrt(1/np.sum(w))
                bin_means.append(mean)
                bin_errors.append(err)
            else:
                bin_means.append(np.nan)
                bin_errors.append(np.nan)

        g.ax_joint.errorbar(bin_centers, bin_means, yerr=bin_errors, fmt='D', 
                           color='black', markersize=8, markeredgecolor='white', 
                           markeredgewidth=1.5, label='Binned mean', zorder=5)
        
        g.ax_joint.set_xlabel('Redshift', fontsize=16, fontweight='normal')
        g.ax_joint.set_ylabel(r'$\log_{10}(M_\mathrm{host})$', fontsize=16, fontweight='normal')
        
        # Increase tick label size
        g.ax_joint.tick_params(axis='both', which='major', labelsize=13)
        g.ax_marg_x.tick_params(axis='both', which='major', labelsize=11)
        g.ax_marg_y.tick_params(axis='both', which='major', labelsize=11)
        
        import statsmodels.api as sm
        z_cosmo, logd, coefficients_cosmo, pcov_cosmo, upper, lower, z_values, log_M_typical = fit_stelar_mass_density('/Users/epadilla/OneDrive/STScI/mass-step/DATA/evol_cos_mass.txt', x_range=(z.min(), z.max()))
       
        logmass = log_M_typical

        X = sm.add_constant(z)
        wls_model = sm.WLS(mass, X, weights=1/(mass_err**2))  # weighted by inverse variance
        results = wls_model.fit()
        print(results.summary())

        # predicted line
        z_fit = np.linspace(z.min(), z.max(), 100)
        pred = results.get_prediction(sm.add_constant(z_fit))
        pred_ci = pred.conf_int(alpha=0.05)  # 95% CI
        
        mass_fit = results.predict(sm.add_constant(z_fit))

        # g.ax_joint.plot(z_fit, mass_fit, color='#2C3E50', linewidth=2.5, 
        #                label='Weighted fit', zorder=4)
        # g.ax_joint.fill_between(z_fit, pred_ci[:,0], pred_ci[:,1], 
        #                        color='#2C3E50', alpha=0.25, zorder=3)

        #do contours
        # cs = g.ax_joint.contour(master_table['zHD'], np.log10(master_table['mass']),  levels=[0.5, 0.9, 0.95], colors=['#2C3E50', '#2C3E50', '#2C3E50'], linewidths=2.5)
        # g.ax_joint.clabel(cs, inline=True, fontsize=12, fmt='%.2f')
        sns.kdeplot(
            x=master_table['zHD'], 
            y=np.log10(master_table['mass']),
            ax=g.ax_joint,
            levels=8,
            color='#696969',    # Darker gray
            linewidths=1.5,     # Thicker lines
            alpha=0.5,          # More transparent
            zorder=0, # Background
            fill=True,
            thresh=0.05,
            cmap='Greys',

        )
        
        # Add literature comparison line with different color
        # g.ax_joint.plot(z_values, np.poly1d(coefficients_cosmo)(z_values), 
        #                color='#F39C12', linewidth=2.5, linestyle='--', 
        #                label='Literature', zorder=4)
        
        # Plot literature data points on correct axes
        # g.ax_joint.scatter(z_cosmo, logd, color='#F39C12', marker='D', s=80, 
        #                   edgecolors='black', linewidths=1, alpha=0.8, zorder=4, label='Literature Data')

        # g.ax_joint.scatter(z_cosmo, logmass, color='#F39C12', marker='D', s=80, 
        #                   edgecolors='black', linewidths=1, alpha=0.8, zorder=4, label='Literature Data')
        
        # Now add marginal histograms after all main plotting is done
        g.ax_marg_x.hist(master_table['zHD'], bins=25, alpha=0.5, 
                        edgecolor='black', linewidth=1.2, color='skyblue')
        g.ax_marg_y.hist(np.log10(master_table['mass']), bins=25, alpha=0.5,
                        edgecolor='black', linewidth=1.2, orientation='horizontal', color='skyblue')
        
        # Better legend positioning and styling
        g.ax_joint.legend(loc='lower left', fontsize=12, frameon=True, 
                         fancybox=True, shadow=False, framealpha=0.95,
                         edgecolor='black', facecolor='white')
        
        # Adjust layout to prevent label cutoff and make more rectangular
        g.figure.set_size_inches(8, 6)  # Width x Height - makes it more rectangular
        plt.subplots_adjust(bottom=0.11, left=0.15, top=0.97, right=0.97)
        
        # Ensure aspect ratio is auto for rectangular plot
        g.ax_joint.set_aspect('auto')
        
        #set axis limits
        g.ax_joint.set_xlim(0,0.7)
        g.ax_joint.set_ylim(8.2,12.2)
        plt.show()
        plt.close()


        # plt.plot(z_values, np.poly1d(coefficients_cosmo)(z_values))
        # plt.fill_between(z_values, upper, lower, color='orange', alpha=0.2)

        #plt.legend()
        #plt.show()
        

    return popt, pcov, popt1, pcov1

def delta_m(mass, gamma, mstep):
        #gamma= 0.039 #original
        #gamma = 0.043
        #gamma = 0.0166#POPVIC et. al 2021B
        #mstep= 10.02
        #tau= 0.134 #original 
        tau= 0.01 

        #d_m = gamma*(1+ np.exp(-(mass-mstep)/tau))**-1 -gamma/2
        d_m = gamma * (expit((mass - mstep) / tau) - 0.5)

        return d_m

def HR_m_step_correction(residual_data): # D.scolnic et. al 2018
    mass = np.array(residual_data['HOST_LOGMASS'])
    try:

        residual_data['HR_new'] = residual_data['HR'] - delta_m(mass)
    except:
       print('need to find the HR')
    return residual_data

def HR_corrected(popt, pcov, uncor_data, model=None, key = 'HR_new'):
    HR = uncor_data[key]
    HR_unc = uncor_data['MU_SH0ES_ERR_DIAG']
    x = uncor_data['HOST_LOGMASS']  # Pantheon mass

    # Calculate the mean sigma (standard deviation) for nonparametric
    mean_sigma_y_nonparam = np.mean(HR)

    # Correct Pantheon HR by subtracting the fitted line
    HR_pantheon_corr = HR - line_fit(x, *popt)

    # Correct nonparametric HR by subtracting the mean sigma (if that's what you want)
    HR_nonparam_corr = HR - mean_sigma_y_nonparam

    # Add the two new columns to the data table
    uncor_data['HR_pantheon_corr'] = HR_pantheon_corr
    uncor_data['HR_nonparam_corr'] = HR_nonparam_corr

    #HR_plot(uncor_data, sigma_cut = 1.5, model=model, HR_key='HR_pantheon_corr')
    #HR_plot(uncor_data, sigma_cut = 1.5, model=model, HR_key='HR_nonparam_corr')



    return uncor_data

def cobaya_file(df, popt, pcov, output_file='my_pantheon_like.dat'):
    # Add zhel if not present (use zHD as a proxy)
    df["zhel"] = df["zHD"]
    # Rename columns
    df["zcmb"] = df["zHD"]
    df["dz"] = df["zHDERR"]
    df["dx1"] = df["x1ERR"] 
    df["color"] = df["c"]
    df["dcolor"] = df["cERR"]
    #df["dbias_m"] = line_fit(np.log10(df["mass"]), *popt)
    # Error propagation
    x = np.log10(df["mass"])
    var = (x**2 * pcov[0, 0] +       # slope variance
       pcov[1, 1] +              # intercept variance
       2 * x * pcov[0, 1])       # covariance term
    #df["dbias_m_err"] = var
    #df["dmb"] = df['mBERR'] + var #df["MU_SH0ES_ERR_DIAG"]
    #df["mag"] = df['mB'] + line_fit(np.log10(df["mass"]), *popt)  #
    df["dmb"] = np.sqrt(df['mBERR']**2 + df['biasCorErr_m_b']**2)
    df["mag"] = df['mB'] + df['biasCor_m_b']


    # Choose minimal columns
    converted = df[["CID", "zcmb", "zhel", "dmb", "mag", "dz", "x1", "dx1", "color", "dcolor"]]
    converted.columns = ["name", "zcmb", "zhel", "dmb", "mag", "dz", "x1","dx1","color", "dcolor"]

    # Save in space-separated format with header
    with open(output_file, "w") as f:
        f.write("# name zcmb zhel dmb mag dz x1 dx1 color dcolor\n")
        converted.to_csv(f, index=False, sep=" ", header=False)

  

    cov_mag = np.diag(df["dmb"] ** 2)
    np.savetxt(output_file[:-4]+"_cov_mag.txt", cov_mag, fmt="%.10e")

def uncertainty_mass_dist(master_table):
    unc_pantheon = master_table['HOST_LOGMASS_ERR']
    unc_nonparm = (master_table['mass_unc'] / master_table['mass']) / np.log(10)

    #plot the histograms of their uncertanties 
    plt.hist(unc_pantheon, label= 'pantheon optical errors', alpha=0.3, bins=30, range=(0, 1), density=True)
    plt.hist(unc_nonparm, label = 'prospector optical + nir', alpha=0.3, bins=30, range=(0, 1), density=True)
    plt.xlabel(r'M$_{host}$ Uncertainty [M$_{\odot}$]')
    plt.ylabel('Counts')
    plt.xlim(0,0.5)
    plt.legend()
    plt.show()

def sigma_M(m_b_err, z, z_err):
    cosmo = FlatLambdaCDM(H0=73.5, Om0=0.334)
    dL = cosmo.luminosity_distance(z) # Mpc
    # numerical derivative of dL wrt z
    dz = 1e-4
    dL_plus = cosmo.luminosity_distance(z + dz)
    dL_minus = cosmo.luminosity_distance(z - dz)
    d_dL_dz = (dL_plus - dL_minus)/(2*dz)
    
    dM_dz = -5/(np.log(10)) * (1/dL) * d_dL_dz
    return np.sqrt(m_b_err**2 + (dM_dz * z_err)**2)

def abs_mag(m_b,z):
    
    cosmo = FlatLambdaCDM(H0=73.5, Om0=0.334)
    dL = cosmo.luminosity_distance(z) # in Mpc
    dl_pc = dL*1E6
    M = m_b - 5*np.log10(dl_pc) +5
    return M

def compute_mu(df):
    cosmo = FlatLambdaCDM(H0=73.5, Om0=0.334)
    alpha, beta = 0.148, 3.09
    m_B = df['mB']
    m_B_err = df['mBERR']
    dl = df['CEPH_DIST']
    c, c_err = df['c'], df['cERR']
    x1, x1_err = df['x1'], df['x1ERR']
    z, z_err = df['zHD'], df['zHDERR']

    M = m_B - df['MU_SH0ES']
    
    #mu_obs = m_B + alpha * x1 - beta * c - abs_mag(m_B, z, dl)
    mu_obs = m_B + alpha * x1 - beta * c  - (-19.2 )
    #mu_obs = m_B  - (-19.26 )
    #mu_obs = m_B + alpha * x1 - beta * c  - (-19.253 )
    
    
    # propagate uncertainties correctly
    dMdz = (5/np.log(10)) * (
        (cosmo.luminosity_distance(z + 1e-4) - cosmo.luminosity_distance(z - 1e-4))
        /(2*1e-4*cosmo.luminosity_distance(z)))
    
    mu_err = np.sqrt(m_B_err**2 + (alpha * x1_err)**2 + (beta * c_err)**2 )#+ (dMdz * z_err)**2)
    return mu_obs, mu_err


def cut_df_metallicity(metallicity, z_low = -1.0, z_high = 0.0):
        if metallicity < -1.0:
            return 'Low Z'
        elif (metallicity > -1.0) & (metallicity < 0.0):
            return 'Mid Z'
        elif metallicity > 0.0:
            return 'High Z'

def cut_df_x1(x1, x_low = -1.0, x_high = 0.0):
    if x1 < x_low:
        return 'Low x1'
    elif (x1 > x_low) & (x1 < x_high):
        return 'Mid x1'
    elif x1 > x_high:
        return 'High x1'

def get_params(df, calculate= False, sigma_cut_error= None, z_cut_l = None, z_cut_g = None, x1_cut_l = None, x1_cut_g=None, 
               color_cut_l = None, color_cut_g = None, metallicity_cut_l = None, metallicity_cut_g = None, sigma_cut_mean =None, Z_bin = None, sSFR_bin = None, dust2_bin = None, x1_bin = None):

    x1 = df['x1']
    z = df['zHD']
    zerr = df['zHDERR']
    mass_pantheon = df['HOST_LOGMASS']
    mass_pantheon_unc = df['HOST_LOGMASS_ERR']
    logzsol = df['logzsol']
    c = df['c']
    mass_nonparam = np.log10(df['mass'])
    mass_nonparam_error = (df['mass_unc'] / df['mass']) / np.log(10)
    try:
        metallicity = df['logzsol'].apply(cut_df_metallicity)
        df['Z_bin'] = metallicity
    except:
        print('no metallicity')
    try:
        
        sfrs = sfr_calculation(df,  mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, model = 'nonparam')
        age = zred_to_age(df, zred=df['zHD'])
        # Plot all data at once
        #mass_errs = table['mass_unc']
        sfrs = np.array(sfrs)
        df['SFR'] = sfrs
        #mass_nonparam = np.array(mass_nonparam)
        ssfr = sfrs - mass_nonparam
        df['sSFR'] = ssfr
        df['age'] = age
        df['sSFR_bin'] = pd.qcut(df['sSFR'], q=3, labels=['Low sSFR', 'Mid sSFR', 'High sSFR'])
        df['dust2_bin'] = pd.qcut(df['dust2'], q=3, labels=['Low dust', 'Mid dust', 'High dust'])
        #df['x1_bin'] = pd.qcut(df['x1'], q=3, labels=['Low x1', 'Mid x1', 'High x1'])
        df['x1_bin'] = df['x1'].apply(cut_df_x1)
    except:
        print('no sSFR, dust2, or x1')

    if calculate == False:
        mu_obs = df['MU_SH0ES']
        mu_err = df['MU_SH0ES_ERR_DIAG']

    else :
        mu_obs, mu_err = compute_mu(df)
        
    mu_model = mu_theory(z)
    mu_plus = mu_theory(z + zerr)
    mu_minus = mu_theory(z - zerr)
    sigma_mu = 0.5 * np.abs(mu_plus - mu_minus)
    mu_err_total = np.sqrt(sigma_mu**2 + mu_err**2)

    HR = mu_obs - mu_model
    HR_unc = mu_err_total
    df['hr'] = HR
    df['hr_unc'] = HR_unc

    #mask bad data 
    mask =  (mass_pantheon >0)  & ~np.isnan(HR) & ~(mass_pantheon_unc < 0) & ~(mass_pantheon_unc >= 99.000)
    print(len(df[mask]))
    
    if sigma_cut_error is not None:
        HR_mean_unc = np.nanmean(HR_unc)
        HR_std_unc = np.nanstd(HR_unc)
        #calculate the upper and lower limits of the HR data
        HR_upper_unc = HR_mean_unc + (sigma_cut_error*HR_std_unc)#/np.sqrt(len(HR_unc))
        HR_lower_unc = HR_mean_unc - (sigma_cut_error*HR_std_unc)#/np.sqrt(len(HR_unc))
        #filter the data to only include the data within the upper and lower limit
        mask_sigma_unc = (HR_unc > HR_lower_unc) & (HR_unc < HR_upper_unc)
        print(len(df[mask_sigma_unc]))
        mask = mask & mask_sigma_unc
        print(len(df[mask]))

    if sigma_cut_mean is not None:
        HR_mean = np.nanmean(HR)
        HR_std = np.nanstd(HR)
        #calculate the upper and lower limits of the HR data
        HR_upper = HR_mean + (sigma_cut_mean*HR_std)/np.sqrt(len(HR))
        HR_lower = HR_mean - (sigma_cut_mean*HR_std)/np.sqrt(len(HR))
        #filter the data to only include the data within the upper and lower limit
        mask_sigma_mean = (HR > HR_lower) & (HR < HR_upper)
        mask = mask & mask_sigma_mean
        print(len(df[mask]))

    # redshift cut
    if z_cut_l is not None:
        mask = mask & (z < z_cut_l)
        
    if z_cut_g is not None:
        mask = mask & (z > z_cut_g)

    #stretch cut
    if x1_cut_l is not None:
        mask = mask & (x1 < x1_cut_l)

    if x1_cut_g is not None:
        mask = mask & (x1  >  x1_cut_g)

    #color cut
    if color_cut_l is not None: 
        mask = mask & (c < color_cut_l)
    
    if color_cut_g is not None: 
        mask = mask & (c > color_cut_g)

    #metallicity cut
    if metallicity_cut_l is not None:
        mask = mask & (logzsol < metallicity_cut_l)
    
    if metallicity_cut_g is not None:
        mask = mask & ( logzsol > metallicity_cut_g)

    if Z_bin is not None:
        if isinstance(Z_bin, (list, tuple)):
            # Handle multiple Z_bin values
            mask = mask & (metallicity.isin(Z_bin))
        else:
            # Handle single Z_bin value
            mask = mask & (metallicity == Z_bin)

    if sSFR_bin is not None:
        if isinstance(sSFR_bin, (list, tuple)):
            mask = mask & (df['sSFR_bin'].isin(sSFR_bin))
        else:
            mask = mask & (df['sSFR_bin'] == sSFR_bin)

    if dust2_bin is not None:
        if isinstance(dust2_bin, (list, tuple)):
            mask = mask & (df['dust2_bin'].isin(dust2_bin))
        else:
            mask = mask & (df['dust2_bin'] == dust2_bin)

    if x1_bin is not None:
        if isinstance(x1_bin, (list, tuple)):
            mask = mask & (df['x1_bin'].isin(x1_bin))
        else:
            mask = mask & (df['x1_bin'] == x1_bin)

    try:
        
        mass_nonparam_unc = (df['mass_unc'] / df['mass']) / np.log(10)
        return mu_obs[mask], mu_model[mask], HR[mask], HR_unc[mask], mass_pantheon[mask], mass_pantheon_unc[mask], mass_nonparam[mask], mass_nonparam_unc[mask], df[mask]

    except:
        return mu_obs[mask], mu_model[mask], HR[mask], HR_unc[mask], mass_pantheon[mask], mass_pantheon_unc[mask], df[mask]

def plot_scatter_binned_fit(
    ax, x, y, xerr=None, yerr=None, fit_params=None, fit_cov=None, color='black', label=None, 
    binned_color='red', fit_color='blue', alpha=0.1, x_fit_range=None, mstep_plot =False, num_bins = 4):
    
    bin_x, bin_y, bin_xerr, bin_yerr = bin_and_calculate_stats(
        x, y, xerr, yerr, ten_to_10=False, mass_cutoff=10.0, num_bins=num_bins)
    # Scatter plot
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt='o', color=color, alpha=alpha, label=label)

    if mstep_plot == True:
        popt_mstep, pcov_mstep = curve_fit(delta_m, x, y, sigma= yerr, p0=[-0.0166, 10.0])
        x_fit = np.linspace(np.nanmin(x), np.nanmax(x), 100)
        ax.plot(x_fit, delta_m(x_fit, *popt_mstep))
        print("Gamma fitted:", popt_mstep[0])

    
    # Binned means
    if bin_x is not None and bin_y is not None:
        ax.errorbar(
            bin_x, bin_y, xerr=bin_xerr, yerr=bin_yerr, fmt='s',
            color= binned_color, markersize=8, capsize=3, 
        )
    
    # Best-fit line and error band
    if fit_params is not None:
        if x_fit_range is None:
            x_fit = np.linspace(np.nanmin(x), np.nanmax(x), 100)
        else:
            x_fit = np.linspace(*x_fit_range, 100)
        y_fit = line_fit(x_fit, *fit_params)
        ax.plot(x_fit, y_fit, color=fit_color, linewidth=2)
        if fit_cov is not None:
            ps = np.random.multivariate_normal(fit_params, fit_cov, 100)
            ysample = np.asarray([line_fit(x_fit, *pie) for pie in ps])
            lower = np.percentile(ysample, 15.9, axis=0)
            upper = np.percentile(ysample, 84.1, axis=0)
            ax.fill_between(x_fit, lower, upper, color=fit_color, alpha=0.25)


    ax.set_xlim(7,12.6)
    ax.set_ylim(-0.1,0.1)
    ax.hlines(xmin = 7, xmax = 12, y = 0, ls= '-.', color = 'purple')
    sigma = np.std(y)
    ax.text(7.5, 0.2, f'$\sigma$: {sigma:.3f}')
    ax.legend()

def panthenon_results_comp(master_table, residual_data):
    mu_obs, mu_model, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_unc , master_table = get_params(master_table, calculate=True)
    mu_obs_total, mu_model_total, HR_total, HR_unc_total, mass_pantheon_total, mass_pantheon_unc_total, residual_data = get_params(residual_data, calculate=True)
   


    sigma_host_total, sigma_host   = delta_m(mu_obs_total, gamma=0.016, mstep=10.02), delta_m(mu_obs, gamma= 0.016, mstep=10.02)

    #do the bias correction 
    # residual_data['bias_correction'] = residual_data['HR_mstep_corrected'] - residual_data['biasCor_m_b']
    # master_table['bias_correction'] = master_table['HR_mstep_corrected'] - master_table['biasCor_m_b']
    residual_data['bias_correction'] =  HR_total - residual_data['biasCor_m_b'] -sigma_host_total
    master_table['bias_correction']  = HR  - master_table['biasCor_m_b'] - sigma_host


    #remove the mass-step for both the full sample and the subsample
    # residual_data['HR_mstep_corrected'] = HR_total + sigma_host_total
    # master_table['HR_mstep_corrected'] = HR + sigma_host
    residual_data['HR_mstep_corrected'] = residual_data['bias_correction'] + sigma_host_total
    master_table['HR_mstep_corrected'] = master_table['bias_correction'] + sigma_host




    #do the linear correction to the data for both the full sample and the subsample
    popt_total_raw, pcov_total_raw = curve_fit(line_fit, mass_pantheon_total, HR_total, sigma= HR_unc_total, p0=[1.0, 0.0])
    #HR_linear_correction_total = HR_corrected(popt_total_raw, pcov_total_raw, residual_data, model='nonparam', key = 'HR_mstep_corrected')


    popt_total_mstep, pcov_total_mstep = curve_fit(line_fit, mass_pantheon_total, residual_data['HR_mstep_corrected'], sigma = HR_unc_total, p0=[0.0, -0.05])
    #HR_linear_correction = HR_corrected(popt_total_mstep, pcov_total_mstep, master_table, model='nonparam', key = 'HR_mstep_corrected')

    #parameters for the biased corrected data
    popt_bias_corr, pcov_bias_corr = curve_fit(line_fit, mass_pantheon_total ,residual_data['bias_correction'] , sigma = HR_unc_total, p0=[0.0, -0.05]) 
    
    #line fit to the param data
    popt_subsample, pcov_subsample = curve_fit(line_fit, mass_pantheon, HR, sigma = HR_unc, p0=[0.0, -0.05])
    popt_nonparm, pcov_nonparm = curve_fit(line_fit, mass_nonparam, HR, sigma = HR_unc, p0=[0.0, -0.05])

    fig, axs = plt.subplots(4, figsize=(10,8), sharex=True)

    #debug 
    # Apply mask to arrays
    masses = mass_pantheon_total
    HRs = HR_total

    # Find indices for low and high mass
    low_mass_idx = masses[masses < 10].index[0]
    high_mass_idx =  masses[masses > 10].index[0]

    if low_mass_idx.any():
        idx_low = low_mass_idx
        mass_low = masses[idx_low]
        HR_low = HRs[idx_low]
        correction_low = delta_m(mass_low, gamma=0.016, mstep=10.02)
        HR_corr_low = HR_low - correction_low

        # print(
        #     f"Low mass: {mass_low:.3f}, HR before: {HR_low:.3f}, correction: {correction_low:.3f},"
        #     f"HR after: {HR_corr_low:.3f}, actual HR value after mass step: {residual_data['HR_mstep_corrected'][idx_low]},"
        #     f"slope: {popt_total[0]}, after the linear correction: {HR_linear_correction_total['HR_pantheon_corr'][idx_low]}")
        print(
            f"Low mass: {mass_low:.3f}, HR before: {HR_low:.3f}, correction: {correction_low:.3f},"
            f"HR after: {HR_corr_low:.3f}, actual HR value after mass step: {residual_data['HR_mstep_corrected'][idx_low]}")
    else:
        print("No mass < 10 found.")

    if high_mass_idx.any():
        idx_high = high_mass_idx
        mass_high = masses[idx_high]
        HR_high = HRs[idx_high]
        correction_high = delta_m(mass_high, gamma = 0.016, mstep=10.02)
        HR_corr_high = HR_high - correction_high
        
        # print(
        #     f"High mass: {mass_high:.3f}, HR before: {HR_high:.3f}, correction: {correction_high:.3f}," 
        #     f"HR after: {HR_corr_high:.3f}, actual HR value after mass step: {residual_data['HR_mstep_corrected'][idx_high]},"
        #     f"slope: {popt_total[0]}, after the linear correction: {HR_linear_correction_total['HR_pantheon_corr'][idx_high]}")
    else:
        print("No mass >= 10 found.")

    #plot all of the raw data from pantheon 
    plot_scatter_binned_fit(axs[0], mass_pantheon_total, HR_total, xerr=mass_pantheon_unc_total, yerr=HR_unc_total, color='red', binned_color='maroon', fit_color='maroon', label='Pantheon+ raw',fit_params=popt_total_raw, fit_cov=pcov_total_raw, mstep_plot=True, num_bins=10)
    #x = np.linspace(8.5, 12.5, 100)
    # axs[0].plot(x,delta_m(x), color = 'black')
    axs[0].text(11.4, 0.02, f'$m$: {popt_total_raw[0]:.3f}')

    #plot the pantheon after mstep correction 
    plot_scatter_binned_fit(axs[1], mass_pantheon_total, residual_data['HR_mstep_corrected'], xerr=mass_pantheon_unc_total, yerr=HR_unc_total, color='red', binned_color='maroon', fit_color='maroon', label='Pantheon+ mass step subtracted', fit_params=popt_total_mstep, fit_cov=pcov_total_mstep, mstep_plot=False, num_bins=10)
    axs[1].text(11.4, 0.05, f'$m$: {popt_total_mstep[0]:.3f}')
    
    #linear corrected
    #plot_scatter_binned_fit(axs[2], mass_pantheon_total, HR_linear_correction_total['HR_pantheon_corr'], xerr=mass_pantheon_unc_total, yerr=HR_unc_total, color='red', binned_color='maroon', fit_color='maroon', label='Pantheon+ linear correction', fit_params=popt_total, fit_cov=pcov_total)
    
    #biase corrected
    plot_scatter_binned_fit(axs[2], mass_pantheon_total, residual_data['bias_correction'], xerr=mass_pantheon_unc_total, yerr=HR_unc_total, color='red', binned_color='maroon', fit_color='maroon', label='Pantheon+ bias subtracted', fit_params=popt_bias_corr, fit_cov=pcov_bias_corr, mstep_plot=False, num_bins=10)
    axs[2].text(11.4, 0.05, f'$m$: {popt_bias_corr[0]:.3f}')
    #popt_mstep, pcov_mstep = curve_fit(delta_m(mass_pantheon_total, residual_data['bias_correction'], sigma= HR_unc_total), p0=[0.0166])


    #plot_scatter_binned_fit(axs[3], np.log10(mass_nonparam[mask_nonparam]), HR_linear_correction['HR_pantheon_corr'][mask_nonparam], xerr=mass_nonparam_unc[mask_nonparam], yerr=HR_unc[mask_nonparam], color='salmon', binned_color='salmon', fit_color='salmon', label='Prospector + linear correction', fit_params=popt1, fit_cov=pcov1)
    #plot_scatter_binned_fit(axs[3], mass_pantheon[mask_param], HR_linear_correction['HR_pantheon_corr'][mask_param], xerr=mass_pantheon_unc[mask_param], yerr=HR_unc[mask_param], color='blue', binned_color='blue', fit_color='blue', label='Prospector + linear correction', fit_params=popt2, fit_cov=pcov2)
    plot_scatter_binned_fit(axs[3], mass_nonparam, HR, xerr=mass_nonparam_unc, yerr=HR_unc, color='teal', binned_color='teal', fit_color='teal', label='Prospector nonparam + linear correction', fit_params=popt_nonparm, fit_cov=pcov_nonparm)
    plot_scatter_binned_fit(axs[3], mass_pantheon, HR, xerr=mass_pantheon_unc, yerr=HR_unc, color='orange', binned_color='orange', fit_color='orange', label='Pantheon param + linear correction', fit_params=popt_subsample, fit_cov=pcov_subsample)
    axs[3].text(11.4, 0.05, f'$m_nonparm$: {popt_nonparm[0]:.3f}')
    axs[3].text(11.4, 0.02, f'$m_pantheon$: {popt_subsample[0]:.3f}')



    # axs[0].plot(mass_pantheon_total, HR)
    # axs[1].plot(mass_pantheon_total, residual_data['HR_mstep_corrected'])
    # axs[2].plot(mass_pantheon_total, HR_linear_correction_total['HR_pantheon_corr'])
    # axs[3].plot(mass_nonparam, HR_linear_correction['HR_pantheon_corr'])

    plt.show()

def bias_mass_corrected_plot(master_table, HR, HR_unc, mass, popt=None, pcov=None, low_Z=False):
    if low_Z == True:
        master_low_Z = master_table[master_table['Z_bin'] == 'Low Z']
        HR = master_low_Z['hr']
        HR_unc = master_low_Z['hr_unc']
        mass = np.log10(master_low_Z['mass'])
        if popt != None:
            popt = popt
            pcov = pcov
        else:
            popt,pcov = curve_fit(line_fit, mass, HR, sigma= HR_unc, p0 = [0.0, 0.0])
            #popt1, pcov1 = curve_fit(line_fit, mass_nonparam, HR, sigma=HR_unc, p0=p0)


        line_correction = line_fit(mass, *popt)
        HR_corrected = HR - line_correction 
        HR_unc_corrected = np.sqrt(HR_unc**2 + np.sqrt(pcov[0,0]))
        plt.errorbar(mass, HR, yerr=HR_unc, linestyle='None', marker='o')
        plt.errorbar(mass, HR_corrected, yerr=HR_unc, linestyle='None', marker='o')
        popt_new, pcov_new = curve_fit(line_fit,mass, HR_corrected, sigma= HR_unc)
        x = np.linspace(7,12,100)
        plt.plot(x, line_fit(x,*popt_new))
        plt.plot(x, line_fit(x,*popt))
        plt.text(8, 0.05, f'slope new: {popt_new[0]:.3f}')
        plt.text(8, 0.02, f'slope: {popt[0]:.3f}')
        plt.show()

        #put the corrected data back the original data, note that the full sample has more data than the low Z sample
        #reindex the master_table
        #master_table = master_table.reset_index(drop=True)
        for i in range(len(master_table)):
            if master_table['Z_bin'].iloc[i] == 'Low Z':
                master_table['hr'].iloc[i] = master_table['hr'].iloc[i] - line_fit(np.log10(master_table['mass'].iloc[i]), *popt)
                master_table['hr_unc'].iloc[i] = np.sqrt(master_table['hr_unc'].iloc[i]**2 + np.sqrt(pcov[0,0]))
        return master_table, master_table['hr'], master_table['hr_unc']

    else:
        line_correction = line_fit(mass, *popt)
        HR_corrected = HR - line_correction
        plt.errorbar(mass, HR_corrected, yerr=HR_unc, linestyle='None', marker='o')
        popt_new, pcov_new = curve_fit(line_fit,mass, HR_corrected, sigma= HR_unc)
        x = np.linspace(7,12,100)
        plt.plot(x, line_fit(x,*popt_new))
        plt.show()
  
def fill_in_err_region(x, popt, pcov, line_fitting):
    ps_x = np.random.multivariate_normal(popt, pcov, 100)
    ysample = np.asarray([line_fitting(x,*pie) for pie in ps_x])
    lower_x = np.percentile(ysample,15.9,axis=0)
    upper_x = np.percentile(ysample,84.1,axis=0)
    return upper_x, lower_x

def sfr_calculation(table, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, model = 'nonparam'):
    from astropy.cosmology import Planck18 as cosmo
    import astropy.units as u
    import ast



    #parametric sfh
    ages = table['tage']
    tau = table['tau']
    mass = mass_nonparam #table['mass']
    z = table['zHD']
    x1 = table['x1']
    #t = Planck13.lookback_time(z).value  
    t = cosmo.age(z).to(u.Gyr).value
    
    #calculate the agebins
    #age = zred_to_agebins(table,zred=z)
   
    # time_grid = np.linspace(0, ages, 100)  # Age grid in Gyr
    # # Normalize SFR so that the total mass formed matches 'mass'
    # dt = time_grid[1] - time_grid[0]
    # sfr = np.exp(-time_grid / tau)
    # sfr_normalized = sfr * (mass / np.sum(sfr * dt))

     ###parametric####
    if model == 'param':
        sfr = np.exp(-t / tau)
        sfr_normalized = sfr * (mass / np.sum(sfr * t))
   
    #######nonparametric sfh######
    elif model == 'nonparam':
        #get the logsfr_ratios
        logsfr_ratios = table['logsfr_ratios']
        
        # Convert string representation of arrays back to actual arrays
        if isinstance(logsfr_ratios.iloc[0], str):
            # Parse the string representation of the array
            def parse_array_string(s):
                if isinstance(s, str):
                    # Remove the outer brackets and split by comma
                    s = s.strip('[]')
                    # Extract the numeric values using regex
                    import re
                    numbers = re.findall(r'np\.float64\(([^)]+)\)', s)
                    if numbers:
                        return [float(num) for num in numbers]
                    else:
                        # Fallback: try to extract numbers directly
                        numbers = re.findall(r'-?\d+\.?\d*', s)
                        return [float(num) for num in numbers]
                return s
            
            logsfr_ratios = logsfr_ratios.apply(parse_array_string)
            # Convert to numpy arrays
            logsfr_ratios = logsfr_ratios.apply(lambda x: np.array(x) if isinstance(x, list) else x)

        # Process each galaxy individually
        #plt.figure(figsize=(10, 6))
        masses = []
        sfrs = []
        
        for i in range(len(table)):
            #reconstruct the sfr in each bin 
            # Reconstruct the SFRs in each bin
            sfrs_new = [1.0]
            for ratio in logsfr_ratios.iloc[i]:
                sfrs_new.append(sfrs_new[-1] * 10**ratio)
            sfrs_new = np.array(sfrs_new)  # Now length N_bins

            # Get the bin edges and widths
            n_bins = len(sfrs_new)
            total_age = 13.7  # Gyr
            bin_edges = np.linspace(0, total_age, n_bins + 1)  # N_bins+1 edges for N_bins
            bin_widths = np.diff(bin_edges) 

            #index of bin closer to t
            bin_centers = bin_edges[:-1] + 2.74/2 #bin_widths/2
            idx_closer_age = np.argmin(np.abs(bin_centers - t[i]))
            closer_age = bin_edges[idx_closer_age]

            # Calculate the total mass formed in each bin
            total_mass = table['mass'].iloc[i] # Mean mass from results_after
            sfrs_at_z = sfrs_new[idx_closer_age] / np.sum(sfrs_new) * total_mass  # Normalize to total mass
            
            # Collect data
            
            sfrs.append(np.log10(sfrs_at_z))

    return sfrs
    
def cut_df_metallicity(metallicity):
        if metallicity < -1.0:
            return 'Low Z'
        elif (metallicity > -1.0) & (metallicity < 0.0):
            return 'Mid Z'
        elif metallicity > 0.0:
            return 'High Z'

def cut_df_age(age):
        if age < 1.0:
            return 'Young'
        elif (age > 1.0) & (age < 7.0):
            return 'Mid Age'
        elif age > 7.0:
            return 'Old'

def sfr_mass_plot(table, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error):
   
   
    # Method 1: Standard curve_fit (only accounts for Y-errors, which we don't have)
    #popt, pcov = curve_fit(line_fit, masses, sfrs)
    popt, pcov = curve_fit(line_fit, table['sSFR'], table['x1'])

     
    #x = np.linspace(masses.min(), masses.max(),100)
    x = np.linspace(table['sSFR'].min(), table['sSFR'].max(),100)

    #to get the fitted line wifth based on the errors:
    ps1 = np.random.multivariate_normal(popt, pcov, 100)
    ysample = np.asarray([line_fit(x,*pie) for pie in ps1])
    lower = np.percentile(ysample,15.9,axis=0)
    upper = np.percentile(ysample,84.1,axis=0)
    #plt.fill_between(x, upper, lower, color='maroon', alpha=0.2)

    ssfr = table['sSFR'] - table['mass']
    fmr = FMR(table['mass'], ssfr)
    #table['metallicity'] =fmr #gas metallicity
    

    palette = {'Low Z': 'purple', 'Mid Z': 'green', 'High Z': 'orange'}
    g= sns.lmplot(data=table, x='sSFR', y='x1', hue='Z_bin',
           palette=palette, scatter_kws={'alpha':0.5}, 
           line_kws={'linewidth':2}, height=5, aspect=1.3, legend_out=False)
    # g= sns.lmplot(data=table, x='logzsol', y='x1', hue='Z_bin',
    #        palette=palette, scatter_kws={'alpha':0.5}, 
    #        line_kws={'linewidth':2}, height=5, aspect=1.3, legend_out=False)
    ax = g.ax
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)

    #plot the slopes of the best fits
    #slope, intercept, r_value, p_value, std_err = stats.linregress(table['sSFR'], table['x1'], )

    
    plt.ylabel('x1', fontsize=14)
    plt.xlabel(f'sSFR (M$_\odot$/yr)', fontsize=14)
    plt.legend()
    plt.show()
    plt.close()


    # Assign colors based on Z_bin values
    color_map = {'Low Z': 'purple', 'Mid Z': 'green', 'High Z': 'orange'}
    table['color'] = table['Z_bin'].map(color_map)

    #mu_obs, mu_model, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, master_table  = get_params(table)
    #hr = mu_obs - mu_model
    # table['hr'] = HR
    # table['hr_unc'] = HR_unc
    table['mass_nonparam'] = mass_nonparam
    table['mass_nonparam_unc'] = mass_nonparam_error
    # table['SFR'] = sfrs
    
    
    # Fix duplicate index issue by resetting index
    #table = table.reset_index(drop=True)
    
    # Create a single figure with multiple subplots
    fig, axes = plt.subplots(4,2 , figsize=(12, 9))
    
    # Flatten axes for easier indexing
    axes = axes.flatten()
    
    parameters = [ 'mass', 'x1', 'c', 'dust2', 'zHD', 'sSFR', 'age', 'logzsol']
    parameters_errs = ['mass_unc', 'x1ERR', 'cERR', 'Nan', 'zHDERR', 'Nan', 'Nan', 'Nan']
    
    names = ['$\log_{10}(M_\mathrm{host})$', 'x1', 'Color', 'Dust', 'Redshift', 'sSFR', 'age', 'logzsol']


    for i, param in enumerate(parameters):
        
        if param == 'mass':
            axes[i].scatter(np.log10(table[param]), table['hr'], c=table['color'], alpha=0.6)
            x = np.linspace(np.log10(table[param]).min(), np.log10(table[param]).max(),100)
        else:
            axes[i].scatter(table[param], table['hr'], c=table['color'], alpha=0.6)
            x = np.linspace(table[param].min(), table[param].max(),100)
    
        
        if i =='weighted_zbin':
            # Fit a weighted line per Z_bin
            for zbin, sub in table.groupby('Z_bin'):
                x_0 = sub[param].to_numpy()
                X0 = np.linspace(x_0.min(), x_0.max(), 100)
                y_0 = sub['hr'].to_numpy()
                yerr_0 = sub['hr_unc'].to_numpy()
                xerr_0 = table[parameters_errs[i]].to_numpy()
                popt_0,pcov_0 = curve_fit(line_fit, x_0,y_0, sigma=np.sqrt(yerr_0**2+xerr_0**2))
                x_upper, x_lower = fill_in_err_region(X0, popt_0, pcov_0, line_fit)
                axes[0].plot(X0, line_fit(X0, *popt_0), color= color_map[zbin])
                axes[0].fill_between(X0, x_upper, x_lower, color= color_map[zbin], alpha=0.12, edgecolor='none')
                axes[0].text(np.mean(x_0), 0.6,  f'slope:{popt_0[0]:.2f}')
            axes[0].spines['top'].set_visible(True)
            axes[0].spines['right'].set_visible(True)
            axes[0].set_ylim(-0.75,0.75)
        else:
            try:
                #popt, pcov = curve_fit(line_fit, table[param], table['hr'], sigma = np.sqrt(table[parameters_errs[i]]**2+table['hr_unc']**2), p0=[0.0, 0.0])
                if param == 'mass':
                    popt, pcov = curve_fit(line_fit, np.log10(table[param]), table['hr'], sigma = table['hr_unc']/(np.log10(table[param])*np.log(10)), p0=[0.0, 0.0])
                else:
                    popt, pcov = curve_fit(line_fit, table[param], table['hr'], sigma = table['hr_unc'], p0=[0.0, 0.0])

            except:
                print('data does not have errors in the x axis')
                if param == 'mass':
                    popt, pcov = curve_fit(line_fit, np.log10(table[param]), table['hr'], sigma=table['hr_unc']/(np.log10(table[param])*np.log(10)), p0=[0.0, 0.0])
                else:
                    popt, pcov = curve_fit(line_fit, table[param], table['hr'], sigma=table['hr_unc'], p0=[0.0, 0.0])
            
            # Debug: Print the data being fitted
            if param == 'mass':
                print(f"\n=== SFR_MASS_PLOT FITTING DEBUG ===")
                print(f"Data length: {len(table[param])}")
                print(f"Mass range: {table[param].min():.3f} to {table[param].max():.3f}")
                print(f"HR range: {table['hr'].min():.3f} to {table['hr'].max():.3f}")
                print(f"Fitted slope: {popt[0]:.6f}")
                print(f"Fitted intercept: {popt[1]:.6f}")
                
                # More detailed comparison
                print(f"\nDetailed comparison:")
                print(f"Mass mean: {table[param].mean():.6f}")
                print(f"HR mean: {table['hr'].mean():.6f}")
                print(f"Mass std: {table[param].std():.6f}")
                print(f"HR std: {table['hr'].std():.6f}")
                
                # Check for any NaN values
                print(f"NaN in mass: {np.isnan(table[param]).sum()}")
                print(f"NaN in HR: {np.isnan(table['hr']).sum()}")
                
                print(f"Data sample (first 5):")
                for j in range(min(5, len(table[param]))):
                    print(f"  Mass: {table[param].iloc[j]:.3f}, HR: {table['hr'].iloc[j]:.3f}")
            
            x_upper, x_lower = fill_in_err_region(x, popt, pcov, line_fit)
            axes[i].plot(x, line_fit(x, *popt))
            axes[i].fill_between(x, x_upper, x_lower, color='black', alpha=0.2)
            axes[i].text(np.mean(x), 0.6,  f'slope:{popt[0]:.3f}')
        axes[i].set_xlabel(param, fontsize=12)
        axes[i].set_ylabel('HR', fontsize=12)
      

    # Add a legend for the color coding
    #from matplotlib.patches import Patch
    #legend_elements = [Patch(facecolor=color, label=label) for label, color in color_map.items()]
    #fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.98, 0.98))
    
    # Adjust layout to prevent overlap
    plt.tight_layout()
    plt.show()
    plt.close()

    return table

def get_galaxy_number_density(logdensity, logdensity_err, z):
    """
    Convert stellar mass density to typical galaxy mass
    
    Parameters:
    -----------
    logd : float or array
        log10(stellar mass density) in M☉/Mpc³ h70
    z : float or array  
        redshift
    
    Returns:
    --------
    log_M_typical : typical stellar mass of galaxies
    """
    
    # Galaxy number density evolution (approximate from literature)
    # For M* > 10^10 M☉ galaxies (Muzzin+ 2013, Tomczak+ 2014)
    # n(z) ~ n0 × (1+z)^β where β ~ -0.5 to -1.0
    
    log_n0 = -2.0  # log10(n) at z=0 in galaxies/Mpc³ (for M>10^10)
    beta = -0.7    # evolution parameter
    
    log_n_z = log_n0 + beta * np.log10(1 + z)  # number density at redshift z
    
    # Typical mass = density / number density
    density = 10**logdensity # M☉/Mpc³ h70
    n = 10**log_n_z     # galaxies/Mpc³

    #density = mass* number density (n(z), N/Volume)
    
    M_typical = density / n  # M☉ h70
    log_M_typical = np.log10(M_typical)
    log_M_typical_err = logdensity_err
    return log_M_typical, log_M_typical_err

def schechter_function(M, log_Mstar, alpha, log_phistar):
    """
    Schechter function Φ(M)
    
    Parameters:
    -----------
    M : log stellar mass
    log_Mstar : log characteristic mass
    alpha : faint-end slope  
    log_phistar : log normalization [dex/Mpc³]
    """
    phistar = 10**log_phistar
    x = 10**(M - log_Mstar)
    phi = np.log(10) * phistar * x**(1 + alpha) * np.exp(-x)
    return phi

def number_density_from_schechter(logdensity, logdensity_err, z, M_min=10.0):
    """
    Integrate Schechter function to get total n(z)
    Using Muzzin+2013 parameters
    """
    # Parameters from Muzzin+2013 Table 1
    # For ALL galaxies (star-forming + quiescent)
    if z < 0.5:  # z~0.375 bin
        log_Mstar = 10.84
        alpha = -1.28
        log_phistar = -2.46
    elif z < 1.0:  # z~0.75 bin
        log_Mstar = 10.82
        alpha = -1.30  
        log_phistar = -2.61
    elif z < 1.5:  # z~1.25 bin
        log_Mstar = 10.81
        alpha = -1.31
        log_phistar = -2.79
    else:  # z~1.75 bin
        log_Mstar = 10.74
        alpha = -1.29
        log_phistar = -2.91
    
    # Integrate from M_min to high mass
    def integrand(M):
        return schechter_function(M, log_Mstar, alpha, log_phistar)
    
    n_total, _ = quad(integrand, M_min, 13.0)

    log_mass =  logdensity - np.log10(n_total)
    log_mass_err = np.sqrt(logdensity_err**2 + (np.log10(n_total)/n_total)**2)
    return n_total , log_mass, log_mass_err # galaxies/Mpc³


def fit_stelar_mass_density(file, x_range=None):
    data = pd.read_csv(file, sep='\t')
    z = data['##rlo']
    logd = data['logd']#+2.5 #the 2 is coming from the scaling factor to adjust to my data
    logd_err = np.sqrt(data['pld']**2+data['mld']**2)
    #w = 1/logd_err
    #log_M_typical, log_M_typical_err = get_galaxy_number_density(logd, logd_err, z)
    log_M_typical = []
    log_M_typical_err = []
    n_total =[]
    for i in range(len(z)):
        n_total_i, log_M_typical_i, log_M_typical_err_i = number_density_from_schechter(logd[i], logd_err[i], z[i])
        n_total.append(n_total_i)
        log_M_typical.append(log_M_typical_i)
        log_M_typical_err.append(log_M_typical_err_i)
          
    # Use provided x_range or default to (0,2)
    if x_range is None:
        z_values = np.linspace(0,2,100)
    else:
        z_values = np.linspace(x_range[0], x_range[1], 100)
    
    #coefficients, pcov = np.polyfit(z,logd,2, cov=True)
    coefficients, pcov = np.polyfit(z,log_M_typical,2, cov=True)
    print(f'Coefficients:{coefficients}')
    # Create polynomial function
    p = np.poly1d(coefficients)
    
    # Calculate confidence intervals
    ps1 = np.random.multivariate_normal(coefficients, pcov, 100)
    # Evaluate polynomial for each set of coefficients at z_values
    ysample = np.array([np.poly1d(pie)(z_values) for pie in ps1])
    lower = np.percentile(ysample, 15.9, axis=0)
    upper = np.percentile(ysample, 84.1, axis=0)

    return z, logd, coefficients, pcov, upper, lower, z_values, log_M_typical

def FMR(mass, SFR):
    alpha = 0.32
    mu = mass - alpha*SFR
    return mu 

def PCA(master_table):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA as SKPCA

    #features = ['sSFR','dust2', 'hr', 'mass_nonparam', 'logzsol', 'metallicity', 'SFR', 'age']
    features = ['SFR','dust2', 'hr', 'mass_nonparam', 'logzsol', 'age', 'x1', 'c']
    features_names = ['SFR', 'Dust', 'HR', 'Mass', 'logzsol', 'Age', 'x1', 'Color']
    #features_names = ['sSFR', 'Dust', 'HR', 'Mass', 'logzsol', 'Metallicity', 'SFR', 'Age']
    X = master_table[features]#.dropna()
    
    # Safer approach: select both X and Z_bin together to ensure same length
    selected_data = master_table[features + ['Z_bin']]
    #selected_data = master_table[features + ['sSFR_bin']]
    X = selected_data[features]
    Zbin = selected_data['Z_bin']
    #Zbin = master_table['sSFR_bin']

    
    # Add debugging prints to check lengths
    print(f"master_table length: {len(master_table)}")
    print(f"X length: {len(X)}")
    print(f"Zbin length: {len(Zbin)}")
    print(f"X.index equals Zbin.index: {X.index.equals(Zbin.index)}")

    X_scaled = StandardScaler().fit_transform(X)
    pca = SKPCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    dfp = (pd.DataFrame({'PC1': X_pca[:,0], 'PC2': X_pca[:,1], 'Z_bin': Zbin})
        .reset_index(drop=True))

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    sns.scatterplot(data=dfp, x='PC1', y='PC2', hue='Z_bin', palette=palette,
                    s=20, alpha=0.7, ax=ax, zorder=3, edgecolor='white', linewidth=0.2, legend=True)



    # filled KDE per group (probability regions)
    levels = [0.5, 0.8, 0.95]  # 50/80/95% prob. regions
    #levels = [0.5, 0.8]  # 50/80/95% prob. regions
    for zbin, sub in dfp.groupby('Z_bin'):
        if len(sub) < 20:
            continue
        sns.kdeplot(data=sub, x='PC1', y='PC2',
                    levels=levels, fill=True, thresh=0.0,
                    alpha=0.12, color=palette[zbin], ax=ax, linewidths=0.8, zorder=2)
        sns.kdeplot(data=sub, x='PC1', y='PC2',
                    levels=levels, fill=False, color=palette[zbin], ax=ax, linewidths=0.8, zorder=2)
        #create boarders for 

    # biplot loadings (scaled for visibility)
    load = pca.components_.T   # shape (4,2)
    # scale = 1.8                 # tweak so arrows are readable
    # for i, f in enumerate(features):
    #     ax.arrow(0, 0, scale*load[i,0], scale*load[i,1],
    #             width=0.01, head_width=0.12, color='crimson', alpha=0.9, zorder=4)
    #     ax.text(scale*load[i,0]*1.12, scale*load[i,1]*1.12, f,
    #             color='crimson', fontsize=9, ha='center', va='center', zorder=5)

    # Use adjustText for automatic label positioning to avoid overlaps
    from adjustText import adjust_text
    
    scale = 4.0
    texts = []
    for i, f in enumerate(features_names):
        if f == 'HR':
            ax.arrow(0, 0, scale*load[i,0],scale*load[i,1],
                    width=0.01, head_width=0.12, color="r", lw=3.0, alpha=0.8)
        else:
            ax.plot([0, scale*load[i,0]], [0, scale*load[i,1]],
                    color="k", lw=1.4, alpha=1.0)
        # Store text objects for adjust_text
        text = ax.text(scale*load[i,0]*1.08, scale*load[i,1]*1.15, f,
                      color="k", fontsize=14, ha="center", va="center", weight='bold')
        texts.append(text)
    
    # Automatically adjust text positions to avoid overlaps
    #adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle='->', color='gray', alpha=0.7))
    adjust_text(texts, ax=ax)


    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)", fontsize=20)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)", fontsize=20)
    ax.set_xlim(-3.5,2.5)
    ax.set_ylim(-4,3)
    ax.legend(title=None, fancybox=True)
    #add minor ticks
    ax.minorticks_on()
    ax.tick_params(axis='both', which='major', labelsize=18)
    ax.tick_params(axis='both', which='minor', labelsize=18)
    #sns.despine(ax=ax)
    plt.tight_layout()
    #plt.savefig('POSTFIT_ANALYSIS/images/pca_plot.pdf')
    plt.show()
    plt.close()

def zred_to_agebins(table,zred=None,agebins=None,**extras):
    tuniv = cosmo.age(zred).value[0]*1e9
    tbinmax = (tuniv*0.9)
    nbins_sfh = len(table['logsfr_ratios'].unique())
    agelims = [0.0,7.4772] + np.linspace(8.0,np.log10(tbinmax),nbins_sfh-2).tolist() + [np.log10(tuniv)]
    agebins = np.array([agelims[:-1], agelims[1:]])
    return agebins.T

def zred_to_age(table,zred=None):
    #tuniv = cosmo.age(zred).value[0]*1e9
    tuniv = [cosmo.age(float(z)).value*1e9 for z in zred]
    return np.array(tuniv)

def make_histogram_mass_uncertainty(mass_pantheon_unc,mass_nonparam_error ):
    #plot kde of the two distributions
    # Filter data to remove outliers that affect KDE bandwidth
    mass_pantheon_filtered = mass_pantheon_unc[mass_pantheon_unc <= 0.65]
    mass_nonparam_filtered = mass_nonparam_error[mass_nonparam_error <= 0.65]
    
    # Calculate summary statistics
    print("\n" + "="*60)
    print("STELLAR MASS UNCERTAINTY COMPARISON")
    print("="*60)
    
    print(f"\nPantheon+ (n={len(mass_pantheon_filtered)}):")
    print(f"  Median:      {np.median(mass_pantheon_filtered):.4f} M☉")
    print(f"  Mean:        {np.mean(mass_pantheon_filtered):.4f} M☉")
    print(f"  Std Dev:     {np.std(mass_pantheon_filtered):.4f} M☉")
    print(f"  16th pctile: {np.percentile(mass_pantheon_filtered, 16):.4f} M☉")
    print(f"  84th pctile: {np.percentile(mass_pantheon_filtered, 84):.4f} M☉")
    print(f"  68% range:   [{np.percentile(mass_pantheon_filtered, 16):.4f}, {np.percentile(mass_pantheon_filtered, 84):.4f}] M☉")
    
    print(f"\nThis Work (n={len(mass_nonparam_filtered)}):")
    print(f"  Median:      {np.median(mass_nonparam_error):.4f} M☉")
    print(f"  Mean:        {np.mean(mass_nonparam_filtered):.4f} M☉")
    print(f"  Std Dev:     {np.std(mass_nonparam_filtered):.4f} M☉")
    print(f"  16th pctile: {np.percentile(mass_nonparam_filtered, 16):.4f} M☉")
    print(f"  84th pctile: {np.percentile(mass_nonparam_filtered, 84):.4f} M☉")
    print(f"  68% range:   [{np.percentile(mass_nonparam_filtered, 16):.4f}, {np.percentile(mass_nonparam_filtered, 84):.4f}] M☉")
    
    print(f"\nImprovement (This Work vs Pantheon+):")
    median_improvement = (1 - np.median(mass_nonparam_filtered)/np.median(mass_pantheon_filtered))*100
    mean_improvement = (1 - np.mean(mass_nonparam_filtered)/np.mean(mass_pantheon_filtered))*100
    print(f"  Median: {median_improvement:+.1f}%")
    print(f"  Mean:   {mean_improvement:+.1f}%")
    print("="*60 + "\n")
    
    # Color choices: use colorblind-friendly palette
    color_pantheon = '#E74C3C'  # coral red
    color_thiswork = '#3498DB'  # bright blue
    
    # Plot histograms first (so KDE lines are on top)
    size_bins = 20  # Good for n~300: balances detail and smoothness
    plt.hist(mass_pantheon_unc, alpha=0.25, bins=size_bins, range=(0, 0.3), 
             density=True, color=color_pantheon, edgecolor='none', label='Pantheon+')
    plt.hist(mass_nonparam_error, alpha=0.25, bins=size_bins, range=(0, 0.3), 
             density=True, color=color_thiswork, edgecolor='none', label='This work')
    
    # Plot KDE with increased smoothing (bw_adjust > 1 for more smoothing)
    sns.kdeplot(mass_pantheon_filtered, clip=(0, 0.3), color=color_pantheon, 
                linewidth=2.5, bw_adjust=1.0)
    sns.kdeplot(mass_nonparam_filtered, clip=(0, 0.3), color=color_thiswork, 
                linewidth=2.5, bw_adjust=1.0)
    
    plt.xlabel(r'$M_{\rm host}$ Uncertainty [M$_{\odot}$]', fontsize=14)
    plt.ylabel('Density', fontsize=14)
    plt.xlim(0, 0.3)
    
    # Add text box with summary statistics
    textstr = f'Median:\n'
    textstr += f'  Pantheon+: {np.median(mass_pantheon_unc):.3f}\n'
    textstr += f'  This work: {np.median(mass_nonparam_error):.3f}\n'
    textstr += f'\n68% Range:\n'
    textstr += f'  P+: [{np.percentile(mass_pantheon_unc, 16):.3f}, {np.percentile(mass_pantheon_unc, 84):.3f}]\n'
    textstr += f'  TW: [{np.percentile(mass_nonparam_error, 16):.3f}, {np.percentile(mass_nonparam_error, 84):.3f}]'
    
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray', linewidth=1)
    plt.text(0.98, 0.97, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', horizontalalignment='right', bbox=props, family='monospace')
    
    plt.legend(fontsize=12, frameon=True, fancybox=True, shadow=False, framealpha=0.9, loc='upper left')
    plt.tight_layout()
    plt.show()
    plt.close()

def load_mass_data(model):
    if model == 'nonparametric':
        ukwide_data = pd.read_csv('MODELING/output_files/ukwide_sne_corner_values_nonparam.csv')
        cosmos_data = pd.read_csv('MODELING/output_files/cosmos_sne_corner_values_nonparam.csv')
        csp_data = pd.read_csv('MODELING/output_files/csp_sne_corner_values_nonparam.csv')
        hst_data = pd.read_csv('MODELING/output_files/hst_sne_corner_values_nonparam.csv')
        list_bad_galaxies = ['03D3cd','1998aq', '2006ef', '2006kf', '2011by', '2012ij', 'ASASSN-15so']
        #print the masses of the bad galaxies
        for galaxy in list_bad_galaxies:
            print(f"Mass of {galaxy}: {np.log10(hst_data[hst_data['name_gal'] == galaxy]['mass'].values[0])}")
        hst_data = hst_data[~hst_data['name_gal'].isin(list_bad_galaxies)]
    elif model == 'parametric':
        ukwide_data = pd.read_csv('MODELING/output_files/ukwide_sne_corner_values_param.csv')
        cosmos_data = pd.read_csv('MODELING/output_files/cosmos_sne_corner_values_param.csv')
        csp_data = pd.read_csv('MODELING/output_files/csp_sne_corner_values_param_new.csv')
        hst_data = pd.read_csv('MODELING/output_files/hst_sne_corner_values_param.csv')
    return ukwide_data, cosmos_data, csp_data, hst_data

def fix_cosmos_data(cosmos_data):
    print("Reading cosmos crossmatch data...")
    cosmos_crossmatched = pd.read_csv('external_files/cosmos_crossmatch_data.csv')
    #rename the object id column as name_gal to merge the two tables
    cosmos_crossmatched = cosmos_crossmatched.rename(columns= {'# objID': 'name_gal'})
    cosmos_data_merged = pd.merge(cosmos_data, cosmos_crossmatched, on ='name_gal', how='inner')
    print(f"COSMOS merged data: {len(cosmos_data_merged)} rows")
    
    # columns to keep 
    columns_to_keep = [x for x in cosmos_data.columns[1:]] + ['SNID']
    
    #drop the columns that are not in the columns to keep
    columns_to_drop = [ col for col in cosmos_data_merged.columns if col not in columns_to_keep]
    cosmos_data = cosmos_data_merged.drop(columns= columns_to_drop, axis=1)
    cosmos_data = cosmos_data.rename(columns={'SNID': 'name_gal'}) 
    
    #reorder the columns so name_gal is at the front
    cols = cosmos_data.columns.tolist()
    cols = cols[-1:]+ cols[:-1]
    cosmos_data = cosmos_data[cols]

    return cosmos_data

def make_histogram(data,  label1 = 'Redshift', data2 = None,label2 = None, ax = None, horizontal=False):
    # Color choices: use colorblind-friendly palette
    #color_pantheon = '#E74C3C'  # coral red
    color_pantheon = 'skyblue'
    color_thiswork = '#3498DB'  # bright blue
    
    # Plot histograms first (so KDE lines are on top)
    size_bins = 20  # Good for n~300: balances detail and smoothness

    # Only create a new figure if no axis is provided
    if ax is None:
        if label1 == 'x1':
            plt.figure(figsize=(8, 6))
            ax = plt.gca()  # Get current axis
        else:
            plt.figure(figsize=(8, 4))
            ax = plt.gca()
    
    if horizontal:
        ax.hist(data, alpha=0.25, bins=size_bins, 
                density=True, color=color_pantheon, edgecolor='k', label=label1, orientation='horizontal')
        sns.kdeplot(y=data, color=color_pantheon, linewidth=2.5, 
                    bw_adjust=1.0, ax=ax)
        ax.set_xlabel('Density', fontsize=15)
        ax.set_ylabel('x1', fontsize=15)
        ax.set_xlim(0, 0.6)

    else:
        ax.hist(data, alpha=0.25, bins=size_bins, 
                density=True, color=color_pantheon, edgecolor='k', label=label1)

        sns.kdeplot(data, color=color_pantheon, 
                    linewidth=2.5, bw_adjust=1.0, ax=ax)
        ax.set_xlabel(label1, fontsize=16)
        ax.set_ylabel('Density', fontsize=16)
        ax.set_xlim(-3.0, 3.0)
    
    if label1 == 'x1 > 0.3':

        if horizontal:
            ax.annotate('91T-like region',(0.5, 0.3), (0.5, 0.8),
                        color='#2C3E50', fontsize=14, weight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                        edgecolor='#2C3E50', alpha=0.9), rotation=270)
        else:
            ax.annotate('91T-like region', xy=(1.6, 1.0), xytext=(0.5, 1.0),
                        arrowprops=dict(arrowstyle='->', lw=1.5, color='#2C3E50'), 
                        fontsize=14, color='#2C3E50', weight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                edgecolor='#2C3E50', alpha=0.9))
        #make an arrow 
        # ax.annotate('91T-like region', xy=(1.6, 1.0), xytext=(0.5, 1.0),
        #             arrowprops=dict(arrowstyle='->', lw=1.5, color='#2C3E50'), 
        #             fontsize=14, color='#2C3E50', weight='bold',
        #             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
        #                      edgecolor='#2C3E50', alpha=0.9))
        #plt.text(0.3, 1.05, '91T-like region', fontsize=14, color='#2C3E50', weight='bold')

    if data2 is not None:
        plt.hist(data2, alpha=0.25, bins=size_bins, range=(0, 0.3), 
                density=True, color=color_thiswork, edgecolor='none', label=label2)
    
        # Plot KDE with increased smoothing (bw_adjust > 1 for more smoothing)
        
        ax.sns.kdeplot(data2, clip=(0, 0.3), color=color_thiswork, 
                    linewidth=2.5, bw_adjust=1.0)
    
   
    #ax.tick_params(axis='both', which='major', labelsize=12, minor=True)
    ax.grid(True, alpha=0.2, linestyle=':', linewidth=0.5)
    if label1 =='x1' or label1 == 'x1 > 0.3':
        
        #plt.figure(figsize=(8, 6))
        if horizontal:
            ax.hlines(0.3, 0, 0.6, color='black', linestyle='-', linewidth=1.5)
            ax.hlines(0.5, 0, 0.6, color='gray', linestyle='--', linewidth=1.5)
            #fill the area between the two lines with a color, fill in y from 0.3 to 2.0 and x from 0 to 3.0
            ax.fill_between([0.0, 3.0], 2.0, 0.5, color='lightgray', alpha=0.4)
        else:
            ax.vlines(0.3, 0, 0.6, color='black', linestyle='-', linewidth=1.5)
            ax.vlines(0.5, 0, 0.6, color='gray', linestyle='--', linewidth=1.5)
            #fill the area between the two lines with a color
            ax.fill_between([0.5, 3.0], 0.6, color='lightgray', alpha=0.4)
        
       
    else:
        ax.set_xlim(data.min(), data.max())    
       
    #add minor ticks
    ax.minorticks_on()
    ax.tick_params(axis='both', which='major', labelsize=12)
    ax.tick_params(axis='both', which='minor', labelsize=10)

    textstr = f'Median:\n'
    textstr += f'  {label1}: {np.median(data):.3f}\n'
    textstr += f'\n68% Range:\n'
    textstr += f'  {label1}: [{np.percentile(data, 16):.3f}, {np.percentile(data, 84):.3f}]'
    
    
    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray', linewidth=1)
    #plt.text(0.98, 0.97, textstr, transform=plt.gca().transAxes, fontsize=10,
    #         verticalalignment='top', horizontalalignment='right', bbox=props, family='monospace')
    
    #plt.legend(fontsize=12, frameon=True, fancybox=True, shadow=False, framealpha=0.9, loc='upper left')


def x1_metallicity_plot(master_table, std_error=False):
    #bin the data for the x1 and metallicity
    x_bin, y_bin, x_err, y_err = bin_and_calculate_stats(master_table['logzsol'], master_table['x1'], np.full(len(master_table), 0.01), master_table['x1ERR'], ten_to_10=False, mass_cutoff=10.0, num_bins=4, std_error=std_error)

    
    #plot the data
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 6), gridspec_kw={'width_ratios': [3, 1]},
                                sharey=True)
    ax1.errorbar(x_bin, y_bin, xerr=x_err, yerr=y_err, 
                 marker='D', markersize=10, markeredgewidth=2,
                 markerfacecolor='black', markeredgecolor='white',
                 color='black', elinewidth=2.5, capsize=6, capthick=2.5,
                 linestyle='None', label='Binned mean', zorder=5)
    # plt.scatter(master_table['logzsol'], master_table['x1'], 
    #             s=30, color='m', alpha=0.3, edgecolors='none',
    #             label='Data', zorder=1)
    ax1.errorbar(master_table['logzsol'], master_table['x1'], yerr=master_table['x1ERR'], fmt='o', color='m', markersize=10, markeredgewidth=2,
                 markerfacecolor='salmon', capsize=6, capthick=2.5,
                 linestyle='None', label='Data', zorder=5, alpha=0.15)

    # plot a line to the data point and fill in the error region
    popt, pcov = curve_fit(line_fit, master_table['logzsol'], master_table['x1'], sigma=master_table['x1ERR'], p0=[0.0, 0.0])
    x_fit = np.linspace(master_table['logzsol'].min(), master_table['logzsol'].max(), 100)
    ax1.plot(x_fit, line_fit(x_fit, *popt), color='gray', linewidth=2.5)
    #fill in the error region
    ps = np.random.multivariate_normal(popt, pcov, 100) #sample the parameters
    y_fit = np.asarray([line_fit(x_fit, *pie) for pie in ps]) #sample the y values
    lower = np.percentile(y_fit, 15.9, axis=0) #15.9% percentile
    upper = np.percentile(y_fit, 84.1, axis=0) #84.1% percentile
    ax1.fill_between(x_fit, lower, upper, color='lightgray', alpha=0.8)

    #add text of the slope and intercept
    ax1.text(-0.3, -3.0, f'Slope: {popt[0]:.3f} $\pm$ {np.sqrt(pcov[0,0]):.3f}', fontsize=15, color='black', 
            style='italic', rotation=0, va='bottom')
  

    ax1.legend(fontsize=13, frameon=True, fancybox=True, shadow=False, 
              framealpha=0.95, loc='upper left', edgecolor='black')
    # 3. Add horizontal reference line at x1=0
    ax1.axhline(0, color='gray', linestyle='--', linewidth=1.5, 
            alpha=0.8, zorder=2, label='x1 = 0 (normal)')

    # 4. Add vertical line at solar metallicity (log Z = 0)
    #plt.axvline(0, color='gray', linestyle=':', linewidth=1.5, 
    #        alpha=0.5, zorder=2)
    # plt.text(0.05, 1.85, 'Solar', fontsize=12, color='gray', 
    #         style='italic', rotation=90, va='top')

    # 5. Improve axes labels with better formatting
    ax1.set_xlabel(r'$\log(Z_*/Z_\odot)$', fontsize=17)
    ax1.set_ylabel(r'$x_1$', fontsize=17)

    # 6. Better tick labels
    ax1.tick_params(axis='both', which='major', labelsize=14, 
                direction='in', top=True, right=True)
    ax1.tick_params(axis='both', which='minor', labelsize=12,
                direction='in', top=True, right=True)
    ax1.minorticks_on()

    # 7. Add subtle grid for readability
    ax1.grid(True, alpha=0.2, linestyle=':', linewidth=0.8, which='major')
    ax1.grid(True, alpha=0.1, linestyle=':', linewidth=0.5, which='minor')

    # 8. Better legend
    ax1.legend(loc='upper left', fontsize=13, frameon=True, 
            fancybox=True, framealpha=0.95, edgecolor='black',
            shadow=True, ncol=1)

    # 9. Set reasonable axis limits with padding
    #ax1.set_xlim(-2.1, 0.8)
    #ax1.set_ylim(-2.3, 2.1)

    #in the right make a side plot of x1 vs distribution of the data 
    #plt.figure(figsize=(8, 6))
    make_histogram(master_table['x1'], label1= 'x1 > 0.3', ax=ax2, horizontal=True)
    #close the gap between the two plots    
    plt.subplots_adjust(wspace=0.0)
    fig.tight_layout()
    #fig.show()
    #fig.close()


def main():
    print("Starting main function...")
    
    #read the cornerplot values from the prospector runs
    model = 'nonparametric'
    print(f"Model: {model}")
    
    #load the mass data
    
    ukwide_data, cosmos_data, csp_data, hst_data = load_mass_data(model)
    #ukwide_data_param, cosmos_data_param, csp_data_param, hst_data_param = load_mass_data('parametric')

    cosmos_data = fix_cosmos_data(cosmos_data)
    #cosmos_data_param = fix_cosmos_data(cosmos_data_param)


    #concatenate the two data sets cosmos and ukwide
    print("Concatenating datasets...")
    #put a new column with the survey name
    ukwide_data['survey'] = 'UKWide'
    cosmos_data['survey'] = 'COSMOS'
    csp_data['survey'] = 'CSP'
    hst_data['survey'] = 'HST'
    mass_data = pd.concat([ukwide_data, cosmos_data, csp_data, hst_data])
    #mass_data_param = pd.concat([ukwide_data_param, cosmos_data_param, csp_data_param, hst_data_param])
    # #rename the mass and mass_unc columns to mass_param and mass_unc_param
    #mass_data_param = mass_data_param.rename(columns={'mass': 'mass_param', 'mass_unc': 'mass_unc_param'})
    # print(f"Combined mass data: {len(mass_data)} rows")

    #read the HR values 
    #residual_data = read_snana_data('sim_data/SIM_0001.FITRES')
    #residual_data = pd.read_csv('sim_data/pantheon+HR.csv')    print("Reading Pantheon+SH0ES data...")
    residual_data = pd.read_csv('sim_data/Pantheon+SH0ES.dat',delim_whitespace=True)
    print(f"Residual data loaded: {len(residual_data)} rows")
    
    print("Merging mass and residual data...")
    #mass_data = pd.merge(mass_data, mass_data_param, on='name_gal', how='inner')
    master_table = merge_mass_residual_data(mass_data, residual_data)
    print(f"Master table created: {len(master_table)} rows")
    #drop duplicate rows based on the name_gal column
    master_table_all = master_table.drop_duplicates(subset=['name_gal'])
    print(f"Master table after dropping duplicates: {len(master_table)} rows")

    #save the master_table to a csv file
    #columns to keep
    #columns_to_keep = ['name_gal', 'mass', 'mass_unc', 'mass_param', 'mass_unc_param', 'HOST_LOGMASS', 'HOST_LOGMASS_ERR']
    #master_table = master_table[columns_to_keep]
    #master_table.to_csv(f'POSTFIT_ANALYSIS/master_table_masses_new.csv', index=False)


    ### Data visualization 
    #plot the density stellar mass and get the paramters to compare with my mass vs z
    #fit_stelar_mass_density('/Users/epadilla/Downloads/evol_cos_mass.txt')
    #plt.hist(master_table['x1'])

    #plot the SFR vs mass 
    print("Running SFR mass plot...")
    # mu_obs, mu_model, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, master_table = get_params(master_table, calculate= True, sigma_cut_error= 1.0, z_cut_l = None, z_cut_g = None, x1_cut_l = None, x1_cut_g=None, 
    #             color_cut_l = None, color_cut_g = None, sigma_cut_mean =None, Z_bin = None, sSFR_bin = None, dust2_bin = None, x1_bin = None)
    


    #cut the data based on the x1 range [-1.5, 0.5]
    #x1_cut_l =[0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.0]
    #x1_cut_l = [1.5, 1.3, 1, 0.8, 0.5, 0.3, 0]

    #x1_cut_l = [0.55, 0.5, 0.45, 0.4, 0.35]
    x1_cut_l = [0.3]
    metallicity_cut=['Low Z']
    #metallicity_cut_g = [-1.6, -1.5,-1.4, -1.3, -1.2, -1.1,-1.0, -0.9, -0.8, -0.7, -0.6]
    
    for x1_cut_l in x1_cut_l:
        mu_obs, mu_model, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, master_table = get_params(master_table_all, calculate= True, sigma_cut_error= 1.0, z_cut_l = None, z_cut_g = None, x1_cut_l = None, x1_cut_g= None,
                    color_cut_l = None, color_cut_g = None, metallicity_cut_l = None, metallicity_cut_g = None, sigma_cut_mean =None, Z_bin = ['Low Z', 'Mid Z', 'High Z'], sSFR_bin = None, dust2_bin = None, x1_bin = None)
        
        #get the paramters excluding the lowZ sample

        mu_obs_nonlowZ, mu_model_nonlowZ, HR_nonlowZ, HR_unc_nonlowZ, mass_pantheon_nonlowZ, mass_pantheon_unc_nonlowZ, mass_nonparam_nonlowZ, mass_nonparam_error_nonlowZ, master_table_nonlowZ = get_params(master_table_all, calculate= True, sigma_cut_error= 1.0, z_cut_l = None, z_cut_g = None, x1_cut_l = None, x1_cut_g= None,
                    color_cut_l = None, color_cut_g = None, metallicity_cut_l = None, metallicity_cut_g = None, sigma_cut_mean =None, Z_bin = ['Mid Z', 'High Z'], sSFR_bin = None, dust2_bin = None, x1_bin = None)



        #print statistics on the masses of the mass_pantheon and mass_nonparam
        print(f"Statistics on the masses of the mass_pantheon: {np.mean(mass_pantheon)}, {np.std(mass_pantheon)}, {np.median(mass_pantheon)}")
        print(f"Statistics on the masses of the mass_nonparam: {np.mean(mass_nonparam)}, {np.std(mass_nonparam)}, {np.median(mass_nonparam)}")
        #print statistics on the uncertainty of the masses
        print(f"Statistics on the uncertainty of the masses of the mass_pantheon: {np.mean(mass_pantheon_unc)}, {np.std(mass_pantheon_unc)}, {np.median(mass_pantheon_unc)}")
        print(f"Statistics on the uncertainty of the masses of the mass_nonparam: {np.mean(mass_nonparam_error)}, {np.std(mass_nonparam_error)}, {np.median(mass_nonparam_error)}")

        #plot the x1 vs metallicity
        #x1_metallicity_plot(master_table, std_error=True)

        #make_histogram(master_table_all['zHD'], label1= 'Redshift')
        #make_histogram(master_table_all['x1'], label1= 'x1 > 0.3')
        #plot the SFR vs mass 
        master_table = sfr_mass_plot(master_table, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error)
        print("SFR mass plot completed")
        
        print("Running PCA...")
        PCA(master_table)
        print("PCA completed")
        
        print("Running delta_mu...")

        #get the popt and pcov values for the non lowZ sample
        popt_pantheon_nonlowZ, pcov_pantheon_nonlowZ, popt_nonparam_nonlowZ, pcov_nonparam_nonlowZ = delta_mu(master_table_nonlowZ, HR_nonlowZ, HR_unc_nonlowZ, mass_pantheon_nonlowZ, mass_pantheon_unc_nonlowZ, mass_nonparam_nonlowZ, mass_nonparam_error_nonlowZ, model=model, subplots=True, 
                                        three_d=True, linear_fit= True, save_fig= True, show_bin_size=True)
        #pass the popt and pcov from the non lowZ sample to delta_mu to do the linear fit comparison before and after                          
        #popt_pantheon, pcov_pantheon, popt_nonparam, pcov_nonparam = delta_mu(master_table, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, model=model, subplots=True, 
        #                                three_d=True, linear_fit= True, save_fig= False, show_bin_size=False, popt0=popt_nonparam_nonlowZ, pcov0=pcov_nonparam_nonlowZ)

         #pass the popt and pcov values back to delta_mu 
        delta_mu_comparison(master_table, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, model=model, subplots=True, three_d=True, linear_fit=True, save_fig=False, show_bin_size=False)     
        print("Running delta_mu_comparison...")
        #delta_mu_comparison(master_table, HR, HR_unc, mass_pantheon, mass_pantheon_unc, mass_nonparam, mass_nonparam_error, model=model, subplots=True, 
        #                                three_d=True, linear_fit= False, save_fig= True, show_bin_size=False)
        print("delta_mu_comparison completed")

        print("Making histogram of mass uncertainty...")
        make_histogram_mass_uncertainty(mass_pantheon_unc, mass_nonparam_error)
        print("Histogram of mass uncertainty completed")

        #print statistics on the masses of the mass_pantheon
        #popt_pantheon, pcov_pantheon, popt_nonparam, pcov_nonparam = HR_plot(uncorrected_HR_data, sigma_cut = 10.0, model=model, HR_key='HR_new')

        


        #save the file and rename it
        print("Creating cobaya file...")
        #cobaya_file(master_table, popt_nonparam, pcov_nonparam, output_file=f'COSMOLOGY/no_high_x1.dat') #used for cobaya 
        print("Cobaya file created")

        #plot the uncertainty of masses from pantheon vs my non parametric fits
        #uncertainty_mass_dist(master_table)
        #panthenon_results_comp(master_table, residual_data)

        print('done')


if __name__ == "__main__": 
    main()