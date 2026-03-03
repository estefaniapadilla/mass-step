
import numpy as np
from astropy.io import fits
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy import coordinates as coords
import time
import eazy
from astroquery.sdss import SDSS
from astropy.table import Table
from astropy.cosmology import Planck15 as cosmo
from astroquery.vizier import Vizier
import sys
import os
from tqdm import tqdm
from astropy.table import vstack
from astropy.table import Table, unique
import matplotlib.pyplot as plt
import json


allbands_cosmos = ['CFHT_ustar', 'HSC_g', 'HSC_r', 'HSC_i', 'HSC_z', 'HSC_y',
            'SC_IB427', 'SC_IB464', 'SC_IA484', 'SC_IB505',
            'SC_IA527', 'SC_IB574', 'SC_IA624', 'SC_IA679',
            'SC_IB709', 'SC_IA738', 'SC_IA767', 'SC_IB827',
            'SC_NB711', 'SC_NB816', 'UVISTA_NB118',
            'SC_B', 'SC_gp', 'SC_V', 'SC_rp', 'SC_ip', 'SC_zp',
            'UVISTA_Y', 'UVISTA_J', 'UVISTA_H', 'UVISTA_Ks',
            'IRAC_CH1', 'IRAC_CH2']

allbands_ukwide = ['u','g','r','i','z','Y','J','H','K' ]

def filter_columns(data_table, allbands, name):
    """
    Filter COSMOS catalog to keep only specific columns:
    - Basic columns (ID, RA, DEC)
    - Magnitude and error columns for specified bands
    
    Parameters:
    -----------
    data_table : astropy.table.Table or astropy.io.fits.fitsrec.FITS_rec
        Input COSMOS catalog
    allbands : list
        List of band names to extract
    
    Returns:
    --------
    astropy.table.Table
        Filtered table with only desired columns
    """
    # Convert to Table if it's a FITS_rec
    if not isinstance(data_table, Table):
        data_table = Table(data_table)
    
    # Initialize list of columns to keep
    columns_to_keep = ['ID', 'ALPHA_J2000', 'DELTA_J2000','lp_zBEST', 'OBJID', 'RA', 'DEC','Z_SPECOBJ_DR10']
    
    # Generate the magnitude and error column names for each band
    for band in allbands:
        if band in allbands_cosmos:
            if 'IRAC' in band:
                photkey = band + '_MAG'
            else:
                photkey = band + '_MAG_AUTO'
            errkey = photkey.replace('MAG', 'MAGERR')
        elif band in allbands_ukwide:
            photkey = band.upper() + 'MAG'
            errkey =  band.upper() + 'ERR'
        
        # Check if columns exist in the data
        if photkey in data_table.colnames:
            columns_to_keep.append(photkey)
        if errkey in data_table.colnames:
            columns_to_keep.append(errkey)
    
    # Create new table with only desired columns
    #filtered_table = data_table[columns_to_keep]
    filtered_table = data_table[[col for col in columns_to_keep if col in data_table.colnames]]
    header = 'objID,RA_ICRS,DE_ICRS,zsp,' + ','.join([f'{band}mag,e_{band}mag' for band in allbands])
    formats = []
    for colname in filtered_table.colnames:
        if colname == 'OBJID':
            formats.append('%d')      # Integer format for OBJID
        elif colname in ['RA', 'DEC', 'Z_SPECOBJ_DR10']:
            formats.append('%.10f')    # Decimal format for coordinates and redshift
        else:
            formats.append('%.8e')    # Scientific notation for magnitudes and errors


    #save the table
    #filtered_table.write('filtered_table.csv', overwrite=True,header=header,delimiter=',',fmt='%.8e')
    np.savetxt(name,
           filtered_table,
           header=header,
           delimiter=',',
           fmt=formats,
           comments='')
    
    return filtered_table
    #return 


def adding_zp(data_table, allbands, name):
    """
    Add zero point corrections to magnitude columns while preserving all other columns.
    
    Parameters:
    -----------
    data_table : astropy.table.Table
        Input table containing all columns
    allbands : list
        List of band names to apply zero point corrections
    
    Returns:
    --------
    astropy.table.Table
        Table with zero point corrections applied to specified bands,
        all other columns remain unchanged
    """
    if allbands == allbands_cosmos:
        zp_file = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/temp_files/cosmos_zp_correction.json'
        with open(zp_file, 'r') as f:
            zp_data = json.load(f)
    elif allbands == allbands_ukwide:
        zp_file = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/temp_files/sdss_zp_correction.json'
        with open(zp_file, 'r') as f:
            zp_data = json.load(f)
    
    # Create a copy to avoid modifying the original table
    modified_table = data_table.copy()
    
    # Apply zero point corrections only to specified bands
    for band in allbands:
        mag_col = band + 'mag'
        if mag_col in modified_table.colnames:  # check if column exists
            modified_table[mag_col] = modified_table[mag_col] + zp_data[band]
        else:
            mag_col = band.upper() + 'MAG'
            if mag_col in modified_table.colnames:  # check if column exists
                modified_table[mag_col] = modified_table[mag_col] + zp_data[band]
    
    # Save the table with all columns (both modified and unmodified)
    header = 'objID,RA_ICRS,DE_ICRS,zsp,' + ','.join([f'{band}mag,e_{band}mag' for band in allbands])
    formats = []
    for colname in modified_table.colnames:
        if colname == 'OBJID':
            formats.append('%d')      # Integer format for OBJID
        elif colname in ['RA', 'DEC', 'ZBOSS']:
            formats.append('%.10f')    # Decimal format for coordinates and redshift
        else:
            formats.append('%.8e') 

    with open(name, 'w') as f:
        np.savetxt(f,
            modified_table,
            header=header,
            delimiter=',',
            fmt=formats,
            comments='')
    
    return modified_table

############################################
# Creating a list of RA and DEC from Pantheon
############################################

data_path_pantheon = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/external_files/'
pantheon_file = 'Pantheon_all_redshifts_PVs.csv'
data_path_survey = '/Users/epadilla/OneDrive/STScI/mass-step/external_files/UKBOSS_pcat_ukwide_v5_2.fits'

def get_pantheon_crossmatch(data_path_pantheon, pantheon_file, data_path_survey):
    objects = Table.read(data_path_pantheon + pantheon_file, format="ascii.csv")
    #ra = np.array(objects['RA_host']).flatten()
    #dec = np.array(objects['Dec_host']).flatten()
    ra = np.array(objects['RA']).flatten()
    dec = np.array(objects['Dec']).flatten()
    z = np.array(objects['zcmb']).flatten()
    distances = cosmo.luminosity_distance(z)
    # Create a mask to remove zeros
    non_zero_mask = (ra != 0) & (dec != 0)

    # Apply the mask to get filtered RA and DEC
    filtered_ra = ra[non_zero_mask]
    filtered_dec = dec[non_zero_mask]
    filtered_distances = distances[non_zero_mask]

    # Convert to degrees
    Ra = filtered_ra * u.deg
    Dec = filtered_dec * u.deg
    DL = filtered_distances #* u.Mpc #luminosity distance

    # Create SkyCoord object for your sources
    coordinates = SkyCoord(Ra, Dec, frame='icrs')

    # open the other file
    hdul = fits.open(data_path_survey)
    data = hdul[1].data
    ra_2 = data['RA']* u.deg
    dec_2 = data['DEC']* u.deg

    # loop over the sources and find the closest source in the COSMOS catalog

    close_sources = []
    for i in range(len(Ra)):
        c = SkyCoord(Ra[i], Dec[i], frame='icrs')
        sep = c.separation(SkyCoord(ra_2, dec_2, frame='icrs'))

        mask = sep.arcsec < 1  # creates boolean mask
        # Check if the source is within 1 arcsec
        if any(mask):
            #get the index of the sources within 1 arcsec
            idx = np.where(mask)[0]
            #filter the sources that are not galaxies
            #idx = idx[data['lp_type'][idx] == 0]

            if len(idx) > 1:
                distances = sep[idx]
                # size_galaxies = data['KRON_RADIUS'][idx]
                # size_distance_relation = size_galaxies / distances
                # #get the index of the source with the smallest distance
                # idx = np.argmin(size_distance_relation)
                #append the index to the list

                #get the index of the source with the smallest distance
                idx = np.argmin(distances)
                close_sources.append(idx)
                print(f'Source {i} is within 1 arcsec of source {idx}')

            elif len(idx) == 1:
                close_sources.append(idx)
                print(f'only one source {i} that is within 1 arcsec of source {idx}')


        #print('-----------------------------')
    print(f'There are {len(close_sources)} sources that are within 1 arcsec of a COSMOS source')
    #save the new catalog
    filtered_catalog = data[close_sources]
    return filtered_catalog

def main(crossmatch=False):
    #if crossmatch is true
    if crossmatch:
        filtered_catalog = get_pantheon_crossmatch(data_path_pantheon, pantheon_file, data_path_survey)
        filtered_catalog = filtered_catalog[filtered_catalog['Z_SPECOBJ_DR10'] > 0]
        name ='ukwide_s82_crossmatch_data.csv'
    else:
        hdul = fits.open(data_path_survey)
        filtered_catalog = hdul[1].data
        filtered_catalog = filtered_catalog[filtered_catalog['Z_SPECOBJ_DR10'] > 0]
        name = 'ukwide_s82_data.csv'
    
    filtered_bands = filter_columns(filtered_catalog, allbands_ukwide, name=name)
    print(filtered_bands)
    name_zp = name.replace('.csv', '_zp_corrected.csv')
    data_zp_corrected = adding_zp(filtered_bands, allbands_ukwide, name=name_zp)



if __name__ == '__main__':
    main(crossmatch=False)



