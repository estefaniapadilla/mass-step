import numpy as np
from astropy.io import fits
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy import coordinates as coords
import time
import eazy
from astroquery.sdss import SDSS
from astropy.table import Table, Column
from astropy.cosmology import Planck15 as cosmo
from astroquery.vizier import Vizier
import sys
import os
from tqdm import tqdm
from astropy.table import vstack
from astropy.table import Table, unique
import matplotlib.pyplot as plt
import json
from astropy.io import ascii

allbands = ['CFHT_ustar', 'HSC_g', 'HSC_r', 'HSC_i', 'HSC_z', 'HSC_y',
            'SC_IB427', 'SC_IB464', 'SC_IA484', 'SC_IB505',
            'SC_IA527', 'SC_IB574', 'SC_IA624', 'SC_IA679',
            'SC_IB709', 'SC_IA738', 'SC_IA767', 'SC_IB827',
            'SC_NB711', 'SC_NB816', 'UVISTA_NB118',
            'SC_B', 'SC_gp', 'SC_V', 'SC_rp', 'SC_ip', 'SC_zp',
            'UVISTA_Y', 'UVISTA_J', 'UVISTA_H', 'UVISTA_Ks',
            'IRAC_CH1', 'IRAC_CH2']


def filter_cosmos_columns(data_table, allbands):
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
    columns_to_keep = ['ID', 'ALPHA_J2000', 'DELTA_J2000','lp_zPDF', 'SNID']
    
    # Generate the magnitude and error column names for each band
    for band in allbands:
        if 'IRAC' in band:
            photkey = band + '_MAG'
        else:
            photkey = band + '_MAG_AUTO'
        errkey = photkey.replace('MAG', 'MAGERR')
        
        # Check if columns exist in the data
        if photkey in data_table.colnames:
            columns_to_keep.append(photkey)
        if errkey in data_table.colnames:
            columns_to_keep.append(errkey)
    
    # Create new table with only desired columns
    filtered_table = data_table[columns_to_keep]
    header = 'objID,RA_ICRS,DE_ICRS,zsp,SNID' + ','.join([f'{band}mag,e_{band}mag' for band in allbands])

    #save the table
    #filtered_table.write('filtered_table.csv', overwrite=True,header=header,delimiter=',',fmt='%.8e')
    arrays = []
    for col in filtered_table.colnames:
        if col == 'SNID':
            arrays.append(filtered_table[col].astype(str))
        else:
            arrays.append(filtered_table[col].astype(float))

    # Stack them horizontally
    data_array = np.column_stack(arrays)

    # Save to CSV
    np.savetxt('cosmos_crossmatch_data.csv',
            data_array,
            header=header,
            delimiter=',',
            fmt='%s')  # Use %s for string formatting
    
    #return filtered_table
    #return 




def get_unmatched_sources(cosmos_table, sdss_table, csp_table,  objects):
    objects_cosmos = cosmos_table['SNID']
    objects_sdss = sdss_table['id']
    objects_csp = csp_table['SNID']
    total_objects = np.concatenate((objects_cosmos, objects_sdss, objects_csp))
    #total_objects = np.concatenate((objects_cosmos, objects_sdss))

    unique_objects = np.unique(total_objects)

    #mask the object table where the SNID is not in the unique_objects
    #mask = np.isin(objects['SNID'], unique_objects)
    #unmatched_pantheon = objects[~mask]

    unique_cids, unique_indices = np.unique(objects['CID'], return_index=True)
    unique_full_sample = objects[unique_indices]
    mask = np.isin(unique_full_sample['CID'], unique_objects)
    unmatched_pantheon = unique_full_sample[~mask]


    #write the unmatched sdss table
    unmatched_pantheon.write('temp_files/unmatched_pantheon.csv', overwrite=True)
    
    


def adding_zp(data_table, allbands):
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
    zp_file = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/temp_files/cosmos_zp_correction.json'
    with open(zp_file, 'r') as f:
        zp_data = json.load(f)
    
    # Create a copy to avoid modifying the original table
    modified_table = data_table.copy()
    
    # Apply zero point corrections only to specified bands
    for band in allbands:
        mag_col = band + 'mag'
        if mag_col in modified_table.colnames:  # check if column exists
            modified_table[mag_col] = modified_table[mag_col] + zp_data[band]
    
    # Save the table with all columns (both modified and unmodified)
    header = 'objID,RA_ICRS,DE_ICRS,zsp,SNID,' + ','.join([f'{band}mag,e_{band}mag' for band in allbands])
    np.savetxt('cosmos_crossmatch_zp_correction.csv',
           modified_table,
           header=header,
           delimiter=',',
           fmt='%s')
    #modified_table.write('cosmos_crossmatch_zp_correction.csv', 
    #                    overwrite=True,
    #                    delimiter=',',
    #                    format='ascii.csv')
    
    return modified_table

############################################
# Creating a list of RA and DEC from Pantheon
############################################

# data_path = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/external_files/'
# pantheon_file = 'Pantheon_all_redshifts_PVs.csv'

data_path = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/sim_data/'
pantheon_file = 'pantheon+HR.csv'

objects = Table.read(data_path + pantheon_file, format="ascii.csv")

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
data_path_2 = '/Users/epadilla/OneDrive/STScI/mass-step/external_files/COSMOS2020_CLASSIC_R1_v2.2_p3.fits'
hdul = fits.open(data_path_2)
data = hdul[1].data
ra_2 = data['ALPHA_J2000']* u.deg
dec_2 = data['DELTA_J2000']* u.deg

# loop over the sources and find the closest source in the COSMOS catalog

close_sources = []
query_sources = []
for i in range(len(Ra)):
    c = SkyCoord(Ra[i], Dec[i], frame='icrs')
    sep = c.separation(SkyCoord(ra_2, dec_2, frame='icrs'))

    mask = sep.arcsec < 1  # creates boolean mask
    # Check if the source is within 1 arcsec
    if any(mask):
        #get the index of the sources within 1 arcsec
        idx = np.where(mask)[0]
        #filter the sources that are not galaxies
        idx = idx[data['lp_type'][idx] == 0]

        if len(idx) > 1:
            distances = sep[idx]
            size_galaxies = data['KRON_RADIUS'][idx]
            size_distance_relation = size_galaxies / distances

            #get the index of the source with the smallest distance
            idx = np.argmin(size_distance_relation)
            #append the index to the list
            close_sources.append(idx)
            query_sources.append(i)
            print(f'Source {i} is within 1 arcsec of source {idx}')

        elif len(idx) == 1:
            close_sources.append(idx)
            query_sources.append(i)
            print(f'only one source {i} that is within 1 arcsec of source {idx}')


    #print('-----------------------------')
print(f'There are {len(close_sources)} sources that are within 1 arcsec of a COSMOS source')
#save the new catalog
filtered_catalog = data[close_sources]
filtered_catalog = Table(filtered_catalog)
filtered_catalog.add_column(Column(name='SNID', data=objects['SNID'][query_sources]))
filtered_bands = filter_cosmos_columns(filtered_catalog, allbands)


### reading the csv file after creating it is casing problems but the columnnames need chaging 
### for the table to be the same as the output file 
filtered_bands = Table.read('data/cosmos/cosmos_crossmatch_data.csv', format='ascii.csv')
data_zp_corrected = adding_zp(filtered_bands, allbands)


#get unmatched sources 
'''
sdss_table = Table.read('temp_files/pcatd_pantheon_S82_mag_zp_corrected_crossmatched.csv', format='ascii.csv')
cosmos_table = Table.read('external_files/cosmos_crossmatch_data.csv', format='ascii.csv')
csp_table = ascii.read('external_files/csp_host_galay_phot.ascii', delimiter='\t')

get_unmatched_sources(cosmos_table, sdss_table, csp_table,  objects)
'''