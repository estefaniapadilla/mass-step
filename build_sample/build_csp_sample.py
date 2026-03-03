import numpy as np
from astropy.io import ascii
from astropy.table import Table
import json
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.io import fits
import re
import pandas as pd


def merge_host_info(filedata):
    # data_path = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/sim_data/'
    # pantheon_file = 'pantheon+HR.csv'
    #data = Table.read(filedata)
    data = pd.read_csv(filedata, delimiter='\t')
    #data = data.to_pandas()
    data_path = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/external_files/'
    pantheon_file = 'all_redshifts_PVs.csv'

    #objects = Table.read(data_path + pantheon_file, format="ascii.csv")
    objects = pd.read_csv(data_path + pantheon_file)
    #data = data.rename(columns={'old_col_A': 'new_col_X'})

    data_merged = data.merge(objects[['SNID','RA','Dec','zcmb']], on = 'SNID')
    data_merged = data_merged.rename(columns={'SNID':'id', 'RA':'ra', 'Dec':'dec', 'zcmb':'z_spec' })
    return data_merged

def extract_error(flux_str):
    if flux_str is np.ma.masked or flux_str is None:
        return np.nan
    if isinstance(flux_str, bytes):
        flux_str = flux_str.decode('utf-8')
    match = re.search(r'\((\d+)\)', flux_str)
    if match:
        return float(match.group(1)) / 100  # e.g., '08' -> 0.08
    else:
        return np.nan  # No error present


def extract_flux(flux_str):
    if flux_str is np.ma.masked or flux_str is None:
        return np.nan
    if isinstance(flux_str, bytes):
        flux_str = flux_str.decode('utf-8')
    try:
        match = re.match(r'([0-9.]+)', flux_str)
    except:
        print(f'failed and tha flux string is {flux_str} ')
        match = False
    if match:
        return float(match.group(1))
    else:
        return np.nan

def abmag_to_fnu(abmag):
    """Convert AB magnitude to flux density in microjanskies"""
    return 1e29 * (10 ** ((abmag + 48.6) / -2.5))

def mag_to_flux_and_error(mag, mag_error):
    """
    Convert AB magnitude and error to flux (microjanskies) and flux error.

    Parameters:
    - mag: AB magnitude (float or array)
    - mag_error: Magnitude error (float or array)

    Returns:
    - flux_error: Flux error in microjanskies
    """
    flux = abmag_to_fnu(mag)
    flux_error = flux * np.log(10) * (mag_error / 2.5)
    
    # Handle invalid or extreme values
    flux_error = np.where(flux > 1e-10, flux_error, np.nan)
    return flux, flux_error


def convert_abmagfile_mjflux(ab_file, flux_file, zp=False):
    flux_data = Table.read(ab_file, format='ascii.csv',  delimiter='\t' )
    flux_new = flux_data.copy()
    if zp:
        zp_file = 'temp_files/bundy_zp_correction.json'
        with open(zp_file, 'r') as f:
            zp_dict = json.load(f)
    
    #get the flux and flux error
    filters = [f for f in flux_data.colnames[3:]]
    #get the flux and flux error
    for f in filters:
        flux = flux_data[f]
        
        flux_val = np.array([extract_flux(s) for s in flux])
        flux_err = np.array([extract_error(s) for s in flux])

        abmag, abmagerr = mag_to_flux_and_error(flux_val, flux_err)
        flux_data['fnu_'+f] = abmag
        flux_data['err_'+f] = abmagerr
        #flux_data.rename_column('fnu_'+f, f+'mag')
        #flux_data.rename_column('err_'+f, 'e_'+f+'mag')

        if zp:
            flux = flux_new['fnu_'+f]
            fluxerr = flux_new['err_'+f]
            abmag, abmagerr = abmag_to_fnu(flux, fluxerr)
            flux_new['fnu_'+f] = abmag + zp_dict[f]
            flux_new['err_'+f] = abmagerr
            #rename the columns
            flux_new.rename_column('fnu_'+f, f+'mag')
            flux_new.rename_column('err_'+f, 'e_'+f+'mag')
    
    print('check the zp correction')
        
    #wirte the files
    flux_data.write(flux_file, format='ascii.csv', overwrite=True)
    if zp:
        flux_new.write(flux_file[:-4]+'_zp_corrected.csv', format='ascii.csv', overwrite=True)


def mag_zp_corrected(mag_file):

    mag_data = merge_host_info(mag_file)
    #mag_data = Table.read(mag_file, format='ascii.csv',  delimiter='\t' )


    zp_file = 'temp_files/CSP_zp_correction.json'
    with open(zp_file, 'r') as f:
        zp_dict = json.load(f)

    filters = [f for f in mag_data.columns[3:-4]]
    #get the flux and flux error
    for f in filters:
        mag_filt = mag_data[f]
        mag_val = np.array([extract_flux(s) for s in mag_filt])
        mag_err = np.array([extract_error(s) for s in mag_filt])
        mag_data[f] = mag_val #+ zp_dict[f]
        mag_data['e_'+f+'mag'] = mag_err
        #rename the columns
        mag_data =mag_data.rename(columns={f : f+'mag'})
        mag_data = mag_data.rename(columns={'id': 'objID'})
        mag_data= mag_data.rename(columns ={'z_spec':'zsp'})
        #mag_data = mag_data.drop('Unnamed: 10', axis=1)

    print(mag_data)
    #mag_data.to_csv(mag_file[:-6]+'_zp_corrected.csv', index=False)
    mag_data.to_csv(mag_file[:-6]+'_mag.csv', index=False)

        #flux.rename_column('err_'+f, 'e_'+f+'mag')


def main():
    abmag_file = 'external_files/csp_host_galay_phot.ascii'
    flux_mjfile = 'external_files/csp_host_galaxy_mjflux.csv'

    #convert_abmagfile_mjflux(abmag_file, flux_mjfile)
    mag_zp_corrected(abmag_file)


if __name__ == "__main__": 
    main()