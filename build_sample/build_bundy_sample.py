
import numpy as np
from astropy.io import ascii
from astropy.table import Table
import json
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.io import fits

def nanomaggies_to_abmag(nanomaggies, nanomaggies_err):
    """Convert nanomaggies to AB magnitude"""
    #check that the nanomaggies are positive else set to Nan
    
    #convert from nanommaggies to maggies
    maggies = nanomaggies/1e9
    maggies_err = nanomaggies_err/1e9
    abmag = -2.5 * np.log10(maggies) 
    abmag_err = (2.5 /np.log(10))*(maggies_err/maggies) #from error propagation 
    return abmag, abmag_err

def abmag_to_fnu(abmag):
    """Convert AB magnitude to flux density in microjanskies"""
    return 1e29 * (10 ** ((abmag + 48.6) / -2.5))

def fluxmj_err_to_mag_err(fnu, fnu_err):
    # Using error propagation: dmag = 2.5/ln(10) * (dfnu/fnu)
    abmag = -2.5 * np.log10(fnu * 1e-29) - 48.6
    abmag_err = 2.5 * np.log10(np.e) * (fnu_err / fnu)
    return abmag, abmag_err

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

def rename_2mass_columns(table, index_2mass):
    """
    Rename 2MASS columns to standardized names.
    
    Parameters:
    -----------
    table : list of astropy.table.Table
        Tables containing 2MASS data
    index_2mass : int
        Index of the 2MASS table
        
    Returns:
    --------
    list of astropy.table.Table
        Tables with renamed columns
    """
    table[index_2mass].rename_column('Jmag', 'J2MASS')
    table[index_2mass].rename_column('e_Jmag', 'e_J2MASS')
    table[index_2mass].rename_column('Hmag', 'H2MASS')
    table[index_2mass].rename_column('e_Hmag', 'e_H2MASS')
    table[index_2mass].rename_column('Kmag', 'K2MASS')
    table[index_2mass].rename_column('e_Kmag', 'e_K2MASS')
    return table

def apply_zp_correction(merged_file, output_file, survey='2mass'):
    #read the merged file
    output_file = merged_file[:-4]+'_zp_corrected.csv'
    lowz_data = Table.read(merged_file, format='ascii.csv')
    
    #read json file
    #with open('mass-step/'+catalog_dic[survey]['zp_file'], 'r') as f:
    with open('external_files/bundy_zp_dict.json', 'r') as f:
        zp_dict = json.load(f)
    # Convert the dictionary to a Table
    zp_data = Table(rows=[zp_dict])  # Create a single-row table from the dictionary
    

    for col in zp_dict.keys():  # Use dictionary keys instead of table columns
        if col in lowz_data.colnames:
            print(col)
            lowz_data[col] = lowz_data[col] + zp_dict[col]  # Use dictionary value directly
            #sometimes the zp has 'mag' in the name check if it is the case
        try:
            lowz_data[col+'mag'] = lowz_data[col+'mag'] + zp_dict[col]  # Use dictionary value directly
            print(col+'mag')
        except:
            pass

        
    # Create list of columns to keep
    # columns_to_keep = []
    # columns_to_keep.extend(['objID', 'ra', 'dec', 'spec_z'])  # Essential columns
    # columns_to_keep.extend(zp_data.colnames)  # ZP corrected columns
    # columns_to_keep.extend([f'err_{col}' for col in zp_data.colnames])  # Error columns
    # columns_to_keep.extend([f'e_{col}' for col in zp_data.colnames])  # Error columns
    # columns_to_keep.extend([f'{col}mag' for col in zp_data.colnames])  # Error columns
    # columns_to_keep.extend([f'e_{col}mag' for col in zp_data.colnames])  # Error columns
    # Keep only the desired columns

    #we are now doing that in the merged function 
    # columns_wanted = columns_to_keep(lowz_data, zp_dict)
    # columns_to_drop = [col for col in lowz_data.colnames if col not in columns_wanted]
    # lowz_data.remove_columns(columns_to_drop)

    #rename the columns
    lowz_data.rename_column('spec_z', 'zsp')
    # Do this:
    try:
        for col in ['u', 'g', 'r', 'i', 'z', 'J2MASS', 'H2MASS', 'K2MASS']:
            lowz_data.rename_column(col, col+'mag')
    except:
        print('columns already renamed')
    for col in lowz_data.colnames:
        if 'err_' in col:
            lowz_data.rename_column(col, 'e_'+col[4:]+'mag')
        if 'e_' in col and 'mag' not in col:
            lowz_data.rename_column(col, col+'mag')

    #open file from eazy that have good fits and filter the table that match the objID        
    #eazy_good_fits = Table.read('mass-step/external_files/lowz_hostphot_corrected_EAZY.csv', format='ascii.csv')
    
    
    # Create mask for matching IDs with the data from eazy
    #mask = np.isin(lowz_data['objID'], eazy_good_fits['id']) # this is where we get duplicates cause the objID is not fully written out
    # Apply mask to both tables
    #lowz_data = lowz_data[mask]

    #save the zp corrected file
    lowz_data.write(output_file, format='ascii.csv', overwrite=True)

    return None

def convert_file_nanomaggies_to_mjflux(nanomaggies_file, output_file):
    flux_data = Table.read(nanomaggies_file, format='ascii.csv')
    #capitalize all the column names
    flux_data.rename_columns(flux_data.colnames, [col.upper() for col in flux_data.colnames])
    #get the flux and flux error
    filters = [f[0] for f in flux_data.colnames if 'FNUERR' in f]

    #get the flux and flux error
    for filter in filters:
        flux = flux_data[filter+'FNU']
        fluxerr = flux_data[filter+'FNUERR']

        abmag, abmagerr = nanomaggies_to_abmag(flux, fluxerr)
        f_mj,f_mj_err = mag_to_flux_and_error(abmag, abmagerr)
        #update the colums
        flux_data[filter+'FNU'] = f_mj
        flux_data[filter+'FNUERR'] = f_mj_err
        #rename the columns
        if filter in filters[:5]:
            filter_rename = filter.lower()
        else:
            filter_rename = filter
        flux_data.rename_column(filter+'FNU', 'fnu_'+filter_rename)
        flux_data.rename_column(filter+'FNUERR', 'err_'+filter_rename)

    #rename the columns SNID, RAhostdef, Dechostdeg
    try:
        flux_data.rename_column('# SNID', 'id')
        flux_data.rename_column('pcatd_ra', 'ra')
        flux_data.rename_column('pcatd_dec', 'dec')
        flux_data.rename_column('zspec_obj_dr10', 'z_spec')

    except:
        flux_data.rename_column('OBJID', 'id')
        flux_data.rename_column('RA', 'ra')
        flux_data.rename_column('DEC', 'dec')
        flux_data.rename_column('Z_SPECOBJ_DR10', 'z_spec')
    
    #save the file
    flux_data.write(output_file, format='ascii.csv', overwrite=True)

def convert_mjflux_abmagfile(flux_file, ab_file, zp=False):
    flux_data = Table.read(flux_file, format='ascii.csv')
    flux_new = flux_data.copy()
    zp_file = 'temp_files/bundy_zp_correction.json'
    with open(zp_file, 'r') as f:
        zp_dict = json.load(f)
    #read json file

    #get the flux and flux error
    filters = [f[-1] for f in flux_data.colnames if 'fnu' in f]
    #get the flux and flux error
    for f in filters:
        flux = flux_data['fnu_'+f]
        fluxerr = flux_data['err_'+f]
        abmag, abmagerr = fluxmj_err_to_mag_err(flux, fluxerr)
        flux_data['fnu_'+f] = abmag
        flux_data['err_'+f] = abmagerr
        flux_data.rename_column('fnu_'+f, f+'mag')
        flux_data.rename_column('err_'+f, 'e_'+f+'mag')

        if zp:
            flux = flux_new['fnu_'+f]
            fluxerr = flux_new['err_'+f]
            abmag, abmagerr = fluxmj_err_to_mag_err(flux, fluxerr)
            flux_new['fnu_'+f] = abmag + zp_dict[f]
            flux_new['err_'+f] = abmagerr
            #rename the columns
            flux_new.rename_column('fnu_'+f, f+'mag')
            flux_new.rename_column('err_'+f, 'e_'+f+'mag')
    
    print('check the zp correction')
        
    #wirte the files
    flux_data.write(ab_file, format='ascii.csv', overwrite=True)
    if zp:
        flux_new.write(ab_file[:-4]+'_zp_corrected.csv', format='ascii.csv', overwrite=True)

def crossmatch_bundy_sdss(bundy_file, nanomaggies_file):
    #open fits file
    hdul = fits.open(bundy_file)
    #get the data
    data = hdul[1].data
    #get the coordinates
    gal = data[(data['Z_SPECOBJ_DR10'] > 0.01) & (data['Z_SPECOBJ_DR10'] < 0.8)]

    print(len(gal))
    columns_to_keep = ['OBJID', 'RA', 'DEC', 'Z_SPECOBJ_DR10','UFNU','UFNUERR','GFNU','GFNUERR','RFNU','RFNUERR','IFNU','IFNUERR','ZFNU','ZFNUERR',
                       'YFNU', 'YFNUERR', 'JFNU', 'JFNUERR', 'HFNU', 'HFNUERR', 'KFNU', 'KFNUERR']
    # Convert the FITS_rec object to an Astropy Table, which allows column selection
    gal_table = Table(gal)

    # Select only the desired columns
    gal_table = gal_table[columns_to_keep]
    
    #save the table
    gal_table.write(nanomaggies_file, format='ascii.csv', overwrite=True)
    
        


def main():
    #bundy full sample
    # bundy_file = '/Users/epadilla/Downloads/pcatd_mColAper4_S82coadd_v4_0.fits'
    # nanomaggies_file = 'temp_files/pcatd_pantheon_S82_nanomagflux_data.csv'
    # flux_mjfile = 'temp_files/pcatd_pantheon_S82_mjflux_data.csv'
    # abmag_file = 'temp_files/pcatd_pantheon_S82_mag.csv'

    #bundy crossmatch
    nanomaggies_file = 'temp_files/pcatd_pantheon_S82_crossmatched.txt' #bhavin's crossmatches in nanomaggies
    flux_mjfile = 'temp_files/pcatd_pantheon_S82_mjflux_crossmatched.csv'
    abmag_file = 'temp_files/pcatd_pantheon_S82_mag_crossmatched.csv'
    
    #crossmatch the files
    #crossmatch_bundy_sdss(bundy_file, nanomaggies_file)
    #read the flux file
    #convert_file_nanomaggies_to_mjflux(nanomaggies_file, flux_mjfile)
    convert_mjflux_abmagfile(flux_mjfile, abmag_file, zp=True)

        

if __name__ == '__main__':
    main()