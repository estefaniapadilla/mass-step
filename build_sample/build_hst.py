import numpy as np
from astropy.io import ascii
from astropy.table import Table
import json
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.io import fits
import re
import pandas as pd
from matplotlib import pyplot as plt

filters_wavelenghts = {
    'F160W': 16000,
    'F125W': 12500,
    'F105W': 10500,
    'F140W': 14000,
    'F132N': 13200,
    'u': 3650,
    'g': 4800,
    'r': 6200,
    'i': 7700,
    'z': 9000,
    'F625W': 6250,
    'F775W': 7797.3,
    'F110W': 11000,
    'F105W': 10500,
    'F130N': 13000,
    'F139M': 13900,
    'F153M': 15300,
    'F128N': 12800,
    'F1500W': 15000,
    'F444W': 4440,
    'F277W': 2770,
    'F150W': 15000,
    'F1130W': 11300,
    'F127M': 12700,
    'F139M': 13900,
    'F153M': 15300,
    'F128N': 12800,
    'F1500W': 15000,
    'F444W': 4440,
    'F277W': 27700,
    'F150W': 15000,
    'F560W': 56000,
}


def merge_host_info(filedata):
    # data_path = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/sim_data/'
    # pantheon_file = 'pantheon+HR.csv'
    #data = Table.read(filedata)
    #data = pd.read_csv(filedata, delimiter='\t')
    data = pd.read_csv(filedata)
    #drop the ra and dec columns
    data = data.drop(columns=['ra', 'dec'])
    #data = filedata.to_pandas()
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
    flux_data = Table.read(ab_file, format='ascii.csv',  delimiter=',' )
    flux_new = flux_data.copy()
    if zp:
        zp_file = 'temp_files/bundy_zp_correction.json'
        with open(zp_file, 'r') as f:
            zp_dict = json.load(f)
    
    #get the flux and flux error
    #filters = [f for f in flux_data.colnames[3:]]
    filters = [f for f in flux_data.colnames if 'Mag' in f or 'mag' in f]
    #drop filters that have the word 'instrumental' or 'kron'
    filters = [f for f in filters if 'Instrumental' not in f and 'kron' not in f and 'N/A' not in f and 'err' not in f and 'Error' not in f]
    #get the flux and flux error
    for f in filters:
        flux = flux_data[f]
        try:
            flux_err = flux_data[f+'_err']
        except:
            flux_err = flux_data[f+'_Error']
        
        # Convert string values to float, handling comma-separated values
        flux_val = np.array([float(s) for s in flux])
        flux_err = np.array([float(s) for s in flux_err])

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
    #remove the columns that do not start with fnu_ or err_ and keep SNID, RA, Dec, z_spec
    flux_data = flux_data[['SNID'] + [col for col in flux_data.colnames if col.startswith('fnu_') or col.startswith('err_')]]
    flux_new = flux_new[['SNID'] + [col for col in flux_new.colnames if col.startswith('fnu_') or col.startswith('err_')]]

    #get the z_spec from merge_host_info
    flux_data = merge_host_info(flux_data)
    #rename the columns snid, sn_ra, sn_dec, z_spec
    #chnage the order of the columns
    flux_data = flux_data[['id', 'ra', 'dec', 'z_spec'] + [col for col in flux_data.columns if col.startswith('fnu_') or col.startswith('err_')]]
   
    flux_data.to_csv(flux_file, index=False)
    if zp:
        flux_new.write(flux_file[:-4]+'_zp_corrected.csv', format='ascii.csv', overwrite=True)


def mag_zp_corrected(mag_file):

    mag_data = merge_host_info(mag_file)
    #mag_data = Table.read(mag_file, format='ascii.csv',  delimiter='\t' )


    zp_file = 'temp_files/sdss_hst_zp_correction.json'
    with open(zp_file, 'r') as f:
        zp_dict = json.load(f)

    filters = ['F160W_Mag', 'F125W_Mag', 'u_mag', 'g_mag', 'r_mag', 'i_mag', 'z_mag', 'F140W_Mag', 'F775W_Mag', 'F110W_Mag', 'F105W_Mag']    #filters = [f for f in mag_data.columns[3:-4]]

    #create a new dataframe with the filters
    mag_new = mag_data[['id', 'ra', 'dec', 'z_spec'] ]
    #get the flux and flux error
    for f in filters:
        mag_filt = mag_data[f]
        if f == 'F110W_Mag':
            print('check here')
        try:
            mag_filt_err = mag_data[f+'_Error']
        except:
            mag_filt_err = mag_data[f+'_err']
        mag_val = np.array([float(s) for s in mag_filt])
        mag_err = np.array([float(s) for s in mag_filt_err])
        
        if f.startswith('F'):
            if np.isnan(zp_dict[f]):
                zp_dict[f] = 0
                print('check here')
            mag_new[f[:-4]+'mag'] = mag_val + zp_dict[f] +2.5*np.log10(0.5) #also adding the half light radius correction
        else:
            mag_new[f[:-4]+'mag'] = mag_val + zp_dict[f] 
        mag_new['e_'+f[:-4]+'mag'] = mag_err
            #rename the columns
        #mag_data =mag_data.rename(columns={f : f+'mag'})
    mag_new = mag_new.rename(columns={'id': 'objID'})
    mag_new= mag_new.rename(columns ={'z_spec':'zsp'})
        #mag_data = mag_data.drop('Unnamed: 10', axis=1)

    print(mag_new)
    #mag_data.to_csv(mag_file[:-6]+'_zp_corrected.csv', index=False)
    
    mag_new.to_csv(mag_file[:-8]+'_zp_corrected.csv', index=False)

        #flux.rename_column('err_'+f, 'e_'+f+'mag')

def plot_mag(mag_file):
    mag_file = pd.read_csv(mag_file)
    filters = [f for f in mag_file.columns if 'mag' in f or 'Mag' in f]
    #drop filters that have the word 'instrumental' or 'kron'
    filters = [f for f in filters if 'Instrumental' not in f and 'kron' not in f and 'N/A' not in f and 'err' not in f and 'Error' not in f]
    filters = [f for f in filters if 'e_' not in f]
    #put filters in order of wavelength
    #filters = sorted(filters, key=lambda x: filters_wavelenghts[x.split('_')[0]])
    filters = sorted(filters, key=lambda x: filters_wavelenghts[x[:-3]])
    for i , (index, mag_row) in enumerate(mag_file.iterrows()):
        print(f"Processing row {i} (SNID: {mag_row.get('SNID', 'Unknown')})")
        
        # Create a new figure for each row
        plt.figure(figsize=(10, 6))
        
        for f in filters:
            try:
                mag_err = mag_row[f+'_err']
                key_err = f+'_err'
            except:
                # mag_err = mag_row[f+'_Error']
                # key_err = f+'_Error'
                mag_err = mag_row['e_'+f]
                key_err = 'e_'+f
            
            #print(f"Debug: mag_row[f] = {repr(mag_row[f])}, type = {type(mag_row[f])}")
            if pd.isna(mag_row[f]) or mag_row[f] == '' or str(mag_row[f]).strip() == '' or str(mag_row[f]).lower() == 'nan':
                print(f"Skipping {f} because value is: {repr(mag_row[f])}")
                continue

            #wavelength = filters_wavelenghts[f.split('_')[0]]
            wavelength = filters_wavelenghts[f[:-3]]
            if len(str(mag_row[f]).split(',')) > 1:
                mag_values = [float(x.strip()) for x in str(mag_row[f]).split(',')]
                for j in range(len(mag_values)):
                    plt.plot(wavelength, mag_values[j], 'o', label=f"{f}_{j}")
                    plt.gca().invert_yaxis()
                    plt.legend()
                #detemerine whih point is the best one
                input_str = input(f'Which point(s) do you want for {f}? (e.g., 0,1,2 or just 0 or 012345): ')
                try:
                    # Parse the input - could be single number, comma-separated, or consecutive digits
                    if ',' in input_str:
                        # Multiple indices with commas
                        indices = [int(x.strip()) for x in input_str.split(',')]
                        selected_values = [mag_values[i] for i in indices]
                        new_value = np.mean(selected_values)
                        mag_file.loc[index, f] = new_value
                        mag_file.loc[index, key_err] = np.mean([float(mag_row[key_err].split(',')[i]) for i in indices])
                        print(f"Selected indices {indices}, values {selected_values}, average: {new_value}")
                    elif len(input_str) > 1 and input_str.isdigit():
                        # Consecutive digits like "012345"
                        indices = [int(digit) for digit in input_str]
                        selected_values = [mag_values[i] for i in indices]
                        new_value = np.mean(selected_values)
                        mag_file.loc[index, f] = new_value
                        mag_file.loc[index, key_err] = np.mean([float(mag_row[key_err].split(',')[i]) for i in indices])

                        print(f"Selected indices {indices}, values {selected_values}, average: {new_value}")
                    else:
                        # Single index
                        idx = int(input_str)
                        new_value = mag_values[idx]
                        mag_file.loc[index, f] = new_value
                        mag_file.loc[index, key_err] = float(mag_row[key_err].split(',')[idx])
                        print(f"Selected index {idx}, value: {new_value}")
                except (ValueError, IndexError) as e:
                    print(f"Invalid input: {e}. Using first value.")
                    mag_row[f] = mag_values[0]
            else:
                # For single values, check if they're valid numbers
                try:
                    float(mag_row[f])
                    plt.plot(wavelength, float(mag_row[f]), 'o', label=f, color='k')
                except (ValueError, TypeError):
                    print(f"Skipping {f} because value is not a valid number: {repr(mag_row[f])}")
                    continue
        
        # Customize and show the plot for this row
        plt.xlabel('Wavelength (Angstroms)')
        plt.ylabel('Magnitude')
        #plt.title(f'Row {i} - SNID: {mag_row.get("SNID", "Unknown")}')
        plt.title(f'Row {i} - SNID: {mag_row.get("objID", "Unknown")}')
        plt.gca().invert_yaxis()
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Ask if user wants to continue to next row
        continue_plot = input(f"Press Enter to continue to next row, or 'q' to quit: ")
        if continue_plot.lower() == 'q':
            break
    
    # Save the updated DataFrame
    output_file = mag_file.replace('.csv', '_processed.csv')
    mag_file.to_csv(output_file, index=False)
    print(f"Updated data saved to: {output_file}")

                
   

def main():
    #test how many crossmatches sdss has alone
    survey = 'hst'
    #abmag_file = 'DATA/sdss_hst/sdss_'+survey+'_merged_cleaned_new.csv'
    abmag_file = 'DATA/sdss_hst/sdss_'+survey+'_merged_cleaned_zp_corrected.csv'
    flux_mjfile = 'DATA/sdss_hst/sdss_'+survey+'_mjflux.csv'

    plot_mag(abmag_file)
    #convert_abmagfile_mjflux(abmag_file, flux_mjfile)
    #mag_zp_corrected(abmag_file)


if __name__ == "__main__": 
    main()

     




   