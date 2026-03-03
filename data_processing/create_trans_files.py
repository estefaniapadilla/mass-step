
import os
import eazy
import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
import pandas as pd

def merge_host_info(filedata):
    # data_path = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/sim_data/'
    # pantheon_file = 'pantheon+HR.csv'
    data = Table.read(filedata)
    data = data.to_pandas()
    data_path = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/external_files/'
    pantheon_file = 'all_redshifts_PVs.csv'

    #objects = Table.read(data_path + pantheon_file, format="ascii.csv")
    objects = pd.read_csv(data_path + pantheon_file)
    #data = data.rename(columns={'old_col_A': 'new_col_X'})

    data_merged = data.merge(objects[['SNID','RA','Dec','zcmb']], on = 'SNID')
    data_merged = data_merged.rename(columns={'SNID':'id', 'RA':'ra', 'Dec':'dec', 'zcmb':'z_spec' })
    columns = list(data_merged.columns[1:-3])
    columns_total = ['id', 'ra', 'dec', 'z_spec'] + columns
    data_merged = data_merged[columns_total]
    data_merged.to_csv(filedata[:-4]+'_new.csv')




def generate_translate_file(filename):
    print('generating translate file')
    # read csv file
    # Initialize lists to store the extracted data
    allid = []
    allra = []
    alldec = []
    allzspec = []
    fnu = []
    efnu = []
    ok_data = []
    data = Table.read(filename, format='ascii.csv')
    #drop columns that have the words 'F560W', 'F1130W', 'F127M', 'F139M', 'F153M', 'F128N', 'F1500W', 'F444W', 'F277W', 'F150W'
    data = data[[col for col in data.colnames if 'F560W' not in col and 'F1130W' not in col and 'F127M' not in col and 'F139M' not in col and 'F153M' not in col and 'F128N' not in col and 'F1500W' not in col and 'F444W' not in col and 'F277W' not in col and 'F150W' not in col]]
    for idx in range(len(data)):
        fnu_object = []
        efnu_object = []
        validbands = []
        num_validbands = 0
       
        # loop over the bands and get the fluxes and errors for each band
        #band = [col[4:] for col in data.colnames if 'fnu' in col][0:5]
        band = [col[4:] for col in data.colnames if 'fnu' in col]

        for f in band:
            fnu_col = 'fnu_' + f
            err_col = 'err_' + f
            #if 'fnu' in data.colnames:
            if fnu_col in data.colnames and err_col in data.colnames:
                flux = data[fnu_col][idx]
                err = data[err_col][idx]

                #check for nan values
                if not np.isnan(flux):
                    num_validbands += 1
                    validbands.append(f)

                #append the flux and error to the lists
                fnu_object.append(flux)
                efnu_object.append(err)

                
        
        #append other data and convert to numpy arrays

        allid.append(data['id'][idx])
        allra.append(data['ra'][idx])
        alldec.append(data['dec'][idx])
        allzspec.append(data['z_spec'][idx])
        fnu.append(fnu_object)
        efnu.append(efnu_object)
        valid_data = ~np.isnan(np.array(fnu_object))
        ok_data.append(valid_data)
        

    # Convert all inputs to numpy arrays
    allid = np.array(allid)
    allra = np.array(allra)
    alldec = np.array(alldec)
    allzspec = np.array(allzspec)
    fnu = np.array(fnu)
    efnu = np.array(efnu)
    ok_data = np.array(ok_data)
    fnu_columns = ['fnu_'+f for f in validbands]
    err_columns = ['err_'+f for f in validbands]
    zp = np.ones(len(validbands))

    return allid, allra, alldec, allzspec, fnu, efnu, ok_data, fnu_columns, err_columns, zp


 

#filename = 'external_files/sdss_crossmatch_flux_data.csv' #errors are mag errors
#filename = 'sdss_crossmatch_flux_data.csv' #errors fixed
#filename = 'external_files/high_quality_lowz_flux_data.csv'
#filename = 'temp_files/pcatd_pantheon_S82_flux_data.csv' #bundy crossmatch
#filename = 'temp_files/pcatd_pantheon_S82_mjflux_data.csv' #bundy crossmatch
#filename_change = 'external_files/csp_host_galaxy_mjflux.csv' #csp data #sdss+hst data
# merge_host_info(filename_change)
# filename = filename_change[:-4]+'_new.csv'
filename = 'DATA/sdss_hst/sdss_hst_mjflux.csv'
allid, allra, alldec, allzspec, fnu, efnu, ok_data,flux_columns, err_columns,zp = generate_translate_file(filename)
#f_numbers = np.array([156, 157, 158, 159, 160,161,162,163,120,121,262, 263,264,265]) #sdss+galex+2mass+ukirt #numbers accessed from filters/filter.res.latest.info
#f_numbers = np.array([156, 157, 158, 159, 160,262, 263,264,265]) #sdsss+ukirt #numbers accessed from filters/filter.res.latest.info
#f_numbers = np.array([425,427,429,430,431,432,433]) #sdsss+ukirt #numbers accessed from filters/filter.res.latest.info ugriYJH
f_numbers = np.array([205,203,156, 157, 158, 159, 160, 204, 215, 216, 241, 202, 346, 345 ]) #sdss+hst #numbers accessed from filters/filter.res.latest.info

tab, tr = eazy.photoz.PhotoZ._csv_from_arrays(allid, allra, alldec,
                                                  allzspec, fnu, efnu, ok_data,
                                                  flux_columns, err_columns,
                                                  zp, f_numbers)

#remove duplicate columns with the same id number
tab_new = tab.group_by('id').groups.aggregate(np.mean)


# WRite to a csv that we will pass into params
#cat_name = 'lowz_hostphot_uncorrected_EAZY.csv'
#cat_name = 'pcatd_pantheon_S82_hostphot_uncorrected_EAZY.csv'
cat_name = 'sdss_hst_hostphot_uncorrected_EAZY.csv'
tab_new.write(cat_name, overwrite=True)

#trans_name = 'lowz_eazy_translatefile.csv'
#trans_name = 'pcatd_pantheon_S82_eazy_translatefile.csv'
trans_name = 'sdss_hst_eazy_translatefile.csv'
tr.write(trans_name, overwrite=True)
    
