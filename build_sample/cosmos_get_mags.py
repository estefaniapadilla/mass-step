import numpy as np
from astropy.io import fits
import astropy.units as u
from astropy.coordinates import SkyCoord
import time
import sys
import os
from astropy.io import ascii

allbands = ['CFHT_ustar', 'HSC_g', 'HSC_r', 'HSC_i', 'HSC_z', 'HSC_y',
                'SC_IB427', 'SC_IB464', 'SC_IA484', 'SC_IB505',
                'SC_IA527', 'SC_IB574', 'SC_IA624', 'SC_IA679',
                'SC_IB709', 'SC_IA738', 'SC_IA767', 'SC_IB827',
                'SC_NB711', 'SC_NB816', 'UVISTA_NB118',
                'SC_B', 'SC_gp', 'SC_V', 'SC_rp', 'SC_ip', 'SC_zp',
                'UVISTA_Y', 'UVISTA_J', 'UVISTA_H', 'UVISTA_Ks',
                'IRAC_CH1', 'IRAC_CH2']

mag_file = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/external_files/cosmos_hostphot_uncorrected_EAZY_new.csv'
zp_file = '/Users/epadilla/Library/CloudStorage/OneDrive-Personal/STScI/mass-step/external_files/cosmos_hostphot_corrected_EAZY_new.csv'


def fnu_to_abmag(fnu):
    return -2.5 * np.log10(fnu * 1e-29) - 48.6

def flux_err_to_mag_err(fnu, fnu_err):
    # Using error propagation: dmag = 2.5/ln(10) * (dfnu/fnu)
    return 2.5 * np.log10(np.e) * (fnu_err / fnu)


def sample_galaxies(zp_file, num_galaxies):
    file = ascii.read(zp_file)
    np.random.seed(42)
    n_samples = min(num_galaxies, len(file))
    indices = np.random.choice(len(file), size=n_samples, replace=False)
    indices = np.sort(indices)
    ids = [file['id'][i] for i in indices]
    return ids
#

def get_mags(file, output_file, num_galaxies=None):
    print(f"Reading input file: {file}")
    table = ascii.read(file)
    print(f"Found {len(table)} rows in table")
    
    # If num_galaxies is specified, get the sample indices first
    if num_galaxies is not None:
        ids = sample_galaxies(zp_file, num_galaxies)
        filter_criteria = np.isin(table['id'], ids)
        table = table[filter_criteria]
        print(f"Sampled {len(table)} galaxies")
    
    print(f"Writing to output file: {output_file}")
    with open(output_file, 'w') as fh:
        # Write header
        header = 'id,ra,dec,z_spec,' + ','.join([f'{b}mag,e_{b}mag' for b in allbands])
        fh.write(header + '\n')
        print("Wrote header")
        
        # Process base columns
        print("Processing base columns...")
        cols = [
            table['id'].astype(str),
            np.array([f"{x:.8f}" for x in table['ra']]),
            np.array([f"{x:.8f}" for x in table['dec']]),
            np.array([f"{x:.4f}" for x in table['z_spec']])
        ]
        
        # Process all bands
        print("Processing band columns...")
        for band in allbands:
            mags = fnu_to_abmag(table[f'fnu_{band}'])
            errs = flux_err_to_mag_err(table[f'fnu_{band}'], table[f'err_{band}'])
            cols.append(np.array([f"{x:.4f}" for x in mags]))
            cols.append(np.array([f"{x:.4f}" for x in errs]))
        
        # Write all rows
        print("Writing rows...")
        for row in zip(*cols):
            fh.write(','.join(row) + '\n')
        
        print("Finished writing file")


def main():
    get_mags(mag_file, 'cosmos_mags.csv', num_galaxies=500)
    get_mags(zp_file, 'cosmos_zp_mags.csv', num_galaxies=500)

if __name__ == '__main__':
    main()







