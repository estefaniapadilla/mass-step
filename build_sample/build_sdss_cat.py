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
from astropy.table import vstack, join
from astropy.table import Table, unique
import matplotlib.pyplot as plt
import json
import warnings
from astropy.utils.exceptions import AstropyWarning
import gc
import pickle
from requests.exceptions import Timeout
import psutil

# Suppress specific warnings
warnings.filterwarnings('ignore', category=AstropyWarning)

# Define possible keywords for RA and Dec
ra_keywords = {'RA_ICRS', 'ra', 'RA', 'RAJ2000', 'right_ascension'}
dec_keywords = {'DE_ICRS', 'dec', 'DEC', 'DEJ2000', 'declination'}

# Catalog dictionary with default values
catalog_dic = {
    'sdss': {
        'catalog': 'V/154', 
        'r': 0.1 * u.arcsec, 
        'output_csv': 'sdss_crossmatch_data.csv', 
        'flux_output_csv': 'sdss_crossmatch_flux_data.csv'
    }, 
    'goods-s': {
        'catalog': 'J/ApJS/244/16', 
        'r': 5.0 * u.arcsec,  
        'output_csv': 'goods-s_crossmatch_data.csv',
        'flux_output_csv': 'goods-s_crossmatch_flux_data.csv'
    },
    'goods-n': {
        'catalog': 'J/ApJS/243/22', 
        'r': 1.0 * u.arcsec,  
        'output_csv': 'goods-n_crossmatch_data.csv', 
        'flux_output_csv': 'goods-s_crossmatch_flux_data.csv'
    },
    'cosmos': {
        'catalog': 'J/ApJS/258/11', 
        'r': 1.0 * u.arcsec,  
        'output_csv': 'temp_files/cosmos_crossmatch_data.csv', 
        'flux_output_csv': 'cosmos_crossmatch_flux_data.csv',
        'zp_file': 'temp_files/cosmos_zp_correction.json'
    },
    '2mass': {
        'catalog': ['V/154','II/335', 'II/310', 'II/246'], #sdsss, galex, ukirt, 2mass
        'r': 1.0 * u.arcsec,  
        'output_csv': 'high_quality_lowz_data.csv', 
        'flux_output_csv': 'high_quality_lowz_flux_data.csv',
        'zp_file': 'temp_files/sdss_zp_correction.json'
    }
}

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
    return flux_error

def getkeys_hack(hdr):
    """
    Have to use this function temporarily because
    the astropy.io.fits.header.Header keys() method
    isn't working as expected. It yields a generator
    function but iterating over that function does not
    give the expected header keywords.
    """
    hdrkeys = []
    for card in hdr._cards:
        kw = card.keyword
        if 'TYPE' in kw:
            hdrkeys.append(card.value)
    return hdrkeys

def find_keyword(column_names, keywords):
    """
    Find the first matching keyword in the column names.
    
    Parameters:
    -----------
    column_names : list
        List of column names to search
    keywords : set
        Set of possible keywords to match
        
    Returns:
    --------
    str
        First matching keyword found
        
    Raises:
    -------
    KeyError
        If no matching keyword is found
    """
    for keyword in keywords:
        if keyword in column_names:
            return keyword
    raise KeyError(f"None of the keywords {keywords} found in the column names")

def average_columns(table):
    """
    Create a single row table with the first non-null value from each column.
    
    Parameters:
    -----------
    table : astropy.table.Table
        Table with multiple rows
        
    Returns:
    --------
    astropy.table.Table
        Single row table with averaged values
    """
    colnames = table.colnames
    avg_row = []
    for col in colnames:
        non_null_values = table[col][~table[col].mask] if hasattr(table[col], 'mask') else table[col]
        first_non_nan = next((val for val in non_null_values if val is not np.ma.masked), None)
        avg_row.append(first_non_nan)
        
    single_row_table = Table(rows=[avg_row], names=colnames, dtype=[table[col].dtype for col in colnames])
    
    # Check if one of the types is object and fill NaN values
    if any([np.issubdtype(single_row_table[col].dtype, np.object_) for col in single_row_table.colnames]):
        single_row_table = single_row_table.filled(np.nan)
    return single_row_table

def distance(ra1, dec1, ra2, dec2):
    """Calculate angular distance between two points in degrees"""
    return np.sqrt((ra1-ra2)**2 + (dec1-dec2)**2)

def get_closest_object(table, coord):
    """
    Takes a table of objects and a coordinate, returns a table with only the closest object.
    
    Parameters:
    -----------
    table : astropy.table.Table
        Table containing multiple objects with RA/Dec coordinates
    coord : astropy.coordinates.SkyCoord
        Reference coordinate to measure distances from
        
    Returns:
    --------
    astropy.table.Table
        Table containing only the closest object
    """
    # Get reference coordinates
    ra_ref = coord.ra.deg
    dec_ref = coord.dec.deg
    
    # Find RA/Dec column names in table
    ra_key = find_keyword(table.colnames, ra_keywords)
    dec_key = find_keyword(table.colnames, dec_keywords)
    
    # Calculate distances to all objects
    distances = distance(ra_ref, dec_ref, table[ra_key], table[dec_key])
    
    # Get index of minimum distance
    min_idx = np.argmin(distances)
    
    # Return table with only the closest object
    return table[min_idx:min_idx+1]

def ensure_consistent_types_size(tables, coord):
    """
    Ensures all columns in the tables have consistent data types.
    Converts object-type columns containing `None` to np.nan and attempts
    to cast numeric-like columns to float.
    
    Parameters:
    -----------
    tables : list of astropy.table.Table
        Tables to process
    coord : astropy.coordinates.SkyCoord
        Reference coordinate for finding closest object
        
    Returns:
    --------
    list of astropy.table.Table
        Processed tables with consistent types
    """
    processed_tables = []
    for table in tables:
        if len(table) > 1:
            table = get_closest_object(table, coord)
        
        # Create a copy of the table to avoid modifying the original
        processed_table = table.copy()
        
        for colname in processed_table.colnames:
            col = processed_table[colname]
            
            # If dtype is object, clean and attempt conversion to float
            if col.dtype == object:
                # Replace None or 'None' with np.nan
                col = [np.nan if val is None or (isinstance(val, str) and val.strip().lower() == 'none') else val for val in col]
                col = np.array(col, dtype=object)  # Recreate as numpy array
            
            #new column for the ID
            if 'ID' in processed_table.colnames:
                processed_table['ID'] = processed_table['ID'].astype(str)
            
            # Attempt to cast to float if possible
            try:
                col = col.astype(float)
            except (ValueError, TypeError):
                col = col.astype(str)  # If conversion fails, fallback to string
            
            # Update column in the processed table
            processed_table[colname] = col
            
        processed_tables.append(processed_table)

    return processed_tables

def custom_outer_join_no_key(tables):
    """
    Join multiple tables without a common key.
    
    Parameters:
    -----------
    tables : list of astropy.table.Table
        Tables to join
        
    Returns:
    --------
    astropy.table.Table
        Combined table
    """
    # Concatenate all tables
    tables_2 = [table for table in tables]
    for table in tables_2:
        if 'ID' in table.colnames:
            table['ID'] = table['ID'].astype(str)
       
    combined_table = vstack(tables_2, join_type='outer')
    
    # Handle merging of rows manually if needed
    # For example, you can average columns with the same name
    combined_table = average_columns(combined_table)
    
    return combined_table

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

def convert_to_fluxes(input_file, output_file=None, catalog_name='2mass'):
    """
    Convert magnitudes in a catalog to fluxes.
    
    Parameters:
    -----------
    input_file : str
        Path to the input file with magnitude data
    output_file : str, optional
        Path to save the flux data. If None, uses the default from catalog_dic
    catalog_name : str, default='2mass'
        Name of the catalog to get default output file if needed
        
    Returns:
    --------
    str
        Path to the saved flux data file
    """
    if output_file is None:
        output_file = catalog_dic[catalog_name]['flux_output_csv']
    
    print(f'Converting {input_file} to fluxes...')
    data = Table.read(input_file, format='ascii.csv')
    
    # Convert to astropy table and choose the columns we need to convert
    data = Table(data)
    
    # Go through the columns and rename appropriately
    for col in data.colnames:   
        if 'mag' in col:
            data.rename_column(col, col[:-3])
        if 'err' in col:
            # Drop the two 'rr' in the 'err'
            colname = col[0]+col[3:]
            data.rename_column(col, colname)
            
    columns_coord = ['objID', 'ra', 'dec', 'spec_z']
    columns_filts = ['u', 'g', 'r', 'i', 'z', 'J', 'H', 'K', 'NUV', 'FUV', 'Y', 'J2MASS', 'H2MASS', 'K2MASS']
    columns_filt_err = ['e_'+col for col in columns_filts]

    # Keep only relevant columns
    columns_drop = [col for col in data.colnames if col not in columns_coord + columns_filts + columns_filt_err]
    data.remove_columns(columns_drop)
    
    flux_columns = [col for col in data.colnames if col not in ['objID', 'spec_z', 'ra', 'dec']]
    
    # Rename descriptor columns
    desc_columns = ['objID', 'ra', 'dec', 'spec_z']
    desc_columns_new = ['id', 'ra', 'dec', 'z_spec']
    all_columns = desc_columns + flux_columns
  
    # Create a new table with only the selected columns
    new_data = Table()
    for col in all_columns:
        new_data[col] = data[col]
    
    # Convert to fluxes and change the column names
    for col in all_columns:
        if col in flux_columns:
            print(col)
            if col[0] == 'e':
                try:
                    filters = col[4:]
                    new_data[col] = mag_to_flux_and_error(data[filters], data[col])
                except:
                    filters = col[2:]
                    new_data[col] = mag_to_flux_and_error(data[filters], data[col])
                
                new_data.rename_column(col, 'err_fnu_'+filters)
            else:
                new_data[col] = abmag_to_fnu(new_data[col])
                if col.endswith('mag'):
                    new_data.rename_column(col, 'fnu_'+col[:-3])
                else:
                    new_data.rename_column(col, 'fnu_'+col)
        else:
            new_data.rename_column(col, desc_columns_new[desc_columns.index(col)])
    
    # Save to csv
    new_data.write(output_file, format='ascii.csv', overwrite=True)
    print(f"Flux data saved to {output_file}")
    
    return output_file

def get_sdss_good_coordinates_all(batch_size=1000, output_file='sdss_good_galaxies_test.csv'):
    """
    Query SDSS DR16 for ALL galaxies with good quality data (q == 3), paginating by ObjID.
    
    Parameters:
    -----------
    batch_size : int, default=1000
        Number of rows to retrieve per batch
    output_file : str, default='sdss_good_galaxies.csv'
        File to save the results
        
    Returns:
    --------
    astropy.table.Table or None
        Table with the retrieved data, or None if no data found
    """
    results = []
    last_objid = 0  # Initialize the starting ObjID for pagination
    n_galaxies = 0
    seen_objids = set()
    batch_size = 100000
    
    sql_query_template = f"""
    SELECT p.type, p.flags, p.objID, p.specObjID, p.u, p.err_u, p.g, p.err_g, p.r, p.err_r, p.i, p.err_i, p.z, p.err_z, p.ra, p.dec, s.z AS spec_z, s.zErr AS spec_zErr
    FROM (
        SELECT TOP {batch_size} type, flags, objID, specObjID, u, err_u, g, err_g, r, err_r, i, err_i, z, err_z, ra, dec
        FROM PhotoObj
        WHERE type = 3 AND clean = 1 AND score = 1 AND objID > {{last_objid}} AND specObjID > 0 AND (flags & dbo.fPhotoFlags('BLENDED')) = 0 AND (flags & dbo.fPhotoFlags('SATURATED')) = 0
        ORDER BY objID DESC
    ) p
    INNER JOIN SpecObj s
    ON p.specObjID = s.specObjID
    """

    print("Querying SDSS DR16 for good quality galaxies...")
    with tqdm(desc="Fetching data", unit="rows") as pbar:
        while True:
            # Format the query with the current ObjID condition
            sql_query = sql_query_template.format(last_objid=last_objid)

            try:
                # Execute the query
                result = SDSS.query_sql(sql_query)
                if result is not None:
                    print(len(result), 'size of the result')

                # Check if the query returned results
                if result is None or len(result) == 0:
                    print("No more results found.")
                    break

                # Filter out duplicates
                new_objids = set(result['objID'])
                duplicate_count = len(new_objids.intersection(seen_objids))
                if duplicate_count > 0:
                    print(f"Found {duplicate_count} duplicate objIDs")
                    result = result[[objid not in seen_objids for objid in result['objID']]]
                
                # Update seen objIDs
                seen_objids.update(new_objids)
                
                # Update the last objID for the next query
                last_objid = max(result['objID'])
                
                # Append the results
                results.append(result)
                n_galaxies += len(result)
                pbar.update(len(result))
                
                # Print progress
                print(f"Retrieved {n_galaxies} galaxies so far")
                
                # Save intermediate results
                if len(results) % 10 == 0:
                    combined_results = vstack(results)
                    combined_results.write(output_file, format='csv', overwrite=True)
                    print(f"Saved {n_galaxies} galaxies to {output_file}")
                
                # Check if we've reached a reasonable limit
                if n_galaxies >= 1000000:
                    print("Reached 1 million galaxies, stopping")
                    break
                
            except Exception as e:
                print(f"Error during query: {e}")
                # Wait a bit before retrying
                time.sleep(5)
                continue
    
    # Combine all results
    if results:
        combined_results = vstack(results)
        combined_results.write(output_file, format='csv', overwrite=True)
        print(f"Saved {n_galaxies} galaxies to {output_file}")
        return combined_results
    else:
        print("No results found")
        return None

def crossmatch_with_catalog(coords=None, catalog_name='2mass', radius=None, 
                           output_file=None, batch_size=100):
    """
    Crossmatch coordinates with a specified catalog.
    
    Parameters:
    -----------
    coords : astropy.coordinates.SkyCoord, optional
        Coordinates to crossmatch. If None, will query the entire catalog.
    catalog_name : str, default='2mass'
        Name of the catalog to query. Options: 'sdss', 'goods-s', 'goods-n', 'cosmos', '2mass'
    radius : astropy.units.Quantity, optional
        Search radius for crossmatching. If None, uses the default from catalog_dic
    output_file : str, optional
        Path to save the results. If None, uses the default from catalog_dic
    batch_size : int, default=100
        Number of coordinates to process in each batch
        
    Returns:
    --------
    str or None
        Path to the saved results file, or None if no results found
    """
    # Get catalog information from the dictionary
    if catalog_name not in catalog_dic:
        raise ValueError(f"Catalog '{catalog_name}' not found. Available catalogs: {list(catalog_dic.keys())}")
    
    catalog_info = catalog_dic[catalog_name]
    catalog = catalog_info['catalog']
    
    if radius is None:
        radius = catalog_info['r']
    
    if output_file is None:
        output_file = catalog_info['output_csv']
    
    print(f"Crossmatching with {catalog_name} catalog...")
    
    # Initialize Vizier with a timeout
    v = Vizier(timeout=40)
    
    # If no coordinates provided, query the entire catalog
    if coords is None:
        print("No coordinates provided. Querying the entire catalog...")
        if catalog_name == '2mass':
            results = get_sdss_good_coordinates_all(batch_size=1000, output_file=output_file)
            if results:
                print(f"Results saved to {output_file}")
                ra = results[0]['ra']
                dec = results[0]['dec']
                coords = SkyCoord(ra=ra, dec=dec, unit='deg')
            return output_file
        else:
            raise ValueError("Full catalog query only supported for SDSS. Please provide coordinates.")
    
    # Process coordinates in batches and 
    batch_tables = []
    test = False

     # Load existing batch tables from pickle file
    if test:
        with open(output_file[:-4]+'.pkl', 'rb') as f:
            batch_tables = pickle.load(f)
    start_index = len(batch_tables)*batch_size


    # Loop through coordinates in batches
    #for i in range(0, len(coords), batch_size):
    for i in range(start_index, len(coords), batch_size): 
        gc.collect()
        batch = coords[i:i + batch_size]
        print(f"Processing batch {i//batch_size + 1}/{len(coords)//batch_size + 1} ({len(batch)} objects)")
    
        batch_results = []
        
        #for coord in tqdm(batch, desc=f"Querying {catalog_name}", unit="object"):
        # Create a progress bar that will be updated manually
        print(f'querying {len(batch)} objects')
        with tqdm(total=len(batch), desc=f"Querying {catalog_name}", unit="object") as pbar:
            for j, coord in enumerate(batch):
                retries = 3
                while retries > 0:
                    try:
                        result = v.query_region(coord, radius=radius, catalog=catalog)
                        break
                    except Timeout:
                        retries -= 1
                        print(f"Timeout, retrying... ({retries} attempts left)")
                        time.sleep(5)
                    except ConnectionError as e:
                        retries -= 1
                        print(f"Connection error for object {j}: {e}, retrying... ({retries} attempts left)")
                        time.sleep(10)  # Longer wait for connection issues
                    except Exception as e:
                        print(f"Error: {e}")
                        if "Remote end closed connection" in str(e) or "Connection aborted" in str(e):
                            retries -= 1
                            print(f"Server disconnected, retrying... ({retries} attempts left)")
                            time.sleep(15)  # Even longer wait for server disconnects
                        else:
                            result = None
                            retries = 0  # Exit the retry loop
                        #break
                
                if result:
                    try:
                        # Process the result
                        index_2mass = None
                        try:
                            index_2mass = [i for i, table in enumerate(result) if 'II/246/out' in table.meta['name']][0]
                        except:
                            pass
                        
                        result = ensure_consistent_types_size(result, coord)
                        
                        if index_2mass is not None:
                            result = rename_2mass_columns(result, index_2mass)
                        
                        # Join tables if multiple tables returned
                        if len(result) > 1:
                            result = custom_outer_join_no_key(result)
                        else:
                            result = result[0]
                        
                        # Add original coordinates
                        result['input_ra'] = coord.ra.deg
                        result['input_dec'] = coord.dec.deg

                        #make sure the 'objId' is an integer 
                        if 'objID' in result.colnames:
                            result['objID'] = result['objID'].astype(int)
                        
                        batch_results.append(result)
                   
                    except Exception as e:
                        print(f"Error processing result for object {j}: {e}")
                
                pbar.update(1)
                time.sleep(0.2)
            # Stack batch results if any
            print(len(batch_results), 'length of the batch results')
            if batch_results:
                batch_table = vstack(batch_results)
                batch_tables.append(batch_table)

            else:
                print("No results in this batch.")
            
            if i % 50 == 0 and i != 0:
                with open(output_file[:-4]+'.pkl', 'wb') as f:
                    pickle.dump(batch_tables, f)
                print(f'saved {i} rows')

    with open(output_file[:-4]+'.pkl', 'wb') as f:
        pickle.dump(batch_tables, f)
    
    
    # # Combine all results
    # if all_results:
    #     final_table = vstack(all_results)
    #     final_table.write(output_file[:-4]+'_final.csv', format='csv', overwrite=True)
    #     print(f"Results saved to {output_file[:-4]+'_final.csv'}")
    #     return output_file[:-4]+'_final.csv'
    # else:
    #     print("No matching objects found.")
        return None
    
def merge_data(output_file, pickle_file, output_merged, survey='2mass'):
    #here we are merging the 
    print('want to overwrite the merged table of objects')
    with open(pickle_file, 'rb') as f:
        nir_table = pickle.load(f)

    with open(catalog_dic[survey]['zp_file'], 'r') as f:
        zp_dict = json.load(f)

    if os.path.exists(output_file):
        #if you want to merge the queried data with a previous catalog
        sdss_table = Table.read(output_file, format='ascii.csv')
        #merge the nir_table with the sdss table based on the ra and dec
        sdss_table['ra'] = sdss_table['ra'].astype(float)
        sdss_table['dec'] = sdss_table['dec'].astype(float)
        #nir_table['ra'] = nir_table['RAJ2000'].astype(float)
        #nir_table['dec'] = nir_table['DEJ2000'].astype(float)

        #join the tables
        nir_final = vstack(nir_table)
        #rename column names to avoid conflicts
        nir_final.rename_column('input_ra', 'ra')
        nir_final.rename_column('input_dec', 'dec')
        merged_table = join(sdss_table, nir_final, keys=['ra', 'dec'], join_type='outer')

        #count to make sure we do not have any duplicates based on the objID
        print(len(merged_table), 'length of the merged table')
        print(len(np.unique(merged_table['objID'])), 'length of the unique objIDs')

        # Specify the desired column order
        desired_order = ['ra', 'dec'] + [col for col in merged_table.colnames if col not in ['ra', 'dec']]

        # Reorder the columns
        merged_table = merged_table[desired_order]
        print('merged_table')
        distances = distance(merged_table['ra'], merged_table['dec'], merged_table['RAJ2000'], merged_table['DEJ2000'])
        plt.hist(distances*3600, bins=100)
        #plt.xlabel('Distance (arcsec)')
   
    else:
        #if you want to simply put the queried data into a nice table
        pantheon_table = Table.read('external_files/Pantheon_all_redshifts_PVs.csv', format='ascii.csv')
        pantheon_table['ra'] = pantheon_table['RA'].astype(float)
        pantheon_table['dec'] = pantheon_table['Dec'].astype(float)
        pantheon_table['spec_z'] = pantheon_table['zcmb']
        nir_final= vstack(nir_table)
        nir_final.rename_column('input_ra', 'ra')
        nir_final.rename_column('input_dec', 'dec')
        merged_table = join(nir_final,pantheon_table, keys=['ra', 'dec'], join_type='left')
        # Specify the desired column order
        desired_order = ['ra', 'dec'] + [col for col in merged_table.colnames if col not in ['ra', 'dec']]
        merged_table = merged_table[desired_order]
        print('merged_table')
        #to plot the distances between the two tables
        #distances = distance(merged_table['ra'], merged_table['dec'], merged_table['RAJ2000'], merged_table['DEJ2000'])
        #plt.hist(distances*3600, bins=100)
        #drop anything not in columns to keep
        columns_to_drop = [col for col in merged_table.colnames if col not in columns_to_keep(merged_table, zp_dict)]
        merged_table.remove_columns(columns_to_drop)
        #remove rows with no objID
        merged_table = merged_table[~merged_table['objID'].mask]

    # Save the merged table to a CSV file
    merged_table.write(output_merged, format='ascii.csv', overwrite=True)
    #np.savetxt('sdss_good_galaxies.csv', merged_table, delimiter=',',header=','.join(merged_table.colnames))

    print(f"Crossmatch results saved to {output_merged}")

def columns_to_keep(table, zp_dict):
    filters = zp_dict.keys()
    filts = [f for f in filters]
    filts_mag = [f+'mag' for f in filters]
    columns_to_keep = []
    essential_columns = ['objID', 'ra', 'dec', 'spec_z']
    columns_filt_e = ['e_'+col for col in filts] + ['e_'+col for col in filts_mag]
    columns_filt_err = ['err_'+col for col in filts] + ['err_' + col for col in filts_mag]

    all_columns = essential_columns + filts + filts_mag+ columns_filt_e + columns_filt_err
    return all_columns

def apply_zp_correction(merged_file, output_file, survey='2mass'):
    #read the merged file
    output_file = merged_file[:-4]+'_zp_corrected.csv'
    lowz_data = Table.read(merged_file, format='ascii.csv')
    
    #read json file
    #with open('mass-step/'+catalog_dic[survey]['zp_file'], 'r') as f:
    with open(catalog_dic[survey]['zp_file'], 'r') as f:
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
    #read the zp file
    

def main():
    """
    Main function to demonstrate usage of the crossmatch and flux conversion functions.
    """
    # Example 1: Crossmatch specific coordinates with 2MASS
    
    patheon_sample = Table.read('external_files/Pantheon_all_redshifts_PVs.csv', format='ascii.csv')
    ra = patheon_sample['RA']
    dec = patheon_sample['Dec']
    # ra = [150.1, 150.2, 150.3]
    # dec = [2.1, 2.2, 2.3]
    coords = SkyCoord(ra=ra, dec=dec, unit='deg')
    
    
    # Specify catalog, radius, and output file
    #coords = None
    catalog_name = '2mass'
    #catalog_name = 'sdss'

    radius = 1.0 * u.arcsec
    # output_file = 'my_crossmatch_sdss_results.csv'
    # output_merged = 'my_merged_sdss_results.csv'
    # output_file_flux = 'my_flux_sdss_results.csv'
    
    #test how many crossmatches sdss has alone
    output_file = 'test_sdss_crossmatch.csv'
    output_merged = 'test_sdss_merged.csv'
    output_file_flux = 'test_sdss_flux.csv'

    #get all the good coordinates from either pantheon or output sddss good galaxies
    # data = Table.read(output_file, format='csv')[0:500]
    # ra = data['ra']
    # dec = data['dec']
    # coords = SkyCoord(ra=ra, dec=dec, unit='deg')
    

    if os.path.exists(output_file[:-4]+'.pkl'):
        print('crossmatch already done')


    #crossmatch the data or get all good coordinates from SDSS and crossmatch those
    else:
        print('crossmatching...')
        result_file = crossmatch_with_catalog(
                coords=coords,
                catalog_name=catalog_name,
                radius=radius,
                output_file=output_file,
                batch_size=10
            )
        
    
    #merge the data
    if os.path.exists(output_merged):
        print('merged data already exists')
    else:
        print('merging data...')
        merged_data = merge_data(output_file, output_file[:-4]+'.pkl', output_merged)

    #apply zp correction
    if os.path.exists(output_file[:-4]+'_zp_corrected.csv'):
        print('zp correction already done')
    else:
        print('applying zp correction...')
        apply_zp_correction(output_merged, output_file[:-4]+'_zp_corrected.csv', survey=catalog_name)



    #convert to fluxes
    if os.path.exists(output_file_flux):
        print(f"Crossmatch complete. Results saved to {result_file}")
    else:
        # Convert to fluxes
        flux_file = convert_to_fluxes(
            input_file= output_merged,
            output_file= output_file_flux,
            catalog_name=catalog_name
        )
        print(f"Flux conversion complete. Results saved to {flux_file}")

    
    # Example 2: Query the entire SDSS catalog
    # Uncomment to run this example
    # sdss_file = crossmatch_with_catalog(catalog_name='sdss', output_file='my_sdss_results.csv')

if __name__ == "__main__":
    main()