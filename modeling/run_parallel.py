#!/usr/bin/env python
"""
run_parallel.py

A Python script to handle parallel processing of galaxy fits.
Replaces the functionality of run_paramsfh_paralle.sh
"""

import os
import time
import sys
import multiprocessing as mp
from datetime import datetime
import numpy as np
from astropy.table import Table
import argparse
from parametric_parallel_fit import process_single_galaxy, load_data  # Import directly from your other file
import warnings
import pandas as pd
import tqdm
# Suppress only SyntaxWarning and RuntimeWarning
warnings.filterwarnings('ignore', category=SyntaxWarning, message="invalid escape sequence")
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)
from concurrent.futures import ProcessPoolExecutor, as_completed

def process_galaxy(args):
    """Process a single galaxy using the imported function"""
    print(f"Processing galaxy {args[0]}")
    try:
        galaxy_index, survey, model_type, data_type, cosmosbands, cat, cat_original = args
        result = process_single_galaxy(galaxy_index, survey, model_type, data_type, cosmosbands, cat, cat_original)
        if result is not None:
            print(f"Successfully processed galaxy {galaxy_index}")
            return True
        else:
            print(f"Error processing galaxy {galaxy_index}")
            return False
    except Exception as e:
        print(f"Exception while processing galaxy {galaxy_index}: {e}")
        return False

def run_parallel_processing(num_galaxies=10, ncores=1, dry_run=False, survey='lowz', model_type='parametric_sfh', data_type='cleaned'):
    """Run the galaxy processing in parallel batches"""
    
    print(f"Starting at: {datetime.now()}")
    print(f"Will process {num_galaxies} galaxies using {ncores} cores")
    
    # Load data once
    print("Loading data...")
    cosmosbands, cat, cat_original = load_data(survey, 50000, data_type)
    print("Data loaded successfully")
    # Remove duplicates on id_col
    id_col = 'objID' if survey == 'lowz' or survey=='ukwide' else '# objID'
    
    # Get counts of each ID
    id_counts = pd.Series(cat[id_col]).value_counts()
    duplicates = id_counts[id_counts > 1].index
    
    # Create mask for non-duplicate rows
    mask = np.array([id_val not in duplicates for id_val in cat[id_col]])
    #mask = ~cat[id_col].isin(duplicates)
    
    # Filter catalogs to remove all duplicates
    cat = cat[mask]
    cat_original = cat_original[mask]
    
    print(f"Removed {len(duplicates)} IDs that had duplicates")
    if len(cat)>num_galaxies:
        cat = cat[:num_galaxies]
        cat_original = cat_original[:num_galaxies]
    
    total_galaxies = len(cat)
    print(f"Total galaxies: {total_galaxies}")
    if num_galaxies > total_galaxies:
        print(f"Warning: num_galaxies is greater than the total number of galaxies in the catalog, setting num_galaxies to {total_galaxies}")
        num_galaxies = total_galaxies
    
    # Check existing processed galaxies from the CSV file
    csv_file = f"{survey}/{model_type}/{data_type}/gal_fits_{model_type}_{data_type}.csv"
    print(f"Checking for existing processed galaxies in {csv_file}")
    processed_galaxies = set()
    
    # Check if the CSV file exists and get the IDs of the processed galaxies
    if os.path.exists(csv_file):
        existing_df = pd.read_csv(csv_file)
        #id_col = 'objID' if survey == 'lowz' else '# objID'
        processed_galaxies = set(existing_df['objID'].values) #get it as ObjID since that is how we saved it in the CSV file
        
    # Get IDs of all galaxies in current batch
    all_ids = cat[id_col]
    
    # Filter out already processed galaxies
    #unprocessed_indices = [i for i,gid in enumerate(all_ids) if gid not in processed_galaxies]
    unprocessed_indices = [i for i, gid in enumerate(all_ids) if gid not in set(map(str, processed_galaxies))]
    
 
    
    if len(unprocessed_indices) == 0:
        print("All galaxies have already been processed!")
        return
    current_galaxy_ids = set(all_ids)

    #already_processed = current_galaxy_ids.intersection(processed_galaxies)
    already_processed = current_galaxy_ids.intersection(set(map(str, processed_galaxies)))


    print(f"Found {len(processed_galaxies)} previously processed galaxies in total")
    print(f"Of which {len(already_processed)} are in the current catalog of {len(current_galaxy_ids)} galaxies")

    # Update num_galaxies to only unprocessed ones
    num_galaxies = min(num_galaxies, len(unprocessed_indices))
    print(f"Will process {num_galaxies} out of {len(unprocessed_indices)} remaining unprocessed galaxies")


    
    # Update catalog to only include unprocessed galaxies
    cat = cat[unprocessed_indices]
    cat_original = cat_original[unprocessed_indices]
    
    
    start_time = time.time()
    total_processed = 0
    errors = 0

    process_args = [(cat[idx][id_col], survey, model_type, data_type, cosmosbands, cat[idx], cat_original[idx]) for idx in range(num_galaxies)]
    
    total_galaxies = len(process_args)
    print(f"Processing {total_galaxies} galaxies with {ncores} cores")
    
    # Create a progress bar
    pbar = tqdm.tqdm(total=total_galaxies, desc="Processing galaxies")
    
    # Initialize counters
    success_count = 0
    error_count = 0
    skipped_count = 0
    
    # Process galaxies with progress tracking
    results = []
    with ProcessPoolExecutor(max_workers=ncores) as executor:
        # Submit all tasks
        futures = [executor.submit(process_galaxy, arg) for arg in process_args]
        
        # Process results as they complete
        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
                
                # Update counters based on result
                if not result:
                    skipped_count += 1
                elif result is None or isinstance(result, Exception):
                    error_count += 1
                else:
                    success_count += 1
                
                # Update progress bar with current stats
                pbar.set_postfix({
                    "success": success_count, 
                    "errors": error_count,
                    "skipped": skipped_count
                })
                
            except Exception as e:
                results.append(None)
                error_count += 1
                print(f"\nUnhandled error: {str(e)}")
            
            # Always update the progress bar
            pbar.update(1)
    
    # Close the progress bar
    pbar.close()
    
    # Print summary
    print(f"Completed: {success_count}/{total_galaxies} galaxies")
    print(f"Errors: {error_count} galaxies")
    print(f"Skipped: {skipped_count} galaxies")

def main(num_galaxies=10, ncores=3, dry_run=False):
    # parser = argparse.ArgumentParser(description='Run parallel galaxy processing')
    # parser.add_argument('--num-galaxies', type=int, default=443,
    #                   help='Number of galaxies to process')
    # parser.add_argument('--ncores', type=int, default=5,
    #                   help='Number of cores to use')
    # parser.add_argument('--dry-run', action='store_true',
    #                   help='Print commands without executing')
    
    # args = parser.parse_args()

    # run_parallel_processing(
    #     num_galaxies=num_galaxies,
    #     ncores=ncores,
    #     dry_run=dry_run,
    #     survey='lowz',
    #     model_type='parametric_sfh',
    #     data_type='cleaned'
    # )

     run_parallel_processing(
        num_galaxies=num_galaxies,
        ncores=ncores,
        dry_run=dry_run,
        survey='ukwide',
        model_type='parametric_sfh',
        data_type='original'
    )

if __name__ == "__main__":
    #main(num_galaxies=400, ncores=20, dry_run=False)
    main(num_galaxies=400, ncores=1, dry_run=False)