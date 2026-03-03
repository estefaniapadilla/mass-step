# Mass step
 Routines for analysis of SN Ia Hubble residuals dependence on host stellar mass

 ##Workflow: 

1. **Build samples** - Run scripts in `build_sample/` to extract photometry and metadata from different surveys (Bundy, COSMOS, CSP, SDSS+HST)

2. **Zero-point correction** - Run `data_processing/zp_correction.py` to correct systematic offsets between surveys using EAZY

3. **Apply ZP corrections** - Apply corrections to photometry (done within `build_sample/` scripts)

4. **SED fitting** - Run `modeling/run_parallel_2.py` to fit galaxy SEDs with Prospector and derive stellar masses

5. **Outputs** - Model outputs (`.h5` files) saved to `modeling/output_files/`

6. **Analysis** - Use scripts in `postfit_analysis/` to compute Hubble residuals and measure the mass step


### `build_sample/`
Scripts to construct and crossmatch galaxy samples from various surveys.

| Script | Description | Inputs | Outputs |
|--------|-------------|--------|---------|
| `build_bundy_sample.py` | Build Bundy et al. S82 sample | External S82 catalogs, ZP corrections | `data/bundy/*.csv` |
| `build_csp_sample.py` | Build Carnegie Supernova Project sample | CSP host photometry | `data/csp/*.csv` |
| `build_hst.py` | Build SDSS+HST sample | SDSS/HST catalogs | `data/sdss_hst/*.csv` |
| `build_sdss_cat.py` | Build SDSS catalog | SDSS photometry | Processed SDSS data |
| `cosmos_crossmatch.py` | Crossmatch COSMOS with Pantheon+ | COSMOS2020 catalog, Pantheon+ | `data/cosmos/*.csv` |
| `cosmos_get_mags.py` | Extract magnitudes from COSMOS | COSMOS catalog | Magnitude tables |
| `cosmos_specz_match.py` | Match spectroscopic redshifts | COSMOS spec-z catalog | Matched redshift table |
| `ukwide_s82_crossmatch.py` | Crossmatch UKIDSS with S82 | UKIDSS catalog, S82 data | `external_files/ukwide_*.csv` |

---

### `data_processing/`
Zero-point correction using EAZY photo-z fitting.

| Script | Description | Inputs | Outputs |
|--------|-------------|--------|---------|
| `zp_correction.py` | Main ZP correction pipeline | Uncorrected photometry catalogs, translate files | ZP-corrected magnitudes, correction JSON files |
| `create_trans_files.py` | Create EAZY translate files | Filter definitions | `*_eazy_translatefile.csv` |

**Subfolders:**
- `EAZY_input/` - Input catalogs and translate files for EAZY
- `ZP_OUTPUT/` - ZP correction results and diagnostic plots

---

### `data/`
Processed photometry organized by survey.

| Subfolder | Contents |
|-----------|----------|
| `bundy/` | Bundy et al. 2015 S82 crossmatched photometry (raw, ZP-corrected) |
| `cosmos/` | COSMOS crossmatched photometry |
| `csp/` | CSP host galaxy photometry |
| `sdss_hst/` | SDSS+HST merged photometry |

---

### `external_files/`
External catalogs and reference data (large files, may need separate download).

| File | Description |
|------|-------------|
| `COSMOS2020_CLASSIC_R1_v2.2_p3.fits` | COSMOS2020 photometric catalog |
| `UKBOSS_pcat_ukwide_v5_2.fits` | UKIDSS survey catalog |
| `Pantheon_all_redshifts_PVs.csv` | Pantheon+ redshifts |
| `specz_compilation_COSMOS_*.fits` | COSMOS spectroscopic redshifts |
| `ukwide_s82_*.csv` | UKIDSS-S82 crossmatched data |

---

### `modeling/`
Prospector SED fitting to derive stellar masses.

| Script | Description | Inputs | Outputs |
|--------|-------------|--------|---------|
| `parametric_parallel_fit.py` | Parallel Prospector fitting (parametric SFH) | ZP-corrected photometry | `*.h5` model files |
| `run_parallel_2.py` | Batch fitting runner | Galaxy catalog | Model outputs |
| `gal_fit_analysis.py` | Analyze fit results | `*.h5` model files | Mass estimates, uncertainties |
| `test_prospector_agebins.py` | Test age bin configurations | - | - |
| `gal_mass_fits.ipynb` | Interactive fitting notebook | - | - |

**Subfolders:**
- `output_files/` - Fitted results from Prospector and derived parameters

---

### `postfit_analysis/`
Hubble residual analysis and mass step measurement.

| Script | Description | Inputs | Outputs |
|--------|-------------|--------|---------|
| `hubble_residuals.py` | Main Hubble residual analysis | Pantheon+ data, stellar masses | Mass step measurement, plots |
| `plot_mass_step.py` | Plot mass step | Mass estimates, HR data | Publication figures |
| `extract_sfhs.py` | Extract star formation histories | `*.h5` model files | SFH tables |
| `check_fit_residuals.py` | Validate SED fit quality | Model outputs | Diagnostic plots |
| `tabulate_fit_results.py` | Tabulate fit parameters | `*.h5` files | `master_table_masses.csv` |
| `msdist.py` | Mass distribution analysis | Mass table | Distribution plots |
| `resid_hist.py` | Residual histograms | HR data | Histogram plots |
| `dm15_x1.py` | Light curve parameter analysis | SN parameters | Correlation plots |

**Outputs:**
- `master_table_masses.csv` - Final stellar mass table
- `images/` - Analysis plots

---