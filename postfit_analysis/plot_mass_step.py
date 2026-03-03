import numpy as np
import matplotlib.pyplot as plt
import corner
from scipy.optimize import curve_fit

import os
import sys
from tqdm import tqdm

import prospect.io.read_results as reader
from prospect.models.templates import TemplateLibrary
from prospect.models import SpecModel
from prospect.models import priors
from prospect.plotting.utils import sample_posterior
from prospect.sources import CSPSpecBasis

from astropy.cosmology import FlatLambdaCDM
cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

home = os.getenv('HOME')
datadir = '/Volumes/Joshi_external_HDD/mass-step-data/'
massstep_dir = home + '/Documents/GitHub/mass-step/'
analysisdir = datadir + 'SDSS_Stripe82/analysis/'
pantheon_data = datadir + 'pantheon_github/Pantheon/data_fitres/'

magphys_dir = home + '/Documents/magphys/'
magphys_outdir = magphys_dir + 'output/'

results_type = 'emcee'

sys.path.append(magphys_dir + 'MAGPHYS_python_plotting/')
sys.path.append(massstep_dir + 'fitting/')
from plot_sed_photoz_BAJEdit import magphys_results  # noqa
from fit_s82_prospector import build_model, get_sps  # noqa


def fermi(m, gamma, mstep, tau):

    delta_m = gamma / (1 + np.exp(-1 * (m - mstep)/tau))

    return delta_m


def line(x, m, c):
    return m * x + c


def fit_func(xdata, ydata, sigma=None, absolute_sigma=None):

    if (sigma is not None) and (absolute_sigma is not None):
        popt, pcov = curve_fit(line, xdata, ydata, sigma=sigma,
                               absolute_sigma=absolute_sigma)
    elif (sigma is not None) and (absolute_sigma is None):
        popt, pcov = curve_fit(line, xdata, ydata, sigma=sigma)
    else:
        popt, pcov = curve_fit(line, xdata, ydata)

    print('Best fit params:', popt)
    print('Errors:', np.sqrt(np.diag(pcov)))

    return popt, pcov


def get_cq_mass(result):

    trace = result['chain']
    samples = trace.reshape(trace.shape[0] * trace.shape[1],
                            trace.shape[2])

    cq_mass = corner.quantile(x=samples[:, 2], q=[0.16, 0.5, 0.84])

    return cq_mass


def read_fitres(fname, col_header, skip_hdr=1):

    tbl = np.genfromtxt(fname, dtype=None, names=col_header,
                        encoding='ascii', skip_header=skip_hdr)

    hostmass = tbl['HOST_LOGMASS']
    hostmass_err = tbl['HOST_LOGMASS_ERR']
    snname_fitres = tbl['CID']

    idsurvey = tbl['IDSURVEY']

    return hostmass, hostmass_err, snname_fitres, idsurvey


def get_surving_mass_prospector(res, obs):

    # ------------- Build model
    model = build_model(obs, obs['redshift'], parametric=False, verbose=False)

    # ------------- Build FSPS source
    sps = get_sps(parametric=False, zcontinuous=1)

    # -------------
    # Now get a bunch of randomly sampled param
    # vectors from the posterior.
    weights = res.get("weights", None)
    nsamp = 100
    theta = sample_posterior(res["chain"], weights=weights,
                             nsample=nsamp)

    # Evaluate the model surviving mass at each theta
    surv_mass = []
    for t in theta:
        spec, phot, mfrac = model.predict(t, obs=obs, sps=sps)
        surviving_mass = np.sum(model.params["mass"]) * mfrac
        surv_mass.append(surviving_mass)

    # Return the median of all the surviving masses sampled
    surv_mass = np.array(surv_mass)

    return np.median(surv_mass)


def get_pantheon_data():

    # Pantheon data files
    g10_file = pantheon_data + 'Ancillary_G10.FITRES'
    # c11_file = pantheon_data + 'Ancillary_C11.FITRES'

    # Header for FITRES files
    col_header = ['dummy', 'CID', 'CIDint', 'IDSURVEY', 'TYPE',
                  'FIELD', 'CUTFLAG_SNANA', 'zCMB', 'zCMBERR',
                  'zHD', 'zHDERR', 'VPEC', 'VPEC_ERR', 'HOST_LOGMASS',
                  'HOST_LOGMASS_ERR', 'SNRMAX1', 'SNRMAX2', 'SNRMAX3',
                  'PKMJD', 'PKMJDERR', 'x1', 'x1ERR', 'c', 'cERR', 'mB',
                  'mBERR', 'x0', 'x0ERR', 'COV_x1_c', 'COV_x1_x0', 'COV_c_x0',
                  'NDOF', 'FITCHI2', 'FITPROB', 'RA', 'DECL', 'TGAPMAX',
                  'TrestMIN', 'TrestMAX', 'MWEBV', 'MU', 'MUMODEL', 'MUERR',
                  'MUERR_RAW', 'MURES', 'MUPULL', 'ERRCODE', 'biasCor_mu',
                  'biasCorErr_mu', 'biasCor_mB', 'biasCor_x1', 'biasCor_c',
                  'biasScale_muCOV', 'IDSAMPLE']

    # Open the FITRES in a text editor to check header lines to skip
    pantheon_mass, pantheon_masserr, snname_fitres, pantheon_idsurvey =\
        read_fitres(g10_file, col_header, skip_hdr=69)

    return pantheon_mass, pantheon_masserr, snname_fitres, pantheon_idsurvey


def fix_snname_search(snname):

    snname_tosearch = snname

    try:
        assert len(snname_tosearch) <= 6
    except AssertionError:
        print('Error with SN name:', snname_tosearch)
        print('Name len:', len(snname_tosearch))
        sys.exit(0)

    if len(snname_tosearch) == 2:
        snname_tosearch = '0000' + snname_tosearch
    elif len(snname_tosearch) == 3:
        snname_tosearch = '000' + snname_tosearch
    elif len(snname_tosearch) == 4:
        snname_tosearch = '00' + snname_tosearch
    elif len(snname_tosearch) == 5:
        snname_tosearch = '0' + snname_tosearch

    assert len(snname_tosearch) == 6

    return snname_tosearch


def get_field_arrays(field):

    print('Getting mass and mu arrays for:', field)

    # Read in the correct file with matched objects
    if field == 'S82':
        s82_catname = datadir + 'SDSS_Stripe82/S82_all_host_photometry.csv'
        field_cat = np.genfromtxt(s82_catname, dtype=None, delimiter=',',
                                  names=True, encoding='ascii')
    elif field == 'COSMOS':
        cosmos_catname = datadir + 'COSMOS2020/pantheon_cosmos_CLASSIC.txt'
        field_cat = np.genfromtxt(cosmos_catname, dtype=None, names=True,
                                  encoding='ascii', delimiter=',')

    # Get Pantheon data
    pantheon_mass, pantheon_masserr, snname_fitres, pantheon_idsurvey =\
        get_pantheon_data()

    # Read in fitting results and store in arrays
    # Loop over all objects
    pantheon_mass_matched = []
    pantheon_masserr_matched = []

    pantheon_mu = []
    pantheon_muerr = []

    mumodel = []
    redshifts = []

    prospector_mass = []
    prospector_mass_le = []
    prospector_mass_he = []

    for i in tqdm(range(len(field_cat)), desc='Processing ' + field):
        snname = field_cat['Name'][i]

        # Save file name
        hfile = (analysisdir + "prospector_"
                 + field + '_SN' + str(snname) + "_" + results_type + ".h5")

        if not os.path.isfile(hfile):
            # print('SN', snname, 'host-galaxy not fitted. Skipping.')
            continue

        # Read in prospector results
        res, obs, _ = reader.results_from(hfile)

        # Get stellar mass
        cq_mass = get_cq_mass(res)
        # mass = get_surving_mass_prospector(res, obs)

        mass = cq_mass[1]
        mloerr = cq_mass[1] - cq_mass[0]
        mhierr = cq_mass[2] - cq_mass[1]

        # Append to pantheon arrays
        # Find hte right SN first
        # print('Matching: ', snname)

        # S82 has an additional condtion so we need to
        # set this condition depending on the field.
        if field == 'S82':
            match_idx = np.where((snname_fitres == snname) &
                                 (pantheon_idsurvey == 1))[0]
        else:
            match_idx = np.where(snname_fitres == snname)[0]

        if match_idx.size:
            match_idx = int(match_idx)
        else:
            # I think this fixing isn't needed anymore
            # if you have idsurvey==1 then that gets S82 galaxies
            if field == 'S82':
                continue
            else:
                # Fixing the name might be needed for COSMOS
                # Some of the SN names start with a zero
                tqdm.write('Fixing SN name: ' + snname + ' len: ' +
                           str(len(snname)))
                snname_tosearch = fix_snname_search(snname)
                match_idx = int(np.where(snname_fitres == snname_tosearch)[0])

        pantheon_mass_matched.append(pantheon_mass[match_idx])
        pantheon_masserr_matched.append(pantheon_masserr[match_idx])

        pantheon_mu.append(field_cat['mu'][i])
        pantheon_muerr.append(field_cat['e_mu'][i])

        # Append cosmo stuff
        redshift = field_cat['zCMB'][i]
        redshifts.append(redshift)
        dlum = cosmo.luminosity_distance(redshift)
        dlum = dlum.value  # in Mpc
        mumodel.append(5 * np.log10(dlum) + 25)

        # Append prospector arrays
        prospector_mass.append(mass)
        le = np.log10(mass / (mass - mloerr))
        he = np.log10((mass + mhierr) / mass)
        prospector_mass_le.append(le)
        prospector_mass_he.append(he)

    # Convert to numpy arrays
    prospector_mass = np.array(prospector_mass)
    prospector_mass_le = np.array(prospector_mass_le)
    prospector_mass_he = np.array(prospector_mass_he)

    pantheon_mass_matched = np.array(pantheon_mass_matched)
    pantheon_masserr_matched = np.array(pantheon_masserr_matched)
    pantheon_mu = np.array(pantheon_mu)
    pantheon_muerr = np.array(pantheon_muerr)

    mumodel = np.array(mumodel)

    return (prospector_mass, prospector_mass_le, prospector_mass_he,
            pantheon_mass_matched, pantheon_masserr_matched,
            pantheon_mu, pantheon_muerr, mumodel)


def make_plots(all_field_arrays, field):

    # Unpack all arrays
    prospector_mass = all_field_arrays[0]
    prospector_mass_le = all_field_arrays[1]
    prospector_mass_he = all_field_arrays[2]

    pantheon_mass_matched = all_field_arrays[3]
    pantheon_masserr_matched = all_field_arrays[4]

    pantheon_mu = all_field_arrays[5]
    pantheon_muerr = all_field_arrays[6]
    mumodel = all_field_arrays[7]

    # Plot the two masses
    fig = plt.figure()
    ax = fig.add_subplot(111)

    yerr = (prospector_mass_le + prospector_mass_he) / 2
    ax.errorbar(pantheon_mass_matched, prospector_mass, yerr=yerr,
                marker='o', ecolor='gray', mec='k', mfc='k',
                ms=3, lw=0.8, ls='None')

    ax.set_ylabel(r'$\mathrm{log(M_s)\ [M_\odot]\ [Prospector]}$',
                  fontsize=15)
    ax.set_xlabel(r'$\mathrm{log(M_s)\ [M_\odot]\ [Pantheon]}$',
                  fontsize=15)

    # 1:1 line
    mass_plot_low = 8.5
    mass_plot_high = 12.5
    xx = np.linspace(mass_plot_low, mass_plot_high, 1000)
    ax.plot(xx, xx, '--', lw=1.5, color='gray')

    # Plot best fit line and errors
    popt, pcov = fit_func(pantheon_mass_matched, prospector_mass,
                          sigma=yerr, absolute_sigma=True)
    ax.plot(xx, line(xx, popt[0], popt[1]), ls='-',
            color='crimson', lw=1.5)

    ps = np.random.multivariate_normal(popt, pcov, 100)
    ysample = np.asarray([line(xx, *pi) for pi in ps])
    lower = np.percentile(ysample, 15.9, axis=0)
    upper = np.percentile(ysample, 84.1, axis=0)
    ax.fill_between(xx, upper, lower, color='crimson', alpha=0.2)

    ax.set_xlim(mass_plot_low, mass_plot_high)
    ax.set_ylim(mass_plot_low, mass_plot_high)

    fig.savefig(datadir +
                'figures/pantheon_vs_prospector_masses_' + field + '.pdf',
                dpi=200, bbox_inches='tight')

    fig.clear()
    plt.close(fig)

    # ---------------------
    # Plot the two mass-step figures side by side
    # circle galaxies from Pantheon that were fit
    # by prospector
    fig1, (ax1, ax2) = plt.subplots(figsize=(10, 6), nrows=2, ncols=1)

    ax1.set_ylabel(r'$\mu\, - \, \mu_\mathrm{\Lambda CDM}$', fontsize=16)
    ax1.yaxis.set_label_coords(-0.1, -0.1)
    ax2.set_xlabel(r'$\mathrm{log(M_s)\ [M_\odot]}$',
                   fontsize=15)

    ax1.scatter(prospector_mass, pantheon_mu - mumodel, s=15,
                alpha=0.7, color='crimson')
    ax2.scatter(pantheon_mass_matched, pantheon_mu - mumodel, s=15,
                alpha=0.7, color='seagreen')

    # Plot best fit line and errors
    popt, pcov = fit_func(prospector_mass, pantheon_mu - mumodel)
    ax1.plot(xx, line(xx, popt[0], popt[1]), ls='--',
             color='purple', lw=3.0)

    # Plot binned medians
    dm = 0.5
    bin_cen = np.arange(mass_plot_low + dm/2, mass_plot_high, dm)
    resid_binned = np.zeros(len(bin_cen))
    resid_binned_err = np.zeros(len(bin_cen))
    all_resid = pantheon_mu - mumodel
    for j in range(len(bin_cen)):
        bin_left_edge = bin_cen[j] - dm/2
        bin_right_edge = bin_cen[j] + dm/2
        bin_idx = np.where((prospector_mass >= bin_left_edge) &
                           (prospector_mass < bin_right_edge))
        resid_binned[j] = np.median(all_resid[bin_idx])
        resid_binned_err[j] = np.std(all_resid[bin_idx])

    ax1.errorbar(bin_cen, resid_binned, yerr=resid_binned_err,
                 marker='s', ecolor='k', mec='k', mfc='crimson',
                 ms=10, mew=2, capsize=5.0, ls='None')

    # Zero lines
    ax1.axhline(y=0.0, ls='--', lw=1.5, color='gray')
    ax2.axhline(y=0.0, ls='--', lw=1.5, color='gray')

    ax1.set_xlim(mass_plot_low, mass_plot_high)
    ax2.set_xlim(mass_plot_low, mass_plot_high)

    ax1.set_ylim(-0.45, 0.45)
    ax2.set_ylim(-0.45, 0.45)

    fig1.savefig(datadir + 'figures/mass_step_' + field + '.pdf',
                 dpi=200, bbox_inches='tight')

    fig1.clear()
    plt.close(fig1)

    return None


if __name__ == '__main__':

    # s82_arrays = get_field_arrays('S82')
    cosmos_arrays = get_field_arrays('COSMOS')

    # ----------------------
    # make_plots(s82_arrays, 'S82')
    make_plots(cosmos_arrays, 'COSMOS')

    # MAGPHYS related code below if needed
    # ----------------------
    # If you have MAGPHYS fits then use
    # the following blocks. First block inside
    # for loop and the next inside the plotting
    # routine.
    """
    # Append magphys arrays
    # ---- Read in MAGPHYS results
    # Initialize results object
    mgr = magphys_results(magphys_outdir + str(snname) + '.fit',
                          magphys_outdir + str(snname) + '.sed',
                          redshift)

    # Read in the parameter PDFs
    mgr.read_fit(mgr.fitfile)

    magphys_mass.append(mgr.Ms_percentile[2])
    magphys_mass_le.append(mgr.Ms_err_low)
    magphys_mass_he.append(mgr.Ms_err_high)

    # -------------------
    # -------------------
    # Do the same for MAGPHYS masses
    fig = plt.figure()
    ax = fig.add_subplot(111)

    ax.scatter(pantheon_mass_matched, magphys_mass, s=8, color='k')

    ax.set_ylabel(r'$\mathrm{log(M_s)\ [M_\odot]\ [MAGPHYS]}$',
                  fontsize=15)
    ax.set_xlabel(r'$\mathrm{log(M_s)\ [M_\odot]\ [Pantheon]}$',
                  fontsize=15)

    ax.plot(xx, xx, '--', lw=1.5, color='gray')

    ax.set_xlim(mass_plot_low, mass_plot_high)
    ax.set_ylim(mass_plot_low, mass_plot_high)

    fig.savefig(datadir + 'figures/pantheon_vs_magphys_masses.pdf',
                dpi=200, bbox_inches='tight')

    fig.clear()
    plt.close(fig)
    """

    sys.exit(0)
