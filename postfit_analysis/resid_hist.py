import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import sys

datadir = '/Volumes/Joshi_external_HDD/mass-step-data/SDSS_Stripe82/'
analysisdir = datadir + 'analysis/'


if __name__ == '__main__':

    yresid_arr = np.load(analysisdir + 'Y_fit_residuals.npy')
    jresid_arr = np.load(analysisdir + 'J_fit_residuals.npy')
    hresid_arr = np.load(analysisdir + 'H_fit_residuals.npy')
    kresid_arr = np.load(analysisdir + 'K_fit_residuals.npy')

    ydiff_mag = np.load(analysisdir + 'Y_fit_diff_mag.npy')
    jdiff_mag = np.load(analysisdir + 'J_fit_diff_mag.npy')
    hdiff_mag = np.load(analysisdir + 'H_fit_diff_mag.npy')
    kdiff_mag = np.load(analysisdir + 'K_fit_diff_mag.npy')

    print('Median Y resdiual [sigma], [mag]:',
          '{:.3f}'.format(np.median(yresid_arr)),
          '{:.3f}'.format(np.median(ydiff_mag)))
    print('Median J resdiual [sigma], [mag]:',
          '{:.3f}'.format(np.median(jresid_arr)),
          '{:.3f}'.format(np.median(jdiff_mag)))
    print('Median H resdiual [sigma], [mag]:',
          '{:.3f}'.format(np.median(hresid_arr)),
          '{:.3f}'.format(np.median(hdiff_mag)))
    print('Median K resdiual [sigma], [mag]:',
          '{:.3f}'.format(np.median(kresid_arr)),
          '{:.3f}'.format(np.median(kdiff_mag)))

    # gridspec plots
    # subpanel for each bandpass
    fig = plt.figure(figsize=(7, 1.9))

    gs = GridSpec(nrows=4, ncols=17, wspace=0.05, hspace=0.05,
                  left=0.03, right=0.97, top=0.92, bottom=0.03)

    ax1 = fig.add_subplot(gs[:3, 1:4])
    ax2 = fig.add_subplot(gs[:3, 5:8])
    ax3 = fig.add_subplot(gs[:3, 9:12])
    ax4 = fig.add_subplot(gs[:3, 13:16])

    ax1.hist(yresid_arr, 40, histtype='step', color='royalblue',
             lw=1.5, range=(-24, 16), label='y residuals [sigma]')
    ax2.hist(jresid_arr, 40, histtype='step', color='orchid',
             lw=1.5, range=(-24, 16), label='j residuals [sigma]')
    ax3.hist(hresid_arr, 40, histtype='step', color='orange',
             lw=1.5, range=(-24, 16), label='h residuals [sigma]')
    ax4.hist(kresid_arr, 40, histtype='step', color='crimson',
             lw=1.5, range=(-24, 16), label='k residuals [sigma]')

    # Vertical line at 0
    ax1.axvline(x=0.0, ls='--', color='gray')
    ax2.axvline(x=0.0, ls='--', color='gray')
    ax3.axvline(x=0.0, ls='--', color='gray')
    ax4.axvline(x=0.0, ls='--', color='gray')

    # Title each axes bandpass
    ax1.set_title('UKIDSS Y')
    ax2.set_title('UKIDSS J')
    ax3.set_title('UKIDSS H')
    ax4.set_title('UKIDSS K')

    xlab = r'$\mathrm{Residuals}\, =\, (f^{model}_\nu - f^{obs}_\nu)/\sigma$'
    ax2.set_xlabel(xlab, fontsize=13)
    ax1.set_ylabel(r'$\# \mathrm{objects}$', fontsize=13)

    fig.savefig(datadir + 'figures/ukidss_residuals_sigma.pdf',
                dpi=200, bbox_inches='tight')

    fig.clear()
    plt.close(fig)

    # -----------

    fig = plt.figure(figsize=(7, 1.9))

    gs = GridSpec(nrows=4, ncols=17, wspace=0.05, hspace=0.05,
                  left=0.03, right=0.97, top=0.92, bottom=0.03)

    ax1 = fig.add_subplot(gs[:3, 1:4])
    ax2 = fig.add_subplot(gs[:3, 5:8])
    ax3 = fig.add_subplot(gs[:3, 9:12])
    ax4 = fig.add_subplot(gs[:3, 13:16])

    ax1.hist(ydiff_mag, 40, histtype='step', color='royalblue',
             lw=1.5, range=(-1, 1), label='y residuals [mag]')
    ax2.hist(jdiff_mag, 40, histtype='step', color='orchid',
             lw=1.5, range=(-1, 1), label='j residuals [mag]')
    ax3.hist(hdiff_mag, 40, histtype='step', color='orange',
             lw=1.5, range=(-1, 1), label='h residuals [mag]')
    ax4.hist(kdiff_mag, 40, histtype='step', color='crimson',
             lw=1.5, range=(-1, 1), label='k residuals [mag]')

    # Vertical line at 0
    ax1.axvline(x=0.0, ls='--', color='gray')
    ax2.axvline(x=0.0, ls='--', color='gray')
    ax3.axvline(x=0.0, ls='--', color='gray')
    ax4.axvline(x=0.0, ls='--', color='gray')

    # Ensure the same x range for all axes
    ax1.set_xlim(-1.05, 1.05)
    ax2.set_xlim(-1.05, 1.05)
    ax3.set_xlim(-1.05, 1.05)
    ax4.set_xlim(-1.05, 1.05)

    # Title each axes bandpass
    ax1.set_title('UKIDSS Y')
    ax2.set_title('UKIDSS J')
    ax3.set_title('UKIDSS H')
    ax4.set_title('UKIDSS K')

    xlab = r'$\mathrm{Residuals\, [mag]}\, =\, (m^{model} - m^{obs})$'
    ax2.set_xlabel(xlab, fontsize=13)
    ax1.set_ylabel(r'$\# \mathrm{objects}$', fontsize=13)

    fig.savefig(datadir + 'figures/ukidss_residuals_mag.pdf',
                dpi=200, bbox_inches='tight')

    fig.clear()
    plt.close(fig)

    sys.exit(0)
