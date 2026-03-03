import matplotlib.pyplot as plt
import numpy as np


def plot_obs_prospector_new(obs, filters, survey_labels_colors=None):

    # Get pivot wavelengths for filters
    wphot = obs['phot_wave']

    # Fluxes
    fnu = obs['maggies'] * 3631  # in Jy
    fnuerr = obs['maggies_unc'] * 3631  # in Jy

    # convert to uJy
    fnu /= 1e-6
    fnuerr /= 1e-6

    # ----
    fig = plt.figure(figsize=(9, 5))
    ax = fig.add_subplot(111)

    if survey_labels_colors is not None:

        survey_names = list(survey_labels_colors.keys())

        # Loop over each data point
        incl_surveys = []
        for count in range(len(wphot)):

            # Filter for current data point
            filter_name = filters[count]

            # Get color for each survey
            # This works but seems inefficient
            for name in survey_names:
                if name in filter_name.upper():
                    col = survey_labels_colors[name]
                    incl_surveys.append(name)
                    break

            # Plot each point
            ax.errorbar(wphot[count], fnu[count], yerr=fnuerr[count],
                        marker='o', ecolor=col, mec=col, mfc=col,
                        ms=4, capsize=0.0, ls='None')

        # Legend
        incl_surveys = np.unique(np.array(incl_surveys))
        for i in range(len(incl_surveys)):

            current_name = incl_surveys[i]

            col = survey_labels_colors[current_name]

            # Add point to show symbol plotted
            ax.scatter(0.86, 0.985-(i+1)*0.05, s=20,
                       color=col,
                       transform=ax.transAxes)

            # Text for survey name
            ax.text(x=0.89, y=0.98-(i+1)*0.05,
                    s=current_name,
                    horizontalalignment='left',
                    verticalalignment='center',
                    transform=ax.transAxes,
                    color='k', fontsize=13)

    else:
        ax.scatter(wphot, fnu, s=5)

    # Labels and scale
    ax.set_xlabel(r'$\mathrm{Wavelength\, [\AA]}$', fontsize=15)
    ax.set_ylabel(r'$\mathrm{f_{\nu}\, [\mu Jy]}$', fontsize=15)

    plt.show()

    return None


def plot_obs_prospector(obs, pause=None):

    wphot = obs['phot_wave']

    # ----
    fig = plt.figure(figsize=(9, 5))
    ax = fig.add_subplot(111)

    # data
    ax.errorbar(wphot, obs['maggies'], yerr=obs['maggies_unc'],
                marker='o', markersize=8, alpha=0.8, ls='', lw=3,
                color='k', ecolor='r')

    # Limits
    xmin, xmax = np.min(wphot)*0.8, np.max(wphot)/0.8
    ymin, ymax = obs["maggies"].min()*0.8, obs["maggies"].max()/0.4

    # Filters
    axt = ax.twinx()
    count = 0
    for f in obs['filters']:
        w, t = f.wavelength.copy(), f.transmission.copy()
        axt.plot(w, t, lw=1.5, color='gray')

        # If SuprimeCam photometry is present
        # There's something wrong with it for the moment
        if 'Subaru_SuprimeCam' in f.name:
            print(f.name, wphot[count], obs['maggies'][count])
            ax.scatter(wphot[count], obs['maggies'][count], s=7, color='r',
                       zorder=4)

        count += 1

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # Labels and scale
    ax.set_xlabel('Wavelength [A]')
    ax.set_ylabel('Flux Density [Jy/3631]')
    ax.set_xscale("log")
    ax.set_yscale("log")

    if pause is not None:
        plt.pause(pause)
    else:
        plt.show()

    fig.clear()
    plt.close(fig)

    return None
