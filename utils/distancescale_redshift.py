from astropy.cosmology import FlatLambdaCDM

cosmo = FlatLambdaCDM(H0=70, Om0=0.3, Tcmb0=2.725)


def get_distscale_redshift(z):
    """
    Returns the distance scale for 1 arcsecond at
    given redshfit in kpc.
    """

    distscale = cosmo.kpc_proper_per_arcmin(z).value / 60

    return distscale
