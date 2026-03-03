# read the csv file
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
import numpy as np

data_before = pd.read_csv('cosmos/gal_fits_original.csv')
data_after = pd.read_csv('cosmos/gal_fits_cleaned.csv')



# Function to calculate FWHM
def calculate_fwhm(data):
    kde = gaussian_kde(data)
    x = np.linspace(min(data), max(data), 1000)
    kde_values = kde(x)
    
    max_kde = np.max(kde_values)
    half_max = max_kde / 2
    
    # Find the points where the KDE crosses the half-maximum value
    indices = np.where(kde_values >= half_max)[0]
    fwhm = x[indices[-1]] - x[indices[0]]
    
    return fwhm


#get the uncertainty of the before and after
unc_before = data_before['delta_mass']
unc_after = data_after['delta_mass']

#get the mass of the before and after
mass_before = data_before['mass']
mass_after = data_after['mass']

# get the ratio of the before and after
ratio_unc = unc_before/mass_before
ratio_unc_after = unc_after/mass_after

# get the reduced chi2 of the before and after
reduced_chi2_before = data_before['reduced_chi']
reduced_chi2_after = data_after['reduced_chi']

#plot the before and after
plt.hist(unc_before, bins=35, label='original')
plt.hist(unc_after, bins=35, label='cleaned')
plt.legend()
plt.show()

#plot the ratio of the before and after
plt.hist(ratio_unc, bins=30, label='original')
plt.hist(ratio_unc_after, bins=30, label='cleaned')
plt.xlim(-0.5,1.5)
plt.legend()
plt.xlabel('uncertainty/mass')
plt.show()

#plot the reduced chi2 of the before and after
plt.hist(reduced_chi2_before, bins=35, label='original')
plt.hist(reduced_chi2_after, bins=35, label='cleaned')
plt.xlabel('reduced chi2')
plt.xlim(0,30)#plt.xlim(-2,2)
plt.legend()
plt.show()

# Option 1: Using seaborn's kdeplot
sns.kdeplot(data=data_before['reduced_chi'], label='original', color='blue')
sns.kdeplot(data=data_after['reduced_chi'], label='cleaned', color='orange')
plt.xlim(0,30)
plt.xlabel('reduced chi2')
plt.legend()
plt.show()

# Option 1: Using seaborn's kdeplot
sns.kdeplot(data=ratio_unc, label='original', color='blue')
sns.kdeplot(data=ratio_unc_after, label='cleaned', color='orange')
#measure the width of the distribution
# Calculate FWHM for both distributions
fwhm_original = calculate_fwhm(ratio_unc)
fwhm_cleaned = calculate_fwhm(ratio_unc_after)

print(f"FWHM of original distribution: {fwhm_original}")
print(f"FWHM of cleaned distribution: {fwhm_cleaned}")

#only show 3 decimal places for the FWHM
fwhm_original = round(fwhm_original, 3)
fwhm_cleaned = round(fwhm_cleaned, 3)
plt.text(0.5, 2, f"FWHM of original: {fwhm_original}", fontsize=12)
plt.text(0.5, 1.8, f"FWHM of cleaned: {fwhm_cleaned}", fontsize=12)
plt.xlim(-0.25,1.25)
plt.xlabel('uncertainty/mass', fontsize=14)
plt.ylabel('Density', fontsize=14)
plt.legend()
plt.savefig('images/ratio_uncertainty.pdf')
plt.show()

#plot mass before and after
# Determine the minimum mass values
min_mass_before = np.min(mass_before)
min_mass_after = np.min(mass_after)
clip_min = min(min_mass_before, min_mass_after) - 1  # Adjust as needed

# Plot mass before and after
sns.kdeplot(data=mass_before, label='original', color='blue', shade=True, alpha=0.5)
sns.kdeplot(data=mass_after, label='cleaned', color='orange', shade=True, alpha=0.5)
#plot x in log scale
plt.xscale('log')
#find the mean of the mass before and after
mean_mass_before = np.mean(mass_before)
mean_mass_after = np.mean(mass_after)

#get the mode
mode_mass_before = mass_before.mode().values[0]
mode_mass_after = mass_after.mode().values[0]
plt.text(0.1e12, 3e-12, f"$\\mu_{{\\text{{original}}}}$: {mean_mass_before:.1e}", fontsize=12)
plt.text(0.1e12, 2.5e-12, f"$\\mu_{{\\text{{cleaned}}}}$: {mean_mass_after:.1e}", fontsize=12)
plt.xlabel('Mass', fontsize=14)
plt.ylabel('Density', fontsize=14)
plt.legend()
plt.xscale('log')
plt.savefig('images/mass_dist_nonparm.pdf')
plt.show()


