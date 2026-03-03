import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# --- aesthetic setup (LaTeX fonts, minor ticks, etc.)
rcParams.update({
    "font.size": 13,
    "axes.linewidth": 1.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "font.family": "serif"
})

# --- 1. define relation from Burns+2014 (eq.6)
def dm15_from_x1(x1):
    return 1.09 - 0.161*x1 + 0.013*x1**2 - 0.0013*x1**3

x1 = np.linspace(-3, 3, 200)
dm15 = dm15_from_x1(x1)

# --- 2. make the plot
fig, ax = plt.subplots(figsize=(6,4.5))
ax.plot(x1, dm15, ls='--', color='k', lw=2.0, label=r'Burns+14 relation', zorder=3)

# --- 3. highlight regions
# 91T-like region: x1 > 0.3, below the relation (overluminous, slow-declining)
x_fill_91T = np.linspace(0.5, 3, 200)
dm15_fill_91T = dm15_from_x1(x_fill_91T)
ax.fill_between(x_fill_91T, 0.6, dm15_fill_91T, 
                color='#9B59B6', alpha=0.3, 
                label='91T-like region', zorder=1, edgecolor='#7D3C98', linewidth=1.5)

# Optional: 91bg-like region (subluminous, fast-declining)
# Uncomment to show the opposite end
# x_fill_91bg = np.linspace(-3, -0.5, 200)
# dm15_fill_91bg = dm15_from_x1(x_fill_91bg)
# ax.fill_between(x_fill_91bg, dm15_fill_91bg, 1.8,
#                 color='#E74C3C', alpha=0.3,
#                 label='91bg-like region', zorder=1, edgecolor='#C0392B', linewidth=1.5)

# --- 4. draw threshold line and improved annotation
ax.axvline(0.3, color='#2C3E50', lw=1.5, linestyle=':', alpha=0.7, zorder=2)
ax.annotate(r'$x_1 > 0.3$', xy=(0.3, 1.2), xytext=(0.7, 1.45),
            arrowprops=dict(arrowstyle='->', lw=1.5, color='#2C3E50'), 
            fontsize=14, color='#2C3E50', weight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                     edgecolor='#2C3E50', alpha=0.9))

# --- 5. text label inside shaded region
ax.text(1.5, 0.73, '91T-like\n(overluminous)', fontsize=13, 
        color='#7D3C98', weight='bold', ha='center',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                 edgecolor='none', alpha=0.8))

# --- 6. add legend
ax.legend(loc='upper right', fontsize=11, frameon=True, 
         fancybox=True, framealpha=0.95, edgecolor='black')

# --- 7. add "Normal SNe Ia" label
ax.text(-1.5, 1.0, 'Normal SNe Ia', fontsize=11, 
        color='gray', style='italic', ha='center',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                 edgecolor='gray', alpha=0.7, linestyle='--'))

# --- 8. labels and limits
ax.set_xlabel(r'Stretch parameter $x_1$', fontsize=15)
ax.set_ylabel(r'$\Delta m_{15}(B)$', fontsize=15)
ax.set_xlim(-3, 3)
ax.set_ylim(0.6, 1.8)

# --- 9. improve tick labels
#ax.tick_params(axis='both', which='major', labelsize=13)
#ax.tick_params(axis='both', which='minor', labelsize=11)

# optional: subtle grid
ax.grid(True, alpha=0.2, linestyle=':', linewidth=0.5)

plt.tight_layout()
plt.savefig('dm15_x1_relation.pdf', dpi=300, bbox_inches='tight')
plt.show()
