import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import matplotlib
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Noto Sans CJK SC']
matplotlib.rcParams['axes.unicode_minus'] = False
import os

# ============================================================
# 1. Data reading
# ============================================================
data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'data.csv')

with open(data_path, 'r', encoding='utf-8-sig') as f:
    lines_raw = [line.strip() for line in f.readlines()]

calib_z = []
calib_D = []
rough_x = []
rough_D = []
smooth_x = []
smooth_D = []

# Skip first 2 header lines (index 0 and 1)
for line in lines_raw[2:]:
    parts = [p.strip() for p in line.split(',')]
    if len(parts) < 6:
        continue
    # Calibration: columns 0,1
    if parts[0]:
        try:
            calib_z.append(float(parts[0]))
            calib_D.append(float(parts[1]))
        except ValueError:
            pass
    # Rough sample: columns 2,3
    if parts[2]:
        try:
            rough_x.append(float(parts[2]))
            rough_D.append(float(parts[3]))
        except ValueError:
            pass
    # Smooth sample: columns 4,5
    if parts[4]:
        try:
            smooth_x.append(float(parts[4]))
            smooth_D.append(float(parts[5]))
        except ValueError:
            pass

calib_z = np.array(calib_z)
calib_D = np.array(calib_D)
rough_x = np.array(rough_x)
rough_D = np.array(rough_D)
smooth_x = np.array(smooth_x)
smooth_D = np.array(smooth_D)

print(f"Calibration points: {len(calib_z)} (z: {calib_z[0]:.0f} to {calib_z[-1]:.0f} um)")
print(f"Rough sample points: {len(rough_x)}")
print(f"Smooth sample points: {len(smooth_x)}")

# ============================================================
# 2. Calibration linear fit (z = -120 to -30, per data notes)
# ============================================================
mask = (calib_z >= -120) & (calib_z <= -30)
z_fit = calib_z[mask]
D_fit = calib_D[mask]

print(f"Fit range: z = {z_fit[0]:.0f} to {z_fit[-1]:.0f}, {len(z_fit)} points")

# Linear regression: D = k * z + b
slope, intercept, r_value, p_value, std_err = stats.linregress(z_fit, D_fit)
R2 = r_value ** 2

print(f"\nCalibration fit (z = -120 to -30 um):")
print(f"  D = ({slope:.4f} +/- {std_err:.4f}) * z + ({intercept:.4f} +/- {std_err:.4f})")
print(f"  R^2 = {R2:.6f}")
print(f"  Sensitivity (dz/dD): {1/slope:.4f} um/pixel")
print(f"  Delta_z = {1/slope:.4f} * Delta_D")

def D_to_z(D_val):
    """Convert spot diameter (pixels) to defocus distance (um)."""
    return (D_val - intercept) / slope

# ============================================================
# 3. Sample surface analysis
# ============================================================
rough_z = D_to_z(rough_D)
smooth_z = D_to_z(smooth_D)

rough_x_rel = rough_x - rough_x[0]
smooth_x_rel = smooth_x - smooth_x[0]
rough_z_rel = rough_z - np.mean(rough_z)
smooth_z_rel = smooth_z - np.mean(smooth_z)

def calc_metrics(z_vals):
    pv = np.max(z_vals) - np.min(z_vals)
    mean_z = np.mean(z_vals)
    em = np.max(np.abs(z_vals - mean_z))
    rmsd = np.sqrt(np.sum((z_vals - mean_z)**2) / (len(z_vals) - 1))
    return pv, em, rmsd

rough_pv, rough_em, rough_rmsd = calc_metrics(rough_z)
smooth_pv, smooth_em, smooth_rmsd = calc_metrics(smooth_z)

print(f"\n=== Rough sample ===")
print(f"  PV = {rough_pv:.3f} um, Em = {rough_em:.3f} um, RMSD = {rough_rmsd:.3f} um")
print(f"  z range: [{np.min(rough_z):.2f}, {np.max(rough_z):.2f}] um")
print(f"\n=== Smooth sample ===")
print(f"  PV = {smooth_pv:.3f} um, Em = {smooth_em:.3f} um, RMSD = {smooth_rmsd:.3f} um")
print(f"  z range: [{np.min(smooth_z):.2f}, {np.max(smooth_z):.2f}] um")

# ============================================================
# 4. Generate figures
# ============================================================
out_dir = os.path.join(os.path.dirname(__file__), '..', 'analysis')
os.makedirs(out_dir, exist_ok=True)

# --- Figure 1: Full calibration curve ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(calib_z, calib_D, 'bo', markersize=4, label='Measured data')
z_line = np.linspace(-125, -25, 100)
ax.plot(z_line, slope * z_line + intercept, 'r-', linewidth=1.5,
        label=f'Linear fit: D = {slope:.2f}z + {intercept:.2f}\n$R^2$ = {R2:.5f}')
ax.set_xlabel('Defocus distance z ($\\mu$m)')
ax.set_ylabel('Spot diameter D (pixels)')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig1_calibration_curve.pdf'), dpi=150)
fig.savefig(os.path.join(out_dir, 'fig1_calibration_curve.png'), dpi=150)
plt.close(fig)
print("\nFigure 1 saved.")

# --- Figure 2: Linear fit region detail ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(z_fit, D_fit, 'bs', markersize=6, label='Data points (z = -120 to -30 $\\mu$m)')
z_line = np.linspace(-125, -25, 100)
ax.plot(z_line, slope * z_line + intercept, 'r-', linewidth=1.5,
        label=f'D = {slope:.4f}z + {intercept:.4f}\n$R^2$ = {R2:.6f}')
ax.set_xlabel('Defocus distance z ($\\mu$m)')
ax.set_ylabel('Spot diameter D (pixels)')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig2_calibration_fit.pdf'), dpi=150)
fig.savefig(os.path.join(out_dir, 'fig2_calibration_fit.png'), dpi=150)
plt.close(fig)
print("Figure 2 saved.")

# --- Figure 3: Rough sample surface profile ---
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(rough_x_rel, rough_z_rel, 's-', color='#d62728', markersize=5, linewidth=1, label='Rough sample')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Relative position x (mm)')
ax.set_ylabel('Relative height ($\\mu$m)')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig3_rough_profile.pdf'), dpi=150)
fig.savefig(os.path.join(out_dir, 'fig3_rough_profile.png'), dpi=150)
plt.close(fig)
print("Figure 3 saved.")

# --- Figure 4: Smooth sample surface profile ---
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(smooth_x_rel, smooth_z_rel, 'o-', color='#1f77b4', markersize=5, linewidth=1, label='Smooth sample')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Relative position x (mm)')
ax.set_ylabel('Relative height ($\\mu$m)')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig4_smooth_profile.pdf'), dpi=150)
fig.savefig(os.path.join(out_dir, 'fig4_smooth_profile.png'), dpi=150)
plt.close(fig)
print("Figure 4 saved.")

# --- Figure 5: Comparison ---
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(rough_x_rel, rough_z_rel, 's-', color='#d62728', markersize=5, linewidth=1.2, label='Rough sample')
ax.plot(smooth_x_rel, smooth_z_rel, 'o-', color='#1f77b4', markersize=5, linewidth=1.2, label='Smooth sample')
ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Relative position x (mm)')
ax.set_ylabel('Relative height ($\\mu$m)')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(out_dir, 'fig5_comparison.pdf'), dpi=150)
fig.savefig(os.path.join(out_dir, 'fig5_comparison.png'), dpi=150)
plt.close(fig)
print("Figure 5 saved.")

# ============================================================
# 5. Generate LaTeX table fragments
# ============================================================
# Calibration data
with open(os.path.join(out_dir, 'table_calib.tex'), 'w', encoding='utf-8') as f:
    f.write('% Auto-generated calibration data table\n')
    for i in range(0, len(calib_z), 2):
        z1, d1 = calib_z[i], calib_D[i]
        f.write(f'{z1:.0f} & {d1:.1f}')
        if i + 1 < len(calib_z):
            z2, d2 = calib_z[i+1], calib_D[i+1]
            f.write(f' & {z2:.0f} & {d2:.1f}')
        f.write(' \\\\\n')

# Rough sample
with open(os.path.join(out_dir, 'table_rough.tex'), 'w', encoding='utf-8') as f:
    for i in range(len(rough_x)):
        f.write(f'{rough_x[i]:.3f} & {rough_D[i]:.1f} & {rough_z[i]:.2f} \\\\\n')

# Smooth sample
with open(os.path.join(out_dir, 'table_smooth.tex'), 'w', encoding='utf-8') as f:
    for i in range(len(smooth_x)):
        f.write(f'{smooth_x[i]:.3f} & {smooth_D[i]:.1f} & {smooth_z[i]:.2f} \\\\\n')

# Metrics
with open(os.path.join(out_dir, 'table_metrics.tex'), 'w', encoding='utf-8') as f:
    f.write(f'Rough sample & {rough_pv:.3f} & {rough_em:.3f} & {rough_rmsd:.3f} \\\\\\n')
    f.write(f'Smooth sample & {smooth_pv:.3f} & {smooth_em:.3f} & {smooth_rmsd:.3f} \\\\\\n')

print("\nAll LaTeX table fragments generated.")
print("Analysis complete.")
