# test 4: what shows up together with ammonium?
# BD2 2.54 um hydrated NaCl, BD4 3.00 um ammonium sulfate, BD5 3.48 um carbonates, BD6 3.58 um NH4Cl

import os
import numpy as np
import matplotlib.pyplot as plt

base = os.path.dirname(os.path.abspath(__file__))
datafile = os.path.join(base, "tosi_data", "source_data", "fig3_band_depths_and_geometry.txt")
outdir = os.path.join(base, "plots")
os.makedirs(outdir, exist_ok=True)

files, values = [], []
with open(datafile, errors="ignore") as f:
    for line in f:
        if line.startswith("JIR_"):
            parts = line.split()
            files.append(parts[0])
            values.append([float(x) for x in parts[1:]])
files = np.array(files)
values = np.array(values)
good = (values[:, 0] >= 4) & (values[:, 0] <= 251)
files, values = files[good], values[good]
slit_names = sorted(set(files))
slit = np.array([slit_names.index(fn) + 1 for fn in files])

nh4 = values[:, 6]
inc = values[:, 19]
partners = {
    "hydrated NaCl (2.54 um)": values[:, 2],
    "ammonium sulfate (3.00 um)": values[:, 4],
    "carbonates (3.48 um)": values[:, 5],
}

nbin = 16


def average_regions(x):
    out, sl = [], []
    for s in range(1, 6):
        idx = np.where(slit == s)[0]
        for j in range(0, len(idx) - nbin + 1, nbin):
            out.append(x[idx[j:j + nbin]].mean())
            sl.append(s)
    return np.array(out), np.array(sl)


def corr_and_p(x, y, n_shuffle=5000):
    r = np.corrcoef(x, y)[0, 1]
    rng = np.random.default_rng(1)
    r_random = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for i in range(n_shuffle)])
    return r, np.mean(np.abs(r_random) >= abs(r))


nh4_bin, slit_bin = average_regions(nh4)
inc_bin, _ = average_regions(inc)


def detrend(y):
    return y - np.polyval(np.polyfit(inc_bin, y, 1), inc_bin)


nh4_detr = detrend(nh4_bin)

print("ammonium vs:              pixels     16-px regions       after detrend")
results = {}
for name, band in partners.items():
    r_pix = np.corrcoef(nh4, band)[0, 1]
    band_bin, _ = average_regions(band)
    r_bin, p_bin = corr_and_p(nh4_bin, band_bin)
    band_detr = detrend(band_bin)
    r_det, p_det = corr_and_p(nh4_detr, band_detr)
    results[name] = (band_bin, band_detr, r_det, p_det)
    print(f"{name:28s} r = {r_pix:5.2f}   r = {r_bin:5.2f} (p={p_bin:.3f})   r = {r_det:5.2f} (p={p_det:.3f})")

# more checks for carbonates
carb_bin = results["carbonates (3.48 um)"][0]
carb_detr = results["carbonates (3.48 um)"][1]
print("\nammonium vs carbonates, each slit:")
for s in range(1, 6):
    m = slit_bin == s
    print(f"slit {s}: r = {np.corrcoef(nh4_bin[m], carb_bin[m])[0, 1]:.2f}")

a, b = nh4_detr.copy(), carb_detr.copy()
for s in range(1, 6):
    m = slit_bin == s
    a[m] -= a[m].mean()
    b[m] -= b[m].mean()
print("inside each slit: r = %.2f, p = %.3f" % corr_and_p(a, b))
ra = np.argsort(np.argsort(nh4_detr)).astype(float)
rb = np.argsort(np.argsort(carb_detr)).astype(float)
print("rank (detrended): r = %.2f, p = %.3f" % corr_and_p(ra, rb))
print("regions:", len(nh4_bin))


# plots
plt.style.use("dark_background")
colors = ["magenta", "cyan", "yellow", "lime", "orange"]

fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
for ax, (name, (band_bin, band_detr, r_det, p_det)) in zip(axs, results.items()):
    for s in range(1, 6):
        m = slit_bin == s
        ax.scatter(band_detr[m], nh4_detr[m], s=40, color=colors[s - 1], label=f"slit {s}")
    fit = np.polyfit(band_detr, nh4_detr, 1)
    xx = np.linspace(band_detr.min(), band_detr.max(), 10)
    ax.plot(xx, np.polyval(fit, xx), color="white", ls="--", lw=2)
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.axvline(0, color="gray", ls=":", lw=1)
    ax.set_xlabel(name, fontweight="bold")
    ax.set_title(f"r = {r_det:.2f},  p = {p_det:.3f}", fontweight="bold")
axs[0].set_ylabel("ammonium NH4Cl (3.58 um)", fontweight="bold")
axs[0].legend(fontsize=8)
fig.suptitle("What shows up together with ammonium? (16-pixel regions, sun-angle trend removed)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test4_partners.png"), dpi=150)
plt.show()

fig, axs = plt.subplots(5, 1, figsize=(12, 10))
window = np.ones(nbin) / nbin
carb = partners["carbonates (3.48 um)"]
for s in range(1, 6):
    ax = axs[s - 1]
    m = slit == s
    a = np.convolve(nh4[m], window, mode="valid")
    b = np.convolve(carb[m], window, mode="valid")
    ax.plot(a / a.mean(), color="magenta", lw=2, label="ammonium NH4Cl (3.58 um)")
    ax.plot(b / b.mean(), color="yellow", lw=2, label="carbonates (3.48 um)")
    ax.axhline(1, color="gray", ls=":", lw=1)
    ax.set_ylabel(f"slit {s}", color=colors[s - 1], fontweight="bold")
axs[0].legend(loc="upper right", fontsize=8)
axs[0].set_title("Ammonium and carbonates along each slit (1 = slit average)", fontweight="bold")
axs[-1].set_xlabel("position along the slit (pixels)", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test4_carbonates_slits.png"), dpi=150)
plt.show()
