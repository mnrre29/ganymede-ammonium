# test 5: hydrated salt vs carbonates
# BD2 2.54 um hydrated NaCl, BD5 3.48 um carbonates, BD6 3.58 um NH4Cl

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

salt = values[:, 2]
carb = values[:, 5]
nh4 = values[:, 6]
inc = values[:, 19]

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


inc_bin, slit_bin = average_regions(inc)


def detrend(y):
    return y - np.polyval(np.polyfit(inc_bin, y, 1), inc_bin)


salt_d = detrend(average_regions(salt)[0])
carb_d = detrend(average_regions(carb)[0])
nh4_d = detrend(average_regions(nh4)[0])

r_sc, p_sc = corr_and_p(salt_d, carb_d)
print(f"salt vs carbonates (detrended): r = {r_sc:.2f}, p = {p_sc:.3f}")
for s in range(1, 6):
    m = slit_bin == s
    print(f"slit {s}: r = {np.corrcoef(salt_d[m], carb_d[m])[0, 1]:.2f}")

pairs = {
    "ammonium\nvs salt": corr_and_p(nh4_d, salt_d),
    "ammonium\nvs carbonates": corr_and_p(nh4_d, carb_d),
    "salt\nvs carbonates": (r_sc, p_sc),
}
print("\nall three pairs:")
for name, (r, p) in pairs.items():
    print(f"{name.replace(chr(10), ' '):28s} r = {r:5.2f}   p = {p:.3f}")


# plots
plt.style.use("dark_background")
colors = ["magenta", "cyan", "yellow", "lime", "orange"]
fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))

for s in range(1, 6):
    m = slit_bin == s
    axs[0].scatter(salt_d[m], carb_d[m], s=40, color=colors[s - 1], label=f"slit {s}")
fit = np.polyfit(salt_d, carb_d, 1)
xx = np.linspace(salt_d.min(), salt_d.max(), 10)
axs[0].plot(xx, np.polyval(fit, xx), color="white", ls="--", lw=2)
axs[0].axhline(0, color="gray", ls=":", lw=1)
axs[0].axvline(0, color="gray", ls=":", lw=1)
axs[0].set_xlabel("hydrated salt NaCl (2.54 um, row 14)", fontweight="bold")
axs[0].set_ylabel("carbonates / nitrate (3.48 um, rows 42-43)", fontweight="bold")
axs[0].set_title(f"Salt vs carbonates:  r = {r_sc:.2f},  p = {p_sc:.2f}", fontweight="bold")
axs[0].legend(fontsize=8)

names = list(pairs.keys())
rs = [pairs[n][0] for n in names]
ps = [pairs[n][1] for n in names]
bar_colors = ["magenta" if p < 0.05 else "gray" for p in ps]
axs[1].bar(names, rs, color=bar_colors, edgecolor="white")
for i, (r, p) in enumerate(zip(rs, ps)):
    axs[1].text(i, r + 0.01, f"p = {p:.2f}", ha="center", color="white", fontsize=10)
axs[1].axhline(0, color="white", lw=1)
axs[1].set_ylabel("correlation r (after detrending)", fontweight="bold")
axs[1].set_title("Which compounds go together? (pink = real link, p < 0.05)", fontweight="bold")
axs[1].set_ylim(-0.1, 0.45)

plt.tight_layout()
plt.savefig(os.path.join(outdir, "test5_salt_vs_carbonates.png"), dpi=150)
plt.show()
