# test 1: ammonium (NH4Cl) vs hydrated salt (NaCl)
# BD2 = 2.54 um hydrated NaCl, BD6 = 3.58 um NH4Cl

import os
import numpy as np
import matplotlib.pyplot as plt

base = os.path.dirname(os.path.abspath(__file__))
datafile = os.path.join(base, "tosi_data", "source_data", "fig3_band_depths_and_geometry.txt")
outdir = os.path.join(base, "plots")
os.makedirs(outdir, exist_ok=True)

files = []
values = []
with open(datafile, errors="ignore") as f:
    for line in f:
        if line.startswith("JIR_"):
            parts = line.split()
            files.append(parts[0])
            values.append([float(x) for x in parts[1:]])
files = np.array(files)
values = np.array(values)

nacl = values[:, 2]
nh4 = values[:, 6]
lon = values[:, 17]
lat = values[:, 18]
lon = (lon + 180) % 360 - 180

slit_names = sorted(set(files))
slit = np.array([slit_names.index(fn) + 1 for fn in files])

print("pixels:", len(nh4))
print("lat:", lat.min(), "to", lat.max())
print("lon:", lon.min(), "to", lon.max())


def corr_and_p(x, y, n_shuffle=5000):
    r = np.corrcoef(x, y)[0, 1]
    rng = np.random.default_rng(1)
    r_random = np.array([np.corrcoef(x, rng.permutation(y))[0, 1] for i in range(n_shuffle)])
    p = np.mean(np.abs(r_random) >= abs(r))
    return r, p


# pixel by pixel
print("\npixel by pixel")
tosi_table = [0.211892, -0.105413, 0.043126, -0.102938, 0.053728]   # Tosi supp table 3
for s in range(1, 6):
    m = slit == s
    r = np.corrcoef(nh4[m], nacl[m])[0, 1]
    print(f"slit {s}: {m.sum()} pixels  r = {r:6.3f}  (tosi: {tosi_table[s - 1]:6.3f})")
r_all, p_all = corr_and_p(nh4, nacl)
print(f"all pixels: r = {r_all:.3f}, p = {p_all:.3f}")


# average 16 pixels
nbin = 16
nh4_bin, nacl_bin, lon_bin, lat_bin, slit_bin = [], [], [], [], []
for s in range(1, 6):
    idx = np.where(slit == s)[0]
    for j in range(0, len(idx) - nbin + 1, nbin):
        group = idx[j:j + nbin]
        nh4_bin.append(nh4[group].mean())
        nacl_bin.append(nacl[group].mean())
        lon_bin.append(lon[group].mean())
        lat_bin.append(lat[group].mean())
        slit_bin.append(s)
nh4_bin, nacl_bin = np.array(nh4_bin), np.array(nacl_bin)
slit_bin = np.array(slit_bin)

r_bin, p_bin = corr_and_p(nh4_bin, nacl_bin)
print(f"\n16 pixel regions: {len(nh4_bin)} regions, r = {r_bin:.3f}, p = {p_bin:.4f}")

rank_nh4 = np.argsort(np.argsort(nh4_bin)).astype(float)
rank_nacl = np.argsort(np.argsort(nacl_bin)).astype(float)
r_rank, p_rank = corr_and_p(rank_nh4, rank_nacl)
print(f"rank: r = {r_rank:.3f}, p = {p_rank:.4f}")
for s in range(1, 6):
    m = slit_bin == s
    print(f"  slit {s}: {m.sum()} regions, r = {np.corrcoef(nh4_bin[m], nacl_bin[m])[0, 1]:.2f}")


# top 25%
nh4_rich = nh4_bin >= np.percentile(nh4_bin, 75)
nacl_rich = nacl_bin >= np.percentile(nacl_bin, 75)
overlap = np.sum(nh4_rich & nacl_rich) / np.sum(nh4_rich)
print(f"\ntop 25% ammonium that are also top 25% NaCl: {overlap * 100:.0f}%")


# detrend with sun angle
inc = values[:, 19]
inc_bin = []
for s in range(1, 6):
    idx = np.where(slit == s)[0]
    for j in range(0, len(idx) - nbin + 1, nbin):
        inc_bin.append(inc[idx[j:j + nbin]].mean())
inc_bin = np.array(inc_bin)

print("\ndetrend")
print(f"ammonium vs sun angle: r = {np.corrcoef(nh4_bin, inc_bin)[0, 1]:.2f}")
print(f"salt vs sun angle: r = {np.corrcoef(nacl_bin, inc_bin)[0, 1]:.2f}")

nh4_detr = nh4_bin - np.polyval(np.polyfit(inc_bin, nh4_bin, 1), inc_bin)
nacl_detr = nacl_bin - np.polyval(np.polyfit(inc_bin, nacl_bin, 1), inc_bin)
r_detr, p_detr = corr_and_p(nh4_detr, nacl_detr)
print(f"after detrend: r = {r_detr:.3f}, p = {p_detr:.4f}")

# inside each slit
nh4_in = nh4_bin.copy()
nacl_in = nacl_bin.copy()
for s in range(1, 6):
    m = slit_bin == s
    nh4_in[m] = nh4_in[m] - nh4_in[m].mean()
    nacl_in[m] = nacl_in[m] - nacl_in[m].mean()
r_in, p_in = corr_and_p(nh4_in, nacl_in)
print(f"inside each slit: r = {r_in:.3f}, p = {p_in:.4f}")


# plots
plt.style.use("dark_background")
colors = ["magenta", "cyan", "yellow", "lime", "orange"]

fig = plt.figure(figsize=(14, 9))
ax_map = plt.subplot2grid((5, 2), (0, 0), rowspan=5)
for s in range(1, 6):
    m = slit == s
    ax_map.plot(lon[m], lat[m], color=colors[s - 1], lw=4)
    ax_map.text(lon[m].mean(), lat[m].max() + 1.0, f"slit {s}", color=colors[s - 1], ha="center", fontweight="bold")
ax_map.axhspan(29, 36, color="gray", alpha=0.3)
ax_map.text(-35, 32.5, "magnetic open/closed boundary (~29-36 N)", color="white", fontsize=9, va="center")
ax_map.set_xlim(-40, 45)
ax_map.set_ylim(10, 40)
ax_map.set_xlabel("Longitude (deg E, 0 = point facing Jupiter)", fontweight="bold")
ax_map.set_ylabel("Latitude (deg N)", fontweight="bold")
ax_map.set_title("Where JIRAM looked on Ganymede", fontweight="bold")

window = np.ones(nbin) / nbin
for s in range(1, 6):
    ax = plt.subplot2grid((5, 2), (s - 1, 1))
    m = slit == s
    nh4_smooth = np.convolve(nh4[m], window, mode="valid")
    nacl_smooth = np.convolve(nacl[m], window, mode="valid")
    ax.plot(nh4_smooth / nh4_smooth.mean(), color="magenta", lw=2, label="NH4Cl (3.58 um)")
    ax.plot(nacl_smooth / nacl_smooth.mean(), color="cyan", lw=2, label="hydrated NaCl (2.54 um)")
    ax.axhline(1, color="gray", ls=":", lw=1)
    ax.set_ylabel(f"slit {s}", color=colors[s - 1], fontweight="bold")
    if s == 1:
        ax.set_title("Band strength along each slit (1 = slit average)", fontweight="bold")
        ax.legend(loc="upper right", fontsize=8)
    if s == 5:
        ax.set_xlabel("position along the slit (pixels)", fontweight="bold")

fig.suptitle("Test 1: do ammonium and salt rise and fall together?", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test1_profiles.png"), dpi=150)
plt.show()

fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
axs[0].scatter(nacl, nh4, s=6, color="magenta", alpha=0.5)
axs[0].set_title(f"Every pixel  (r = {r_all:.2f})", fontweight="bold")
for s in range(1, 6):
    m = slit_bin == s
    axs[1].scatter(nacl_bin[m], nh4_bin[m], s=40, color=colors[s - 1], label=f"slit {s}")
fit = np.polyfit(nacl_bin, nh4_bin, 1)
xx = np.linspace(nacl_bin.min(), nacl_bin.max(), 10)
axs[1].plot(xx, np.polyval(fit, xx), color="white", ls="--", lw=2, label="best fit line")
axs[1].set_title(f"Averaged regions of {nbin} pixels  (r = {r_bin:.2f}, rank r = {r_rank:.2f})", fontweight="bold")
axs[1].legend(fontsize=9)
for ax in axs:
    ax.set_xlabel("Hydrated NaCl band depth (2.54 um)", fontweight="bold")
    ax.set_ylabel("NH4Cl band depth (3.58 um)", fontweight="bold")
fig.suptitle("Test 1: does ammonium follow the salt?", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test1_correlation.png"), dpi=150)
plt.show()

fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
for ax, band, name in [(axs[0], nh4_bin, "NH4Cl band depth (3.58 um)"),
                       (axs[1], nacl_bin, "Hydrated NaCl band depth (2.54 um)")]:
    for s in range(1, 6):
        m = slit_bin == s
        ax.scatter(inc_bin[m], band[m], s=40, color=colors[s - 1], label=f"slit {s}")
    fit = np.polyfit(inc_bin, band, 1)
    xx = np.linspace(inc_bin.min(), inc_bin.max(), 10)
    ax.plot(xx, np.polyval(fit, xx), color="white", ls="--", lw=2, label="trend with sun angle")
    ax.set_xlabel("Sun angle from overhead (incidence, deg)", fontweight="bold")
    ax.set_ylabel(name, fontweight="bold")
    ax.set_title(f"r = {np.corrcoef(inc_bin, band)[0, 1]:.2f}", fontweight="bold")
axs[0].legend(fontsize=8)

for s in range(1, 6):
    m = slit_bin == s
    axs[2].scatter(nacl_detr[m], nh4_detr[m], s=40, color=colors[s - 1])
fit = np.polyfit(nacl_detr, nh4_detr, 1)
xx = np.linspace(nacl_detr.min(), nacl_detr.max(), 10)
axs[2].plot(xx, np.polyval(fit, xx), color="white", ls="--", lw=2)
axs[2].axhline(0, color="gray", ls=":", lw=1)
axs[2].axvline(0, color="gray", ls=":", lw=1)
axs[2].set_xlabel("NaCl after removing sun-angle trend", fontweight="bold")
axs[2].set_ylabel("NH4Cl after removing sun-angle trend", fontweight="bold")
axs[2].set_title(f"After detrending: r = {r_detr:.2f}, p = {p_detr:.2f}", fontweight="bold")

fig.suptitle("Detrending: removing the effect of the sun angle", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test1_detrend.png"), dpi=150)
#plt.show()
