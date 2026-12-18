# test 2: ammonium on each terrain type
# terrain from the USGS geologic map of Ganymede (Collins et al. 2013)
# pip install pyshp

import os
import glob
import zipfile
import numpy as np
import requests
import shapefile
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import Patch

base = os.path.dirname(os.path.abspath(__file__))
datafile = os.path.join(base, "tosi_data", "source_data", "fig3_band_depths_and_geometry.txt")
geo_dir = os.path.join(base, "usgs_geology")
outdir = os.path.join(base, "plots")
os.makedirs(geo_dir, exist_ok=True)
os.makedirs(outdir, exist_ok=True)

# download the map (only the first time)
zip_url = "https://pubs.usgs.gov/sim/3237/downloads/Ganymede_SIM3237_Database.zip"
zip_path = os.path.join(geo_dir, "Ganymede_SIM3237_Database.zip")
if not os.path.exists(zip_path):
    print("downloading map...")
    r = requests.get(zip_url, headers={"User-Agent": "Mozilla/5.0"}, stream=True, timeout=120)
    with open(zip_path, "wb") as f:
        for chunk in r.iter_content(1024 * 1024):
            f.write(chunk)
if not glob.glob(os.path.join(geo_dir, "**", "*.shp"), recursive=True):
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(geo_dir)

shp_files = [p for p in glob.glob(os.path.join(geo_dir, "**", "*.shp"), recursive=True)
             if os.path.basename(p) == "GeologyUnits.shp"]
sf = shapefile.Reader(shp_files[0])
fields = [f[0] for f in sf.fields[1:]]
unit_field = [f for f in fields if f.lower() == "unit"][0]

# read data
files, values = [], []
with open(datafile, errors="ignore") as f:
    for line in f:
        if line.startswith("JIR_"):
            parts = line.split()
            files.append(parts[0])
            values.append([float(x) for x in parts[1:]])
files = np.array(files)
values = np.array(values)

# remove edge pixels (0-3 and 252-255), they look weird
sample = values[:, 0]
good = (sample >= 4) & (sample <= 251)
files = files[good]
values = values[good]
print("pixels used:", good.sum(), "of", len(good))

nh4 = values[:, 6]
nacl = values[:, 2]
lon = values[:, 17]
lat = values[:, 18]
slit_names = sorted(set(files))
slit = np.array([slit_names.index(fn) + 1 for fn in files])

lon_map = lon.copy()
if sf.bbox[0] < 0:
    lon_map = (lon + 180) % 360 - 180

# terrain unit of each pixel
points = np.column_stack([lon_map, lat])
unit = np.array(["?"] * len(lat), dtype=object)
for shape_rec in sf.iterShapeRecords():
    box = shape_rec.shape.bbox
    if box[2] < lon_map.min() or box[0] > lon_map.max() or box[3] < lat.min() or box[1] > lat.max():
        continue
    pts = np.array(shape_rec.shape.points)
    starts = list(shape_rec.shape.parts) + [len(pts)]
    inside_count = np.zeros(len(lat), dtype=int)
    for k in range(len(starts) - 1):
        ring = Path(pts[starts[k]:starts[k + 1]])
        inside_count += ring.contains_points(points)
    inside = inside_count % 2 == 1
    unit[inside] = shape_rec.record[unit_field]

print("\nunits along each slit:")
for s in range(1, 6):
    m = np.where(slit == s)[0]
    seq = [unit[m[0]]]
    for u in unit[m]:
        if u != seq[-1]:
            seq.append(u)
    print(f"slit {s}: " + " -> ".join(seq))


def category(u):
    if u.startswith("c"):
        return "crater"
    if u.startswith("lg"):
        return "light grooved"
    if u.startswith("ls"):
        return "light subdued"
    if u.startswith("li"):
        return "light irregular"
    if u.startswith("d"):
        return "dark"
    return "other"


cat = np.array([category(u) for u in unit])

# relative to slit average
rel = np.zeros(len(nh4))
for s in range(1, 6):
    m = slit == s
    rel[m] = nh4[m] / nh4[m].mean()

print("\nslit  unit  pixels  mean NH4  error  relative")
for s in range(1, 6):
    m = slit == s
    for u in sorted(set(unit[m])):
        k = m & (unit == u)
        err = nh4[k].std() / np.sqrt(k.sum())
        print(f" {s}    {u:5s} {k.sum():5d}    {nh4[k].mean():.3f}    {err:.3f}   {rel[k].mean():.2f}")


def diff_and_p(a, b, n_shuffle=5000):
    d = a.mean() - b.mean()
    both = np.concatenate([a, b])
    rng = np.random.default_rng(1)
    d_random = []
    for i in range(n_shuffle):
        mix = rng.permutation(both)
        d_random.append(mix[:len(a)].mean() - mix[len(a):].mean())
    p = np.mean(np.abs(d_random) >= abs(d))
    return d, p


print("\ninside each slit:")
for s in range(1, 6):
    m = slit == s
    units_here = [u for u in sorted(set(unit[m])) if np.sum(m & (unit == u)) >= 10]
    for i in range(len(units_here)):
        for j in range(i + 1, len(units_here)):
            a = nh4[m & (unit == units_here[i])]
            b = nh4[m & (unit == units_here[j])]
            d, p = diff_and_p(a, b)
            print(f"slit {s}: {units_here[i]} vs {units_here[j]}: diff = {d:+.3f}, p = {p:.3f}")

print("\nall slits, by terrain type:")
cats = [c for c in ["dark", "light subdued", "light grooved", "light irregular", "crater", "other"] if np.any(cat == c)]
for c in cats:
    k = cat == c
    print(f"{c:16s} {k.sum():5d} pixels   {rel[k].mean():.2f} +- {rel[k].std() / np.sqrt(k.sum()):.2f}")


# plots
plt.style.use("dark_background")
unit_list = sorted(set(unit))
palette = ["#ff2fd6", "#00e5ff", "#ffe600", "#39ff14", "#ff8c00", "#b388ff", "#ff5c5c", "#7fffd4", "#ffffff"]
unit_colors = {}
for i, u in enumerate(unit_list):
    unit_colors[u] = palette[i % len(palette)]

fig, axs = plt.subplots(5, 1, figsize=(13, 11))
window = np.ones(16) / 16
for s in range(1, 6):
    ax = axs[s - 1]
    m = np.where(slit == s)[0]
    x = np.arange(len(m))
    for i in x:
        ax.axvspan(i - 0.5, i + 0.5, color=unit_colors[unit[m[i]]], alpha=0.25, lw=0)
    ax.plot(x, nh4[m], color="white", lw=0.5, alpha=0.4)
    smooth = np.convolve(nh4[m], window, mode="same") / np.convolve(np.ones(len(m)), window, mode="same")
    ax.plot(x, smooth, color="white", lw=2.5)
    ax.set_xlim(0, len(m) - 1)
    ax.set_ylabel(f"slit {s}\nNH4Cl", fontweight="bold")
    start = 0
    for i in range(1, len(m) + 1):
        if i == len(m) or unit[m[i]] != unit[m[start]]:
            u = unit[m[start]]
            u_mean = nh4[(slit == s) & (unit == u)].mean()
            ax.hlines(u_mean, start - 0.5, i - 0.5, color=unit_colors[u], lw=2.5, ls="--")
            ax.text((start + i - 1) / 2, ax.get_ylim()[1] * 0.85, u, ha="center",
                    color=unit_colors[u], fontweight="bold", fontsize=11)
            start = i
axs[-1].set_xlabel("position along the slit (pixels)", fontweight="bold")
fig.suptitle("Test 2: ammonium (white line) on each terrain unit (colored background, dashed = mean of that unit)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test2_slits_terrain.png"), dpi=150)
plt.show()

fig, ax = plt.subplots(figsize=(9, 5.5))
means = [rel[cat == c].mean() for c in cats]
errs = [rel[cat == c].std() / np.sqrt(np.sum(cat == c)) for c in cats]
labels = []
for c in cats:
    codes = sorted(set(unit[cat == c]))
    labels.append(c.capitalize() + "\n(" + ", ".join(codes) + ")")
ax.bar(labels, means, yerr=errs, color="magenta", edgecolor="white", ecolor="white", capsize=6)
ax.axhline(1, color="cyan", ls="--", lw=2, label="slit average")
for i, c in enumerate(cats):
    ax.text(i, 0.05, f"{np.sum(cat == c)} px", ha="center", color="white", fontsize=10)
ax.set_ylabel("ammonium relative to slit average", fontweight="bold")
ax.set_title("Test 2: ammonium on each terrain type", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test2_terrain_bars.png"), dpi=150)
plt.show()

cat_colors = {"dark": "#ff8c00", "light subdued": "#00e5ff", "light grooved": "#39ff14",
              "light irregular": "#b388ff", "crater": "#ff2fd6", "other": "#ffffff"}
fig, axs = plt.subplots(1, 5, figsize=(17, 5.5), sharey=True)
for s in range(1, 6):
    ax = axs[s - 1]
    m = slit == s
    means, errs, cols, names = [], [], [], []
    for u in sorted(set(unit[m])):
        k = m & (unit == u)
        means.append(nh4[k].mean())
        errs.append(nh4[k].std() / np.sqrt(k.sum()))
        cols.append(cat_colors[category(u)])
        names.append(f"{u}\n({k.sum()} px)")
    ax.bar(names, means, yerr=errs, color=cols, edgecolor="white", ecolor="white", capsize=5)
    ax.axhline(nh4[m].mean(), color="white", ls=":", lw=1.5)
    ax.set_title(f"slit {s}", fontweight="bold")
    ax.tick_params(axis="x", labelsize=8)
axs[0].set_ylabel("mean NH4Cl band depth (3.58 um)", fontweight="bold")
handles = [Patch(color=cat_colors[c], label=c) for c in cats]
handles.append(plt.Line2D([], [], color="white", ls=":", label="slit average"))
axs[-1].legend(handles=handles, fontsize=8, loc="upper right")
fig.suptitle("Test 2: mean ammonium on each terrain unit, slit by slit", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test2_units_per_slit.png"), dpi=150)
plt.show()
