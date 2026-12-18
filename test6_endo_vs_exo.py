# test 6: endogenic vs exogenic compounds in slit 3 (exposed vs shielded part)
# endogenic: 2.54 NaCl, 3.58 NH4Cl, 3.48 carbonates
# exogenic: 3.65 carbonic acid
# debated: 4.25 CO2

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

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
lat = values[:, 18]

bands = {
    "hydrated NaCl\n(2.54 um)": (values[:, 2], "endogenic"),
    "NH4Cl\n(3.58 um)": (values[:, 6], "endogenic"),
    "carbonates\n(3.48 um)": (values[:, 5], "endogenic"),
    "carbonic acid\n(3.65 um)": (values[:, 7], "exogenic"),
    "CO2\n(4.25 um)": (values[:, 8], "debated"),
}

boundary = 29.1      # from test 3
m3 = slit == 3
exposed = m3 & (lat >= boundary)
shielded = m3 & (lat < boundary)
print(f"slit 3: {exposed.sum()} exposed, {shielded.sum()} shielded")


def diff_and_p(a, b, n_shuffle=5000):
    d = a.mean() - b.mean()
    both = np.concatenate([a, b])
    rng = np.random.default_rng(1)
    d_random = []
    for i in range(n_shuffle):
        mix = rng.permutation(both)
        d_random.append(mix[:len(a)].mean() - mix[len(a):].mean())
    return d, np.mean(np.abs(d_random) >= abs(d))


names, changes, pvals, types = [], [], [], []
for name, (band, kind) in bands.items():
    d, p = diff_and_p(band[exposed], band[shielded])
    change = 100 * d / band[shielded].mean()
    print(f"{name.replace(chr(10), ' '):26s} {kind:10s} {change:+6.0f} %   p = {p:.2f}")
    names.append(name)
    changes.append(change)
    pvals.append(p)
    types.append(kind)


# plot
plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(11, 5.5))
type_colors = {"endogenic": "magenta", "exogenic": "cyan", "debated": "gray"}
colors = [type_colors[t] for t in types]
ax.bar(names, changes, color=colors, edgecolor="white")
for i, (c, p) in enumerate(zip(changes, pvals)):
    ax.text(i, c + (1 if c > 0 else -3), f"p = {p:.2f}", ha="center", color="white", fontsize=10)
ax.axhline(0, color="white", lw=1)
handles = [Patch(color="magenta", label="endogenic (from the ocean): expected LESS"),
           Patch(color="cyan", label="exogenic (made by radiation): expected MORE"),
           Patch(color="gray", label="origin debated")]
ax.set_ylabel("exposed vs shielded part of slit 3 (%)", fontweight="bold")
ax.set_title("Test 6: endogenic vs exogenic compounds where Jupiter's particles reach the surface",
             fontweight="bold")
ax.set_ylim(-35, 20)
ax.legend(handles=handles, loc="upper right", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test6_endo_vs_exo.png"), dpi=150)
plt.show()
