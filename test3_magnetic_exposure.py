# test 3: less ammonium where jupiter's particles reach the surface?
# same field model as ganymede_bfield.py

import os
import numpy as np
import matplotlib.pyplot as plt

base = os.path.dirname(os.path.abspath(__file__))
datafile = os.path.join(base, "tosi_data", "source_data", "fig3_band_depths_and_geometry.txt")
outdir = os.path.join(base, "plots")
os.makedirs(outdir, exist_ok=True)

R_G = 2634.0e3
M = np.array([0.0, 0.0, -716.8])
B0_above = np.array([0.0, -86.0, -79.0])
B0_below = np.array([0.0, 86.0, -79.0])

mu0 = 4 * np.pi * 1e-7
omega = 2 * np.pi / (10.5 * 3600)
R_ocean = R_G - 200e3
tau = mu0 * 0.5 * 100e3 * R_ocean / 3
A = omega * tau / np.sqrt(1 + (omega * tau) ** 2)
rc = R_ocean / R_G


def dipole(x, y, z, m):
    r = np.sqrt(x**2 + y**2 + z**2)
    mr = (m[0] * x + m[1] * y + m[2] * z) / r
    return ((3 * mr * x / r - m[0]) / r**3,
            (3 * mr * y / r - m[1]) / r**3,
            (3 * mr * z / r - m[2]) / r**3)


def B_field(x, y, z, B0):
    bx, by, bz = dipole(x, y, z, M)
    m_ind = -A * rc**3 / 2 * np.array([0.0, B0[1], 0.0])
    ix, iy, iz = dipole(x, y, z, m_ind)
    return bx + B0[0] + ix, by + B0[1] + iy, bz + B0[2] + iz


def unit_B(p, B0, sgn):
    bx, by, bz = B_field(p[0], p[1], p[2], B0)
    b = np.sqrt(bx**2 + by**2 + bz**2) + 1e-12
    return sgn * np.array([bx / b, by / b, bz / b])


def trace(lat, lonW, B0, ds=0.01, rmax=8.0, nmax=4000):
    # 1 = closed, 2 = open
    lat = np.radians(lat)
    lonW = np.radians(lonW)
    p = 1.001 * np.array([np.cos(lat) * np.sin(lonW), np.cos(lat) * np.cos(lonW), np.sin(lat)])
    bx, by, bz = B_field(p[0], p[1], p[2], B0)
    sgn = np.sign(bx * p[0] + by * p[1] + bz * p[2])
    sgn[sgn == 0] = 1
    status = np.zeros(p.shape[1])
    for i in range(nmax):
        k1 = unit_B(p, B0, sgn)
        k2 = unit_B(p + 0.5 * ds * k1, B0, sgn)
        k3 = unit_B(p + 0.5 * ds * k2, B0, sgn)
        k4 = unit_B(p + ds * k3, B0, sgn)
        step = ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        step[:, status != 0] = 0
        p = p + step
        r = np.sqrt(p[0]**2 + p[1]**2 + p[2]**2)
        status[(status == 0) & (r < 1.0)] = 1
        status[(status == 0) & (r > rmax)] = 2
        if np.all(status != 0):
            break
    status[status == 0] = 2
    return status


# boundary near the slits
lon_line = np.arange(-60, 61, 2.0)
lat_try = np.arange(20, 45, 0.1)
LON, LAT = np.meshgrid(lon_line, lat_try)
lonW = (-LON.ravel()) % 360
print("finding boundary...")
boundary = {}
for name, B0 in [("above", B0_above), ("below", B0_below)]:
    st = trace(LAT.ravel(), lonW, B0).reshape(LAT.shape)
    boundary[name] = lat_try[np.argmax(st == 2, axis=0)]
low = np.minimum(boundary["above"], boundary["below"])
high = np.maximum(boundary["above"], boundary["below"])
print(f"boundary between {low.min():.1f} and {high.max():.1f} deg N")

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
good = (values[:, 0] >= 4) & (values[:, 0] <= 251)
files, values = files[good], values[good]

nh4 = values[:, 6]
lon = (values[:, 17] + 180) % 360 - 180
lat = values[:, 18]
inc = values[:, 19]
slit_names = sorted(set(files))
slit = np.array([slit_names.index(fn) + 1 for fn in files])

# zone of each pixel
pix_low = np.interp(lon, lon_line, low)
pix_high = np.interp(lon, lon_line, high)
zone = np.where(lat < pix_low, "shielded", np.where(lat < pix_high, "sometimes exposed", "always exposed"))
dist = pix_low - lat

print("\npixels in each zone:")
for z in ["shielded", "sometimes exposed", "always exposed"]:
    k = zone == z
    if k.sum() > 0:
        print(f"{z:18s} {k.sum():5d}   mean NH4 = {nh4[k].mean():.3f}")
    else:
        print(f"{z:18s}     0")

print("\nslit  lat  deg below boundary  sun angle  mean NH4")
slit_mean, slit_dist, slit_inc = [], [], []
for s in range(1, 6):
    m = slit == s
    slit_mean.append(nh4[m].mean())
    slit_dist.append(dist[m].mean())
    slit_inc.append(inc[m].mean())
    print(f" {s}  {lat[m].min():4.1f}-{lat[m].max():4.1f}   {dist[m].min():5.1f} to {dist[m].max():5.1f}"
          f"   {inc[m].mean():3.0f}   {nh4[m].mean():.3f}")


def diff_and_p(a, b, n_shuffle=5000):
    d = a.mean() - b.mean()
    both = np.concatenate([a, b])
    rng = np.random.default_rng(1)
    d_random = []
    for i in range(n_shuffle):
        mix = rng.permutation(both)
        d_random.append(mix[:len(a)].mean() - mix[len(a):].mean())
    return d, np.mean(np.abs(d_random) >= abs(d))


# slit 3 only
m3 = slit == 3
exp3 = nh4[m3 & (zone == "sometimes exposed")]
shd3 = nh4[m3 & (zone == "shielded")]
d, p = diff_and_p(exp3, shd3)
print(f"\nslit 3: exposed {len(exp3)} px = {exp3.mean():.3f}, shielded {len(shd3)} px = {shd3.mean():.3f}")
print(f"diff = {d:+.3f}, p = {p:.3f}")

print("\nall slits:")
print(f"NH4 vs distance: r = {np.corrcoef(slit_dist, slit_mean)[0, 1]:.2f}")
print(f"NH4 vs sun angle: r = {np.corrcoef(slit_inc, slit_mean)[0, 1]:.2f}")
print(f"distance vs sun angle: r = {np.corrcoef(slit_dist, slit_inc)[0, 1]:.2f}")


# plots
plt.style.use("dark_background")
colors = ["magenta", "cyan", "yellow", "lime", "orange"]

fig, ax = plt.subplots(figsize=(12, 7))
ax.fill_between(lon_line, -10, low, color="magenta", alpha=0.25, label="shielded (always closed)")
ax.fill_between(lon_line, low, high, color="mediumorchid", alpha=0.5, label="sometimes exposed (boundary moves)")
ax.fill_between(lon_line, high, 75, color="cyan", alpha=0.15, label="always exposed (open field lines)")
ax.plot(lon_line, boundary["above"], color="magenta", lw=2, label="boundary, Ganymede above current sheet")
ax.plot(lon_line, boundary["below"], color="cyan", lw=2, ls="--", label="boundary, Ganymede below current sheet")
for s in range(1, 6):
    m = slit == s
    ax.plot(lon[m], lat[m], color="white", lw=6)
    ax.plot(lon[m], lat[m], color=colors[s - 1], lw=3.5)
    ax.text(lon[m].mean(), lat[m].min() - 2.5, f"slit {s}", color=colors[s - 1], ha="center", fontweight="bold")
ax.text(0, 60, "EXPOSED: Jupiter's particles reach the surface", color="cyan", ha="center", fontsize=12, fontweight="bold")
ax.text(0, 2, "SHIELDED by Ganymede's magnetic field", color="white", ha="center", fontsize=12, fontweight="bold")
ax.set_xlim(-60, 60)
ax.set_ylim(-5, 70)
ax.set_xlabel("Longitude (deg E, 0 = point facing Jupiter)", fontweight="bold")
ax.set_ylabel("Latitude (deg N)", fontweight="bold")
ax.set_title("Test 3: where JIRAM looked compared to Ganymede's magnetic shield", fontweight="bold")
ax.legend(loc="lower left", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test3_map.png"), dpi=150)
plt.show()

fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
groups = [shd3, exp3]
names = [f"shielded\n({len(shd3)} px)", f"sometimes exposed\n({len(exp3)} px)"]
means = [g.mean() for g in groups]
errs = [g.std() / np.sqrt(len(g)) for g in groups]
axs[0].bar(names, means, yerr=errs, color=["magenta", "mediumorchid"], edgecolor="white", ecolor="white", capsize=8)
axs[0].set_ylabel("NH4Cl band depth (3.58 um)", fontweight="bold")
axs[0].set_title(f"Inside slit 3 (difference p = {p:.2f})", fontweight="bold")

for s in range(1, 6):
    axs[1].scatter(slit_dist[s - 1], slit_mean[s - 1], s=150, color=colors[s - 1], edgecolor="white", zorder=3)
    axs[1].text(slit_dist[s - 1] + 0.3, slit_mean[s - 1] + 0.005, f"slit {s}\nsun {slit_inc[s - 1]:.0f} deg",
                color=colors[s - 1], fontsize=9)
axs[1].set_xlabel("degrees below the magnetic boundary (more = more shielded)", fontweight="bold")
axs[1].set_ylabel("mean NH4Cl band depth (3.58 um)", fontweight="bold")
axs[1].set_title("All slits (but sun angle changes too!)", fontweight="bold")
axs[1].set_xlim(-1, 17)
axs[1].set_ylim(min(slit_mean) - 0.02, max(slit_mean) + 0.04)

fig.suptitle("Test 3: is there less ammonium where the surface is exposed?", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(outdir, "test3_results.png"), dpi=150)
plt.show()
