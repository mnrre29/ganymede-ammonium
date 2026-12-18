# ganymede magnetic field: dipole + jupiter field + ocean
# x = plasma flow, y = toward jupiter, z = north (distances in R_G, field in nT)

import os
import numpy as np
import matplotlib.pyplot as plt

base = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(base, "plots")
os.makedirs(outdir, exist_ok=True)

R_G = 2634.0e3
g10 = -716.8                      # Kivelson et al. 2002
M = np.array([0.0, 0.0, g10])

# jupiter field (Saur et al. 2015)
B0_above = np.array([0.0, -86.0, -79.0])
B0_below = np.array([0.0, 86.0, -79.0])

# ocean
mu0 = 4 * np.pi * 1e-7
sigma = 0.5
h = 100e3
R_ocean = R_G - 200e3
T = 10.5 * 3600
omega = 2 * np.pi / T

tau = mu0 * sigma * h * R_ocean / 3
A = omega * tau / np.sqrt(1 + (omega * tau) ** 2)
rc = R_ocean / R_G

print("omega*tau =", omega * tau, "  A =", A)


def dipole(x, y, z, m):
    r = np.sqrt(x**2 + y**2 + z**2)
    mr = (m[0] * x + m[1] * y + m[2] * z) / r
    bx = (3 * mr * x / r - m[0]) / r**3
    by = (3 * mr * y / r - m[1]) / r**3
    bz = (3 * mr * z / r - m[2]) / r**3
    return bx, by, bz


def B_field(x, y, z, B0, ocean=False):
    bx, by, bz = dipole(x, y, z, M)
    bx = bx + B0[0]
    by = by + B0[1]
    bz = bz + B0[2]
    if ocean:
        # ocean only answers to the y part
        m_ind = -A * rc**3 / 2 * np.array([0.0, B0[1], 0.0])
        ix, iy, iz = dipole(x, y, z, m_ind)
        bx, by, bz = bx + ix, by + iy, bz + iz
    return bx, by, bz


def unit_B(p, B0, ocean, sgn):
    bx, by, bz = B_field(p[0], p[1], p[2], B0, ocean)
    b = np.sqrt(bx**2 + by**2 + bz**2) + 1e-12
    return sgn * np.array([bx / b, by / b, bz / b])


def trace(lat, lon, B0, ocean=False, ds=0.01, rmax=8.0, nmax=4000, keep_path=False):
    # lat, lon in deg (lon West). 1 = closed, 2 = open
    lat = np.radians(np.atleast_1d(lat))
    lon = np.radians(np.atleast_1d(lon))
    p = 1.001 * np.array([np.cos(lat) * np.sin(lon), np.cos(lat) * np.cos(lon), np.sin(lat)])

    bx, by, bz = B_field(p[0], p[1], p[2], B0, ocean)
    sgn = np.sign(bx * p[0] + by * p[1] + bz * p[2])
    sgn[sgn == 0] = 1

    status = np.zeros(p.shape[1])
    path = [p.copy()]
    for i in range(nmax):
        # rk4
        k1 = unit_B(p, B0, ocean, sgn)
        k2 = unit_B(p + 0.5 * ds * k1, B0, ocean, sgn)
        k3 = unit_B(p + 0.5 * ds * k2, B0, ocean, sgn)
        k4 = unit_B(p + ds * k3, B0, ocean, sgn)
        step = ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        step[:, status != 0] = 0
        p = p + step
        if keep_path:
            path.append(p.copy())
        r = np.sqrt(p[0]**2 + p[1]**2 + p[2]**2)
        status[(status == 0) & (r < 1.0)] = 1
        status[(status == 0) & (r > rmax)] = 2
        if np.all(status != 0):
            break

    status[status == 0] = 2
    if keep_path:
        return status, np.array(path)
    return status


def ocfb_lat(lon, B0, ocean=False):
    lats = np.arange(0, 90, 0.1)
    st = trace(lats, np.full(lats.size, lon), B0, ocean)
    return lats[np.argmax(st == 2)]


# boundary and rocking angle
results = {}
for ocean in [False, True]:
    for name, B0 in [("above", B0_above), ("below", B0_below)]:
        lat_jup = ocfb_lat(0, B0, ocean)
        lat_anti = ocfb_lat(180, B0, ocean)
        tilt = (lat_jup - lat_anti) / 2
        results[(ocean, name)] = tilt
        print(f"ocean={ocean}  {name}:  0W = {lat_jup:.1f}  180W = {lat_anti:.1f}  tilt = {tilt:.1f}")

for ocean in [False, True]:
    rock = abs(results[(ocean, "above")] - results[(ocean, "below")])
    print(f"rocking angle, ocean={ocean}: {rock:.1f} deg")


# field lines plot
plt.style.use("dark_background")
fig, axs = plt.subplots(1, 2, figsize=(13, 7.2))

for ax, (name, B0) in zip(axs, [("Ganymede above Jupiter's current sheet", B0_above),
                                ("Ganymede below Jupiter's current sheet", B0_below)]):
    seed_lat = np.concatenate([np.arange(-85, 86, 5)] * 2)
    seed_lon = np.concatenate([np.zeros(35), np.full(35, 180.0)])
    st, path = trace(seed_lat, seed_lon, B0, keep_path=True, rmax=4.0)
    for j in range(len(seed_lat)):
        col = "magenta" if st[j] == 1 else "cyan"
        ax.plot(path[:, 1, j], path[:, 2, j], color=col, lw=1)

    ax.add_patch(plt.Circle((0, 0), 1, color="gray"))
    ax.text(0, 0, "Ganymede", color="black", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.annotate("to Jupiter", xy=(3.9, 3.6), xytext=(2.6, 3.6), color="white", fontsize=10, fontweight="bold",
                va="center", arrowprops=dict(arrowstyle="->", color="white"))
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.set_aspect("equal")
    ax.set_xlabel("distance from Ganymede's center (Ganymede radii)", fontweight="bold")
    ax.set_ylabel("south  <--     distance (Ganymede radii)     -->  north", fontweight="bold")
    ax.set_title(name, fontweight="bold")
    ax.plot([], [], color="magenta", label="closed (both ends on Ganymede)")
    ax.plot([], [], color="cyan", label="open (connects to Jupiter)")
    ax.legend(loc="lower left", fontsize=8)

fig.suptitle("Ganymede's magnetic field lines", fontsize=15, fontweight="bold")
plt.subplots_adjust(left=0.06, right=0.98, bottom=0.1, top=0.86, wspace=0.2)
plt.savefig(os.path.join(outdir, "ganymede_field_lines.png"), dpi=150)
plt.show()


# map of the boundary
lons = np.arange(0, 361, 3)
lats = np.arange(15, 50, 0.25)
LON, LAT = np.meshgrid(lons, lats)


def boundary_line(B0, sign):
    st = trace(sign * LAT.ravel(), LON.ravel(), B0, ocean=True).reshape(LAT.shape)
    return sign * lats[np.argmax(st == 2, axis=0)]


north_above = boundary_line(B0_above, 1)
north_below = boundary_line(B0_below, 1)
south_above = boundary_line(B0_above, -1)
south_below = boundary_line(B0_below, -1)

fig, ax = plt.subplots(figsize=(12, 6))
north_min = np.minimum(north_above, north_below)
south_max = np.maximum(south_above, south_below)
ax.fill_between(lons, south_max, north_min, color="magenta", alpha=0.25)
ax.fill_between(lons, north_min, np.maximum(north_above, north_below), color="mediumorchid", alpha=0.45)
ax.fill_between(lons, np.minimum(south_above, south_below), south_max, color="mediumorchid", alpha=0.45)

ax.plot(lons, north_above, color="magenta", lw=2.5, label="boundary (Ganymede above Jupiter's current sheet)")
ax.plot(lons, south_above, color="magenta", lw=2.5)
ax.plot(lons, north_below, color="cyan", lw=2.5, ls="--", label="boundary (Ganymede below Jupiter's current sheet)")
ax.plot(lons, south_below, color="cyan", lw=2.5, ls="--")

ax.text(180, 0, "PROTECTED\n(closed field lines)", color="white", ha="center", va="center", fontsize=13, fontweight="bold")
ax.text(180, 65, "EXPOSED (open field lines)", color="cyan", ha="center", fontsize=12, fontweight="bold")
ax.text(180, -65, "EXPOSED (open field lines)", color="cyan", ha="center", fontsize=12, fontweight="bold")
for lon in [90, 180, 270]:
    ax.axvline(lon, color="gray", ls=":", lw=1)

ax.set_xlim(360, 0)
ax.set_ylim(-90, 90)
ax.set_xticks([0, 90, 180, 270, 360])
ax.set_xticklabels(["0°\nfaces Jupiter", "90°W\nleading side", "180°W\nfar side from Jupiter",
                    "270°W\ntrailing side", "360°\nfaces Jupiter"])
ax.set_yticks(np.arange(-90, 91, 30))
ax.set_yticklabels(["90°S", "60°S", "30°S", "Equator", "30°N", "60°N", "90°N"])
ax.set_xlabel("Longitude", fontweight="bold")
ax.set_ylabel("Latitude", fontweight="bold")
ax.set_title("Where Ganymede's surface is protected by its magnetic field", fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(outdir, "ganymede_boundary_map.png"), dpi=150)
plt.show()
