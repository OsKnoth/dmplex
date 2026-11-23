# ERF terrain file for the FEBUKO area (Schmuecke, Thueringer Wald) from the Copernicus 30 m DEM.
# Local plane: x east, y north, origin at LAT0/LON0 (the lower left corner of the ASAM domain
# of Heinold et al. 2005). Heights are relative to ZBASE (below the lowest valley), and the
# terrain is blended to the mean boundary height within BLEND metres of the lateral boundaries.
# Writes terrain.txt (nx, ny, x, y, z with y fastest), sites.txt and terrain.png.
import numpy as np
import rasterio
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAT0, LON0 = 50.61, 10.70
L, DX = 12800.0, 50.0
BLEND = 1500.0
ZBASE = 400.0
R = 6371000.0
mlat = np.pi / 180 * R
mlon = mlat * np.cos(np.deg2rad(LAT0 + L / 2 / mlat))

def dms(d, m, s):
    return d + m / 60 + s / 3600

# Table 2 of Heinold et al. (2005): number, name, longitude, latitude
SITES = [(10, "Goldlauter", dms(10, 45, 20), dms(50, 38, 25)),
         (20, "Schmuecke", dms(10, 46, 15), dms(50, 39, 19)),
         (21, "Muehltiegel", dms(10, 45, 16), dms(50, 39, 10)),
         (22, "BorstenPlatz", dms(10, 46, 23), dms(50, 38, 46)),
         (23, "Mordfleck", dms(10, 46, 34), dms(50, 38, 14)),
         (40, "GueldeneBruecke", dms(10, 46, 42), dms(50, 39, 53)),
         (41, "Jaegerstein", dms(10, 45, 59), dms(50, 39, 38)),
         (42, "Seiffartsburg", dms(10, 46, 58), dms(50, 39, 25)),
         (43, "Schneekopf", dms(10, 45, 49), dms(50, 39, 59)),
         (30, "Gehlberg", dms(10, 47, 16), dms(50, 40, 42)),
         (31, "Schneetiegel", dms(10, 46, 56), dms(50, 40, 38)),
         (32, "Pfanntal", dms(10, 47, 32), dms(50, 40, 21)),
         (33, "ZweiWiesen", dms(10, 49, 20), dms(50, 39, 48))]

with rasterio.open("dem/cop30_N50_E010.tif") as src:
    z = src.read(1).astype(float)
    t = src.transform
lon = t.c + (np.arange(z.shape[1]) + 0.5) * t.a
lat = t.f + (np.arange(z.shape[0]) + 0.5) * t.e
f = RegularGridInterpolator((lat[::-1], lon), z[::-1, :])

x = np.arange(0.0, L + DX / 2, DX)
y = np.arange(0.0, L + DX / 2, DX)
X, Y = np.meshgrid(x, y, indexing="ij")
h = f(np.stack([LAT0 + Y / mlat, LON0 + X / mlon], axis=-1))

# weight 0 at the boundary, 1 beyond BLEND, smooth in between
d = np.minimum(np.minimum(X, L - X), np.minimum(Y, L - Y))
s = np.clip(d / BLEND, 0, 1)
w = s * s * (3 - 2 * s)
zedge = round(float(np.mean(h[w < 0.05])))
zbase = ZBASE
hb = w * (h - zedge) + zedge - zbase

with open("terrain.txt", "w") as io:
    io.write(f"{len(x)}\n{len(y)}\n")
    np.savetxt(io, x, fmt="%.2f")
    np.savetxt(io, y, fmt="%.2f")
    np.savetxt(io, hb.ravel(), fmt="%.2f")  # i * ny + j: y fastest

fi = RegularGridInterpolator((x, y), hb)
with open("sites.txt", "w") as io:
    io.write(f"# zbase {zbase} m above sea level, local plane origin {LAT0} N {LON0} E\n")
    io.write("# number name x y height_above_zbase height_msl_dem\n")
    for n, name, lo, la in SITES:
        xs, ys = (lo - LON0) * mlon, (la - LAT0) * mlat
        io.write(f"{n} {name} {xs:.1f} {ys:.1f} {float(fi((xs, ys))):.1f} {float(f((la, lo))):.1f}\n")

print(f"zbase {zbase} m, edge {zedge} m, raw min {h.min():.1f} max {h.max():.1f}, blended min {hb.min():.1f} max {hb.max():.1f}")
fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
c = ax.contourf(x / 1000, y / 1000, hb.T + zbase, levels=30, cmap="terrain")
fig.colorbar(c, label="height above sea level [m]")
for n, name, lo, la in SITES:
    xs, ys = (lo - LON0) * mlon / 1000, (la - LAT0) * mlat / 1000
    ax.plot(xs, ys, "k^" if n != 10 else "r*", ms=6)
    ax.annotate(str(n), (xs, ys), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.annotate("", xy=(2.5, 2.5), xytext=(1.2, 0.4), arrowprops=dict(arrowstyle="->", lw=2))
ax.set_xlabel("x [km]"); ax.set_ylabel("y [km]"); ax.set_aspect("equal")
ax.set_title("ERF terrain (blended to the boundary), 212 deg wind")
fig.savefig("terrain.png", dpi=110)
