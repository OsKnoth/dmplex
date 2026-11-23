# FEBUKO run analysis: receptor time series of SF6 against the measured bars of Fig. 5b of
# Heinold et al. (2005, 16 October 2002), and maps of the lowest layer from the plotfiles.
# Usage: python3 analyse.py <run directory>
import glob
import os
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPINUP = 3600.0
PPT = 28.97 / 146.06 * 1e12      # SF6 mass fraction -> mixing ratio in ppt
# Fig. 5b, 5-min bags from the start of the release, read off by eye (ppt above background)
MEASURED = {21: [0, 3, 36, 67, 63, 52, 67, 53, 22, 5, 0, 0],
            20: [0, 0, 35, 28, 35, 52, 45, 45, 3, 0, 0, 0],
            40: [0, 5, 27, 45, 15, 8, 45, 10, 0, 0, 0, 0],
            32: [0, 0, 17, 3, 10, 20, 18, 6, 0, 0, 0, 0],
            41: [0, 0, 1, 1, 1, 1, 2, 3, 1, 0, 0, 0],
            42: [0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
            22: [0, 1, 2, 1, 2, 2, 2, 2, 1, 0, 0, 0]}
ORDER = [30, 31, 32, 41, 40, 42, 21, 20, 22, 43, 23, 33]


def read_plotfile(d, names):
    """Level 0 of an AMReX plotfile: dict name -> array (nx, ny, nz), and the time."""
    h = open(os.path.join(d, "Header")).read().split("\n")
    nvar = int(h[1])
    var = h[2:2 + nvar]
    time = float(h[3 + nvar])
    dom = re.findall(r"-?\d+", h[8 + nvar])
    n = [int(dom[3]) - int(dom[0]) + 1, int(dom[4]) - int(dom[1]) + 1, int(dom[5]) - int(dom[2]) + 1]
    out = {v: np.zeros(n) for v in names}
    for line in open(os.path.join(d, "Level_0", "Cell_H")):
        m = re.match(r"FabOnDisk: (\S+) (\d+)", line)
        if not m:
            continue
        with open(os.path.join(d, "Level_0", m.group(1)), "rb") as f:
            f.seek(int(m.group(2)))
            hdr = f.readline().decode()
            b = [int(v) for v in re.findall(r"\((-?\d+),(-?\d+),(-?\d+)\)", hdr)[0] +
                 re.findall(r"\((-?\d+),(-?\d+),(-?\d+)\)", hdr)[1]]
            nc = int(hdr.split()[-1])
            sz = [b[3] - b[0] + 1, b[4] - b[1] + 1, b[5] - b[2] + 1]
            a = np.fromfile(f, dtype="<f8", count=nc * sz[0] * sz[1] * sz[2])
            a = a.reshape(nc, sz[2], sz[1], sz[0])
        for v in names:
            out[v][b[0]:b[3] + 1, b[1]:b[4] + 1, b[2]:b[5] + 1] = a[var.index(v)].transpose(2, 1, 0)
    return out, time


os.chdir(sys.argv[1])
sites = {}
for line in open("../sites.txt"):
    if not line.startswith("#"):
        p = line.split()
        sites[int(p[0])] = (p[1], float(p[2]), float(p[3]))

# receptor series: time rho rho*theta rho*k rho*s
fig, ax = plt.subplots(4, 3, figsize=(12, 11), sharex=True, constrained_layout=True)
summary = []
for a, n in zip(ax.ravel(), ORDER):
    name = sites[n][0]
    d = np.loadtxt(f"site{n}_{name}")
    t = (d[:, 0] - SPINUP) / 60.0
    c = d[:, 4] / d[:, 1] * PPT
    a.plot(t, c, "k-", lw=1.2, label="ERF")
    if n in MEASURED:
        a.bar(np.arange(12) * 5 + 2.5, MEASURED[n], width=4.5, color="0.7", label="measured (Fig. 5b)")
    else:
        a.text(0.5, 0.85, "no measurement", transform=a.transAxes, ha="center", fontsize=8)
    a.set_title(f"{n} {name}", fontsize=9)
    a.set_xlim(-5, 60)
    w = (t >= 0) & (t <= 60)
    summary.append((n, name, c[w].max(), c[w].mean(), max(MEASURED.get(n, [np.nan]))))
for a in ax[-1]:
    a.set_xlabel("minutes after the start of the release")
for a in ax[:, 0]:
    a.set_ylabel("SF6 [ppt]")
ax[0, 0].legend(fontsize=7)
fig.suptitle("FEBUKO 16 Oct 2002: SF6 at 3 m above ground, ERF (line) and measured 5-min bags (bars)")
fig.savefig("receptors.png", dpi=100)

with open("receptors.txt", "w") as io:
    io.write("# site name max_ERF_ppt mean_ERF_ppt_0-60min max_measured_ppt\n")
    for s in summary:
        io.write(f"{s[0]} {s[1]} {s[2]:.1f} {s[3]:.1f} {s[4]}\n")
print(open("receptors.txt").read())

# maps of the lowest layer
files = sorted(glob.glob("plt*"), key=lambda s: int(s[3:]))
want = [SPINUP, SPINUP + 900, SPINUP + 1800, SPINUP + 2700]
fields = {}
for d in files:
    q, t = read_plotfile(d, ["x_velocity", "y_velocity", "scalar", "z_phys", "theta"])
    fields[round(t)] = q
times = [min(fields, key=lambda tt: abs(tt - w)) for w in want]
terr = np.loadtxt("terrain.txt", skiprows=2)
nx = 257
zt = terr[2 * nx:].reshape(nx, nx)
xt = np.arange(nx) * 50.0 / 1000
fig, ax = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
for a, tt in zip(ax.ravel(), times):
    q = fields[tt]
    nxc, nyc = q["scalar"].shape[:2]
    xc = (np.arange(nxc) + 0.5) * 50.0 / 1000
    a.contour(xt, xt, zt.T + 400, levels=np.arange(450, 1000, 50), colors="0.6", linewidths=0.5)
    c = q["scalar"][:, :, 0] * PPT
    m = a.contourf(xc, xc, np.ma.masked_less(c.T, 1.0), levels=[1, 3, 10, 30, 100, 300, 1000, 3000],
                   cmap="viridis", norm=matplotlib.colors.LogNorm(), extend="max")
    s = 8
    a.quiver(xc[::s], xc[::s], q["x_velocity"][::s, ::s, 0].T, q["y_velocity"][::s, ::s, 0].T,
             scale=150, width=0.002, color="k")
    for n, (name, x, y) in sites.items():
        a.plot(x / 1000, y / 1000, "r*" if n == 10 else "w^", ms=6, mec="k")
        a.annotate(str(n), (x / 1000, y / 1000), fontsize=7, xytext=(3, 3), textcoords="offset points")
    a.set_xlim(2, 10); a.set_ylim(1.5, 9.5); a.set_aspect("equal")
    a.set_title(f"lowest layer, {(tt - SPINUP) / 60:.0f} min after the release start")
fig.colorbar(m, ax=ax, label="SF6 [ppt]", shrink=0.6)
fig.savefig("plume.png", dpi=100)

# winds at the sites at the release start
q = fields[times[0]]
print("wind in the lowest layer at the release start")
for n, (name, x, y) in sorted(sites.items()):
    i, j = int(x / 50), int(y / 50)
    u, v = q["x_velocity"][i, j, 0], q["y_velocity"][i, j, 0]
    print(f"{n} {name:16s} speed {np.hypot(u, v):5.1f} m/s from {np.degrees(np.arctan2(-u, -v)) % 360:5.0f} deg")
