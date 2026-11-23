# ERF inputs for a first FEBUKO tracer run: 16 October 2002, SF6 released at Goldlauter
# 10:00-10:30 UTC (Heinold et al. 2005, Table 3). Idealized: one sounding for the initial state
# and the south-west inflow, wind from 212 deg, stable stratification (Fr about 0.6),
# no Coriolis force (Ro > 10). Reads sites.txt from make_terrain.py.
# Writes input_sounding, inflow.txt, release.txt and inputs.
import math

ZBASE = 400.0            # m above sea level of z = 0 (make_terrain.py)
PSURF = 963.0            # hPa at ZBASE
THSURF = 286.0           # K at ZBASE
DTHDZ = 0.005            # K/m, N = 0.013 1/s
WDIR = 212.0             # deg, direction the wind comes from
U_RIDGE, H_RIDGE, ALPHA = 11.0, 400.0, 0.25   # m/s at H_RIDGE above ground, power law below
U_TOP, H_TOP = 13.0, 2000.0                    # m/s above H_TOP, linear in between
SPINUP, RELEASE, AFTER = 3600.0, 1800.0, 3600.0
RATE = 19.5e-3 / 60.0    # kg/s, 19.5 g/min
ZTOP, DZ0, STRETCH, DZMAX = 4000.0, 10.0, 1.07, 200.0
SAMPLE_AGL = 3.0         # m, sampling height of the bags

def speed(z):
    if z <= H_RIDGE:
        return U_RIDGE * (max(z, 0.5) / H_RIDGE) ** ALPHA
    return U_RIDGE + (U_TOP - U_RIDGE) * min((z - H_RIDGE) / (H_TOP - H_RIDGE), 1.0)

def uv(z):
    a = math.radians(WDIR)
    s = speed(z)
    return -s * math.sin(a), -s * math.cos(a)

# vertical levels: DZ0 at the ground, stretched by STRETCH up to DZMAX, then constant, ending at ZTOP
levels, dz = [0.0], DZ0
while levels[-1] + dz < ZTOP - 0.5 * dz:
    levels.append(levels[-1] + dz)
    dz = min(dz * STRETCH, DZMAX)
levels.append(ZTOP)
nz = len(levels) - 1

prof = [0.5, 2, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 5000]
with open("input_sounding", "w") as io:
    io.write(f"{PSURF:.1f} {THSURF:.2f} 0.0\n")
    for z in prof:
        u, v = uv(z)
        io.write(f"{z:.1f} {THSURF + DTHDZ * z:.3f} 0.0 {u:.4f} {v:.4f}\n")

# inflow heights are above the local ground; the boundary ground is at the mean edge height.
# xlo/ylo.dirichlet_file takes no comment lines: z u v w theta
with open("inflow.txt", "w") as io:
    for z in prof:
        u, v = uv(z)
        io.write(f"{z:.1f} {u:.4f} {v:.4f} 0.0 {THSURF + DTHDZ * z:.3f}\n")

with open("release.txt", "w") as io:
    io.write("# t [s] SF6 rate [kg/s], release 10:00-10:30 UTC after the spin-up\n")
    t0, t1 = SPINUP, SPINUP + RELEASE
    for t, r in [(0.0, 0.0), (t0 - 1.0, 0.0), (t0, RATE), (t1, RATE), (t1 + 1.0, 0.0), (1.0e7, 0.0)]:
        io.write(f"{t:.1f} {r:.6e}\n")

sites = []
for line in open("sites.txt"):
    if line.startswith("#"):
        continue
    n, name, x, y = line.split()[:4]
    sites.append((int(n), name, float(x), float(y)))
src = [s for s in sites if s[0] == 10][0]
rec = [s for s in sites if s[0] != 10]

inputs = f"""# FEBUKO tracer experiment 16 October 2002 (Heinold et al. 2005), first ERF run
# Thueringer Wald around the Schmuecke, Copernicus 30 m DEM, local plane from 50.61 N 10.70 E,
# heights above {ZBASE:.0f} m above sea level. Wind {WDIR:.0f} deg, {U_RIDGE:.0f} m/s at ridge level,
# dtheta/dz {DTHDZ} K/m. SF6 at Goldlauter, {RATE*60e3:.1f} g/min from t = {SPINUP:.0f} s for {RELEASE:.0f} s.

stop_time = {SPINUP + RELEASE + AFTER:.1f}
amrex.fpe_trap_invalid = 0
fabarray.mfiter_tile_size = 1024 1024 1024

erf.compressibility_type = FullyCompressible

geometry.prob_lo     = 0.     0.     0.
geometry.prob_hi     = 12800. 12800. {ZTOP:.1f}
amr.n_cell           = 256    256    {nz}
geometry.is_periodic = 0 0 0
amr.max_grid_size    = 256 256 {nz}
amr.blocking_factor  = 8 8 1

erf.terrain_type      = StaticFittedMesh
erf.terrain_file_name = "terrain.txt"
erf.terrain_smoothing = 1
erf.terrain_z_levels  = {" ".join(f"{z:.2f}" for z in levels)}

# BOUNDARY CONDITIONS
zlo.type = "surface_layer"
erf.most.z0 = 0.5           # forest
erf.most.surf_temp_flux = 0.0
zhi.type = "SlipWall"
xlo.type = "Inflow"
ylo.type = "Inflow"
xlo.dirichlet_file = "inflow.txt"
ylo.dirichlet_file = "inflow.txt"
xhi.type = "Outflow"
yhi.type = "Outflow"

# Lateral sponges in the flat 1.5 km edge band: relax u, v to the inflow profile. Without
# them the low-level flow at the north outflow boundary grew unstable after 50 min.
erf.sponge_type       = "input_sponge"
erf.input_sponge_file = "inflow.txt"
erf.sponge_strength   = 0.02
erf.use_xlo_sponge_damping = true
erf.use_ylo_sponge_damping = true
erf.use_xhi_sponge_damping = true
erf.use_yhi_sponge_damping = true
erf.xlo_sponge_end   = 1000.
erf.ylo_sponge_end   = 1000.
erf.xhi_sponge_start = 11800.
erf.yhi_sponge_start = 11800.

erf.rayleigh_damp_W   = true
erf.rayleigh_damp_T   = false
erf.rayleigh_dampcoef = 0.05
erf.rayleigh_zdamp    = 1500.

# INITIALIZATION
erf.init_type = "input_sounding"
erf.input_sounding_file = "input_sounding"

# TIME STEP: for the compressible solver erf.cfl is the acoustic Courant number of the slow
# step (horizontal; the vertical is implicit), the fast steps follow from erf.substepping_cfl
erf.cfl            = 2.0
erf.substepping_cfl = 1.0

# TRACER: SF6 mass fraction in the first passive scalar
erf.mass_source.center    = {src[2]:.1f} {src[3]:.1f}
erf.mass_source.radius    = 40.0
erf.mass_source.height    = 10.0
erf.mass_source.rate_file = "release.txt"
erf.mass_source.tracer    = true

# RECEPTORS (Table 2), {SAMPLE_AGL:.0f} m above ground
erf.sample_point_real  = {" ".join(f"{s[2]:.1f} {s[3]:.1f} {SAMPLE_AGL:.1f}" for s in rec)}
erf.sample_point_z_agl = true
erf.sample_point_log   = {" ".join(f"site{s[0]}_{s[1]}" for s in rec)}

# DIAGNOSTICS AND OUTPUT
erf.sum_interval = 10
erf.v = 1
amr.v = 1
amr.max_level = 0
erf.check_file = chk
erf.check_int  = -1
erf.plot_file_1 = plt
erf.plot_per_1  = 600.0
erf.plot_vars_1 = density x_velocity y_velocity z_velocity theta scalar z_phys Kmv

# SOLVER
erf.dycore_horiz_adv_type  = "Upwind_5th"
erf.dycore_vert_adv_type   = "Upwind_3rd"
erf.dryscal_horiz_adv_type = "WENO5"
erf.dryscal_vert_adv_type  = "WENO5"
erf.molec_diff_type = "None"
erf.use_gravity  = true
erf.use_coriolis = false

# TURBULENCE: k-equation RANS as in the Askervein case
erf.rans_type       = "kEqn"
erf.dirichlet_k     = true
erf.sigma_k         = 1.0
erf.max_geom_lscale = 30.0
"""
with open("inputs", "w") as io:
    io.write(inputs)
print(f"nz {nz}, dz top {levels[-1]-levels[-2]:.1f}, first levels {levels[:6]}")
print(f"source {src}, {len(rec)} receptors")
