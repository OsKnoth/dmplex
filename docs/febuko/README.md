# FEBUKO with ERF on the Levante GPUs

The goal is to repeat the flow and SF6 tracer simulations of the FEBUKO hill cap cloud
experiment with the compressible ERF model (erf-model/ERF, AMReX) on one A100 on Levante. The
reference is Heinold et al. (2005, Atmos. Environ. 39, 4195-4207). Those simulations used LM at
1.1 km to drive ASAM with cut cells: 100 m horizontal and 20 m vertical spacing, 99 x 99 x 80
cells. The first target is the tracer experiment of 16 October 2002.

The files in this directory:

| File | Purpose |
|---|---|
| `levante/env.sh`, `levante/build.sh`, `levante/run.sh` | modules, GPU build job, GPU run job |
| `make_terrain.py` | terrain from the Copernicus 30 m DEM, writes `terrain.txt`, `sites.txt` |
| `make_case.py` | writes `inputs`, `input_sounding`, `inflow.txt`, `release.txt` |
| `inputs`, `input_sounding`, `inflow.txt`, `release.txt` | the generated case of the first run (run2) |
| `analyse.py`, `vmax.py`, `pyjob.sh` | analysis (receptors against Fig. 5b, plume maps, wind maxima), run as GPU-partition jobs |
| `receptors.txt`, `images/` | results of run2 |

## Installation on Levante

| | |
|---|---|
| Location | `/work/bb1143/b383021/GPUTests/ERF`, next to `GPUTests/TestGPU` like the other models there |
| Source | erf-model/ERF `bd1d7e1c9`, AMReX 26.11-82 (Mac clone: `/Users/knoth/ERF`, shallow) |
| Environment | `levante/env.sh`: gcc 11.2, OpenMPI 4.1.2, CUDA 12.5 from NVHPC 24.7, cmake 3.31 |
| Build | `sbatch levante/build.sh` (GPU job, 14 min): CUDA sm_80, MPI, FFT, Release, tests off; executable `build-cuda/Exec/erf_exec` |
| Run | `sbatch -D <run dir> levante/run.sh inputs [overrides]`, one A100 |
| Not built | ekat/Kokkos (its submodule needs a GitHub SSH key), so no RRTMGP radiation |

Things to know:

- The modules must be loaded one by one. Loading them in one `module load` failed silently.
- Levante is used for GPU jobs only. The Python analysis also runs as a job on the gpu
  partition (`pyjob.sh`, module python3).

**GPU test.** I ran the DensityCurrent (Straka) case with `inputs_crse_halfdomain`: 256 x 64
cells, 900 s, 1800 steps. It took 9.5 s on one A100-40GB.

## Case setup

### Terrain

- `make_terrain.py` reads the Copernicus DEM tile N50 E010 and projects it onto a plane from
  50.61 N 10.70 E, the ASAM corner.
- The domain is 12.8 x 12.8 km at 50 m spacing (256 x 256 cells).
- Heights are above 400 m a.s.l. Within 1.5 km of the boundary the terrain is blended
  (smoothstep) to the mean edge height of 669 m.
- The DEM includes the forest canopy. The site heights of Table 2 agree within 13 m.

![terrain](images/terrain.png)

### Vertical grid

There are 51 terrain-following levels (`StaticFittedMesh`). The spacing is 10 m at the ground,
stretched by 1.07 up to 200 m, with the top at 4 km.

### Flow

- One sounding is used for the initial state and for the inflow at the west and south
  boundaries.
- The wind comes from 212 deg: 11 m/s at 400 m above ground, a power law with alpha = 0.25
  below that, and 13 m/s above 2 km.
- The stratification is dtheta/dz = 0.005 K/m with theta = 286 K at the base (N = 0.013 1/s,
  Fr about 0.6).
- There is no Coriolis force (Ro > 10) and no moisture.

### Boundaries

- Outflow at the north and east boundaries.
- Input sponges relax u and v to the inflow profile within 1 km of every lateral boundary
  (strength 0.02).
- A Rayleigh layer damps w in the top 1.5 km.
- The surface uses MOST with z0 = 0.5 m and zero heat flux.

### Numerics

- Fully compressible equations with acoustic substepping, `erf.cfl = 2`,
  `erf.substepping_cfl = 1`. This gives about 0.39 s per step with 6 substeps.
- Advection: Upwind 5th order in the horizontal and 3rd order in the vertical; WENO5 for the
  scalars.
- Turbulence: k-equation RANS, as in the Askervein case.

### Tracer

- SF6 is carried as the first passive scalar, with the source given by `erf.mass_source`.
- It is released at Goldlauter at 19.5 g/min from t = 1 h (after the spin-up) for 30 min.
  The source has a 40 m radius and is 10 m high.
- The 12 receptor sites of Table 2 are logged every 10 steps, 3 m above ground
  (`erf.sample_point_real`, `erf.sample_point_z_agl`).

### Analysis

- `analyse.py <run>` converts the receptor series to ppt (x 28.97/146.06 x 1e12) and compares
  them with the 5-min bags of Fig. 5b.
- It also draws the lowest-layer tracer maps and prints the winds at the sites.
- `vmax.py <run>` gives the largest wind, the largest |w| and the theta range per plotfile.

## Problems found while setting up the case

| Problem | Fix |
|---|---|
| Terrain blended to the edge mean gave negative heights (-222 m) | base at 400 m a.s.l., blend to the edge height (terrain 47-586 m above the base) |
| `Unknown inflow file format!` | `xlo.dirichlet_file` takes no comment lines and 4 or 5 columns `z u v w [theta]`, heights above the local ground |
| Default time step only 0.095 s | for the compressible solver `erf.cfl` is the acoustic Courant number of the slow step |
| `fixed_dt = 0.75`, `fixed_fast_dt = 0.125`: `Bad rho` at step 2 | `erf.cfl = 2`, `erf.substepping_cfl = 1` (0.39 s, 6 substeps) |
| run1 crashed at t = 3614 s (`Rho is not positive`); `vmax.py` showed low-level growth at the north outflow boundary from 50 min | lateral input sponges on all four sides |
| `erf.mass_source` | needs FullyCompressible; not available with EB (cut cells) |

## First run (run2): results

### Cost and stability

- The run covers 2.5 h of model time (1 h spin-up, 30 min release, 1 h after) and took
  36 min (2141 s) on one A100. That is 22611 steps; dt fell from 0.39 s to 0.24 s.
- The flow is steady after 20 min.
- The largest wind is 15 m/s and the largest |w| is 3 m/s, over the ridge, with no growth.
- Theta stays within 286.3-305.7 K.

### Winds at the release start

Winds in the lowest layer, about 5 m above ground:

| site | speed [m/s] | from [deg] |
|---|---|---|
| 10 Goldlauter (source) | 2.5 | 184 |
| 20 Schmuecke | 4.4 | 222 |
| 21 Muehltiegel | 3.7 | 195 |
| 22 Borsten Platz | 3.7 | 250 |
| 40 Gueldene Bruecke | 3.2 | 217 |
| 41 Jaegerstein | 5.7 | 224 |
| 42 Seiffartsburg | 5.9 | 212 |
| 43 Schneekopf | 7.6 | 211 |

### Tracer

Peak SF6 at 3 m above ground, ERF against the measured bags (Fig. 5b, read off by eye, above
background):

| site | ERF max [ppt] | measured max [ppt] |
|---|---|---|
| 21 Muehltiegel | 0 | 67 |
| 20 Schmuecke | 78 | 52 |
| 40 Gueldene Bruecke | 41 | 45 |
| 32 Pfanntal | 26 | 20 |
| 41 Jaegerstein | 3 | 3 |
| 42 Seiffartsburg | 53 | 1 |
| 22 Borsten Platz | 301 | 2 |
| 30 Gehlberg | 13 | - |
| 31 Schneetiegel | 7 | - |
| 33 Zwei Wiesen | 0.5 | - |
| 23 Mordfleck, 43 Schneekopf | 0 | - |

![receptors](images/receptors.png)

![plume](images/plume.png)

### Findings

1. **The plume direction is wrong in the same way as in the paper.** The ERF plume goes
   north-east along the mean wind, as the ASAM plume did, and it lies too far east:
   - Schmuecke, Gueldene Bruecke, Pfanntal and Jaegerstein are about right (within a factor of
     1.5).
   - Muehltiegel, north-north-west of the source, gets nothing, but it measured the highest
     values.
   - Borsten Platz and Seiffartsburg, east of the plume axis, get 50-300 ppt against 1-2
     measured.
2. **The measured plume went more to the north,** up the Muehltiegel valley. That needs a
   southerly flow near the source; Table 3 gives 120 deg for the valley wind at
   Pochwerksgrund. A single sounding from 212 deg cannot produce that. The model's flow at
   Goldlauter (2.5 m/s from 184 deg) is weak and only partly channelled.
3. **The modelled series are smooth plateaus,** with the arrival 8-15 min after the release
   start and the end 35-45 min after it. The measured bags vary strongly from bag to bag. RANS
   gives no plume meandering; LES would be needed for that.
4. **Arrival times** at the Schmuecke and Gueldene Bruecke agree with the bags (first values
   10-15 min after the release start).
5. **ERF is cheap enough for parameter studies:** 50 m resolution over the ASAM area with
   2.5 h of model time takes about 35 min on one GPU.

## Plan

1. **Idealized run of 16 October 2002.** Done (run2).
2. **Sensitivity of the idealized case.** Each run takes about 35 min on one A100:
   - wind direction near the ground 190-200 deg, turning with height (first priority, from
     finding 2);
   - wind direction aloft 205-220 deg;
   - stratification 0.003-0.006 K/m;
   - z0 0.3-1 m, or a canopy drag (`erf.forest_drag`) instead of the roughness;
   - horizontal resolution 25 m;
   - LES (Deardorff) instead of RANS, for the variability of the bags.
3. **Realistic forcing.** The valley wind came from 120 deg and the ridge wind from 212 deg
   (Table 3). Two options:
   - Nest ERF in mesoscale data. ERF reads WRF `wrfinput`/`wrfbdy` and WPS `met_em` files
     (Exec/RegTests/WPS_Test, MetGrid). The path is ERA5 or ICON-D2 analyses, then WPS, then an
     ERF outer domain at 1 km, then the 50 m inner domain. This needs ERF rebuilt with NetCDF.
   - Use the measured Meiningen rawinsonde, which the paper used for Fr and Ri, as the
     sounding, with the valley flow as a separate inflow profile.
4. **31 October 2001** (Fig. 5a). This case has a stronger westerly component; ASAM missed the
   north-western sites. Repeat steps 1-3 for it.
5. **Cloud events** E I, E II and E III (26/27 Oct 2001, 6-8 Oct 2001, 16/17 Oct 2002):
   - moist ERF with Kessler or SAM microphysics;
   - flow over or around the ridge, checked against the Froude numbers of Table 4 and the ozone
     connectivity of Table 5;
   - the hill cap cloud against the LWC observations at the Schmuecke;
   - later, a passive aerosol or chemistry tracer for the cloud passage (the SPACCIM side).
6. **Cut cells as in ASAM:** run EB (`erf.terrain_type = EB`) against the terrain-following
   grid on the same terrain. `erf.mass_source` does not work with EB yet, so the tracer needs
   another source.

## Open points

- The time axis of Fig. 5b runs 8:00-9:00, while Table 3 gives the release at 10:00-10:30 UTC.
  The bags are aligned to the start of the release.
- The SF6 background of 4.5 ppt is not in the model. The bars are taken as values above
  background.
- The bag values are read off the figure by eye. The original data should replace them if they
  exist.
