# Galewsky et al. (2004) barotropically unstable jet with the staggered CG-DG shallow-water model
# (variant V1 of Dumbser 2026: continuous height of order N+1, covariant DG velocity of order N),
# vector-invariant, explicit RK4, on an icosahedral triangle mesh or on the fan triangles of a
# polygonal mesh (hexagons, cubed sphere).
#
#   julia --project examples/cgdg_galewsky.jl [mesh] [resolution] [N] [days] [cfl] [upwind] [variant]
#
# mesh: fan (fan triangles of the hexagonal mesh), fancubed (fan triangles of the cubed sphere),
# triangle (icosahedral); cfl relative to the RK4 limit on the imaginary axis for the fastest gravity
# wave (default 0.8); upwind: factor of the edge-jump dissipation of V1 (default 1, 0: energy conserving);
# variant: v1 (default), v2 (continuous state velocity, CGDGV2ShallowWater), v3 or v4 (velocity on the
# barycentric dual cells, continuous or DG height, DualCGDGShallowWater, triangle meshes only) or v1c (V1 in
# conservation form, momentum h u in the DG space, Rusanov flux, CGDGConservativeShallowWater; upwind is then
# the factor of the Rusanov dissipation), v2c, v3c, v4c (V2, V3, V4 in conservation form,
# CGDGV2ConservativeShallowWater, DualCGDGConservativeShallowWater); apvm: for v2, the APVM
# time scale in units of the time step (default 0.5, 0: off); for v1c, v2c, v3c the factor of the
# continuous interior penalty (default 0). Nondimensional units a = Ω = 1, heights in
# units of 10 km (as examples/galewsky.jl). Writes the relative vorticity at the cell centres
# (cgdg_galewsky_<mesh>_<res>_N<N>.vtkhdf) and a lat-lon sample (….txt) for plotting.
using LinearAlgebra
using Printf
using StaticArrays
using dmplex

include(joinpath(@__DIR__, "galewsky.jl"))   # jet, balanced_height, perturbation, constants

function cgdg_mesh(mesh, resolution)
    mesh == "fan" && return create_fan_mesh(create_hexagon_mesh(resolution))
    mesh == "fancubed" && return create_fan_mesh(create_cubed_sphere_mesh(resolution))
    mesh == "triangle" && return create_spherical_mesh(resolution)
    error("unknown mesh $mesh")
end

"Relative vorticity (1/s) on a regular lat-lon grid, by locating every sample in the mesh."
function latlon_vorticity(m, ζ; nlon=360, nlat=180)
    m = m isa CGDGV2ConservativeShallowWater ? m.v2.base :
        m isa Union{CGDGV2ShallowWater, CGDGConservativeShallowWater, DualCGDGConservativeShallowWater} ? m.base : m
    centers = [normalize(sum(cell_coordinates(m.dm, c))) for c in cell_range(m.dm)]
    cells = collect(cell_range(m.dm))
    out = zeros(nlat, nlon)
    for j in 1:nlat, i in 1:nlon
        λ, φ = -π + (i - 0.5) * 2π / nlon, -π / 2 + (j - 0.5) * π / nlat
        x = SVector(cos(φ) * cos(λ), cos(φ) * sin(λ), sin(φ))
        c = cells[argmax([dot(x, z) for z in centers])]
        out[j, i] = OMEGA * cell_value_at(m, ζ, c, x)
    end
    return out
end

"Value of `a ∈ W` at the surface point `x` of cell `c` (Newton on the reference coordinates)."
function cell_value_at(m, a, c, x)
    cmap = CellMap(m.W, c)
    ξ = SVector(-1 / 3, -1 / 3)
    for _ in 1:8
        p, J, _ = map_point(cmap, ξ)
        ξ = ξ + (J' * J) \ (J' * (x - p))
    end
    return evaluate(m.W, a, c, ξ)[2]
end

function cgdg_main(args)
    mesh = length(args) >= 1 ? args[1] : "fan"
    resolution = length(args) >= 2 ? parse(Int, args[2]) : 4
    N = length(args) >= 3 ? parse(Int, args[3]) : 1
    days = length(args) >= 4 ? parse(Float64, args[4]) : 6.0
    cfl = length(args) >= 5 ? parse(Float64, args[5]) : 0.8
    upwind = length(args) >= 6 ? parse(Float64, args[6]) : 1.0
    variant = length(args) >= 7 ? args[7] : "v1"
    apvm = length(args) >= 8 ? parse(Float64, args[8]) : 0.5

    dm = cgdg_mesh(mesh, resolution)
    setup = @elapsed m = variant == "v2" ? CGDGV2ShallowWater(dm, N; gravity=G, coriolis=x -> 2x[3], tol=1e-10) :
                         variant == "v2c" ? CGDGV2ConservativeShallowWater(dm, N; gravity=G, coriolis=x -> 2x[3], cip=(length(args) >= 8 ? apvm : 0.0)) :
                         variant in ("v3c", "v4c") ?
                         DualCGDGConservativeShallowWater(dm, N; variant=Symbol(variant[1:2]), gravity=G, coriolis=x -> 2x[3], rusanov=upwind,
                                                          cip=(variant == "v3c" && length(args) >= 8 ? apvm : 0.0)) :
                         variant == "v1c" ? CGDGConservativeShallowWater(dm, N; gravity=G, coriolis=x -> 2x[3], rusanov=upwind,
                                                                       cip=(length(args) >= 8 ? apvm : 0.0)) :
                         variant in ("v3", "v4") ?
                         DualCGDGShallowWater(dm, N; variant=Symbol(variant), gravity=G, coriolis=x -> 2x[3], upwind) :
                         CGDGShallowWater(dm, N; gravity=G, coriolis=x -> 2x[3], upwind)
    nvel = variant in ("v2", "v2c") ? length(state_dofs(m)) : length(velocity_dofs(m))
    dx = sqrt(4π / num_cells(dm))
    @printf("%s %d, %s, N = %d, upwind %g: %d cells (≈ %.0f km), %d + %d dofs, setup %.1f s\n", mesh, resolution, variant,
            N, upwind, num_cells(dm), dx * EARTH_RADIUS / 1000, nvel, length(height_dofs(m)), setup)

    hb = balanced_height()
    y = initial_state(m, velocity, x -> hb(latitude(x)) + perturbation(x))
    wave_speed = sqrt(G * 1.1) + U_MAX
    k = max_wavenumber(m)                      # fastest gravity wave: √(gH) k
    dt = cfl * 2.8 / (wave_speed * k)          # RK4 is stable on the imaginary axis up to 2√2
    @printf("max wavenumber × dx = %.2f\n", k * dx)
    nsteps = ceil(Int, days * DAY / dt)
    dt = days * DAY / nsteps
    @printf("dt = %.1f s, %d steps\n", dt / OMEGA, nsteps)
    variant == "v2" && (m.apvm[] = apvm * dt; @printf("APVM τ = %.2f Δt\n", apvm))
    cache = RK4Cache(y)
    mass0, energy0, ens0 = total_mass(m, y), total_energy(m, y), potential_enstrophy(m, y)
    elapsed = @elapsed for step in 1:nsteps
        rk4_step!(y, dt, tendency!, cache, m)
        if step % max(1, nsteps ÷ 12) == 0 || step == nsteps
            ζ = relative_vorticity(m, y)
            @printf("day %5.2f  mass %.1e  energy %.1e  enstrophy %.1e  max|ζ| %.2e /s\n", step * dt / DAY,
                    (total_mass(m, y) - mass0) / mass0, (total_energy(m, y) - energy0) / energy0,
                    (potential_enstrophy(m, y) - ens0) / ens0, OMEGA * maximum(abs, ζ))
            flush(stdout)
            all(isfinite, y) || error("blow-up")
        end
    end
    @printf("%.1f s wall time, %.1f ms per step\n", elapsed, 1000elapsed / nsteps)
    tag = "cgdg_galewsky_$(mesh)_$(resolution)_N$(N)" * (variant == "v2" ? "_v2" * (apvm == 0 ? "" : "_apvm") : variant == "v1" ? "" : "_$(variant)") *
          (variant in ("v1c", "v2c", "v3c") && m.cip > 0 ? "_cip$(m.cip)" : "") *
          (variant != "v2" && upwind != 1 ? "_up$(upwind)" : "")
    ζ = relative_vorticity(m, y)
    write_vtkhdf("$tag.vtkhdf", dm; vorticity=OMEGA .* center_values(m, ζ))
    open("$tag.txt", "w") do io
        for row in eachrow(latlon_vorticity(m, ζ))
            println(io, join(row, " "))
        end
    end
    println("wrote $tag.vtkhdf and $tag.txt")
    return m, y
end

if abspath(PROGRAM_FILE) == @__FILE__
    cgdg_main(ARGS)
end
