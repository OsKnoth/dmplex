# Staggered CG-DG shallow water (variant V1 of Dumbser 2026) on triangles and on the fan triangles of
# polygonal meshes: compatibility, conservation, mass matrices.
@testset "CG-DG shallow water" begin
    hex = create_hexagon_mesh(1)
    fan = create_fan_mesh(hex)
    @test num_cells(fan) == sum(get_cone_size(hex, c) for c in cell_range(hex))
    @test all(get_cone_size(fan, c) == 3 for c in cell_range(fan))
    @test_throws ArgumentError CGDGShallowWater(hex, 1)
    vel(x) = 0.05 * SVector(-x[2], x[1], 0.0)
    hgt(x) = 1 - 0.06 * x[3]^2
    for (name, dm) in (("triangles", create_spherical_mesh(1)), ("hexagon fan", fan),
                       ("cubed-sphere fan", create_fan_mesh(create_cubed_sphere_mesh(3))))
        for N in 0:2, upwind in (0.0, 1.0)
            m = CGDGShallowWater(dm, N; upwind)
            @test norm(m.C * m.G, Inf) < 1e-12                            # curl of a gradient
            @test norm(m.G * ones(num_dofs(m.W)), Inf) < 1e-12            # gradient of a constant
            @test maximum(length, m.D.factor.indices) == (N + 1) * (N + 2)  # one velocity block per triangle
            y = initial_state(m, vel, hgt) .+ 1e-3 .* sin.(1:(num_dofs(m.U) + num_dofs(m.W)))
            dy = similar(y)
            tendency!(dy, y, m)
            @test abs(sum(m.weights .* (m.IW * dy[height_dofs(m)]))) < 1e-14
            # exact rate of the energy: Σ w (ḣ |u|²/2 + h u⋅u̇) + g hᵀ M ḣ
            u, h, du, dh = (v[r] for v in (y, dy) for r in (velocity_dofs(m), height_dofs(m)))
            pv = dmplex.ShallowWater.point_vectors
            uq, duq = pv(m, u), pv(m, du)
            rate = sum(m.weights .* ((m.IW * dh) .* dot.(uq, uq) ./ 2 .+ (m.IW * h) .* dot.(uq, duq))) +
                   m.gravity * dot(h, m.Mmat * dh)
            scale = sum(m.weights .* abs.((m.IW * h) .* dot.(uq, duq))) + abs(m.gravity * dot(h, m.Mmat * dh))
            upwind == 0 ? (@test abs(rate) < 1e-12 * scale) : (@test rate < 1e-12 * scale)
        end
    end
end
