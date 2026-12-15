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
    # variant V2: continuous tangent state velocity, mass flux and gradients in the covariant DG space
    for (name, dm) in (("triangles", create_spherical_mesh(1)), ("hexagon fan", fan),
                       ("cubed-sphere fan", create_fan_mesh(create_cubed_sphere_mesh(3))))
        for N in 0:2
            m = CGDGV2ShallowWater(dm, N; tol=1e-14)
            @test maximum(abs, dot.(m.t1, m.nodes)) < 1e-14 && maximum(abs, dot.(m.t1, m.t2)) < 1e-14
            y = initial_state(m, vel, hgt) .+ 1e-3 .* sin.(1:(length(state_dofs(m)) + length(height_dofs(m))))
            dy = zeros(length(y))
            tendency!(dy, y, m)
            b = m.base
            @test abs(sum(b.weights .* (b.IW * dy[height_dofs(m)]))) < 1e-14
            sp = dmplex.ShallowWater.state_points
            hq, dhq = b.IW * y[height_dofs(m)], b.IW * dy[height_dofs(m)]
            uq, duq = sp(m, y[state_dofs(m)]), sp(m, dy[state_dofs(m)])
            t1 = sum(b.weights .* hq .* dot.(uq, duq))
            t2 = sum(b.weights .* (dot.(uq, uq) ./ 2 .+ b.gravity .* hq) .* dhq)
            scale = sum(b.weights .* (abs.(hq .* dot.(uq, duq)) .+ abs.((dot.(uq, uq) ./ 2 .+ b.gravity .* hq) .* dhq)))
            @test abs(t1 + t2) < 1e-12 * scale
            # APVM changes only the vorticity of the PV term: energy still exactly conserved
            m.apvm[] = 0.3
            tendency!(dy, y, m)
            dhq, duq = b.IW * dy[height_dofs(m)], sp(m, dy[state_dofs(m)])
            t1 = sum(b.weights .* hq .* dot.(uq, duq))
            t2 = sum(b.weights .* (dot.(uq, uq) ./ 2 .+ b.gravity .* hq) .* dhq)
            @test abs(t1 + t2) < 1e-12 * scale
            m.apvm[] = 0.0
            # solid-body rotation: relative vorticity 2 z
            ys = initial_state(m, x -> SVector(-x[2], x[1], 0.0), x -> 1.0)
            @test maximum(abs, relative_vorticity(m, ys) .- 2 .* getindex.(m.nodes, 3)) < 0.2
        end
    end
    # variants V3 and V4: velocity on the barycentric dual cells, continuous (V3) or DG (V4) height
    tri = create_spherical_mesh(1)
    @test_throws ArgumentError DualCGDGShallowWater(hex, 1)
    for variant in (:v3, :v4), N in 0:2, upwind in (0.0, 1.0)
        m = DualCGDGShallowWater(tri, N; variant, upwind)
        @test m.nV == 2 * max(1, (N + 1)^2) * num_edges(tri)
        @test maximum(length, m.D.factor.indices) == 2 * (N + 1)^2           # one block per dual cell
        hconst = m.MH \ (m.IH' * m.weights)                                  # constant height
        @test norm(m.B' * hconst, Inf) < 1e-12                               # no force from a constant
        y = initial_state(m, vel, hgt) .+ 1e-3 .* sin.(1:(m.nV + m.nH))
        dy = similar(y)
        tendency!(dy, y, m)
        u, h, du, dh = (v[r] for v in (y, dy) for r in (velocity_dofs(m), height_dofs(m)))
        hq, dhq = m.IH * h, m.IH * dh
        @test abs(sum(m.weights .* dhq)) < 1e-14
        pv = dmplex.ShallowWater.point_vectors
        uq, duq = pv(m, u), pv(m, du)
        rate = sum(m.weights .* (hq .* dot.(uq, duq) .+ (dot.(uq, uq) ./ 2 .+ m.gravity .* hq) .* dhq))
        scale = sum(m.weights .* (abs.(hq .* dot.(uq, duq)) .+ abs.((dot.(uq, uq) ./ 2 .+ m.gravity .* hq) .* dhq)))
        upwind == 0 ? (@test abs(rate) < 1e-12 * scale) : (@test rate < 0)
    end
    @testset "V1 in conservation form" begin
        c0, ch0 = 0.2, 1.0
        cvel(x) = c0 * SVector(-x[2], x[1], 0.0)
        chgt(x) = ch0 - (c0 + c0^2 / 2) * x[3]^2
        for cip in (0.0, 0.001)
        res = map(2:3) do r
            m = CGDGConservativeShallowWater(create_spherical_mesh(r), 1; cip)
            b = m.base
            y = initial_state(m, cvel, chgt)
            dy = similar(y)
            tendency!(dy, y, m)
            @test abs(sum(b.weights .* (b.IW * dy[height_dofs(m)]))) < 1e-14   # exact mass
            rest = [zeros(length(velocity_dofs(m))); y[height_dofs(m)] .* 0 .+ 1.0]
            tendency!(dy, rest, m)
            @test norm(dy, Inf) < 1e-12                                           # lake at rest
            tendency!(dy, y, m)
            mq = dmplex.ShallowWater.point_vectors(b, dy[velocity_dofs(m)])
            sqrt(sum(b.weights .* dot.(mq, mq)))                                  # W2 is steady
        end
        @test res[1] / res[2] > 1.8          # DG truncation error O(Δx^N); the solution converges with N+1
        end
    end
    @testset "V2c, V3c, V4c in conservation form" begin
        c0, ch0 = 0.2, 1.0
        cvel(x) = c0 * SVector(-x[2], x[1], 0.0)
        chgt(x) = ch0 - (c0 + c0^2 / 2) * x[3]^2
        pv = dmplex.ShallowWater.point_vectors
        for make in (dm -> CGDGV2ConservativeShallowWater(dm, 1),
                     dm -> CGDGV2ConservativeShallowWater(dm, 1; cip=0.001),
                     dm -> DualCGDGConservativeShallowWater(dm, 1; variant=:v3),
                     dm -> DualCGDGConservativeShallowWater(dm, 1; variant=:v3, cip=0.001),
                     dm -> DualCGDGConservativeShallowWater(dm, 1; variant=:v4))
            res = map(2:3) do r
                m = make(create_spherical_mesh(r))
                v2 = m isa CGDGV2ConservativeShallowWater
                b = v2 ? m.v2.base : m.base
                IHm = v2 ? b.IW : (m.base.variant == :v3 ? b.IW : b.IH)
                y = initial_state(m, cvel, chgt)
                dy = similar(y)
                tendency!(dy, y, m)
                @test abs(sum(b.weights .* (IHm * dy[height_dofs(m)]))) < 1e-14        # exact mass
                rest = copy(y)
                rest[v2 ? state_dofs(m) : velocity_dofs(m)] .= 0
                rest[height_dofs(m)] .= v2 ? 1.0 : (m.base.MH \ (m.base.IH' * b.weights))
                tendency!(dy, rest, m)
                @test norm(dy, Inf) < 1e-11                                               # lake at rest
                tendency!(dy, y, m)
                d = v2 ? dmplex.ShallowWater.state_points(m.v2, dy[state_dofs(m)]) : pv(b, dy[velocity_dofs(m)])
                sqrt(sum(b.weights .* dot.(d, d)))                                         # W2 is steady
            end
            @test res[1] / res[2] > 1.8
        end
    end
end
