# Variants V3 and V4 of the staggered CG-DG schemes of Dumbser (arXiv:2612.09711) for the nonlinear
# rotating shallow-water equations on the sphere in conservation form: the momentum m = h u lives on the
# barycentric dual cells, convected by DG with a Rusanov flux on the dual faces. Theory:
# docs/notes/cgdg_shallow_water.tex, chapters V3c and V4c.

"""
    DualCGDGConservativeShallowWater(dm, N; variant=:v3, gravity=1, coriolis=x -> 2x[3], degree=3N + 3, rusanov=1)

Nonlinear rotating shallow-water equations in conservation form,

    ∂m/∂t + ∇⋅(m ⊗ v) + f r̂ × m + ∇(g h²/2) = 0,    ∂h/∂t + ∇⋅m = 0,    v = m/h,

with the spaces of V3 (`variant = :v3`, continuous height) or V4 (`:v4`, DG height) of
[`DualCGDGShallowWater`](@ref): the momentum `m` in the dual-cell space `V` (continuous inside every dual
cell `R_j`, discontinuous across the dual faces). In Cartesian components, with `∇ₛφ_i` the surface
gradient of the Cartesian component `i` of the basis function `φ = (I - r̂r̂ᵀ) e φ̂`,

    D̂ ṁ = Σᵢ ∫ m_i v ⋅ ∇ₛφ_i - Σ_dual faces ∫ [φ] ⋅ f̂ ds - ∫ φ ⋅ f r̂ × m - Bᵀ Π_H(g h²/2),
    M_H ḣ = B m,
    f̂ = ½ ((v⁻⋅n) m⁻ + (v⁺⋅n) m⁺) - ½ rusanov ⋅ s (m⁺ - m⁻),    s = 2 max(|v⁻|, |v⁺|).

The volume term is the weak form on the whole dual cell (no flux across the edge inside `R_j`, where `φ`
and `m` are continuous); the height is single valued on the dual faces, which lie inside the triangles.
The pressure is the projection of `g h²/2` onto the height space with the divergence matrix `B` of the
variant (for V4 the distributional gradient of the DG pressure). Mass is conserved exactly, the energy is
not. The state vector is `[m; h]`.
"""
struct DualCGDGConservativeShallowWater
    base::DualCGDGShallowWater
    fq::Vector{Float64}
    A::NTuple{3, NTuple{3, SparseMatrixCSC{Float64, Int}}}  # A[i][d]: component d of ∇ₛ(φ_γ)_i
    normals::Vector{SVector{3, Float64}}                   # dual-face conormals, from the L to the R half
    rusanov::Float64
end

function DualCGDGConservativeShallowWater(dm::Plex, N::Integer; variant::Symbol=:v3, gravity::Real=1.0,
                                          coriolis=x -> 2x[3], degree::Integer=3N + 3, rusanov::Real=1.0)
    base = DualCGDGShallowWater(dm, N; variant, gravity, coriolis, degree, upwind=0.0)
    W, elV = base.W, base.elV
    nloc = N == 0 ? 1 : (N + 1)^2
    vdof(j, a, c) = ((j - 1) * nloc + a - 1) * 2 + c
    rule = quadrature_rule(Triangle(), degree)
    φ, dφ = tabulate(elV, rule.points)
    rows, cols = Int[], Int[]
    vals = ntuple(_ -> ntuple(_ -> Float64[], 3), 3)
    nq = 0
    for ((j, cell), half) in base.halves               # same order as the constructor of the base
        ebasis = base.edge_basis[j]
        cmap = CellMap(W, cell)
        Hinv = inv(half_matrix(half))
        for (q, η) in enumerate(rule.points)
            x, J, _ = map_point(cmap, half_point(half, η))
            r = normalize(x)
            P = I - r * r'
            Pc = J * inv(J' * J)
            nq += 1
            for (a, la) in enumerate(half.nodes)
                gφ = Pc * (Hinv' * SVector(dφ[a, 1, 1, q], dφ[a, 1, 2, q]))     # ∇ₛφ̂
                for (c, e) in enumerate(ebasis)
                    re = dot(r, e)
                    push!(rows, nq); push!(cols, vdof(j, la, c))
                    for i in 1:3
                        # component i of φ̂ (I - r rᵀ) e is φ̂ (eᵢ - rᵢ (r⋅e)); ∇ₛr = I - r rᵀ on the unit sphere
                        g = (e[i] - r[i] * re) * gφ - φ[a, 1, q] * (re * P[:, i] + r[i] * (P * e))
                        for d in 1:3
                            push!(vals[i][d], g[d])
                        end
                    end
                end
            end
        end
    end
    A = ntuple(i -> ntuple(d -> sparse(rows, cols, vals[i][d], nq, base.nV), 3), 3)
    normals = dual_face_normals(dm, W, base.halves, N + 2)
    return DualCGDGConservativeShallowWater(base, coriolis.(base.rhat), A, normals, Float64(rusanov))
end

"Conormals of the dual faces at the points of [`dual_face_traces`](@ref), from the left to the right half."
function dual_face_normals(dm, W, halves, npoints)
    t, _ = gauss_legendre(npoints)
    refv = reference_vertices(Triangle())
    normals = SVector{3, Float64}[]
    for cell in cell_range(dm)
        cone = get_cone(dm, cell)
        cmap = CellMap(W, cell)
        for k in 1:3
            hR = halves[(edge_index(dm, cone[mod1(k - 1, 3)]), cell)]
            xR = map_point(cmap, (hR.ξA + hR.ξB + ξCENTER) / 3)[1]
            for τ in t
                ξ = ξCENTER + (τ + 1) / 2 * (refv[k] - ξCENTER)
                x, J, _ = map_point(cmap, ξ)
                n = normalize(cross(J * (refv[k] - ξCENTER), normalize(x)))
                dot(n, xR - x) < 0 && (n = -n)
                push!(normals, n)
            end
        end
    end
    return normals
end

velocity_dofs(m::DualCGDGConservativeShallowWater) = velocity_dofs(m.base)
height_dofs(m::DualCGDGConservativeShallowWater) = height_dofs(m.base)
point_vectors(m::DualCGDGConservativeShallowWater, a) = point_vectors(m.base, a)
max_wavenumber(m::DualCGDGConservativeShallowWater; kw...) = max_wavenumber(m.base; kw...)
center_values(m::DualCGDGConservativeShallowWater, a) = center_values(m.base, a)
total_mass(m::DualCGDGConservativeShallowWater, y) = total_mass(m.base, y)

function initial_state(m::DualCGDGConservativeShallowWater, velocity, height)
    b = m.base
    h = initial_state(b, velocity, height)[height_dofs(b)]
    mom = b.D \ vector_load(b, (b.IH * h) .* [SVector{3, Float64}(velocity(p)) for p in b.rhat])
    return [mom; h]
end

"Velocity state `[Π_V(m/h); h]` of the vector-invariant model (for vorticity diagnostics)."
function velocity_state(m::DualCGDGConservativeShallowWater, y)
    b = m.base
    h = y[height_dofs(b)]
    return [b.D \ vector_load(b, point_vectors(b, y[velocity_dofs(b)]) ./ (b.IH * h)); h]
end

absolute_vorticity(m::DualCGDGConservativeShallowWater, y) = absolute_vorticity(m.base, velocity_state(m, y))
relative_vorticity(m::DualCGDGConservativeShallowWater, y) = relative_vorticity(m.base, velocity_state(m, y))
potential_enstrophy(m::DualCGDGConservativeShallowWater, y) = potential_enstrophy(m.base, velocity_state(m, y))

function total_energy(m::DualCGDGConservativeShallowWater, y)
    b = m.base
    hq = b.IH * y[height_dofs(b)]
    mq = point_vectors(b, y[velocity_dofs(b)])
    return sum(b.weights .* (dot.(mq, mq) ./ (2 .* hq) .+ b.gravity .* hq .^ 2 ./ 2))
end

function tendency!(dy::AbstractVector, y::AbstractVector, m::DualCGDGConservativeShallowWater)
    b = m.base
    mom, h = view(y, velocity_dofs(b)), view(y, height_dofs(b))
    w = b.weights
    hq = b.IH * h
    mq = point_vectors(b, mom)
    vq = mq ./ hq
    bm = zeros(length(mom))
    for i in 1:3, d in 1:3
        bm .+= m.A[i][d]' * (w .* getindex.(mq, i) .* getindex.(vq, d))
    end
    bm .+= vector_load(b, .-m.fq .* cross.(b.rhat, mq))
    p = b.MH \ (b.IH' * (w .* (b.gravity / 2) .* hq .^ 2))      # Π_H(g h²/2)
    bm .-= b.B' * p
    mL, mR = trace_vectors(b.EL, mom), trace_vectors(b.ER, mom)
    he = b.EH * h
    vL, vR = mL ./ he, mR ./ he
    n = m.normals
    s = 2 .* max.(norm.(vL), norm.(vR))
    flux = (dot.(vL, n) .* mL .+ dot.(vR, n) .* mR) ./ 2 .- (m.rusanov / 2) .* s .* (mR .- mL)
    for d in 1:3
        fd = b.face_weights .* getindex.(flux, d)
        bm .+= b.ER[d]' * fd .- b.EL[d]' * fd
    end
    dy[velocity_dofs(b)] .= b.D \ bm
    dy[height_dofs(b)] .= b.MH \ (b.B * mom)
    return dy
end
