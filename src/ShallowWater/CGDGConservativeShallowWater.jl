# Variant V1 of the staggered CG-DG schemes of Dumbser (arXiv:2612.09711) for the nonlinear rotating
# shallow-water equations on the sphere in conservation form: the momentum m = h u is the state in the
# covariant DG space of order N, the height is continuous of order N+1, the convective flux m ⊗ v is
# discretized by standard DG with a Rusanov flux. Theory: docs/notes/cgdg_shallow_water.tex, section
# "Conservation form".

"""
    CGDGConservativeShallowWater(dm, N; gravity=1, coriolis=x -> 2x[3], degree=3N + 3, rusanov=1, cip=0)

Nonlinear rotating shallow-water equations in conservation form,

    ∂m/∂t + ∇⋅(m ⊗ v) + f r̂ × m + g h ∇h = 0,    ∂h/∂t + ∇⋅m = 0,    v = m/h,

with variant V1 of Dumbser (2026): the momentum `m` in the covariant DG space `U` of order `N` and the
height `h` in the continuous space `W = Lagrange(N + 1)` of [`CGDGShallowWater`](@ref) (same spaces,
quadrature and exact gradient). The momentum is written in Cartesian components; for a tangent test
function `φ` the normal part of the Cartesian surface divergence `∇ₛ⋅(m ⊗ v)` (the curvature term
`-(m⋅v) r̂`) drops out, and `m_i v` is tangent, so integration by parts has no curvature term either:

    D ṁ = Σᵢ ∫ m_i v ⋅ ∇ₛφ_i - Σ_edges ∫ [φ] ⋅ f̂ ds - ∫ φ ⋅ (f r̂ × m + g h ∇h),
    M ḣ = ∫ ∇ψ ⋅ m = Gᵀ D m,
    f̂ = ½ ((v⁻⋅n) m⁻ + (v⁺⋅n) m⁺) - ½ rusanov ⋅ s (m⁺ - m⁻),    s = 2 max(|v⁻|, |v⁺|),

with `∇ₛφ_i` the surface gradient of the Cartesian component `i` of the covariant basis function
(derivative of the covariant map `J (JᵀJ)⁻¹` by central differences at setup), `n` the edge conormal
pointing out of the left cell, and `v = m/h` at the quadrature points (the continuous `h` has no jump).
Mass is conserved exactly; the energy `∫ |m|²/(2h) + g h²/2` is not (v is not in `U`), as for
Dumbser's V1 in conservation form. The state vector is `[m; h]`.

With `cip > 0` the continuous interior penalty of [`CGDGV2ConservativeShallowWater`](@ref) is added to
the continuity equation, `M ḣ -= Σ_edges ∫ cip ⋅ s ⋅ h_e² [∂ₙh] [∂ₙψ] ds` with `s = |v| + √(g h)`; the DG
momentum has its own jump dissipation, the Rusanov flux.
"""
struct CGDGConservativeShallowWater
    base::CGDGShallowWater
    fq::Vector{Float64}                                  # Coriolis parameter at the points
    A::NTuple{3, NTuple{3, SparseMatrixCSC{Float64, Int}}}  # A[i][d]: component d of ∇ₛ(φ_j)_i
    normals::Vector{SVector{3, Float64}}                 # edge conormals out of the left cell
    rusanov::Float64
    cip::Float64
    he::Vector{Float64}                                  # edge length at the edge points
end

function CGDGConservativeShallowWater(dm::Plex, N::Integer; gravity::Real=1.0, coriolis=x -> 2x[3],
                                      degree::Integer=3N + 3, rusanov::Real=1.0, cip::Real=0.0)
    base = CGDGShallowWater(dm, N; gravity, coriolis, degree, upwind=0.0)
    U, W = base.U, base.W
    fq = coriolis.(base.rhat)
    covariant(cmap, ξ) = (J = map_point(cmap, ξ)[2]; J * inv(J' * J))
    ε = 1e-5
    rows, cols = Int[], Int[]
    vals = ntuple(_ -> ntuple(_ -> Float64[], 3), 3)
    nq = 0
    for cell in cell_range(dm)
        elW = reference_element(W, cell)
        rule = quadrature_rule(elW.shape, degree)
        φ̂, dφ̂ = tabulate(U.scalar, rule.points)
        iU = velocity_indices(U, cell)
        cmap = CellMap(W, cell)
        for (q, ξ) in enumerate(rule.points)
            nq += 1
            P = covariant(cmap, ξ)
            dP = ntuple(k -> (e = SVector(k == 1 ? ε : 0.0, k == 2 ? ε : 0.0);
                              (covariant(cmap, ξ + e) - covariant(cmap, ξ - e)) / 2ε), 2)
            for j in 1:U.nloc
                a, c = (j + 1) ÷ 2, U.comp[j]
                # reference derivatives of the Cartesian components of P[:, c] φ̂_a (3×2), then the
                # surface gradient P ∇̂ of every component
                R = hcat((dP[k][:, c] * φ̂[a, 1, q] + P[:, c] * dφ̂[a, 1, k, q] for k in 1:2)...)
                S = P * R'                         # S[:, i] = ∇ₛ (φ_j)_i
                push!(rows, nq); push!(cols, iU[j])
                for i in 1:3, d in 1:3
                    push!(vals[i][d], S[d, i])
                end
            end
        end
    end
    nU = num_dofs(U)
    A = ntuple(i -> ntuple(d -> sparse(rows, cols, vals[i][d], nq, nU), 3), 3)
    normals = edge_normals(dm, W, N + 2)
    he = repeat(vec(sum(reshape(base.edge_weights, N + 2, :); dims=1)); inner=N + 2)
    return CGDGConservativeShallowWater(base, fq, A, normals, Float64(rusanov), Float64(cip), he)
end

"Unit conormals (tangent to the sphere, normal to the edge, out of the left cell) at the edge points of [`edge_traces`](@ref)."
function edge_normals(dm::Plex, W::FESpace, npoints::Integer)
    t, _ = gauss_legendre(npoints)
    normals = SVector{3, Float64}[]
    for e in edge_range(dm)
        left, right = get_edge_cells(dm, e)
        (left == 0 || right == 0) && continue
        i = findfirst(==(e), get_cone(dm, left))
        cmap = CellMap(W, left)
        center = map_point(cmap, SVector(-1 / 3, -1 / 3))[1]
        for τ in t
            ξ = edge_point(Triangle(), i, τ)
            x, J, _ = map_point(cmap, ξ)
            n = normalize(cross(J * edge_tangent(Triangle(), i), normalize(x)))
            dot(n, x - center) < 0 && (n = -n)
            push!(normals, n)
        end
    end
    return normals
end

velocity_dofs(m::CGDGConservativeShallowWater) = velocity_dofs(m.base)
height_dofs(m::CGDGConservativeShallowWater) = height_dofs(m.base)
point_vectors(m::CGDGConservativeShallowWater, a) = point_vectors(m.base, a)
max_wavenumber(m::CGDGConservativeShallowWater; kw...) = max_wavenumber(m.base; kw...)
center_values(m::CGDGConservativeShallowWater, a) = center_values(m.base, a)
total_mass(m::CGDGConservativeShallowWater, y) = total_mass(m.base, y)

"State `[m; h]`: `h` the L2 projection onto `W`, `m` the L2 projection of `h u` onto `U`."
function initial_state(m::CGDGConservativeShallowWater, velocity, height)
    b = m.base
    h = initial_state(b, velocity, height)[height_dofs(b)]
    hq = b.IW * h
    mom = b.D \ vector_load(b, hq .* [SVector{3, Float64}(velocity(p)) for p in b.rhat])
    return [mom; h]
end

"Velocity state `[Π_D(m/h); h]` of the vector-invariant model (for vorticity diagnostics)."
function velocity_state(m::CGDGConservativeShallowWater, y)
    b = m.base
    h = y[height_dofs(b)]
    u = b.D \ vector_load(b, point_vectors(b, y[velocity_dofs(b)]) ./ (b.IW * h))
    return [u; h]
end

absolute_vorticity(m::CGDGConservativeShallowWater, y) = absolute_vorticity(m.base, velocity_state(m, y))
relative_vorticity(m::CGDGConservativeShallowWater, y) = relative_vorticity(m.base, velocity_state(m, y))
potential_enstrophy(m::CGDGConservativeShallowWater, y) = potential_enstrophy(m.base, velocity_state(m, y))

"Total energy `∫ |m|²/(2h) + g h²/2` with the quadrature of the model."
function total_energy(m::CGDGConservativeShallowWater, y)
    b = m.base
    hq = b.IW * y[height_dofs(b)]
    mq = point_vectors(b, y[velocity_dofs(b)])
    return sum(b.weights .* (dot.(mq, mq) ./ (2 .* hq) .+ b.gravity .* hq .^ 2 ./ 2))
end

function tendency!(dy::AbstractVector, y::AbstractVector, m::CGDGConservativeShallowWater)
    b = m.base
    mom, h = view(y, velocity_dofs(b)), view(y, height_dofs(b))
    w = b.weights
    hq = b.IW * h
    mq = point_vectors(b, mom)
    vq = mq ./ hq
    # volume term Σᵢ ∫ m_i v ⋅ ∇ₛφ_i
    bm = zeros(length(mom))
    for i in 1:3, d in 1:3
        bm .+= m.A[i][d]' * (w .* getindex.(mq, i) .* getindex.(vq, d))
    end
    # Coriolis and pressure
    gradh = point_vectors(b, b.G * h)
    bm .+= vector_load(b, .-m.fq .* cross.(b.rhat, mq) .- b.gravity .* hq .* gradh)
    # Rusanov flux on the interior edges
    mL, mR = trace_vectors(b.EL, mom), trace_vectors(b.ER, mom)
    he = b.EW * h
    vL, vR = mL ./ he, mR ./ he
    n = m.normals
    s = 2 .* max.(norm.(vL), norm.(vR))
    flux = (dot.(vL, n) .* mL .+ dot.(vR, n) .* mR) ./ 2 .- (m.rusanov / 2) .* s .* (mR .- mL)
    for d in 1:3
        fd = b.edge_weights .* getindex.(flux, d)
        bm .+= b.ER[d]' * fd .- b.EL[d]' * fd
    end
    dy[velocity_dofs(b)] .= b.D \ bm
    rh = b.G' * (b.Dmat * mom)
    if m.cip > 0
        sp = norm.(mL .+ mR) ./ (2 .* he) .+ sqrt.(b.gravity .* max.(he, 0))
        rh .+= cip_load(b, n, m.cip .* b.edge_weights .* sp .* m.he .^ 2, h)
    end
    dy[height_dofs(b)] .= b.M \ rh
    return dy
end
