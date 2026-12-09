# Variant V1 of the staggered CG-DG schemes of Dumbser (arXiv:2612.09711) for the nonlinear rotating
# shallow-water equations on the sphere, in vector-invariant form and with explicit time stepping:
# height, absolute vorticity and kinetic energy continuous of order N+1, velocity discontinuous and
# covariant, so that the gradient of every continuous function lies exactly in the velocity space.
# Polygonal meshes are split into fan triangles (centre + edge) or into kites (quadrilaterals).
# Theory: docs/notes/cgdg_shallow_water.tex.

"""
    create_fan_mesh(primal; centers=nothing)

Fan triangulation of a polygonal `primal` mesh: every primal cell with `n` vertices `w₁ … wₙ`
(counter-clockwise) and center `c` is split into the `n` triangles `(wᵢ, wᵢ₊₁, c)`, one per primal
edge. Vertices are numbered primal vertices, then centers. `centers` defaults to
[`cell_centers`](@ref)`(primal)`. The label `"fan_parent_cell"` gives the primal cell of every
triangle. Two fan triangles that share a primal edge form the edge-based dual cell of the variants V3
and V4 of Dumbser's schemes.
"""
function create_fan_mesh(primal::Plex; centers=nothing)
    centers = centers === nothing ? cell_centers(primal) :
              [surface_point(primal, SVector{3, Float64}(x)) for x in centers]
    nv = num_vertices(primal)
    coordinates = [primal.coordinates; centers]
    triangles = Vector{Int}[]
    parent = Int[]
    for c in cell_range(primal)
        w = get_cell_vertices(primal, c)
        n = length(w)
        for i in 1:n
            push!(triangles, [vertex_index(primal, w[i]), vertex_index(primal, w[mod1(i + 1, n)]),
                              nv + cell_index(primal, c)])
            push!(parent, cell_index(primal, c))
        end
    end
    dm = plex_from_polygons(triangles, coordinates; period=primal.period)
    for (k, c) in enumerate(cell_range(dm))
        set_label!(dm, "fan_parent_cell", c, parent[k])
    end
    return dm
end

"""
    CovariantVelocity(dm, N)

Covariant broken velocity on a triangle mesh: on every triangle `u = J (JᵀJ)⁻¹ û`, both reference
components of `û` in `P_N` with the nodal basis of `Discontinuous(N)`. Local dof `j` is the component
`comp[j]` at the node `nodes[j]`; the dofs are numbered cell by cell, `nloc = (N + 1)(N + 2)` per cell.
"""
struct CovariantVelocity
    dm::Plex
    scalar::ReferenceElement
    comp::Vector{Int}
    nodes::Vector{SVector{2, Float64}}
    nloc::Int
    ndofs::Int
end

function CovariantVelocity(dm::Plex, N::Integer)
    el = ReferenceElement(Discontinuous(N), Triangle())
    n = num_dofs(el)
    comp = [c for a in 1:n for c in 1:2]
    nodes = [el.nodes[a] for a in 1:n for c in 1:2]
    return CovariantVelocity(dm, el, comp, nodes, 2n, 2n * num_cells(dm))
end

"Scalar basis values `φ[j, q]` of the local velocity dofs at the reference `points`."
function tabulate_velocity(V::CovariantVelocity, points)
    values, _ = tabulate(V.scalar, points)
    return [values[(j + 1) ÷ 2, 1, q] for j in 1:V.nloc, q in eachindex(points)]
end

FEM.num_dofs(V::CovariantVelocity) = V.ndofs
velocity_indices(V::CovariantVelocity, cell::Integer) = (cell_index(V.dm, cell) - 1) * V.nloc .+ (1:V.nloc)

"""
    CGDGShallowWater(dm, N; gravity=1, coriolis=x -> 2x[3], degree=3N + 3, upwind=1)

Nonlinear rotating shallow-water equations in vector-invariant form,

    ∂u/∂t + q r̂ × F + ∇(K + g h) = 0,    ∂h/∂t + ∇⋅F = 0,    F = h u,  q = (ζ + f)/h,  K = |u|²/2,

with variant V1 of the staggered CG-DG schemes of Dumbser (2026): the height `h`, the absolute
vorticity `ω` and the kinetic energy `K` lie in the continuous space `W = Lagrange(N + 1)`, the velocity
`u` and the mass flux `F` in a discontinuous space `U` of covariant vectors, `u = J (JᵀJ)⁻¹ û` with
reference components `û` in `P_N²` (see [`CovariantVelocity`](@ref)). Since the
covariant components of the surface gradient of `ψ ∈ W` are the reference derivatives `∇̂ψ̂`, the
gradient maps `W` into `U` exactly (matrix `G`, nodal values of `∇̂ψ̂`, no mass matrix), also on the
curved sphere. The semi-discretization

    M ω = -∫ (r̂ × ∇ψ) ⋅ u + ∫ ψ f,     D F = ∫ φ ⋅ h u,     M K = ∫ ψ |u|²/2,
    D u̇ = -∫ φ ⋅ (q r̂ × F) - D G (K + g h),     M ḣ = ∫ ∇ψ ⋅ F = Gᵀ D F

conserves mass and the energy `∫ h|u|²/2 + g h²/2` exactly for any `q`, provided all integrals use the
same quadrature rule. `D` (velocity) is block diagonal per cell; `M` is the global mass matrix of `W`.

The broken velocity space is larger than the gradients and curls of `W`; its remaining (jump) modes are
seen by `h` and `ω` only through the nonlinear terms and grow at the grid scale. As the Rusanov flux of
Dumbser's V1, a dissipation of the jumps of the mass flux across the cell edges removes them,

    D u̇ -= Σ_edges ∫ upwind ⋅ s/h [F] ⋅ [φ] ds,    s = max(|u⁻|, |u⁺|),

which keeps the exact mass conservation and makes the energy non-increasing,
`dE/dt = -Σ ∫ upwind ⋅ s/h |[F]|² ≤ 0` (the two traces of an edge share the tangent plane, so the
jumps are Cartesian vectors). `upwind = 0` gives the energy-conserving scheme.

`dm` is a triangle mesh: an icosahedral mesh or the fan triangulation ([`create_fan_mesh`](@ref)) of a
polygonal mesh (hexagons, Voronoi cells, quadrilaterals). All integrals use one Gauss rule exact for
reference polynomials of `degree` (default `3N + 3`, as in Dumbser 2026). Sub-triangles rather than
sub-kites: `P_N²` is the smallest space with the exact gradient and is closed under the rotation
`r̂ ×` of the PV flux; on quadrilaterals no velocity space has both properties (see the notes in
`docs/notes/cgdg_shallow_water.tex`). The state vector is `[u; h]`.
"""
struct CGDGShallowWater
    dm::Plex
    order::Int
    U::CovariantVelocity               # covariant broken velocity
    W::FESpace                         # continuous height, vorticity, kinetic energy
    gravity::Float64
    weights::Vector{Float64}           # w detJ of every quadrature point
    rhat::Vector{SVector{3, Float64}}  # radial unit vector at the points
    IW::SparseMatrixCSC{Float64, Int}  # W coefficients -> values at the points
    IU::NTuple{3, SparseMatrixCSC{Float64, Int}}  # U coefficients -> Cartesian components at the points
    G::SparseMatrixCSC{Float64, Int}   # exact gradient W -> U
    C::SparseMatrixCSC{Float64, Int}   # C[p, j] = ∫ (r̂ × ∇ψ_p) ⋅ φ_j
    Dmat::SparseMatrixCSC{Float64, Int}
    Mmat::SparseMatrixCSC{Float64, Int}
    D::MassSolver
    M::MassSolver
    fload::Vector{Float64}             # ∫ ψ f
    upwind::Float64                    # factor of the edge-jump dissipation
    edge_weights::Vector{Float64}      # w ds of the edge quadrature points
    EL::NTuple{3, SparseMatrixCSC{Float64, Int}}  # U -> left trace at the edge points
    ER::NTuple{3, SparseMatrixCSC{Float64, Int}}  # U -> right trace
    EW::SparseMatrixCSC{Float64, Int}  # W -> values at the edge points
end

"Mass solver of an assembled symmetric matrix: block inverses if it decouples, else Cholesky."
function matrix_solver(A::SparseMatrixCSC; max_block::Integer=512)
    blocks = FEM.matrix_blocks(A)
    maximum(length, blocks) <= max_block || return MassSolver(A, cholesky(Symmetric(A)))
    # dense blocks from the column structure (sparse A[i, i] costs O(size(A)) per block)
    position = zeros(Int, size(A, 1))
    rows, vals = rowvals(A), nonzeros(A)
    inverses = map(blocks) do idx
        position[idx] .= eachindex(idx)
        B = zeros(length(idx), length(idx))
        for (b, j) in enumerate(idx), k in nzrange(A, j)
            a = position[rows[k]]
            a > 0 && (B[a, b] = vals[k])
        end
        position[idx] .= 0
        inv(B)
    end
    return MassSolver(A, FEM.BlockInverse(blocks, inverses))
end

function CGDGShallowWater(dm::Plex, N::Integer; gravity::Real=1.0, coriolis=x -> 2x[3],
                          degree::Integer=3N + 3, upwind::Real=1.0)
    all(get_cone_size(dm, c) == 3 for c in cell_range(dm)) ||
        throw(ArgumentError("CGDGShallowWater needs a triangle mesh; use create_fan_mesh for polygons"))
    W = FESpace(dm, Lagrange(N + 1); name="h")
    U = CovariantVelocity(dm, N)
    nW, nU = num_dofs(W), num_dofs(U)

    weights = Float64[]
    rhat = SVector{3, Float64}[]
    fq = Float64[]
    rW, cW, vW = Int[], Int[], Float64[]
    rU, cU = Int[], Int[]
    vU = (Float64[], Float64[], Float64[])
    rR, cR = Int[], Int[]
    vR = (Float64[], Float64[], Float64[])
    rG, cG, vG = Int[], Int[], Float64[]
    nq = 0
    for cell in cell_range(dm)
        elW = reference_element(W, cell)
        rule = quadrature_rule(elW.shape, degree)
        ψ, dψ = tabulate(elW, rule.points)
        φ = tabulate_velocity(U, rule.points)
        iW, _ = cell_dofs(W, cell)
        iU = velocity_indices(U, cell)
        cmap = CellMap(W, cell)
        for (q, (ξ, w)) in enumerate(zip(rule.points, rule.weights))
            x, J, detJ = map_point(cmap, ξ)
            r = normalize(x)
            P = J * inv(J' * J)                 # covariant map, 3×2
            nq += 1
            push!(weights, w * detJ)
            push!(rhat, r)
            push!(fq, coriolis(r))
            for b in eachindex(iW)
                push!(rW, nq); push!(cW, iW[b]); push!(vW, ψ[b, 1, q])
                g = cross(r, P * SVector(dψ[b, 1, 1, q], dψ[b, 1, 2, q]))
                push!(rR, nq); push!(cR, iW[b])
                for k in 1:3
                    push!(vR[k], g[k])
                end
            end
            for j in 1:U.nloc
                v = P[:, U.comp[j]] * φ[j, q]
                push!(rU, nq); push!(cU, iU[j])
                for k in 1:3
                    push!(vU[k], v[k])
                end
            end
        end
        # exact gradient: the covariant components of ∇ψ at the nodes of U are ∇̂ψ̂
        _, dψn = tabulate(elW, U.nodes)
        for j in 1:U.nloc, b in eachindex(iW)
            g = dψn[b, 1, U.comp[j], j]
            abs(g) > 1e-13 || continue
            push!(rG, iU[j]); push!(cG, iW[b]); push!(vG, g)
        end
    end
    IW = sparse(rW, cW, vW, nq, nW)
    IU = ntuple(k -> sparse(rU, cU, vU[k], nq, nU), 3)
    R = ntuple(k -> sparse(rR, cR, vR[k], nq, nW), 3)
    G = sparse(rG, cG, vG, nU, nW)
    Wq = spdiagm(weights)
    Dmat = sum(IU[k]' * Wq * IU[k] for k in 1:3)
    Mmat = IW' * Wq * IW
    C = sum(R[k]' * Wq * IU[k] for k in 1:3)
    fload = IW' * (weights .* fq)
    edge_weights, EL, ER, EW = edge_traces(dm, U, W, N + 2)
    return CGDGShallowWater(dm, Int(N), U, W, Float64(gravity), weights, rhat, IW, IU, G, C,
                            Dmat, Mmat, matrix_solver(Dmat), matrix_solver(Mmat), fload, Float64(upwind),
                            edge_weights, EL, ER, EW)
end

"""
Traces of the covariant velocity space on both sides of every interior edge, and of the continuous
space, at `npoints` Gauss points per edge: the weights `w ds` and the sparse matrices from the
coefficients to the Cartesian components (left and right trace) and to the values of `W`.
"""
function edge_traces(dm::Plex, U::CovariantVelocity, W::FESpace, npoints::Integer)
    t, wt = gauss_legendre(npoints)
    weights = Float64[]
    rows, colsL, colsR = Int[], Int[], Int[]
    vL, vR = (Float64[], Float64[], Float64[]), (Float64[], Float64[], Float64[])
    rL, rR = Int[], Int[]
    rW, cW, vW = Int[], Int[], Float64[]
    nq = 0
    for e in edge_range(dm)
        left, right = get_edge_cells(dm, e)
        (left == 0 || right == 0) && continue
        sides = map((left, right)) do c
            i = findfirst(==(e), get_cone(dm, c))
            (; c, i, shape=Triangle(), cmap=CellMap(W, c), iU=velocity_indices(U, c))
        end
        elW = reference_element(W, left)
        iW, _ = cell_dofs(W, left)
        for (k, τ) in enumerate(t)
            nq += 1
            ξL = edge_point(sides[1].shape, sides[1].i, τ)
            ξR = edge_point(sides[2].shape, sides[2].i, -τ)    # the neighbour traverses the edge backwards
            xL, JL, _ = map_point(sides[1].cmap, ξL)
            push!(weights, wt[k] * norm(JL * edge_tangent(sides[1].shape, sides[1].i)))
            for (side, ξ, r, v) in ((sides[1], ξL, rL, vL), (sides[2], ξR, rR, vR))
                x, J, _ = map_point(side.cmap, ξ)
                norm(x - xL) < 1e-10 || error("edge traces do not match")
                P = J * inv(J' * J)
                φ = tabulate_velocity(U, [ξ])
                cols = side === sides[1] ? colsL : colsR
                for j in eachindex(side.iU)
                    w = P[:, U.comp[j]] * φ[j, 1]
                    push!(r, nq); push!(cols, side.iU[j])
                    for d in 1:3
                        push!(v[d], w[d])
                    end
                end
            end
            ψ, _ = tabulate(elW, [ξL])
            for b in eachindex(iW)
                push!(rW, nq); push!(cW, iW[b]); push!(vW, ψ[b, 1, 1])
            end
        end
    end
    nU = num_dofs(U)
    EL = ntuple(d -> sparse(rL, colsL, vL[d], nq, nU), 3)
    ER = ntuple(d -> sparse(rR, colsR, vR[d], nq, nU), 3)
    return weights, EL, ER, sparse(rW, cW, vW, nq, num_dofs(W))
end

trace_vectors(E, a) = [SVector(x, y, z) for (x, y, z) in zip(E[1] * a, E[2] * a, E[3] * a)]

velocity_dofs(m::CGDGShallowWater) = 1:num_dofs(m.U)
height_dofs(m::CGDGShallowWater) = num_dofs(m.U) .+ (1:num_dofs(m.W))

"Cartesian components of the velocity-space function `u` at the quadrature points."
point_vectors(m::CGDGShallowWater, u) = [SVector(a, b, c) for (a, b, c) in zip(m.IU[1] * u, m.IU[2] * u, m.IU[3] * u)]

"Load vector `∫ φ_j ⋅ v` of the velocity space for Cartesian vectors `v` given at the quadrature points."
function vector_load(m::CGDGShallowWater, v::AbstractVector{<:SVector{3}})
    return sum(m.IU[k]' * [m.weights[q] * v[q][k] for q in eachindex(v)] for k in 1:3)
end

"""
    initial_state(model::CGDGShallowWater, velocity, height)

L2 projections (with the quadrature of the model) of a Cartesian `velocity(x)` onto `U` and of
`height(x)` onto `W`.
"""
function initial_state(m::CGDGShallowWater, velocity, height)
    x = m.rhat
    u = m.D \ vector_load(m, [SVector{3, Float64}(velocity(p)) for p in x])
    h = m.M \ (m.IW' * (m.weights .* height.(x)))
    return [u; h]
end

"Absolute vorticity `ω ∈ W`: `M ω = -C u + ∫ ψ f`."
absolute_vorticity(m::CGDGShallowWater, y) = m.M \ (m.fload - m.C * y[velocity_dofs(m)])

"Relative vorticity `ζ ∈ W`: `M ζ = -C u`."
relative_vorticity(m::CGDGShallowWater, y) = m.M \ (-(m.C * y[velocity_dofs(m)]))

function tendency!(dy::AbstractVector, y::AbstractVector, m::CGDGShallowWater)
    u, h = view(y, velocity_dofs(m)), view(y, height_dofs(m))
    w = m.weights
    hq = m.IW * h
    uq = point_vectors(m, u)
    bF = vector_load(m, hq .* uq)                      # D F
    F = m.D \ bF
    ω = m.M \ (m.fload - m.C * u)
    K = m.M \ (m.IW' * (w .* (dot.(uq, uq) ./ 2)))
    q = (m.IW * ω) ./ hq
    Fq = point_vectors(m, F)
    bu = vector_load(m, -q .* cross.(m.rhat, Fq))     # -∫ φ ⋅ (q r̂ × F)
    if m.upwind > 0                                    # -∫ upwind s/h [F] ⋅ [φ] over the edges
        uL, uR = trace_vectors(m.EL, u), trace_vectors(m.ER, u)
        s = max.(norm.(uL), norm.(uR))
        jump = trace_vectors(m.ER, F) .- trace_vectors(m.EL, F)
        pen = (m.upwind .* m.edge_weights .* s ./ (m.EW * h)) .* jump
        for d in 1:3
            pd = getindex.(pen, d)
            bu .+= m.EL[d]' * pd .- m.ER[d]' * pd
        end
    end
    dy[velocity_dofs(m)] .= m.D \ bu .- m.G * (K .+ m.gravity .* h)
    dy[height_dofs(m)] .= m.M \ (m.G' * bF)
    return dy
end

"Total mass `∫ h`."
total_mass(m::CGDGShallowWater, y) = sum(m.weights .* (m.IW * y[height_dofs(m)]))

"Total energy `∫ h|u|²/2 + g h²/2` with the quadrature of the model."
function total_energy(m::CGDGShallowWater, y)
    hq = m.IW * y[height_dofs(m)]
    uq = point_vectors(m, y[velocity_dofs(m)])
    return sum(m.weights .* (hq .* dot.(uq, uq) ./ 2 .+ m.gravity .* hq .^ 2 ./ 2))
end

"Potential enstrophy `∫ ω²/(2h)`."
function potential_enstrophy(m::CGDGShallowWater, y)
    hq = m.IW * y[height_dofs(m)]
    ωq = m.IW * absolute_vorticity(m, y)
    return sum(m.weights .* ωq .^ 2 ./ (2 .* hq))
end

"Values of the continuous function `a ∈ W` at the cell centers (for plotting)."
function center_values(m::CGDGShallowWater, a::AbstractVector)
    return [evaluate(m.W, a, c, SVector(-1 / 3, -1 / 3))[2] for c in cell_range(m.dm)]
end

"""
    max_wavenumber(m; iterations=200)

Square root of the largest eigenvalue of `M⁻¹ Gᵀ D G` (the stiffness matrix of the height space
relative to its mass matrix), by power iteration: the fastest gravity wave has the frequency
`√(g H) ⋅ max_wavenumber(m)`, which sets the explicit time step.
"""
function max_wavenumber(m::CGDGShallowWater; iterations::Integer=200)
    x = ones(num_dofs(m.W)) .+ 0.1 .* sin.(1:num_dofs(m.W))
    λ = 0.0
    for _ in 1:iterations
        y = m.M \ (m.G' * (m.Dmat * (m.G * x)))
        λ = norm(y) / norm(x)
        x = y ./ norm(y)
    end
    return sqrt(λ)
end
