# Variants V3 and V4 of the staggered CG-DG schemes of Dumbser (arXiv:2612.09711) for the nonlinear
# rotating shallow-water equations on the sphere, vector-invariant, explicit time stepping, on triangle
# meshes: the velocity lives on the barycentric dual cells R_j of the edges (continuous across the edge
# inside R_j, discontinuous across the dual faces), the height is continuous of order N+1 (V3) or
# discontinuous of order N on the triangles (V4). Theory: docs/notes/cgdg_shallow_water.tex.

"One of the two sub-triangles `(A, B, barycentre)` of a dual cell, in the reference coordinates of its triangle."
struct DualHalf
    cell::Int
    ξA::SVector{2, Float64}
    ξB::SVector{2, Float64}
    nodes::Vector{Int}          # local velocity node of the dual cell for every node of the half
end

const ξCENTER = SVector(-1 / 3, -1 / 3)

"Reference coordinates of the triangle for the sub-triangle coordinates `η` of a half."
half_point(h::DualHalf, η) = h.ξA + (η[1] + 1) / 2 * (h.ξB - h.ξA) + (η[2] + 1) / 2 * (ξCENTER - h.ξA)
half_matrix(h::DualHalf) = hcat(h.ξB - h.ξA, ξCENTER - h.ξA) ./ 2
half_coordinates(h::DualHalf, ξ) = half_matrix(h) \ (ξ - h.ξA) .- 1

"""
    DualCGDGShallowWater(dm, N; variant=:v3, gravity=1, coriolis=x -> 2x[3], degree=3N + 3, upwind=1)

Nonlinear rotating shallow-water equations in vector-invariant form with variant V3 or V4 of the
staggered CG-DG schemes of Dumbser (2026) on a triangle mesh `dm`. For every edge `Γ_j` the dual cell
`R_j` is the union of the two sub-triangles `(A, B, c)` with the endpoints `A, B` of the edge and the
barycentre `c` of each neighbouring triangle. The velocity lies in the space `V` of functions that are
`P_N` on every sub-triangle and continuous inside `R_j` (`(N + 1)²` nodes per dual cell, `1` for `N = 0`),
with two components in a fixed orthonormal tangent basis `e₁, e₂` at the midpoint of the edge, projected
onto the tangent plane at every point. The height lies in

* `:v3` — the continuous space `W = Lagrange(N + 1)`;
* `:v4` — the discontinuous space `P_N` of the triangles.

The vorticity and the PV `q = ω/h` are continuous of order `N + 1` in both variants. With the divergence
matrix `B` (`∫ ∇ψ ⋅ φ̂` for V3; `∫_T ∇ϕ ⋅ φ̂ - ∮_{∂T} ϕ φ̂ ⋅ n` for V4, well defined since `φ̂` is
continuous across the edges), the semi-discretization

    M_W ω = ∫ ψ f - C u,   D̂ F = ∫ φ̂ ⋅ h u,   M_H K = ∫ ϕ |u|²/2,
    D̂ u̇ = -∫ φ̂ ⋅ (q r̂ × F) - Bᵀ (K + g h) - jump dissipation,   M_H ḣ = B F

conserves mass and, without the dissipation (`upwind = 0`), the energy `∫ h|u|²/2 + g h²/2` for any
quadrature rule. The dissipation `-Σ ∫ upwind s/h [F] ⋅ [φ̂]` acts on the dual faces (the segments from
the barycentres to the vertices, inside the triangles, where `h` is single valued) as in V1. The state
vector is `[u; h]`.
"""
struct DualCGDGShallowWater
    dm::Plex
    order::Int
    variant::Symbol
    W::FESpace                         # continuous order N+1: vorticity (and height for V3)
    nV::Int                            # velocity unknowns
    nH::Int                            # height unknowns
    gravity::Float64
    weights::Vector{Float64}
    rhat::Vector{SVector{3, Float64}}
    IW::SparseMatrixCSC{Float64, Int}  # W -> values at the points
    IH::SparseMatrixCSC{Float64, Int}  # height space -> values at the points
    IV::NTuple{3, SparseMatrixCSC{Float64, Int}}  # V -> Cartesian components at the points
    B::SparseMatrixCSC{Float64, Int}   # divergence, nH × nV
    C::SparseMatrixCSC{Float64, Int}   # C[p, γ] = ∫ (r̂ × ∇ψ_p) ⋅ φ̂_γ
    Dmat::SparseMatrixCSC{Float64, Int}
    MWmat::SparseMatrixCSC{Float64, Int}
    MHmat::SparseMatrixCSC{Float64, Int}
    D::MassSolver
    MW::MassSolver
    MH::MassSolver
    fload::Vector{Float64}
    upwind::Float64
    face_weights::Vector{Float64}      # w ds at the points of the dual faces
    EL::NTuple{3, SparseMatrixCSC{Float64, Int}}
    ER::NTuple{3, SparseMatrixCSC{Float64, Int}}
    EH::SparseMatrixCSC{Float64, Int}  # height at the dual-face points
    halves::Dict{Tuple{Int, Int}, DualHalf}             # (edge index, cell) -> half of the dual cell
    edge_basis::Vector{NTuple{2, SVector{3, Float64}}}  # tangent basis of every edge
    elV::ReferenceElement                               # velocity element of the halves
end

"Velocity element of the sub-triangles and the local numbering of the dual cell (shared nodes on η₂ = -1)."
function dual_velocity_element(N::Integer)
    el = N == 0 ? ReferenceElement(Discontinuous(0), Triangle()) : ReferenceElement(Lagrange(N), Triangle())
    n = length(el.nodes)
    first_half = collect(1:n)
    second_half = zeros(Int, n)
    next = n
    for (a, η) in enumerate(el.nodes)
        if N == 0
            second_half[a] = 1
        elseif abs(η[2] + 1) < 1e-12
            second_half[a] = findfirst(b -> norm(el.nodes[b] - η) < 1e-12, 1:n)
        else
            second_half[a] = (next += 1)
        end
    end
    return el, first_half, second_half, next
end

function DualCGDGShallowWater(dm::Plex, N::Integer; variant::Symbol=:v3, gravity::Real=1.0,
                              coriolis=x -> 2x[3], degree::Integer=3N + 3, upwind::Real=1.0)
    all(get_cone_size(dm, c) == 3 for c in cell_range(dm)) ||
        throw(ArgumentError("DualCGDGShallowWater needs a triangle mesh"))
    variant in (:v3, :v4) || throw(ArgumentError("variant must be :v3 or :v4"))
    W = FESpace(dm, Lagrange(N + 1); name="h")
    nW = num_dofs(W)
    elV, half1, half2, nloc = dual_velocity_element(N)
    elD = ReferenceElement(Discontinuous(N), Triangle())        # V4 height
    nD = length(elD.nodes)
    nV = 2nloc * num_edges(dm)
    nH = variant == :v3 ? nW : nD * num_cells(dm)
    refv = reference_vertices(Triangle())
    vdof(j, a, c) = ((j - 1) * nloc + a - 1) * 2 + c
    hdofs(cell) = variant == :v3 ? cell_dofs(W, cell)[1] : (cell_index(dm, cell) - 1) * nD .+ (1:nD)

    # halves of every dual cell
    halves = Dict{Tuple{Int, Int}, DualHalf}()
    edge_basis = Vector{NTuple{2, SVector{3, Float64}}}(undef, num_edges(dm))
    for e in edge_range(dm)
        j = edge_index(dm, e)
        A, B = get_cone(dm, e)
        xA, xB = get_coordinates(dm, A), get_coordinates(dm, B)
        mid = normalize(xA + xB)
        e1 = normalize((xB - xA) - dot(xB - xA, mid) * mid)
        edge_basis[j] = (e1, cross(mid, e1))
        for (s, c) in enumerate(get_edge_cells(dm, e))
            c == 0 && throw(ArgumentError("DualCGDGShallowWater needs a closed mesh"))
            v = get_cell_vertices(dm, c)
            halves[(j, c)] = DualHalf(c, refv[findfirst(==(A), v)], refv[findfirst(==(B), v)], s == 1 ? half1 : half2)
        end
    end

    weights, rhat, fq = Float64[], SVector{3, Float64}[], Float64[]
    rW, cW, vW = Int[], Int[], Float64[]
    rH, cH, vH = Int[], Int[], Float64[]
    rV, cV = Int[], Int[]
    vV = (Float64[], Float64[], Float64[])
    rR, cR = Int[], Int[]
    vR = (Float64[], Float64[], Float64[])                  # r̂ × ∇ψ
    rG, cG = Int[], Int[]
    vG = (Float64[], Float64[], Float64[])                  # ∇ of the height basis
    rule = quadrature_rule(Triangle(), degree)
    φ, _ = tabulate(elV, rule.points)
    nq = 0
    for ((j, cell), half) in halves
        e1, e2 = edge_basis[j]
        elW = reference_element(W, cell)
        iW, _ = cell_dofs(W, cell)
        iH = hdofs(cell)
        cmap = CellMap(W, cell)
        ξq = [half_point(half, η) for η in rule.points]
        detA = abs(det(half_matrix(half)))
        ψ, dψ = tabulate(elW, ξq)
        ϕ, dϕ = variant == :v3 ? (ψ, dψ) : tabulate(elD, ξq)
        for q in eachindex(ξq)
            x, J, detJ = map_point(cmap, ξq[q])
            r = normalize(x)
            P = J * inv(J' * J)
            nq += 1
            push!(weights, rule.weights[q] * detA * detJ)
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
            for b in eachindex(iH)
                push!(rH, nq); push!(cH, iH[b]); push!(vH, ϕ[b, 1, q])
                g = P * SVector(dϕ[b, 1, 1, q], dϕ[b, 1, 2, q])
                push!(rG, nq); push!(cG, iH[b])
                for k in 1:3
                    push!(vG[k], g[k])
                end
            end
            Pr = I - r * r'
            for (a, la) in enumerate(half.nodes), (c, ec) in ((1, e1), (2, e2))
                v = φ[a, 1, q] * (Pr * ec)
                push!(rV, nq); push!(cV, vdof(j, la, c))
                for k in 1:3
                    push!(vV[k], v[k])
                end
            end
        end
    end
    IW = sparse(rW, cW, vW, nq, nW)
    IH = sparse(rH, cH, vH, nq, nH)
    IV = ntuple(k -> sparse(rV, cV, vV[k], nq, nV), 3)
    R = ntuple(k -> sparse(rR, cR, vR[k], nq, nW), 3)
    GH = ntuple(k -> sparse(rG, cG, vG[k], nq, nH), 3)
    Wq = spdiagm(weights)
    Dmat = sum(IV[k]' * Wq * IV[k] for k in 1:3)
    MWmat = IW' * Wq * IW
    MHmat = IH' * Wq * IH
    C = sum(R[k]' * Wq * IV[k] for k in 1:3)
    B = sum(GH[k]' * Wq * IV[k] for k in 1:3)
    variant == :v4 && (B = B + dual_edge_flux(dm, W, elV, elD, halves, edge_basis, nloc, nD, nH, nV, N + 2))
    fload = IW' * (weights .* fq)
    face_weights, EL, ER, EH = dual_face_traces(dm, W, elV, elD, variant, halves, edge_basis, nloc, nD, nH, nV, N + 2)
    MW = matrix_solver(MWmat)
    MH = variant == :v3 ? MW : matrix_solver(MHmat)
    return DualCGDGShallowWater(dm, Int(N), variant, W, nV, nH, Float64(gravity), weights, rhat, IW, IH, IV, B, C,
                                Dmat, MWmat, MHmat, matrix_solver(Dmat), MW, MH, fload, Float64(upwind),
                                face_weights, EL, ER, EH, halves, edge_basis, elV)
end

"Velocity vectors of the local nodes of a half at the sub-triangle point `η` (Cartesian, tangent at `r`)."
function half_vectors(elV, half, η, r, (e1, e2))
    φ, _ = tabulate(elV, [η])
    Pr = I - r * r'
    return [(la, c, φ[a, 1, 1] * (Pr * ec)) for (a, la) in enumerate(half.nodes) for (c, ec) in ((1, e1), (2, e2))]
end

"V4: edge part `-∮_{∂T} ϕ φ̂ ⋅ n_T` of the divergence matrix (the velocity is continuous across the edges)."
function dual_edge_flux(dm, W, elV, elD, halves, edge_basis, nloc, nD, nH, nV, npoints)
    t, wt = gauss_legendre(npoints)
    rows, cols, vals = Int[], Int[], Float64[]
    vdof(j, a, c) = ((j - 1) * nloc + a - 1) * 2 + c
    for e in edge_range(dm)
        j = edge_index(dm, e)
        L, R = get_edge_cells(dm, e)
        hL, hR = halves[(j, L)], halves[(j, R)]
        cL, cR = CellMap(W, L), CellMap(W, R)
        xcR = map_point(cR, ξCENTER)[1]
        for (k, τ) in enumerate(t)
            ξL = hL.ξA + (τ + 1) / 2 * (hL.ξB - hL.ξA)
            ξR = hR.ξA + (τ + 1) / 2 * (hR.ξB - hR.ξA)
            x, J, _ = map_point(cL, ξL)
            norm(map_point(cR, ξR)[1] - x) < 1e-10 || error("edge points do not match")
            dx = J * (hL.ξB - hL.ξA) / 2
            r = normalize(x)
            n = normalize(cross(dx, r))
            dot(n, xcR - x) < 0 && (n = -n)                  # from L to R
            ds = wt[k] * norm(dx)
            vecs = half_vectors(elV, hL, SVector(τ, -1.0), r, edge_basis[j])
            for (cell, ξ, sgn) in ((L, ξL, -1.0), (R, ξR, 1.0))
                ϕ, _ = tabulate(elD, [ξ])
                base = (cell_index(dm, cell) - 1) * nD
                for b in 1:nD, (la, c, v) in vecs
                    push!(rows, base + b); push!(cols, vdof(j, la, c)); push!(vals, sgn * ds * ϕ[b, 1, 1] * dot(v, n))
                end
            end
        end
    end
    return sparse(rows, cols, vals, nH, nV)
end

"""
Traces of the velocity on both sides of the dual faces (barycentre to vertex, inside every triangle) and
of the height, at `npoints` Gauss points per face.
"""
function dual_face_traces(dm, W, elV, elD, variant, halves, edge_basis, nloc, nD, nH, nV, npoints)
    t, wt = gauss_legendre(npoints)
    refv = reference_vertices(Triangle())
    vdof(j, a, c) = ((j - 1) * nloc + a - 1) * 2 + c
    weights = Float64[]
    rL, cL, rR, cR = Int[], Int[], Int[], Int[]
    vL, vR = (Float64[], Float64[], Float64[]), (Float64[], Float64[], Float64[])
    rH, cH, vH = Int[], Int[], Float64[]
    nq = 0
    for cell in cell_range(dm)
        cone = get_cone(dm, cell)
        cmap = CellMap(W, cell)
        elW = reference_element(W, cell)
        iH = variant == :v3 ? cell_dofs(W, cell)[1] : (cell_index(dm, cell) - 1) * nD .+ (1:nD)
        elHeight = variant == :v3 ? elW : elD
        for k in 1:3
            jL, jR = edge_index(dm, cone[k]), edge_index(dm, cone[mod1(k - 1, 3)])   # the two edges at vertex k
            hL, hR = halves[(jL, cell)], halves[(jR, cell)]
            for (i, τ) in enumerate(t)
                ξ = ξCENTER + (τ + 1) / 2 * (refv[k] - ξCENTER)
                x, J, _ = map_point(cmap, ξ)
                r = normalize(x)
                nq += 1
                push!(weights, wt[i] * norm(J * (refv[k] - ξCENTER) / 2))
                for (half, j, rows, cols, vals) in ((hL, jL, rL, cL, vL), (hR, jR, rR, cR, vR))
                    for (la, c, v) in half_vectors(elV, half, half_coordinates(half, ξ), r, edge_basis[j])
                        push!(rows, nq); push!(cols, vdof(j, la, c))
                        for d in 1:3
                            push!(vals[d], v[d])
                        end
                    end
                end
                ψ, _ = tabulate(elHeight, [ξ])
                for b in eachindex(iH)
                    push!(rH, nq); push!(cH, iH[b]); push!(vH, ψ[b, 1, 1])
                end
            end
        end
    end
    EL = ntuple(d -> sparse(rL, cL, vL[d], nq, nV), 3)
    ER = ntuple(d -> sparse(rR, cR, vR[d], nq, nV), 3)
    return weights, EL, ER, sparse(rH, cH, vH, nq, nH)
end

velocity_dofs(m::DualCGDGShallowWater) = 1:m.nV
height_dofs(m::DualCGDGShallowWater) = m.nV .+ (1:m.nH)

point_vectors(m::DualCGDGShallowWater, u) = [SVector(a, b, c) for (a, b, c) in zip(m.IV[1] * u, m.IV[2] * u, m.IV[3] * u)]
vector_load(m::DualCGDGShallowWater, v::AbstractVector{<:SVector{3}}) =
    sum(m.IV[k]' * [m.weights[q] * v[q][k] for q in eachindex(v)] for k in 1:3)

function initial_state(m::DualCGDGShallowWater, velocity, height)
    x = m.rhat
    u = m.D \ vector_load(m, [SVector{3, Float64}(velocity(p)) for p in x])
    h = m.MH \ (m.IH' * (m.weights .* height.(x)))
    return [u; h]
end

absolute_vorticity(m::DualCGDGShallowWater, y) = m.MW \ (m.fload - m.C * y[velocity_dofs(m)])
relative_vorticity(m::DualCGDGShallowWater, y) = m.MW \ (-(m.C * y[velocity_dofs(m)]))

function tendency!(dy::AbstractVector, y::AbstractVector, m::DualCGDGShallowWater)
    u, h = view(y, velocity_dofs(m)), view(y, height_dofs(m))
    w = m.weights
    hq = m.IH * h
    uq = point_vectors(m, u)
    bF = vector_load(m, hq .* uq)                       # D̂ F
    F = m.D \ bF
    ω = m.MW \ (m.fload - m.C * u)
    K = m.MH \ (m.IH' * (w .* (dot.(uq, uq) ./ 2)))
    q = (m.IW * ω) ./ hq
    bu = vector_load(m, -q .* cross.(m.rhat, point_vectors(m, F))) .- m.B' * (K .+ m.gravity .* h)
    if m.upwind > 0
        uL, uR = trace_vectors(m.EL, u), trace_vectors(m.ER, u)
        s = max.(norm.(uL), norm.(uR))
        jump = trace_vectors(m.ER, F) .- trace_vectors(m.EL, F)
        pen = (m.upwind .* m.face_weights .* s ./ (m.EH * h)) .* jump
        for d in 1:3
            pd = getindex.(pen, d)
            bu .+= m.EL[d]' * pd .- m.ER[d]' * pd
        end
    end
    dy[velocity_dofs(m)] .= m.D \ bu
    dy[height_dofs(m)] .= m.MH \ (m.B * F)
    return dy
end

total_mass(m::DualCGDGShallowWater, y) = sum(m.weights .* (m.IH * y[height_dofs(m)]))

function total_energy(m::DualCGDGShallowWater, y)
    hq = m.IH * y[height_dofs(m)]
    uq = point_vectors(m, y[velocity_dofs(m)])
    return sum(m.weights .* (hq .* dot.(uq, uq) ./ 2 .+ m.gravity .* hq .^ 2 ./ 2))
end

function potential_enstrophy(m::DualCGDGShallowWater, y)
    hq = m.IH * y[height_dofs(m)]
    ωq = m.IW * absolute_vorticity(m, y)
    return sum(m.weights .* ωq .^ 2 ./ (2 .* hq))
end

center_values(m::DualCGDGShallowWater, a::AbstractVector) =
    [evaluate(m.W, a, c, SVector(-1 / 3, -1 / 3))[2] for c in cell_range(m.dm)]

"Square root of the largest eigenvalue of `M_H⁻¹ B D̂⁻¹ Bᵀ` (fastest gravity wave `√(gH) k`)."
function max_wavenumber(m::DualCGDGShallowWater; iterations::Integer=200)
    x = ones(m.nH) .+ 0.1 .* sin.(1:m.nH)
    λ = 0.0
    for _ in 1:iterations
        y = m.MH \ (m.B * (m.D \ (m.B' * x)))
        λ = norm(y) / norm(x)
        x = y ./ norm(y)
    end
    return sqrt(λ)
end
