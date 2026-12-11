# Variant V2 of the staggered CG-DG schemes of Dumbser (arXiv:2612.09711) for the nonlinear rotating
# shallow-water equations on the sphere, vector-invariant, explicit time stepping: the height and the
# state velocity are both continuous of order N+1, the mass flux and all gradients live in the covariant
# DG space of order N of V1. Theory: docs/notes/cgdg_shallow_water.tex, section "Variant V2".

"""
    CGDGV2ShallowWater(dm, N; gravity=1, coriolis=x -> 2x[3], degree=3N + 3, tol=1e-13, maxiter=500)

Nonlinear rotating shallow-water equations in vector-invariant form with variant V2 of the staggered
CG-DG schemes of Dumbser (2026): the height `h`, the absolute vorticity `ω`, the kinetic energy `K`
and the **state velocity** `ũ` lie in the continuous space `W = Lagrange(N + 1)`; `ũ` is a tangent
vector at every node, `ũ = Σ_p ψ_p (a_p t₁ₚ + b_p t₂ₚ)` with an orthonormal tangent basis per node.
The mass flux `F = Π_D(h ũ)` and the gradients `∇ψ` lie in the covariant DG space `U` of order `N` of
[`CGDGShallowWater`](@ref), where the gradient is exact. With `Φ = K + g h`, the semi-discretization

    M ω = ∫ ψ f - ∫ (r̂ × ∇ψ) ⋅ ũ,       M K = ∫ ψ |ũ|²/2,       M ḣ = ∫ ∇ψ ⋅ (h ũ) = Gᵀ D F,
    ∫ h w ⋅ ∂ũ/∂t = -∫ ω w ⋅ (r̂ × h ũ) - ∫ h w ⋅ ∇Φ        for all w ∈ Wₜ,

(the vector-invariant momentum equation multiplied by `h`, tested with the tangent continuous
functions `w`) conserves mass and the energy `∫ h|ũ|²/2 + g h²/2` exactly for any quadrature rule:
`ũ ⋅ (r̂ × h ũ) = 0` pointwise, `∫ h ũ ⋅ ∇Φ = ∫ F ⋅ ∇Φ` because `∇Φ ∈ U`, and `∫ Φ ḣ = ∫ ∇Φ ⋅ F`.
The `h`-weighted mass matrix of `Wₜ` changes with `h` and is inverted by
conjugate gradients (preconditioned with the mass matrix of `W`) to the relative tolerance `tol`. No edge terms and no Riemann solver are involved.
The state vector is `[a; b; h]` (tangent components of `ũ` at the nodes, then the height).

`apvm = τ > 0` (also settable later, `model.apvm[] = τ`) replaces the vorticity in the PV term by the
anticipated potential vorticity, `ω* = h (q - τ ũ ⋅ ∇q)` with `q = Π_W(ω/h)` and its exact gradient: the
energy stays exactly conserved (the PV term does no work for any vorticity), while potential enstrophy
cascading to the grid scale is removed (Sadourny and Basdevant 1985, Ringler et al. 2010); `τ = Δt/2`
is the usual choice.
"""
struct CGDGV2ShallowWater
    base::CGDGShallowWater                 # spaces, quadrature, exact gradient, mass matrices
    nodes::Vector{SVector{3, Float64}}     # unit vectors of the nodes of W
    t1::Vector{SVector{3, Float64}}        # orthonormal tangent basis at the nodes
    t2::Vector{SVector{3, Float64}}
    tol::Float64
    maxiter::Int
    apvm::Base.RefValue{Float64}           # APVM time scale τ (0: off)
end

"Unit vectors of the nodes of the continuous space `W`."
function node_points(W::FESpace, dm::Plex)
    x = fill(SVector(0.0, 0.0, 0.0), num_dofs(W))
    for cell in cell_range(dm)
        el = reference_element(W, cell)
        idx, _ = cell_dofs(W, cell)
        cmap = CellMap(W, cell)
        for (b, ξ) in enumerate(el.nodes)
            x[idx[b]] = normalize(map_point(cmap, ξ)[1])
        end
    end
    return x
end

"Orthonormal tangent vectors at the unit vector `r` (no pole singularity)."
function tangent_basis(r::SVector{3, Float64})
    k = argmin(abs.(r))
    e = SVector(ntuple(i -> i == k ? 1.0 : 0.0, 3))
    t1 = normalize(cross(e, r))
    return t1, cross(r, t1)
end

function CGDGV2ShallowWater(dm::Plex, N::Integer; gravity::Real=1.0, coriolis=x -> 2x[3],
                            degree::Integer=3N + 3, tol::Real=1e-13, maxiter::Integer=500, apvm::Real=0.0)
    base = CGDGShallowWater(dm, N; gravity, coriolis, degree, upwind=0.0)
    nodes = node_points(base.W, dm)
    basis = tangent_basis.(nodes)
    return CGDGV2ShallowWater(base, nodes, first.(basis), last.(basis), Float64(tol), Int(maxiter),
                              Ref(Float64(apvm)))
end

state_dofs(m::CGDGV2ShallowWater) = 1:2num_dofs(m.base.W)
height_dofs(m::CGDGV2ShallowWater) = 2num_dofs(m.base.W) .+ (1:num_dofs(m.base.W))

"Cartesian state velocity `ũ` at the quadrature points from the tangent components `v = [a; b]`."
function state_points(m::CGDGV2ShallowWater, v::AbstractVector)
    n = num_dofs(m.base.W)
    a, b = view(v, 1:n), view(v, n+1:2n)
    c = ntuple(k -> m.base.IW * (a .* getindex.(m.t1, k) .+ b .* getindex.(m.t2, k)), 3)
    return [SVector(x, y, z) for (x, y, z) in zip(c...)]
end

"Load `∫ w ⋅ v` of the tangent continuous space for Cartesian vectors `v` at the quadrature points."
function state_load(m::CGDGV2ShallowWater, v::AbstractVector{<:SVector{3}})
    z = ntuple(k -> m.base.IW' * (m.base.weights .* getindex.(v, k)), 3)
    Z = [SVector(x, y, w) for (x, y, w) in zip(z...)]
    return [dot.(m.t1, Z); dot.(m.t2, Z)]
end

"""
Preconditioner of the `h`-weighted mass matrix: the tangent components are turned into Cartesian
nodal vectors, scaled by `1/√h` at the nodes, multiplied componentwise by `M⁻¹` (the factorized mass
matrix of `W`), scaled again and projected back onto the tangent bases (symmetric positive definite).
"""
function state_preconditioner(m::CGDGV2ShallowWater, s::AbstractVector, r::AbstractVector)
    n = num_dofs(m.base.W)
    a, b = view(r, 1:n), view(r, n+1:2n)
    z = ntuple(k -> s .* (m.base.M \ (s .* (a .* getindex.(m.t1, k) .+ b .* getindex.(m.t2, k)))), 3)
    Z = [SVector(x, y, w) for (x, y, w) in zip(z...)]
    return [dot.(m.t1, Z); dot.(m.t2, Z)]
end

"""
Preconditioned conjugate gradients for the `h`-weighted mass matrix `∫ h w ⋅ w'` of the state
velocity; `hq` is the height at the quadrature points, `hnode` at the nodes.
"""
function solve_state_mass(m::CGDGV2ShallowWater, hq::AbstractVector, hnode::AbstractVector, r::AbstractVector;
                          x0=nothing)
    A(x) = state_load(m, hq .* state_points(m, x))
    s = 1 ./ sqrt.(hnode)
    P(x) = state_preconditioner(m, s, x)
    bnorm = norm(r)
    bnorm == 0 && return zero(r)
    x = x0 === nothing ? P(r) : copy(x0)
    res = r .- A(x)
    z = P(res)
    p = copy(z)
    rz = dot(res, z)
    for _ in 1:m.maxiter
        norm(res) <= m.tol * bnorm && return x
        Ap = A(p)
        α = rz / dot(p, Ap)
        x .+= α .* p
        res .-= α .* Ap
        z = P(res)
        rz, rz_old = dot(res, z), rz
        p .= z .+ (rz / rz_old) .* p
    end
    @warn "solve_state_mass: no convergence" norm(res) / bnorm
    return x
end

"""
    initial_state(model::CGDGV2ShallowWater, velocity, height)

L2 projections (with the quadrature of the model) of the Cartesian `velocity(x)` onto the tangent
continuous space and of `height(x)` onto `W`.
"""
function initial_state(m::CGDGV2ShallowWater, velocity, height)
    x = m.base.rhat
    h = m.base.M \ (m.base.IW' * (m.base.weights .* height.(x)))
    v = solve_state_mass(m, ones(length(x)), ones(num_dofs(m.base.W)),
                         state_load(m, [SVector{3, Float64}(velocity(p)) for p in x]))
    return [v; h]
end

"`∫ (r̂ × ∇ψ) ⋅ ũ = ∫ ∇ψ ⋅ (ũ × r̂)` for the state velocity at the points."
curl_load(m::CGDGV2ShallowWater, uq) = m.base.G' * vector_load(m.base, cross.(uq, m.base.rhat))

"Absolute vorticity `ω ∈ W`: `M ω = ∫ ψ f - ∫ (r̂ × ∇ψ) ⋅ ũ`."
absolute_vorticity(m::CGDGV2ShallowWater, y) =
    m.base.M \ (m.base.fload - curl_load(m, state_points(m, y[state_dofs(m)])))

"Relative vorticity `ζ ∈ W`."
relative_vorticity(m::CGDGV2ShallowWater, y) = m.base.M \ (-curl_load(m, state_points(m, y[state_dofs(m)])))

function tendency!(dy::AbstractVector, y::AbstractVector, m::CGDGV2ShallowWater)
    b = m.base
    v, h = view(y, state_dofs(m)), view(y, height_dofs(m))
    w = b.weights
    hq = b.IW * h
    uq = state_points(m, v)
    Fq = hq .* uq
    bF = vector_load(b, Fq)                                 # D F,  F = Π_D(h ũ)
    ω = b.M \ (b.fload - curl_load(m, uq))
    K = b.M \ (b.IW' * (w .* (dot.(uq, uq) ./ 2)))
    gradΦ = point_vectors(b, b.G * (K .+ b.gravity .* h))   # exact, in U
    ωq = b.IW * ω
    τ = m.apvm[]
    if τ > 0                                                # APVM: q* = q - τ ũ ⋅ ∇q, ω* = h q*
        qW = b.M \ (b.IW' * (w .* ωq ./ hq))                 # q = ω/h projected onto W
        ωq = ωq .- τ .* hq .* dot.(uq, point_vectors(b, b.G * qW))
    end
    R = .-ωq .* cross.(b.rhat, Fq) .- hq .* gradΦ
    dv = view(dy, state_dofs(m))
    x0 = all(isfinite, dv) ? Vector(dv) : nothing            # warm start from the previous stage
    dv .= solve_state_mass(m, hq, h, state_load(m, R); x0)
    dy[height_dofs(m)] .= b.M \ (b.G' * bF)
    return dy
end

total_mass(m::CGDGV2ShallowWater, y) = sum(m.base.weights .* (m.base.IW * y[height_dofs(m)]))

"Total energy `∫ h|ũ|²/2 + g h²/2` with the quadrature of the model."
function total_energy(m::CGDGV2ShallowWater, y)
    hq = m.base.IW * y[height_dofs(m)]
    uq = state_points(m, y[state_dofs(m)])
    return sum(m.base.weights .* (hq .* dot.(uq, uq) ./ 2 .+ m.base.gravity .* hq .^ 2 ./ 2))
end

"Potential enstrophy `∫ ω²/(2h)`."
function potential_enstrophy(m::CGDGV2ShallowWater, y)
    hq = m.base.IW * y[height_dofs(m)]
    ωq = m.base.IW * absolute_vorticity(m, y)
    return sum(m.base.weights .* ωq .^ 2 ./ (2 .* hq))
end

center_values(m::CGDGV2ShallowWater, a::AbstractVector) = center_values(m.base, a)

"""
    max_wavenumber(m::CGDGV2ShallowWater; iterations=200)

Square root of the largest eigenvalue of the linear gravity-wave operator of V2 with unit depth,
`M⁻¹ Bᵀ M_t⁻¹ B` with `B h = ∫ w ⋅ ∇h` and the mass matrix `M_t` of the tangent continuous space.
"""
function max_wavenumber(m::CGDGV2ShallowWater; iterations::Integer=200)
    b = m.base
    one, onen = ones(length(b.weights)), ones(num_dofs(b.W))
    x = ones(num_dofs(b.W)) .+ 0.1 .* sin.(1:num_dofs(b.W))
    λ = 0.0
    for _ in 1:iterations
        v = solve_state_mass(m, one, onen, state_load(m, point_vectors(b, b.G * x)))
        y = b.M \ (b.G' * vector_load(b, state_points(m, v)))
        λ = norm(y) / norm(x)
        x = y ./ norm(y)
    end
    return sqrt(λ)
end
