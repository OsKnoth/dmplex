# Variant V2 of the staggered CG-DG schemes of Dumbser (arXiv:2612.09711) for the nonlinear rotating
# shallow-water equations on the sphere in conservation form (his Section 3.3.2 for the weakly
# compressible Euler equations): continuous state momentum and height of order N+1, DG flux momentum of
# order N. Theory: docs/notes/cgdg_shallow_water.tex, chapter V2c.

"""
    CGDGV2ConservativeShallowWater(dm, N; gravity=1, coriolis=x -> 2x[3], degree=3N + 3)

Nonlinear rotating shallow-water equations in conservation form with variant V2 of Dumbser (2026): the
height `h` and the **state momentum** `m̃` lie in the continuous space `W = Lagrange(N + 1)` (`m̃` with two
tangent components per node, as the state velocity of [`CGDGV2ShallowWater`](@ref)), the state velocity
`ṽ` is defined by its nodal values `ṽ_p = m̃_p / h_p`, and the **flux momentum** `m = Π_D m̃` lies in the
covariant DG space `U` of order `N`. Each Cartesian component `k` of the momentum equation is tested with
the scalar functions `ψ_p` (skew-symmetric form of Temam plus the divergence term of the compressible case,
Dumbser's (41)), and the nodal tendencies are projected onto the tangent planes of the nodes:

    M ṁ̃_k = ½ ∫ (m ⋅ ∇ψ) ṽ_k - ½ ∫ ψ (m ⋅ ∇ṽ_k) + ½ ∫ ψ ṽ_k ḣ - ∫ ψ (f r̂ × m̃ + g h ∇h)_k,
    M ḣ = ∫ ∇ψ ⋅ m = Gᵀ D m,

where `-ḣ = ∇ₕ⋅m` is the discrete divergence of the flux momentum and `∇h = G h` is exact. The mass matrix
is the constant `M` of `W` (Cholesky); no edge terms, no Riemann solver and no dissipation. Mass is
conserved exactly. The state vector is `[a; b; h]` (tangent components of `m̃` at the nodes, then `h`).
"""
struct CGDGV2ConservativeShallowWater
    v2::CGDGV2ShallowWater       # nodes, tangent bases, and the V1 spaces in v2.base
    fq::Vector{Float64}
end

function CGDGV2ConservativeShallowWater(dm::Plex, N::Integer; gravity::Real=1.0, coriolis=x -> 2x[3],
                                        degree::Integer=3N + 3)
    v2 = CGDGV2ShallowWater(dm, N; gravity, coriolis, degree)
    return CGDGV2ConservativeShallowWater(v2, coriolis.(v2.base.rhat))
end

state_dofs(m::CGDGV2ConservativeShallowWater) = state_dofs(m.v2)
height_dofs(m::CGDGV2ConservativeShallowWater) = height_dofs(m.v2)
max_wavenumber(m::CGDGV2ConservativeShallowWater; kw...) = max_wavenumber(m.v2; kw...)
center_values(m::CGDGV2ConservativeShallowWater, a) = center_values(m.v2, a)
total_mass(m::CGDGV2ConservativeShallowWater, y) = total_mass(m.v2, y)

"Nodal Cartesian vectors from the tangent components `[a; b]`."
function nodal_vectors(v2::CGDGV2ShallowWater, s::AbstractVector)
    n = length(v2.nodes)
    return [s[p] * v2.t1[p] + s[n+p] * v2.t2[p] for p in 1:n]
end

"State `[a; b; h]`: `h` the L2 projection, `m̃` the L2 projection of `h u` per Cartesian component, projected onto the nodal tangent planes."
function initial_state(m::CGDGV2ConservativeShallowWater, velocity, height)
    b = m.v2.base
    h = b.M \ (b.IW' * (b.weights .* height.(b.rhat)))
    hq = b.IW * h
    u = [SVector{3, Float64}(velocity(p)) for p in b.rhat]
    c = ntuple(k -> b.M \ (b.IW' * (b.weights .* hq .* getindex.(u, k))), 3)
    mn = [SVector(c[1][p], c[2][p], c[3][p]) for p in eachindex(h)]
    return [dot.(mn, m.v2.t1); dot.(mn, m.v2.t2); h]
end

"Velocity state `[ṽ; h]` (nodal `m̃_p / h_p`) of the vector-invariant V2 (for vorticity diagnostics)."
function velocity_state(m::CGDGV2ConservativeShallowWater, y)
    n = length(m.v2.nodes)
    h = y[height_dofs(m)]
    return [y[1:n] ./ h; y[n+1:2n] ./ h; h]
end

absolute_vorticity(m::CGDGV2ConservativeShallowWater, y) = absolute_vorticity(m.v2, velocity_state(m, y))
relative_vorticity(m::CGDGV2ConservativeShallowWater, y) = relative_vorticity(m.v2, velocity_state(m, y))
potential_enstrophy(m::CGDGV2ConservativeShallowWater, y) = potential_enstrophy(m.v2, velocity_state(m, y))

"Total energy `∫ |m̃|²/(2h) + g h²/2` with the quadrature of the model."
function total_energy(m::CGDGV2ConservativeShallowWater, y)
    b = m.v2.base
    hq = b.IW * y[height_dofs(m)]
    mq = state_points(m.v2, y[state_dofs(m)])
    return sum(b.weights .* (dot.(mq, mq) ./ (2 .* hq) .+ b.gravity .* hq .^ 2 ./ 2))
end

function tendency!(dy::AbstractVector, y::AbstractVector, m::CGDGV2ConservativeShallowWater)
    v2 = m.v2
    b = v2.base
    n = length(v2.nodes)
    s, h = view(y, state_dofs(m)), view(y, height_dofs(m))
    w = b.weights
    hq = b.IW * h
    m̃q = state_points(v2, s)                                   # state momentum at the points
    mD = b.D \ vector_load(b, m̃q)                              # flux momentum Π_D m̃
    mq = point_vectors(b, mD)
    hdot = b.M \ (b.G' * (b.Dmat * mD))
    hdotq = b.IW * hdot
    ṽ = nodal_vectors(v2, s) ./ h                               # nodal state velocity
    force = .-m.fq .* cross.(b.rhat, m̃q) .- b.gravity .* hq .* point_vectors(b, b.G * h)
    T = ntuple(3) do k
        vk = getindex.(ṽ, k)
        vkq = b.IW * vk
        r = (b.G' * vector_load(b, mq .* vkq)) ./ 2 .-
            (b.IW' * (w .* dot.(mq, point_vectors(b, b.G * vk)))) ./ 2 .+
            (b.IW' * (w .* vkq .* hdotq)) ./ 2 .+
            b.IW' * (w .* getindex.(force, k))
        b.M \ r
    end
    Tn = [SVector(T[1][p], T[2][p], T[3][p]) for p in 1:n]
    dy[1:n] .= dot.(Tn, v2.t1)
    dy[n+1:2n] .= dot.(Tn, v2.t2)
    dy[height_dofs(m)] .= hdot
    return dy
end
