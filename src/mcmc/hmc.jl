abstract type Hamiltonian <: AbstractSampler end
abstract type StaticHamiltonian <: Hamiltonian end
abstract type AdaptiveHamiltonian <: Hamiltonian end
allow_discrete_variables(sampler::Hamiltonian) = false

###
### Sampler states
###

struct HMCState{
    TKernel<:AHMC.HMCKernel,
    THam<:AHMC.Hamiltonian,
    PhType<:AHMC.PhasePoint,
    TAdapt<:AHMC.Adaptation.AbstractAdaptor,
    L<:DynamicPPL.LogDensityFunction,
    S<:NamedTuple,
}
    i::Int
    kernel::TKernel
    hamiltonian::THam
    z::PhType
    adaptor::TAdapt
    # Box `ldf` behind a reference so `HMCState` and `AHMC.Hamiltonian` (whose log-density
    # closures also reference it) stay small when passed and returned by value every step.
    # The reference is never mutated; Gibbs creates a fresh `Ref(new_ldf)` on state update.
    _ldf::Base.RefValue{L}
    # Statistics of the last step, kept so that they survive Gibbs, which drops component
    # transitions (see `gibbs_get_stats`).
    stat::S
end

function HMCState(
    i::Int,
    kernel::AHMC.HMCKernel,
    hamiltonian::AHMC.Hamiltonian,
    z::AHMC.PhasePoint,
    adaptor::AHMC.Adaptation.AbstractAdaptor,
    ldf::DynamicPPL.LogDensityFunction,
    stat::NamedTuple,
)
    return HMCState(i, kernel, hamiltonian, z, adaptor, Ref(ldf), stat)
end

Base.propertynames(::HMCState) = (:i, :kernel, :hamiltonian, :z, :adaptor, :ldf, :stat)
@inline function Base.getproperty(state::HMCState, name::Symbol)
    if name === :ldf
        return getfield(state, :_ldf)[]
    end
    return getfield(state, name)
end

@inline function _ldf_logdensity(ldf_ref::Base.RefValue, x)
    return LogDensityProblems.logdensity(ldf_ref[], x)
end
@inline function _ldf_logdensity_and_gradient(ldf_ref::Base.RefValue, x)
    return LogDensityProblems.logdensity_and_gradient(ldf_ref[], x)
end

###
### Hamiltonian Monte Carlo samplers.
###

"""
    HMC(ϵ::Float64, n_leapfrog::Int; adtype::ADTypes.AbstractADType = AutoForwardDiff())

Hamiltonian Monte Carlo sampler with static trajectory.

# Arguments

- `ϵ`: The leapfrog step size to use.
- `n_leapfrog`: The number of leapfrog steps to use.
- `adtype`: The automatic differentiation (AD) backend.
    If not specified, `ForwardDiff` is used, with its `chunksize` automatically determined.

# Usage

```julia
HMC(0.05, 10)
```

# Tips

If you are receiving gradient errors when using `HMC`, try reducing the leapfrog step size `ϵ`, e.g.

```julia
# Original step size
sample(gdemo([1.5, 2]), HMC(0.1, 10), 1000)

# Reduced step size
sample(gdemo([1.5, 2]), HMC(0.01, 10), 1000)
```
"""
struct HMC{AD,metricT<:AHMC.AbstractMetric} <: StaticHamiltonian
    ϵ::Float64 # leapfrog step size
    n_leapfrog::Int # leapfrog step number
    adtype::AD
end

function HMC(
    ϵ::Float64,
    n_leapfrog::Int,
    ::Type{metricT};
    adtype::ADTypes.AbstractADType=Turing.DEFAULT_ADTYPE,
) where {metricT<:AHMC.AbstractMetric}
    return HMC{typeof(adtype),metricT}(ϵ, n_leapfrog, adtype)
end
function HMC(
    ϵ::Float64,
    n_leapfrog::Int;
    metricT=AHMC.UnitEuclideanMetric,
    adtype::ADTypes.AbstractADType=Turing.DEFAULT_ADTYPE,
)
    return HMC(ϵ, n_leapfrog, metricT; adtype=adtype)
end

Turing.Inference.init_strategy(::Hamiltonian) = DynamicPPL.InitFromUniform()

"""
    sample([rng,] model, sampler::Union{NUTS,HMCDA}, N_or_isdone; kwargs...)

Draw `N` samples from `model` using [`NUTS`](@ref) or [`HMCDA`](@ref), or sample until
`isdone` returns `true`.
For these samplers, `nadapts` controls adaptation rather than `num_warmup`.

# Keyword Arguments

- `nadapts=sampler.n_adapts`: Maximum number of adaptation steps. `-1`, which constructors
    set when not given `n_adapts`, selects `min(1000, N ÷ 2)`, or throws with `isdone`.
    `0` disables adaptation.
    `NUTS(0, δ)` and `HMCDA(0, δ, λ)` never adapt, regardless of `nadapts`.
- `discard_adapt=true`: Whether to discard the first `nadapts` samples.
- `discard_initial=discard_adapt ? nadapts : 0`: Number of initial samples to discard, drawn
    in addition to the `N` returned.

When resuming from `initial_state`, these keywords are ignored: adaptation is disabled and
no samples are discarded.

See [Sampling Options](https://turinglang.org/docs/usage/sampling-options/) for shared keyword arguments.
"""
function AbstractMCMC.sample(
    rng::AbstractRNG,
    model::DynamicPPL.Model,
    sampler::AdaptiveHamiltonian,
    N_or_isdone;
    check_model=true,
    chain_type=DEFAULT_CHAIN_TYPE,
    initial_params=Turing.Inference.init_strategy(sampler),
    initial_state=nothing,
    progress=AbstractMCMC.PROGRESS[],
    nadapts=sampler.n_adapts,
    discard_adapt=true,
    discard_initial=-1,
    verbose=true,
    kwargs...,
)
    check_model && Turing._check_model(model, sampler)
    # The generic `sample` in `abstractmcmc.jl` converts a `NamedTuple`/`Dict` here; this
    # method exists only to resolve `nadapts` and `discard_initial`, so it has to do the same
    # or `NUTS`/`HMCDA` reject an `initial_params` that `HMC` accepts.
    initial_params = Turing._convert_initial_params(initial_params)
    if initial_state === nothing
        # If `nadapts` is `-1`, then the user called a convenience
        # constructor like `NUTS()` or `NUTS(0.65)`,
        # and we should set a default for them.
        if nadapts == -1
            N_or_isdone isa Integer || throw(
                ArgumentError(
                    "without an integer number of samples, $(nameof(typeof(sampler))) needs `nadapts` or the constructor's `n_adapts`",
                ),
            )
            _nadapts = min(1000, N_or_isdone ÷ 2)
        else
            _nadapts = nadapts
        end

        # If `discard_initial` is `-1`, then users did not specify the keyword argument.
        if discard_initial == -1
            _discard_initial = discard_adapt ? _nadapts : 0
        else
            _discard_initial = discard_initial
        end

        chn = mcmcsample_and_bundle(
            rng,
            model,
            sampler,
            N_or_isdone;
            chain_type=chain_type,
            initial_state=initial_state,
            progress=progress,
            nadapts=_nadapts,
            discard_initial=_discard_initial,
            initial_params=initial_params,
            verbose=verbose,
            kwargs...,
        )
        post_sample_hook(chn, sampler; verbose)
        return chn
    else
        chn = mcmcsample_and_bundle(
            rng,
            model,
            sampler,
            N_or_isdone;
            chain_type=chain_type,
            initial_state=initial_state,
            progress=progress,
            nadapts=0,
            discard_adapt=false,
            discard_initial=0,
            initial_params=initial_params,
            verbose=verbose,
            kwargs...,
        )
        post_sample_hook(chn, sampler; verbose)
        return chn
    end
end

function AbstractMCMC.step(
    rng::AbstractRNG,
    model::DynamicPPL.Model,
    spl::Hamiltonian;
    # the initial_params kwarg is always passed on from sample(), cf. DynamicPPL
    # src/sampler.jl, so we don't need to provide a default value here
    initial_params::DynamicPPL.AbstractInitStrategy,
    nadapts=0,
    discard_sample=false,
    verbose::Bool=true,
    fix_transforms::Bool=false,
    kwargs...,
)
    # Create a LogDensityFunction
    ldf = DynamicPPL.LogDensityFunction(
        model,
        DynamicPPL.getlogjoint_internal,
        DynamicPPL.LinkAll();
        adtype=spl.adtype,
        fix_transforms=fix_transforms,
    )
    # And a Hamiltonian
    metricT = getmetricT(spl)
    metric = metricT(LogDensityProblems.dimension(ldf))
    ldf_ref = Ref(ldf)
    lp_func = Base.Fix1(_ldf_logdensity, ldf_ref)
    lp_grad_func = Base.Fix1(_ldf_logdensity_and_gradient, ldf_ref)
    hamiltonian = AHMC.Hamiltonian(metric, lp_func, lp_grad_func)

    # Find initial values
    theta = find_initial_params_ldf(rng, ldf, initial_params)
    z = AHMC.phasepoint(rng, theta, hamiltonian)

    # Find good eps if not provided one
    if iszero(spl.ϵ)
        ϵ = AHMC.find_good_stepsize(rng, hamiltonian, theta)
        verbose && @info "Found initial step size" ϵ
    else
        ϵ = spl.ϵ
    end
    # Generate a kernel and adaptor.
    kernel = make_ahmc_kernel(spl, ϵ)
    adaptor = AHMCAdaptor(spl, hamiltonian.metric, nadapts; ϵ=ϵ)

    transition = if discard_sample
        nothing
    else
        DynamicPPL.ParamsWithStats(theta, ldf, NamedTuple())
    end

    state = HMCState(0, kernel, hamiltonian, z, adaptor, ldf_ref, NamedTuple())

    return transition, state
end

function AbstractMCMC.step(
    rng::Random.AbstractRNG,
    model::DynamicPPL.Model,
    spl::Hamiltonian,
    state::HMCState;
    nadapts=0,
    discard_sample=false,
    kwargs...,
)
    # Get step size
    @debug "current ϵ" getstepsize(spl, state)

    # Compute transition.
    hamiltonian = state.hamiltonian
    z = state.z
    t = AHMC.transition(rng, hamiltonian, state.kernel, z)

    # Adaptation
    i = state.i + 1
    if spl isa AdaptiveHamiltonian
        hamiltonian, kernel, _ = AHMC.adapt!(
            hamiltonian,
            state.kernel,
            state.adaptor,
            i,
            nadapts,
            t.z.θ,
            t.stat.acceptance_rate,
        )
    else
        kernel = state.kernel
    end

    # Compute next transition and state.
    transition = if discard_sample
        nothing
    else
        DynamicPPL.ParamsWithStats(t.z.θ, state.ldf, t.stat)
    end
    newstate = HMCState(
        i, kernel, hamiltonian, t.z, state.adaptor, getfield(state, :_ldf), t.stat
    )

    return transition, newstate
end

"""
    HMCDA(
        n_adapts::Int, δ::Float64, λ::Float64; ϵ::Float64 = 0.0;
        adtype::ADTypes.AbstractADType = AutoForwardDiff(),
    )

Hamiltonian Monte Carlo sampler with Dual Averaging algorithm.

# Usage

```julia
HMCDA(200, 0.65, 0.3)
```

# Arguments

- `n_adapts`: Numbers of samples to use for adaptation.
- `δ`: Target acceptance rate. 65% is often recommended.
- `λ`: Target leapfrog length.
- `ϵ`: Initial step size; 0 means automatically search by Turing.
- `adtype`: The automatic differentiation (AD) backend.
    If not specified, `ForwardDiff` is used, with its `chunksize` automatically determined.

# Reference

For more information, please view the following paper ([arXiv link](https://arxiv.org/abs/1111.4246)):

Hoffman, Matthew D., and Andrew Gelman. "The No-U-turn sampler: adaptively
setting path lengths in Hamiltonian Monte Carlo." Journal of Machine Learning
Research 15, no. 1 (2014): 1593-1623.
"""
struct HMCDA{AD,metricT<:AHMC.AbstractMetric} <: AdaptiveHamiltonian
    n_adapts::Int         # number of samples with adaption for ϵ
    δ::Float64     # target accept rate
    λ::Float64     # target leapfrog length
    ϵ::Float64     # (initial) step size
    adtype::AD
end

function HMCDA(
    n_adapts::Int,
    δ::Float64,
    λ::Float64,
    ϵ::Float64,
    ::Type{metricT};
    adtype::ADTypes.AbstractADType=Turing.DEFAULT_ADTYPE,
) where {metricT<:AHMC.AbstractMetric}
    return HMCDA{typeof(adtype),metricT}(n_adapts, δ, λ, ϵ, adtype)
end

function HMCDA(
    δ::Float64,
    λ::Float64;
    init_ϵ::Float64=0.0,
    metricT=AHMC.UnitEuclideanMetric,
    adtype::ADTypes.AbstractADType=Turing.DEFAULT_ADTYPE,
)
    return HMCDA(-1, δ, λ, init_ϵ, metricT; adtype=adtype)
end

function HMCDA(n_adapts::Int, δ::Float64, λ::Float64, ::Tuple{}; kwargs...)
    return HMCDA(n_adapts, δ, λ; kwargs...)
end

function HMCDA(
    n_adapts::Int,
    δ::Float64,
    λ::Float64;
    init_ϵ::Float64=0.0,
    metricT=AHMC.UnitEuclideanMetric,
    adtype::ADTypes.AbstractADType=Turing.DEFAULT_ADTYPE,
)
    return HMCDA(n_adapts, δ, λ, init_ϵ, metricT; adtype=adtype)
end

"""
    NUTS(n_adapts::Int, δ::Float64; max_depth::Int=10, Δ_max::Float64=1000.0, init_ϵ::Float64=0.0, adtype::ADTypes.AbstractADType=AutoForwardDiff())

No-U-Turn Sampler (NUTS) sampler.

# Usage

```julia
NUTS()            # Use default NUTS configuration.
NUTS(1000, 0.65)  # Use 1000 adaption steps, and target accept ratio 0.65.
```

# Arguments

- `n_adapts::Int`: The number of samples to use with adaptation.
- `δ::Float64`: Target acceptance rate for dual averaging.
- `max_depth::Int`: Maximum doubling tree depth.
- `Δ_max::Float64`: Maximum divergence during doubling tree.
- `init_ϵ::Float64`: Initial step size; 0 means automatically searching using a heuristic procedure.
- `adtype::ADTypes.AbstractADType`: The automatic differentiation (AD) backend.
    If not specified, `ForwardDiff` is used, with its `chunksize` automatically determined.

"""
struct NUTS{AD,metricT<:AHMC.AbstractMetric} <: AdaptiveHamiltonian
    n_adapts::Int         # number of samples with adaption for ϵ
    δ::Float64        # target accept rate
    max_depth::Int         # maximum tree depth
    Δ_max::Float64
    ϵ::Float64     # (initial) step size
    adtype::AD
end

function NUTS(
    n_adapts::Int,
    δ::Float64,
    max_depth::Int,
    Δ_max::Float64,
    ϵ::Float64,
    ::Type{metricT};
    adtype::ADTypes.AbstractADType=Turing.DEFAULT_ADTYPE,
) where {metricT}
    return NUTS{typeof(adtype),metricT}(n_adapts, δ, max_depth, Δ_max, ϵ, adtype)
end

function NUTS(n_adapts::Int, δ::Float64, ::Tuple{}; kwargs...)
    return NUTS(n_adapts, δ; kwargs...)
end

function NUTS(
    n_adapts::Int,
    δ::Float64;
    max_depth::Int=10,
    Δ_max::Float64=1000.0,
    init_ϵ::Float64=0.0,
    metricT=AHMC.DiagEuclideanMetric,
    adtype::ADTypes.AbstractADType=Turing.DEFAULT_ADTYPE,
)
    return NUTS(n_adapts, δ, max_depth, Δ_max, init_ϵ, metricT; adtype=adtype)
end

function NUTS(
    δ::Float64;
    max_depth::Int=10,
    Δ_max::Float64=1000.0,
    init_ϵ::Float64=0.0,
    metricT=AHMC.DiagEuclideanMetric,
    adtype::ADTypes.AbstractADType=Turing.DEFAULT_ADTYPE,
)
    return NUTS(-1, δ, max_depth, Δ_max, init_ϵ, metricT; adtype=adtype)
end

function NUTS(; kwargs...)
    return NUTS(-1, 0.65; kwargs...)
end

for alg in (:HMC, :HMCDA, :NUTS)
    @eval getmetricT(::$alg{<:Any,metricT}) where {metricT} = metricT
end

#####
##### HMC core functions
#####

getstepsize(sampler::Hamiltonian, state) = sampler.ϵ
getstepsize(::AdaptiveHamiltonian, state) = AHMC.getϵ(state.adaptor)
function getstepsize(
    ::AdaptiveHamiltonian, state::HMCState{TKernel,THam,PhType,AHMC.Adaptation.NoAdaptation}
) where {TKernel,THam,PhType}
    return state.kernel.τ.integrator.ϵ
end

gen_metric(dim::Int, ::Hamiltonian, state) = AHMC.UnitEuclideanMetric(dim)
function gen_metric(::Int, ::AdaptiveHamiltonian, state)
    return AHMC.renew(state.hamiltonian.metric, AHMC.getM⁻¹(state.adaptor.pc))
end
# `n_adapts = 0` asks an adaptive sampler not to adapt, which `AHMCAdaptor` honours with
# `NoAdaptation`. There is then no preconditioner to renew a metric from, so it is built at the
# current dimension in the sampler's own metric type, exactly as for a `StaticHamiltonian`.
# Without this, any Gibbs use of `NUTS(0, δ)` or `HMCDA(0, δ, λ)` failed on the first state
# update with `FieldError: NoAdaptation has no field pc`, while the same sampler used on its
# own worked (Turing.jl#2400).
function gen_metric(
    dim::Int,
    spl::AdaptiveHamiltonian,
    ::HMCState{TKernel,THam,PhType,AHMC.Adaptation.NoAdaptation},
) where {TKernel,THam,PhType}
    return getmetricT(spl)(dim)
end

function make_ahmc_kernel(alg::HMC, ϵ)
    return AHMC.HMCKernel(
        AHMC.Trajectory{AHMC.EndPointTS}(AHMC.Leapfrog(ϵ), AHMC.FixedNSteps(alg.n_leapfrog))
    )
end
function make_ahmc_kernel(alg::HMCDA, ϵ)
    return AHMC.HMCKernel(
        AHMC.Trajectory{AHMC.EndPointTS}(AHMC.Leapfrog(ϵ), AHMC.FixedIntegrationTime(alg.λ))
    )
end
function make_ahmc_kernel(alg::NUTS, ϵ)
    return AHMC.HMCKernel(
        AHMC.Trajectory{AHMC.MultinomialTS}(
            AHMC.Leapfrog(ϵ), AHMC.GeneralisedNoUTurn(alg.max_depth, alg.Δ_max)
        ),
    )
end

####
#### Default HMC stepsize and mass matrix adaptor
####

function AHMCAdaptor(
    alg::AdaptiveHamiltonian, metric::AHMC.AbstractMetric, nadapts::Int; ϵ=alg.ϵ
)
    pc = AHMC.MassMatrixAdaptor(metric)
    da = AHMC.StepSizeAdaptor(alg.δ, ϵ)

    iszero(alg.n_adapts) && return AHMC.Adaptation.NoAdaptation()
    adaptor = AHMC.StanHMCAdaptor(pc, da)
    AHMC.initialize!(adaptor, nadapts)
    return adaptor
end

function AHMCAdaptor(::Hamiltonian, ::AHMC.AbstractMetric, nadapts::Int; kwargs...)
    return AHMC.Adaptation.NoAdaptation()
end

function warn_divergences(output::SamplingOutput, ::Union{HMC,NUTS,HMCDA}; verbose::Bool)
    verbose || return nothing
    for draws in eachcol(output.samples)
        n_divergent = count(draw -> get(draw.stats, :numerical_error, false), draws)
        if n_divergent > 0
            @warn "There were $n_divergent divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`."
        end
    end
    return nothing
end

####
#### Gibbs interface
####

function gibbs_get_parameter_values(state::HMCState)
    # In general this needs reevaluation (unless the LDF has all fixed transforms --
    # DynamicPPL handles this.)
    pws = DynamicPPL.ParamsWithStats(
        state.z.θ, state.ldf; include_log_probs=false, include_colon_eq=false
    )
    return pws.params
end

gibbs_get_stats(state::HMCState) = state.stat

function gibbs_update_state!!(
    spl::Hamiltonian,
    state::HMCState,
    model::DynamicPPL.Model,
    global_vals::DynamicPPL.VarNamedTuple,
)
    # Construct a new LDF with the newly conditioned `model` (not `state.ldf.model`, which
    # contains stale conditioned values) and recompute the vectorised params.
    new_ldf, new_params, _ = gibbs_recompute_ldf_and_params(state.ldf, model, global_vals)
    # Update the Hamiltonian (because that depends on the LDF).
    metric = gen_metric(LogDensityProblems.dimension(new_ldf), spl, state)
    new_ldf_ref = Ref(new_ldf)
    lp_func = Base.Fix1(_ldf_logdensity, new_ldf_ref)
    lp_grad_func = Base.Fix1(_ldf_logdensity_and_gradient, new_ldf_ref)
    new_hamiltonian = AHMC.Hamiltonian(metric, lp_func, lp_grad_func)
    # We also need to update the position variables in the PhasePoint. Writing into a copy
    # keeps the cached `ℓπ` and gradient at the previous conditioning's values, which is safe
    # only because `AHMC.transition` rebuilds the phasepoint from `new_hamiltonian` before
    # using it, under `FullMomentumRefreshment`; a kernel that trusted the incoming `z.ℓπ`
    # would start from a log-density computed under the old conditioning. It also cannot
    # absorb a change of length, so a block whose dimension moved gets one built from scratch
    # instead, correct by construction at the cost of one gradient.
    new_z = if length(new_params) == length(state.z.θ)
        z = deepcopy(state.z)
        z.θ .= new_params
        z
    else
        AHMC.phasepoint(new_hamiltonian, new_params, zero(new_params))
    end
    return HMCState(
        state.i,
        state.kernel,
        new_hamiltonian,
        new_z,
        state.adaptor,
        new_ldf_ref,
        state.stat,
    )
end

# A `StaticHamiltonian` can take its block at a new shape with no special handling: the layout
# is rebuilt from the current values either way, `gen_metric` builds its metric at the current
# dimension, and the phasepoint above is rebuilt when the length moved. An
# `AdaptiveHamiltonian` deliberately has no such method -- `gen_metric` renews its metric from
# `state.adaptor`, whose mass matrix is sized for the shape it adapted to, and resetting the
# adaptation mid-chain is the user's call rather than a detail of conditioning.
function gibbs_update_state!!(
    spl::StaticHamiltonian,
    state::HMCState,
    model::DynamicPPL.Model,
    global_vals::DynamicPPL.VarNamedTuple,
    ::ReshapedBlock,
)
    return gibbs_update_state!!(spl, state, model, global_vals)
end

# The property is really "nothing this state carries is sized for the block", which also holds
# for an `AdaptiveHamiltonian` asked not to adapt: `NoAdaptation` has no mass matrix to be
# stale, and `gen_metric` builds one at the current dimension for it. Declaring the capability
# on `StaticHamiltonian` alone refused `NUTS(0, δ)` and `HMCDA(0, δ, λ)` a block they can take.
function gibbs_update_state!!(
    spl::AdaptiveHamiltonian,
    state::HMCState{TKernel,THam,PhType,AHMC.Adaptation.NoAdaptation},
    model::DynamicPPL.Model,
    global_vals::DynamicPPL.VarNamedTuple,
    ::ReshapedBlock,
) where {TKernel,THam,PhType}
    return gibbs_update_state!!(spl, state, model, global_vals)
end
