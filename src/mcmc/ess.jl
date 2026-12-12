"""
    ESS

Elliptical slice sampling algorithm.

Every variable `ESS` samples must have a Gaussian prior (`Normal`, `NormalCanon` or an
`AbstractMvNormal`), given the values of the variables before it. Such a prior may depend on
other variables, including ones `ESS` samples in the same block.

# Examples
```jldoctest; setup = :(Random.seed!(1))
julia> @model function gdemo(x)
           m ~ Normal()
           x ~ Normal(m, 0.5)
       end
gdemo (generic function with 2 methods)

julia> sample(gdemo(1.0), ESS(), 1_000) |> mean
Mean

│ Row │ parameters │ mean     │
│     │ Symbol     │ Float64  │
├─────┼────────────┼──────────┤
│ 1   │ m          │ 0.824853 │
```
"""
struct ESS <: AbstractSampler end

# ESS runs in whitened coordinates `z`, whose prior is a standard normal. The parameters are
# rebuilt from `z` in evaluation order, each as `mean(dist) + L * z` with `dist` its prior given
# the values set so far and `L` the Cholesky factor of `cov(dist)`. The prior over the
# parameters is then the pushforward of the standard normal whatever the dependence between
# them, so no prior mean has to be computed: the ellipse is centred on `z = 0`.
#
# Centring the ellipse on each variable's own prior mean instead is only correct when no prior
# depends on another variable in the block: for `m ~ Normal(); x ~ Normal(m, 1)` it centred `x`
# on `m` rather than on the joint prior mean `0`, and the chain converged to the wrong posterior.
# With no such dependence `x = mean + L * z` is a fixed affine map, so the two agree.
struct TuringESSState{
    L<:DynamicPPL.LogDensityFunction,
    P<:AbstractVector{<:Real},
    Z<:AbstractVector{<:Real},
    R<:Real,
}
    ldf::L
    params::P
    whitened::Z
    loglikelihood::R
end

# always accept in the first step
function AbstractMCMC.step(
    rng::AbstractRNG,
    model::DynamicPPL.Model,
    ::ESS;
    discard_sample=false,
    initial_params,
    kwargs...,
)
    # The LogDensityFunction is only used for its layout of the parameter vector.
    # Note that this costs one model evaluation (fine since it's only in the first step)
    loglike_ldf = DynamicPPL.LogDensityFunction(
        model, DynamicPPL.getloglikelihood, DynamicPPL.UnlinkAll()
    )

    # Run the model using the specified initialisation strategy and extract all necessary
    # information.
    accs = DynamicPPL.OnlyAccsVarInfo(
        # no transforms so no need for LogJacobianAccumulator
        DynamicPPL.LogPriorAccumulator(),
        DynamicPPL.LogLikelihoodAccumulator(),
        DynamicPPL.VectorParamAccumulator(loglike_ldf),
        DynamicPPL.PriorDistributionAccumulator(),
        DynamicPPL.RawValueAccumulator(true),  # for ParamsWithStats later
    )
    _, accs = DynamicPPL.init!!(rng, model, accs, initial_params, DynamicPPL.UnlinkAll())

    priors = DynamicPPL.get_priors(accs)
    vector_params = DynamicPPL.get_vector_params(accs)
    loglike = DynamicPPL.getloglikelihood(accs)

    # Check that priors are all Gaussian
    for dist in values(priors)
        EllipticalSliceSampling.isgaussian(typeof(dist)) ||
            error("ESS only supports Gaussian prior distributions")
    end

    transition = discard_sample ? nothing : DynamicPPL.ParamsWithStats(accs)
    whitened = whiten(loglike_ldf, priors, vector_params)
    state = TuringESSState(loglike_ldf, vector_params, whitened, loglike)
    return transition, state
end

function AbstractMCMC.step(
    rng::AbstractRNG,
    model::DynamicPPL.Model,
    ::ESS,
    state::TuringESSState;
    discard_sample=false,
    kwargs...,
)
    # define previous sampler state
    # (do not use cache to avoid in-place sampling from prior)
    wrapped_state = EllipticalSliceSampling.ESSState(
        state.whitened, state.loglikelihood, nothing
    )

    # compute next state
    likelihood = ESSLikelihood(model, state)
    whitened, new_wrapped_state = AbstractMCMC.step(
        rng,
        EllipticalSliceSampling.ESSModel(ESSPrior(state.whitened), likelihood),
        EllipticalSliceSampling.ESS(),
        wrapped_state,
    )
    # The sampler returns the last proposal it evaluated, so its parameters are already known.
    params = if likelihood.last_whitened[] == whitened
        likelihood.last_params[]
    else
        last(unwhiten(model, state.ldf, whitened))
    end

    transition = discard_sample ? nothing : DynamicPPL.ParamsWithStats(params, state.ldf)
    new_state = TuringESSState(
        state.ldf, params, copy(whitened), new_wrapped_state.loglikelihood
    )
    return transition, new_state
end

"""
    InitFromWhitened(whitened, ldf)

Set each variable to `mean(dist) + L * z`, where `dist` is its prior given the variables set
before it, `L` the Cholesky factor of `cov(dist)` and `z` its part of `whitened` in the layout
of `ldf`.
"""
struct InitFromWhitened{Z<:AbstractVector{<:Real},L<:DynamicPPL.LogDensityFunction} <:
       DynamicPPL.AbstractInitStrategy
    whitened::Z
    ldf::L
end
function DynamicPPL.init(
    ::Random.AbstractRNG, vn::VarName, dist::Distribution, init::InitFromWhitened
)
    range = DynamicPPL.get_range_and_transform(init.ldf, vn).range
    value = _unwhiten(dist, view(init.whitened, range))
    return DynamicPPL.TransformedValue(value, DynamicPPL.NoTransform())
end

function _unwhiten(dist::UnivariateDistribution, z::AbstractVector)
    return mean(dist) + std(dist) * only(z)
end
function _unwhiten(dist::AbstractMvNormal, z::AbstractVector)
    return mean(dist) + _cholesky_lower(dist) * z
end
function _whiten(dist::UnivariateDistribution, x::AbstractVector)
    return (only(x) - mean(dist)) / std(dist)
end
function _whiten(dist::AbstractMvNormal, x::AbstractVector)
    return _cholesky_lower(dist) \ (x - mean(dist))
end

# `MvNormal` keeps the factorisation of its covariance, so this reuses it.
_cholesky_lower(dist::MvNormal) = cholesky(dist.Σ).L
_cholesky_lower(dist::AbstractMvNormal) = cholesky(Symmetric(cov(dist))).L

"""
    unwhiten(model, ldf, whitened)

Run `model` with its parameters rebuilt from `whitened`, and return the log-likelihood and the
parameters in the layout of `ldf`.
"""
function unwhiten(
    model::DynamicPPL.Model, ldf::DynamicPPL.LogDensityFunction, whitened::AbstractVector
)
    accs = DynamicPPL.OnlyAccsVarInfo(
        DynamicPPL.LogLikelihoodAccumulator(), DynamicPPL.VectorParamAccumulator(ldf)
    )
    # `InitFromWhitened` draws nothing, so any RNG will do.
    _, accs = DynamicPPL.init!!(
        Random.default_rng(),
        model,
        accs,
        InitFromWhitened(whitened, ldf),
        DynamicPPL.UnlinkAll(),
    )
    return DynamicPPL.getloglikelihood(accs), DynamicPPL.get_vector_params(accs)
end

"""
    whiten(ldf, priors, params)

The whitened coordinates of `params`, given each variable's prior at those values.
"""
function whiten(
    ldf::DynamicPPL.LogDensityFunction,
    priors::DynamicPPL.VarNamedTuple,
    params::AbstractVector{<:Real},
)
    whitened = fill(NaN, LogDensityProblems.dimension(ldf))
    for (vn, dist) in pairs(priors)
        range = DynamicPPL.get_range_and_transform(ldf, vn).range
        whitened[range] .= _whiten(dist, view(params, range))
    end
    if any(isnan, whitened)
        error(
            "Some whitened coordinates were not filled in. This is likely a bug in Turing.jl, please report it.",
        )
    end
    return whitened
end

# Prior distribution of the whitened coordinates: a standard normal.
struct ESSPrior{T<:AbstractVector{<:Real}}
    # only used for its length and element type
    whitened::T
end

EllipticalSliceSampling.isgaussian(::Type{<:ESSPrior}) = true

# Only define out-of-place sampling
function Base.rand(rng::Random.AbstractRNG, p::ESSPrior)
    return randn(rng, eltype(p.whitened), length(p.whitened))
end

Distributions.mean(p::ESSPrior) = zero(p.whitened)

# Evaluate log-likelihood of proposals. We need this struct because
# EllipticalSliceSampling.jl expects a callable struct / a function as its
# likelihood. It keeps the parameters of the last proposal, which is the one the sampler
# accepts, to spare evaluating the model once more.
struct ESSLikelihood{M<:DynamicPPL.Model,L<:DynamicPPL.LogDensityFunction,Z,P}
    model::M
    ldf::L
    last_whitened::Base.RefValue{Z}
    last_params::Base.RefValue{P}
end
function ESSLikelihood(model::DynamicPPL.Model, state::TuringESSState)
    return ESSLikelihood(
        model, state.ldf, Ref(similar(state.whitened, 0)), Ref(state.params)
    )
end

function (ℓ::ESSLikelihood)(whitened::AbstractVector)
    loglike, params = unwhiten(ℓ.model, ℓ.ldf, whitened)
    # The sampler may update `whitened` in place for the next proposal.
    ℓ.last_whitened[] = copy(whitened)
    ℓ.last_params[] = params
    return loglike
end

# Needed for method ambiguity resolution, even though this method is never going to be
# called in practice. This just shuts Aqua up.
# TODO(penelopeysm): Remove this when the default `step(rng, ::DynamicPPL.Model,
# ::AbstractSampler) method in `src/mcmc/abstractmcmc.jl` is removed.
function AbstractMCMC.step(
    rng::AbstractRNG,
    model::DynamicPPL.Model,
    sampler::EllipticalSliceSampling.ESS;
    kwargs...,
)
    return error(
        "This method is not implemented! If you want to use the ESS sampler in Turing.jl, please use `Turing.ESS()` instead. If you want the default behaviour in EllipticalSliceSampling.jl, wrap your model in a different subtype of `AbstractMCMC.AbstractModel`, and then implement the necessary EllipticalSliceSampling.jl methods on it.",
    )
end

####
#### Gibbs interface
####

function gibbs_get_parameter_values(state::TuringESSState)
    pws = DynamicPPL.ParamsWithStats(
        state.params, state.ldf; include_log_probs=false, include_colon_eq=false
    )
    return pws.params
end

function gibbs_update_state!!(
    ::ESS,
    state::TuringESSState,
    model::DynamicPPL.Model,
    global_vals::DynamicPPL.VarNamedTuple,
)
    # Another component can change the parameters of this block's conditional priors, and so
    # the whitened coordinates of the block's current values.
    new_ldf, new_params, accs = gibbs_recompute_ldf_and_params(
        state.ldf,
        model,
        global_vals,
        (DynamicPPL.LogLikelihoodAccumulator(), DynamicPPL.PriorDistributionAccumulator()),
    )
    new_loglike = DynamicPPL.getloglikelihood(accs)
    new_whitened = whiten(new_ldf, DynamicPPL.get_priors(accs), new_params)
    return TuringESSState(new_ldf, new_params, new_whitened, new_loglike)
end
