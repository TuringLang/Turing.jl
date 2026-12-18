module Inference

using DynamicPPL:
    DynamicPPL,
    @model,
    VarInfo,
    LogDensityFunction,
    AbstractVarInfo,
    setindex!!,
    push!!,
    setlogp!!,
    getlogjoint,
    getlogjoint_internal,
    VarName,
    getsym,
    Model,
    DefaultContext
using Distributions, Libtask, Bijectors
using FlexiChains: FlexiChains, VNChain
using LinearAlgebra
using ..Turing: Turing
using StatsFuns: logsumexp
using Random: AbstractRNG
using AbstractMCMC: AbstractModel, AbstractSampler, SamplingOutput
using DocStringExtensions: FIELDS, TYPEDEF, TYPEDFIELDS
using DataStructures: OrderedSet, OrderedDict

import ADTypes
import AbstractMCMC
import AbstractPPL
import AdvancedHMC
const AHMC = AdvancedHMC
import AdvancedMH
const AMH = AdvancedMH
import EllipticalSliceSampling
import LogDensityProblems
import Random
import StatsBase: predict

export Hamiltonian,
    StaticHamiltonian,
    AdaptiveHamiltonian,
    MH,
    ESS,
    Emcee,
    Gibbs,
    GibbsConditional,
    HMC,
    HMCDA,
    NUTS,
    SMC,
    CSMC,
    PG,
    RepeatSampler,
    Prior,
    externalsampler,
    allow_discrete_variables,
    init_strategy,
    loadstate

const DEFAULT_CHAIN_TYPE = VNChain

"""
    Turing.loadstate(chain::FlexiChain{<:VarName})

Extracts the last sampler state from a `FlexiChain`. This is the same function as 
[`FlexiChains.last_sampler_state`](@ref).

$(FlexiChains._INITIAL_STATE_DOCSTRING)
"""
function loadstate(chain::VNChain)
    return FlexiChains.last_sampler_state(chain)
end

"""
    loadstate(chain::AbstractMCMC.AbstractChains)

Load the final state of the sampler from a chain that stores it in
`chain.info[:samplerstate]`, such as an `MCMCChains.Chains`.

To save the final state of the sampler, you must use `sample(...; save_state=true)`. If this
argument was not used during sampling, calling `loadstate` will throw an error.
"""
function loadstate(chain::AbstractMCMC.AbstractChains)
    # Unsupported without `info` (as for `SamplingOutput`): throw as if no method matched.
    hasproperty(chain, :info) || throw(MethodError(loadstate, (chain,)))
    if !haskey(chain.info, :samplerstate)
        throw(
            ArgumentError(
                "the chain object does not contain the final state of the sampler; to save the final state you must sample with `save_state=true`",
            ),
        )
    end
    return chain.info[:samplerstate]
end

include("abstractmcmc.jl")
include("repeat_sampler.jl")
include("external_sampler.jl")

# Directly overload the constructor of `AbstractMCMC.ParamsWithStats` so that we don't
# hit the default method, which uses `getparams(state)` and `getstats(state)`. For Turing's
# MCMC samplers, the state might contain results that are in linked space. Using the
# outputs of the transition here ensures that parameters and logprobs are provided in
# user space (similar to chains output).
function AbstractMCMC.ParamsWithStats(
    model,
    sampler,
    transition::DynamicPPL.ParamsWithStats,
    state;
    params::Bool=true,
    stats::Bool=false,
    extras::Bool=false,
)
    p = params ? [string(k) => v for (k, v) in pairs(transition.params)] : nothing
    s = stats ? transition.stats : NamedTuple()
    e = extras ? NamedTuple() : NamedTuple()
    return AbstractMCMC.ParamsWithStats(p, s, e)
end

#######################################
# Concrete algorithm implementations. #
#######################################

include("ess.jl")
include("hmc.jl")
include("mh.jl")
include("is.jl")
include("particle_mcmc.jl")
include("emcee.jl")
include("prior.jl")

include("gibbs.jl")
include("gibbs_conditional.jl")

end # module
