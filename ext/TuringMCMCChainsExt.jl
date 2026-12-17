module TuringMCMCChainsExt

using Turing: AbstractMCMC, DynamicPPL
using Turing.Inference: AbstractPPL, HMC, NUTS, HMCDA, SMC
using MCMCChains: MCMCChains

import Turing.Inference: bundle_output, post_sample_hook

# TODO: remove this extension once DynamicPPL's `bundle_samples` for `MCMCChains.Chains`
# splits array-valued statistics without colliding with parameter names.
function bundle_output(
    output::AbstractMCMC.SamplingOutput,
    model,
    spl::SMC,
    state,
    chain_type::Type{MCMCChains.Chains};
    kwargs...,
)
    # `from_samples` stores array statistics as `missing`; SMC needs one ESS column per step.
    samples = map(output.samples) do draw
        leaves = AbstractPPL.varname_and_value_leaves(draw.stats)
        return DynamicPPL.ParamsWithStats(
            draw.params, (; (Symbol(vn) => v for (vn, v) in leaves)...)
        )
    end
    flat = AbstractMCMC.SamplingOutput(samples)
    return @invoke bundle_output(
        flat::AbstractMCMC.SamplingOutput,
        model,
        spl::AbstractMCMC.AbstractSampler,
        state,
        chain_type;
        kwargs...,
    )
end

"""
    post_sample_hook(chain::MCMCChains.Chains, sampler::Union{HMC,NUTS,HMCDA}; kwargs...)

Emit a warning message if there are divergent transitions in the chain.
"""
function post_sample_hook(
    chain::MCMCChains.Chains, ::Union{HMC,NUTS,HMCDA}; verbose::Bool=true, kwargs...
)
    n_divergent = round(Int, sum(skipmissing(vec(chain[:numerical_error]))))
    if verbose && n_divergent > 0
        @warn "There were $n_divergent divergent transitions. Consider reparameterising your model or using a smaller step size. For adaptive samplers such as NUTS and HMCDA, consider increasing `target_accept`."
    end
    return nothing
end

end
