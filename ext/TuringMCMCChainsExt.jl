module TuringMCMCChainsExt

using Turing: AbstractMCMC, DynamicPPL
using Turing.Inference: AbstractPPL, SMC
using MCMCChains: MCMCChains

import Turing.Inference: bundle_output

if isdefined(MCMCChains, :SamplingOutputChains)
    function bundle_output(
        output::AbstractMCMC.SamplingOutput,
        model,
        sampler,
        state,
        ::Type{MCMCChains.SamplingOutputChains};
        kwargs...,
    )
        return MCMCChains.SamplingOutputChains(output)
    end
end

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

end
