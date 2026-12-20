# Test sampling with each `chain_type`.
module TuringChainsTests

using ..NumericalTests: draws_of
using AbstractMCMC: AbstractMCMC
using DynamicPPL
using InferenceObjects: InferenceData
using MCMCChains: MCMCChains
using Random: Random, Xoshiro
using Test
using Turing

Turing.setprogress!(false)

# This sampler does nothing (it just stays at the existing state)
struct StaticSampler{H} <: AbstractMCMC.AbstractSampler
    hook::H
end
StaticSampler() = StaticSampler(nothing)
function AbstractMCMC.step(
    rng::Random.AbstractRNG,
    model::DynamicPPL.Model,
    ::StaticSampler;
    initial_params::DynamicPPL.AbstractInitStrategy,
    kwargs...,
)
    # generate raw values according to requested initialisation strategy
    vi = DynamicPPL.OnlyAccsVarInfo((DynamicPPL.RawValueAccumulator(false),))
    vi = last(DynamicPPL.init!!(rng, model, vi, initial_params, DynamicPPL.UnlinkAll()))
    vnt = DynamicPPL.get_raw_values(vi)
    return DynamicPPL.ParamsWithStats(vnt, (;)), vnt
end
function AbstractMCMC.step(
    rng::Random.AbstractRNG,
    model::DynamicPPL.Model,
    ::StaticSampler,
    vnt::DynamicPPL.VarNamedTuple;
    kwargs...,
)
    return DynamicPPL.ParamsWithStats(vnt, (;)), vnt
end

function Turing.Inference.post_sample_hook(
    chain::Union{MCMCChains.Chains,AbstractMCMC.SamplingOutput},
    sampler::StaticSampler;
    kwargs...,
)
    sampler.hook === nothing || (sampler.hook[] = chain)
    return nothing
end

function mcmc_values(chain::MCMCChains.Chains, name::Symbol)
    return reshape(Array(chain[name]), size(chain, 1), size(chain, 3))
end

@testset verbose = true "chains.jl" begin
    @testset "post_sample_hook receives the returned chain" begin
        @model hook_model() = x ~ Normal()
        for chain_type in (MCMCChains.Chains, AbstractMCMC.SamplingOutput)
            for args in ((3,), (MCMCSerial(), 3, 2))
                hook = Ref{Any}()
                chain = sample(hook_model(), StaticSampler(hook), args...; chain_type)
                @test hook[] === chain
            end
        end
    end

    @testset "basic sampling" begin
        @model function demomodel(x)
            m ~ Normal(0, 1.0)
            x ~ Normal(m, 1.0)
            return nothing
        end
        model = demomodel(1.5)

        @testset "single-chain sampling" begin
            @testset "MCMCChains" begin
                chn = sample(
                    model, NUTS(), 100; chain_type=MCMCChains.Chains, verbose=false
                )
                @test chn isa MCMCChains.Chains
                @test size(chn)[1] == 100
                @test size(chn)[3] == 1
            end
        end

        @testset "multi-chain sampling" begin
            @testset "MCMCChains" begin
                chn = sample(
                    model,
                    NUTS(),
                    MCMCSerial(),
                    100,
                    3;
                    chain_type=MCMCChains.Chains,
                    verbose=false,
                )
                @test chn isa MCMCChains.Chains
                @test size(chn)[1] == 100
                @test size(chn)[3] == 3
            end
        end

        @testset "rng is respected" begin
            @testset "single-chain" begin
                @testset "MCMCChains" begin
                    chn1 = sample(
                        Xoshiro(468),
                        model,
                        NUTS(),
                        100;
                        chain_type=MCMCChains.Chains,
                        verbose=false,
                    )
                    chn2 = sample(
                        Xoshiro(468),
                        model,
                        NUTS(),
                        100;
                        chain_type=MCMCChains.Chains,
                        verbose=false,
                    )
                    @test chn1.value == chn2.value
                    chn3 = sample(
                        Xoshiro(469),
                        model,
                        NUTS(),
                        100;
                        chain_type=MCMCChains.Chains,
                        verbose=false,
                    )
                    @test chn1.value != chn3.value
                end
            end

            @testset "single-chain with seed!" begin
                @testset "MCMCChains" begin
                    Random.seed!(468)
                    chn1 = sample(
                        model, NUTS(), 100; chain_type=MCMCChains.Chains, verbose=false
                    )
                    Random.seed!(468)
                    chn2 = sample(
                        model, NUTS(), 100; chain_type=MCMCChains.Chains, verbose=false
                    )
                    @test chn1.value == chn2.value
                end
            end

            @testset "multi-chain" begin
                @testset "MCMCChains" begin
                    chn1 = sample(
                        Xoshiro(468),
                        model,
                        NUTS(),
                        MCMCSerial(),
                        100,
                        3;
                        chain_type=MCMCChains.Chains,
                        verbose=false,
                    )
                    chn2 = sample(
                        Xoshiro(468),
                        model,
                        NUTS(),
                        MCMCSerial(),
                        100,
                        3;
                        chain_type=MCMCChains.Chains,
                        verbose=false,
                    )
                    @test chn1.value == chn2.value
                    chn3 = sample(
                        Xoshiro(469),
                        model,
                        NUTS(),
                        MCMCSerial(),
                        100,
                        3;
                        chain_type=MCMCChains.Chains,
                        verbose=false,
                    )
                    @test chn1.value != chn3.value
                end
            end
        end

        @testset "ordering of parameters follows that of model" begin
            @model function f()
                a ~ Normal()
                x = zeros(2)
                x .~ Normal()
                return b ~ Normal()
            end

            @testset "MCMCChains" begin
                chn = sample(f(), NUTS(), 10; chain_type=MCMCChains.Chains, verbose=false)
                chn = MCMCChains.get_sections(chn, :parameters)
                @test MCMCChains.names(chn) == Symbol.(["a", "x[1]", "x[2]", "b"])
            end
        end

        @testset "with another sampler: $spl_name" for (spl_name, spl) in
                                                       [("MH", MH()), ("HMC", HMC(0.1, 10))]
            @testset "MCMCChains" begin
                chn = sample(model, spl, 20; chain_type=MCMCChains.Chains, verbose=false)
                @test chn isa MCMCChains.Chains
                @test size(chn)[1] == 20
                @test size(chn)[3] == 1
            end
        end
    end

    @testset "MCMCChains metadata" begin
        @testset "Chains2 iterations" begin
            @model f() = x ~ Normal()
            for args in ((10,), (MCMCSerial(), 10, 2))
                chain = sample(
                    f(),
                    MH(),
                    args...;
                    chain_type=MCMCChains.Chains2,
                    discard_initial=5,
                    thinning=2,
                )
                @test chain isa MCMCChains.Chains2
                @test chain.iterations == 6:2:24
            end
        end

        @testset "save_state and initial_state" begin
            @model f() = x ~ Normal()
            model = f()

            @testset "single chain" begin
                chn1 = sample(
                    model,
                    StaticSampler(),
                    10;
                    chain_type=MCMCChains.Chains,
                    verbose=false,
                    save_state=true,
                )
                state = loadstate(chn1)
                @test state isa DynamicPPL.VarNamedTuple

                chn2 = sample(
                    model,
                    StaticSampler(),
                    10;
                    chain_type=MCMCChains.Chains,
                    verbose=false,
                    initial_state=state,
                )
                xval = mcmc_values(chn1, :x)[end, 1]
                @test all(==(xval), mcmc_values(chn2, :x))
            end

            @testset "multiple chain" begin
                chn1 = sample(
                    model,
                    StaticSampler(),
                    MCMCThreads(),
                    10,
                    3;
                    chain_type=MCMCChains.Chains,
                    verbose=false,
                    save_state=true,
                )
                states = loadstate(chn1)
                @test states isa AbstractVector{<:DynamicPPL.VarNamedTuple}
                @test length(states) == 3

                chn2 = sample(
                    model,
                    StaticSampler(),
                    MCMCThreads(),
                    10,
                    3;
                    chain_type=MCMCChains.Chains,
                    verbose=false,
                    initial_state=states,
                )
                xval = mcmc_values(chn1, :x)[end, :]
                samples = mcmc_values(chn2, :x)
                @test all(i -> samples[i, :] == xval, axes(samples, 1))
            end
        end
    end
end

@testset "underlying data is same regardless of backend" begin
    @model function demomodel(x)
        m ~ Normal(0, 1.0)
        x ~ Normal(m, 1.0)
        return nothing
    end
    model = demomodel(1.5)

    output = sample(Xoshiro(468), model, NUTS(), 100; verbose=false)
    chn_mcmc = sample(
        Xoshiro(468), model, NUTS(), 100; chain_type=MCMCChains.Chains, verbose=false
    )
    @test vec(draws_of(output, @varname(m))) == vec(chn_mcmc[:m])
    for lp_type in [:logprior, :loglikelihood, :logjoint]
        @test vec(draws_of(output, lp_type)) == vec(chn_mcmc[lp_type])
    end
end

@testset "InferenceData holds every chain" begin
    @model f() = x ~ Normal()
    for (args, n) in (((5,), 1), ((MCMCSerial(), 5, 2), 2))
        chain = sample(f(), MH(), args...; chain_type=InferenceData)
        @test chain isa InferenceData
        @test size(chain.posterior.x, 2) == n
    end
end

end # module
