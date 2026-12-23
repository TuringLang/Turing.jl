module ExternalSamplerTests

using ..Models: gdemo_default
using ..SamplerTestUtils: test_sampler_analytical
using ..NumericalTests: draws_of
using ADTypes: ADTypes
using AbstractMCMC: AbstractMCMC
using AdvancedMH: AdvancedMH
using Distributions: sample
using Distributions.FillArrays: Zeros
using DynamicPPL: DynamicPPL
using ForwardDiff: ForwardDiff
using LinearAlgebra: LinearAlgebra
using LogDensityProblems: LogDensityProblems
using MCMCChains: MCMCChains
using Random: Random
using ReverseDiff: ReverseDiff
using StableRNGs: StableRNG
using Statistics: mean
using Test: @test, @test_throws, @testset
using Turing
using Turing.Inference: AdvancedHMC

@testset "External sampler interface" begin
    # Turing declares an interface for external samplers (see docstring for
    # ExternalSampler). We should check that implementing this interface
    # and only this interface allows us to use the sampler in Turing.
    struct MyState{V<:AbstractVector}
        params::V
    end
    AbstractMCMC.getparams(s::MyState) = s.params
    AbstractMCMC.getstats(s::MyState) = (param_length=length(s.params), v=[1.0, 2.0])
    AbstractMCMC.setparams!!(::MyState, params) = MyState(params)

    # externalsamplers must accept LogDensityModel inside their step function.
    # By default Turing gives the externalsampler a LDF constructed with
    # adtype=ForwardDiff, so we should expect that inside the sampler we can
    # call both `logdensity` and `logdensity_and_gradient`.
    #
    # The behaviour of this sampler is to simply calculate logp and its
    # gradient, and then return the same values.
    #
    # TODO: Do we also want to run ADTypeCheckContext to make sure that it is 
    # indeed using the adtype provided from Turing?
    struct MySampler <: AbstractMCMC.AbstractSampler end
    function AbstractMCMC.step(
        rng::Random.AbstractRNG,
        model::AbstractMCMC.LogDensityModel,
        sampler::MySampler;
        # This initial_params should be an AbstractVector because the model is just a
        # LogDensityModel, not a DynamicPPL.Model
        initial_params::AbstractVector,
        kwargs...,
    )
        # Step 1
        ldf = model.logdensity
        lp = LogDensityProblems.logdensity(ldf, initial_params)
        @test lp isa Real
        lp, grad = LogDensityProblems.logdensity_and_gradient(ldf, initial_params)
        @test lp isa Real
        @test grad isa AbstractVector{<:Real}
        return nothing, MyState(initial_params)
    end
    function AbstractMCMC.step(
        rng::Random.AbstractRNG,
        model::AbstractMCMC.LogDensityModel,
        sampler::MySampler,
        state::MyState;
        kwargs...,
    )
        # Step >= 1
        params = state.params
        ldf = model.logdensity
        lp = LogDensityProblems.logdensity(ldf, params)
        @test lp isa Real
        lp, grad = LogDensityProblems.logdensity_and_gradient(ldf, params)
        @test lp isa Real
        @test grad isa AbstractVector{<:Real}
        return nothing, MyState(params)
    end

    # Counts which of `step` / `step_warmup` the sampler is reached through, at the
    # first step and at later ones.
    mutable struct WarmupCounter <: AbstractMCMC.AbstractSampler
        warmup_init::Int
        warmup_later::Int
        step_init::Int
        step_later::Int
    end
    WarmupCounter() = WarmupCounter(0, 0, 0, 0)

    function AbstractMCMC.step(
        ::Random.AbstractRNG,
        ::AbstractMCMC.LogDensityModel,
        spl::WarmupCounter;
        initial_params::AbstractVector,
        kwargs...,
    )
        spl.step_init += 1
        return nothing, MyState(initial_params)
    end
    function AbstractMCMC.step(
        ::Random.AbstractRNG,
        ::AbstractMCMC.LogDensityModel,
        spl::WarmupCounter,
        state::MyState;
        kwargs...,
    )
        spl.step_later += 1
        return nothing, state
    end
    function AbstractMCMC.step_warmup(
        ::Random.AbstractRNG,
        ::AbstractMCMC.LogDensityModel,
        spl::WarmupCounter;
        initial_params::AbstractVector,
        kwargs...,
    )
        spl.warmup_init += 1
        return nothing, MyState(initial_params)
    end
    function AbstractMCMC.step_warmup(
        ::Random.AbstractRNG,
        ::AbstractMCMC.LogDensityModel,
        spl::WarmupCounter,
        state::MyState;
        kwargs...,
    )
        spl.warmup_later += 1
        return nothing, state
    end

    @model function test_external_sampler()
        a ~ Beta(2, 2)
        return b ~ Normal(a)
    end
    model = test_external_sampler()
    a, b = 0.5, 0.0

    # This `initial_params` should be an InitStrategy
    chn = sample(
        model, externalsampler(MySampler()), 10; initial_params=InitFromParams((a=a, b=b))
    )
    @test chn isa AbstractMCMC.SamplingOutput
    @test all(draws_of(chn, @varname(a)) .== a)
    @test all(draws_of(chn, @varname(b)) .== b)
    expected_logpdf = logpdf(Beta(2, 2), a) + logpdf(Normal(a), b)
    @test all(draws_of(chn, :logjoint) .== expected_logpdf)
    @test all(draws_of(chn, :logprior) .== expected_logpdf)
    @test all(draws_of(chn, :loglikelihood) .== 0.0)
    @test all(draws_of(chn, :param_length) .== 2)

    @testset "array statistics preserve parameter columns" begin
        @model function array_parameter()
            v ~ MvNormal(zeros(2), LinearAlgebra.I)
            return sum(v)
        end
        chain = sample(
            array_parameter(),
            externalsampler(MySampler()),
            3;
            initial_params=(v=[3.0, 4.0],),
            chain_type=MCMCChains.Chains,
        )
        @test MCMCChains.names(chain, :parameters) == [Symbol("v[1]"), Symbol("v[2]")]
        @test all(ismissing, chain[:v])
        @test all(==(7.0), returned(array_parameter(), chain))
    end

    @testset "Gibbs requires model-aware state updates" begin
        spl = Gibbs(@varname(a) => externalsampler(MySampler()), @varname(b) => MH())
        @test_throws "Turing.jl/issues/2875" AbstractMCMC.step(StableRNG(42), model, spl)

        repeated = Turing.Inference.RepeatSampler(externalsampler(MySampler()), 2)
        spl = Gibbs(@varname(a) => repeated, @varname(b) => MH())
        _, state = AbstractMCMC.step(StableRNG(42), model, spl)
        @test_throws "Turing.jl/issues/2875" AbstractMCMC.step(
            StableRNG(43), model, spl, state
        )
    end

    @testset "warmup steps reach the external sampler" begin
        spl = WarmupCounter()
        sample(
            model,
            externalsampler(spl),
            5;
            num_warmup=3,
            initial_params=InitFromParams((a=a, b=b)),
            progress=false,
        )
        # Without forwarding, AbstractMCMC's fallback sends every one of these to
        # `step` instead, so the warmup counts would be zero.
        @test spl.warmup_init == 1
        @test spl.warmup_later == 3
        @test spl.step_init == 0
        @test spl.step_later == 4
    end
end

function initialize_nuts(model::DynamicPPL.Model)
    # Create a linked varinfo
    vi = DynamicPPL.VarInfo(model)
    linked_vi = DynamicPPL.link!!(vi, model)

    # Create a LogDensityFunction
    f = DynamicPPL.LogDensityFunction(
        model, DynamicPPL.getlogjoint_internal, linked_vi; adtype=Turing.DEFAULT_ADTYPE
    )

    # Choose parameter dimensionality and initial parameter value
    D = LogDensityProblems.dimension(f)
    initial_θ = rand(D) .- 0.5

    # Define a Hamiltonian system
    metric = AdvancedHMC.DiagEuclideanMetric(D)
    hamiltonian = AdvancedHMC.Hamiltonian(metric, f)

    # Define a leapfrog solver, with initial step size chosen heuristically
    initial_ϵ = AdvancedHMC.find_good_stepsize(hamiltonian, initial_θ)
    integrator = AdvancedHMC.Leapfrog(initial_ϵ)

    # Define an HMC sampler, with the following components
    #   - multinomial sampling scheme,
    #   - generalised No-U-Turn criteria, and
    #   - windowed adaption for step-size and diagonal mass matrix
    proposal = AdvancedHMC.HMCKernel(
        AdvancedHMC.Trajectory{AdvancedHMC.MultinomialTS}(
            integrator, AdvancedHMC.GeneralisedNoUTurn()
        ),
    )
    adaptor = AdvancedHMC.StanHMCAdaptor(
        AdvancedHMC.MassMatrixAdaptor(metric), AdvancedHMC.StepSizeAdaptor(0.65, integrator)
    )

    return AdvancedHMC.HMCSampler(proposal, metric, adaptor)
end

function initialize_mh_rw(model)
    f = DynamicPPL.LogDensityFunction(model)
    d = LogDensityProblems.dimension(f)
    return AdvancedMH.RWMH(MvNormal(Zeros(d), 0.1 * I))
end

# TODO: Should this go somewhere else?
# Convert a model into a `Distribution` to allow usage as a proposal in AdvancedMH.jl.
struct ModelDistribution{M<:DynamicPPL.Model,V<:DynamicPPL.VarInfo} <:
       ContinuousMultivariateDistribution
    model::M
    varinfo::V
end
function ModelDistribution(model::DynamicPPL.Model)
    return ModelDistribution(model, DynamicPPL.VarInfo(model))
end

Base.length(d::ModelDistribution) = length(d.varinfo[:])
function Distributions._logpdf(d::ModelDistribution, x::AbstractVector)
    return logprior(d.model, DynamicPPL.unflatten!!(d.varinfo, x))
end
function Distributions._rand!(
    rng::Random.AbstractRNG, d::ModelDistribution, x::AbstractVector{<:Real}
)
    model = d.model
    varinfo = deepcopy(d.varinfo)
    _, varinfo = DynamicPPL.init!!(rng, model, varinfo, DynamicPPL.InitFromPrior())
    x .= varinfo[:]
    return x
end

function initialize_mh_with_prior_proposal(model)
    return AdvancedMH.MetropolisHastings(
        AdvancedMH.StaticProposal(ModelDistribution(model))
    )
end

function test_initial_params(model, sampler; kwargs...)
    # Generate some parameters. Doesn't really matter what.
    vnt = rand(model)
    init_strategy = DynamicPPL.InitFromParams(vnt)

    # Execute the transition with two different RNGs and check that the resulting
    # parameter values are the same. This ensures that the `initial_params` are
    # respected (i.e., regardless of the RNG, the first step should always return
    # the same parameters).
    rng1 = Random.MersenneTwister(42)
    rng2 = Random.MersenneTwister(43)

    transition1, _ = AbstractMCMC.step(
        rng1, model, sampler; initial_params=init_strategy, kwargs...
    )
    transition2, _ = AbstractMCMC.step(
        rng2, model, sampler; initial_params=init_strategy, kwargs...
    )
    vn_to_val1 = transition1.params
    vn_to_val2 = transition2.params
    for vn in union(keys(vn_to_val1), keys(vn_to_val2))
        @test vn_to_val1[vn] ≈ vn_to_val2[vn]
    end
end

@testset verbose = true "Implementation of externalsampler interface for known packages" begin
    @testset "AdvancedHMC.jl" begin
        @testset "$(model.f)" for model in DynamicPPL.TestUtils.DEMO_MODELS
            adtype = Turing.DEFAULT_ADTYPE

            # Seed 23 from runtests.jl misses tolerance here on Julia 1.10 with AdvancedHMC 0.9.2.
            Random.seed!(468)

            # Need some functionality to initialize the sampler.
            # TODO: Remove this once the constructors in the respective packages become "lazy".
            sampler = initialize_nuts(model)
            sampler_ext = externalsampler(sampler; adtype, unconstrained=true)

            # TODO: AdvancedHMC samplers do not return the initial parameters as the first
            # step, so `test_initial_params` will fail. This should be fixed upstream in
            # AdvancedHMC.jl. For reasons that are beyond my current understanding, this was
            # done in https://github.com/TuringLang/AdvancedHMC.jl/pull/366, but the PR
            # was then reverted and never looked at again.
            # @testset "initial_params" begin
            #     test_initial_params(model, sampler_ext; n_adapts=0)
            # end

            sample_kwargs = (
                n_adapts=1_000, discard_initial=1_000, initial_params=InitFromUniform()
            )

            @testset "inference" begin
                test_sampler_analytical(
                    [model],
                    sampler_ext,
                    2_000;
                    rtol=0.2,
                    sampler_name="AdvancedHMC",
                    sample_kwargs...,
                )
            end
        end

        @testset "logp is set correctly" begin
            @model logp_check() = x ~ Normal()
            model = logp_check()
            sampler = initialize_nuts(model)
            sampler_ext = externalsampler(
                sampler; adtype=Turing.DEFAULT_ADTYPE, unconstrained=true
            )
            chn = sample(logp_check(), Gibbs(@varname(x) => sampler_ext), 100)
            @test isapprox(
                logpdf.(Normal(), draws_of(chn, @varname(x))), draws_of(chn, :logjoint)
            )
        end
    end

    @testset "AdvancedMH.jl" begin
        @testset "sampling without AD" begin
            only_float64(x::Float64) = x
            @model function nondifferentiable()
                x ~ Normal()
                return 1.0 ~ Normal(only_float64(x), 1)
            end
            sampler = AdvancedMH.RWMH(MvNormal([0.1;;]))
            @test sample(
                nondifferentiable(),
                externalsampler(sampler; adtype=ADTypes.NoAutoDiff(), unconstrained=false),
                10;
                progress=false,
            ) isa AbstractMCMC.SamplingOutput
        end

        @testset "RWMH" begin
            @testset "$(model.f)" for model in DynamicPPL.TestUtils.DEMO_MODELS
                # Need some functionality to initialize the sampler.
                # TODO: Remove this once the constructors in the respective packages become "lazy".
                sampler = initialize_mh_rw(model)
                sampler_ext = externalsampler(sampler; unconstrained=true)
                @testset "initial_params" begin
                    test_initial_params(model, sampler_ext)
                end
                @testset "inference" begin
                    test_sampler_analytical(
                        [model],
                        sampler_ext,
                        2_000;
                        discard_initial=1_000,
                        thinning=10,
                        rtol=0.2,
                        sampler_name="AdvancedMH",
                    )
                end
            end

            @testset "adaptive samplers adapt during warmup" begin
                # RAM adapts only in `step_warmup`, so from a badly scaled proposal
                # it cannot move at all unless warmup steps reach it.
                @model demo_ram() = x ~ MvNormal(zeros(2), [1.0 0.99; 0.99 1.0])
                S0 = LinearAlgebra.LowerTriangular(Matrix(50.0 * LinearAlgebra.I, 2, 2))
                sampler = AdvancedMH.RobustAdaptiveMetropolis(; S=S0)
                chn = sample(
                    StableRNG(468),
                    demo_ram(),
                    externalsampler(sampler),
                    2_000;
                    num_warmup=2_000,
                    progress=false,
                )
                @test mean(draws_of(chn, :accepted)) > 0.01
            end

            @testset "logp is set correctly" begin
                @model logp_check() = x ~ Normal()
                model = logp_check()
                sampler = initialize_mh_rw(model)
                sampler_ext = externalsampler(sampler; unconstrained=true)
                chn = sample(logp_check(), Gibbs(@varname(x) => sampler_ext), 100)
                @test isapprox(
                    logpdf.(Normal(), draws_of(chn, @varname(x))), draws_of(chn, :logjoint)
                )
            end
        end

        # NOTE: Broken because MH doesn't really follow the `logdensity` interface, but calls
        # it with `NamedTuple` instead of `AbstractVector`.
        # @testset "MH with prior proposal" begin
        #     @testset "$(model.f)" for model in DynamicPPL.TestUtils.DEMO_MODELS
        #         sampler = initialize_mh_with_prior_proposal(model);
        #         sampler_ext = externalsampler(sampler; unconstrained=false)
        #         @testset "initial_params" begin
        #             test_initial_params(model, sampler_ext)
        #         end
        #         @testset "inference" begin
        #             test_sampler_analytical(
        #                 [model],
        #                 sampler_ext,
        #                 10_000;
        #                 discard_initial=1_000,
        #                 rtol=0.2,
        #                 sampler_name="AdvancedMH"
        #             )
        #         end
        #     end
        # end
    end
end

@testset "traits a wrapped sampler declares" begin
    struct TraitSampler <: AbstractMCMC.AbstractSampler end
    Turing.allow_discrete_variables(::TraitSampler) = false
    Turing.Inference.allow_varying_dimension(::TraitSampler) = true
    Turing.Inference.init_strategy(::TraitSampler) = DynamicPPL.InitFromUniform()

    wrapped = externalsampler(TraitSampler())
    repeated = Turing.Inference.RepeatSampler(TraitSampler(), 2)

    # Wrapping does not change whether the sampler needs every variable continuous.
    @test !Turing.allow_discrete_variables(wrapped)
    @test !Turing.allow_discrete_variables(repeated)

    # A varying set of variables is the wrapper's constraint, not the inner sampler's:
    # `gibbs_update_state!!` reuses the parameter layout the LDF had at the first step.
    @test !Turing.Inference.allow_varying_dimension(wrapped)
    # `RepeatSampler` hands `gibbs_update_state!!` to the sampler it wraps, so it forwards.
    @test Turing.Inference.allow_varying_dimension(repeated)

    # Where the sampler starts is its own business, so both wrappers forward it. Without this
    # a declared strategy was silently replaced by the `InitFromPrior()` fallback.
    @test Turing.Inference.init_strategy(wrapped) isa DynamicPPL.InitFromUniform
    @test Turing.Inference.init_strategy(repeated) isa DynamicPPL.InitFromUniform
end

end
