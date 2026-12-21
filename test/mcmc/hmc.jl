module HMCTests

using ..Models: gdemo_default
using ..NumericalTests: check_gdemo, check_numerical
import AbstractMCMC
using Bijectors: Bijectors
using Distributions: Bernoulli, Beta, Categorical, Dirichlet, Normal, Wishart, sample
using DynamicPPL: DynamicPPL
using FlexiChains: FlexiChains
import ForwardDiff
using HypothesisTests: ApproximateTwoSampleKSTest, pvalue
import ReverseDiff
using LinearAlgebra: I, dot, vec
import Random
using StableRNGs: StableRNG
using StatsFuns: logistic
using Test: @test, @testset, @test_throws
using Turing

@testset verbose = true "Testing hmc.jl" begin
    @info "Starting HMC tests"
    seed = 123

    @testset "constrained bounded" begin
        obs = [0, 1, 0, 1, 1, 1, 1, 1, 1, 1]

        @model function constrained_test(obs)
            p ~ Beta(2, 2)
            for i in 1:length(obs)
                obs[i] ~ Bernoulli(p)
            end
            return p
        end

        chain = sample(
            StableRNG(seed),
            constrained_test(obs),
            HMC(1.5, 3),# using a large step size (1.5)
            1_000,
        )

        check_numerical(chain, [:p], [10 / 14]; atol=0.1)
    end

    @testset "constrained simplex" begin
        obs12 = [1, 2, 1, 2, 2, 2, 2, 2, 2, 2]

        @model function constrained_simplex_test(obs12)
            ps ~ Dirichlet(2, 3)
            pd ~ Dirichlet(4, 1)
            for i in 1:length(obs12)
                obs12[i] ~ Categorical(ps)
            end
            return ps
        end

        chain = sample(StableRNG(seed), constrained_simplex_test(obs12), HMC(0.75, 2), 1000)

        check_numerical(
            chain, [@varname(ps[1]), @varname(ps[2])], [5 / 16, 11 / 16]; atol=0.015
        )
    end

    # Test the sampling of a matrix-value distribution.
    @testset "matrix support" begin
        dist = Wishart(7, [1 0.5; 0.5 1])
        @model hmcmatrixsup() = v ~ dist
        model_f = hmcmatrixsup()
        n_samples = 1_000

        chain = sample(StableRNG(24), model_f, HMC(0.15, 7), n_samples)
        @test isapprox(mean(chain[@varname(v)]), mean(dist); atol=0.2)
    end

    @testset "multivariate support" begin
        # Define NN flow
        function nn(x, b1, w11, w12, w13, bo, wo)
            h = tanh.([w11 w12 w13]' * x .+ b1)
            return logistic(dot(wo, h) + bo)
        end

        # Generating training data
        N = 20
        M = N ÷ 4
        x1s = rand(M) * 5
        x2s = rand(M) * 5
        xt1s = Array([[x1s[i]; x2s[i]] for i in 1:M])
        append!(xt1s, Array([[x1s[i] - 6; x2s[i] - 6] for i in 1:M]))
        xt0s = Array([[x1s[i]; x2s[i] - 6] for i in 1:M])
        append!(xt0s, Array([[x1s[i] - 6; x2s[i]] for i in 1:M]))

        xs = [xt1s; xt0s]
        ts = [ones(M); ones(M); zeros(M); zeros(M)]

        # Define model

        alpha = 0.16                  # regularizatin term
        var_prior = sqrt(1.0 / alpha) # variance of the Gaussian prior

        @model function bnn(ts)
            b1 ~ MvNormal(
                [0.0; 0.0; 0.0], [var_prior 0.0 0.0; 0.0 var_prior 0.0; 0.0 0.0 var_prior]
            )
            w11 ~ MvNormal([0.0; 0.0], [var_prior 0.0; 0.0 var_prior])
            w12 ~ MvNormal([0.0; 0.0], [var_prior 0.0; 0.0 var_prior])
            w13 ~ MvNormal([0.0; 0.0], [var_prior 0.0; 0.0 var_prior])
            bo ~ Normal(0, var_prior)

            wo ~ MvNormal(
                [0.0; 0; 0], [var_prior 0.0 0.0; 0.0 var_prior 0.0; 0.0 0.0 var_prior]
            )
            for i in rand(1:N, 10)
                y = nn(xs[i], b1, w11, w12, w13, bo, wo)
                ts[i] ~ Bernoulli(y)
            end
            return b1, w11, w12, w13, bo, wo
        end

        # Sampling
        chain = sample(StableRNG(seed), bnn(ts), HMC(0.1, 5), 10)
    end

    @testset "hmcda inference" begin
        alg1 = HMCDA(500, 0.8, 0.015)
        res1 = sample(StableRNG(seed), gdemo_default, alg1, 3_000)
        check_gdemo(res1)
    end

    # TODO(mhauru) The below one is a) slow, b) flaky, in that changing the seed can
    # easily make it fail, despite many more samples than taken by most other tests. Hence
    # explicitly specifying the seeds here.
    @testset "hmcda+gibbs inference" begin
        alg = Gibbs(:s => PG(20), :m => HMCDA(500, 0.8, 0.25; init_ϵ=0.05))
        res = sample(StableRNG(123), gdemo_default, alg, 3000; discard_initial=1000)
        check_gdemo(res)
    end

    @testset "nuts inference" begin
        alg = NUTS(1000, 0.8)
        res = sample(StableRNG(seed), gdemo_default, alg, 5_000)
        check_gdemo(res)
    end

    @testset "check discard" begin
        alg = NUTS(100, 0.8)

        c1 = sample(StableRNG(seed), gdemo_default, alg, 500; discard_adapt=true)
        c2 = sample(StableRNG(seed), gdemo_default, alg, 500; discard_adapt=false)

        @test size(c1, 1) == 500
        @test size(c2, 1) == 500

        # A convergence criterion leaves no `N` to derive the default `nadapts` from.
        isdone(rng, model, spl, samples, state, i; kwargs...) = i > 5
        @test_throws "needs `nadapts`" sample(gdemo_default, NUTS(), isdone)
        c3 = sample(StableRNG(seed), gdemo_default, NUTS(5, 0.8), isdone)
        @test FlexiChains.iter_indices(c3) == 6:10
    end

    @testset "AHMC resize" begin
        alg1 = Gibbs(:m => PG(10), :s => NUTS(100, 0.65))
        alg2 = Gibbs(:m => PG(10), :s => HMC(0.1, 3))
        alg3 = Gibbs(:m => PG(10), :s => HMCDA(100, 0.65, 0.3))
        @test sample(StableRNG(seed), gdemo_default, alg1, 10) isa VNChain
        @test sample(StableRNG(seed), gdemo_default, alg2, 10) isa VNChain
        @test sample(StableRNG(seed), gdemo_default, alg3, 10) isa VNChain
    end

    # issue #1923
    @testset "reproducibility" begin
        alg = NUTS(1000, 0.8)
        res1 = sample(StableRNG(seed), gdemo_default, alg, 10)
        res2 = sample(StableRNG(seed), gdemo_default, alg, 10)
        res3 = sample(StableRNG(seed), gdemo_default, alg, 10)
        @test FlexiChains.has_same_data(res1, res2)
        @test FlexiChains.has_same_data(res1, res3)
    end

    @testset "initial params are respected" begin
        @model demo_norm() = x ~ Beta(2, 2)
        init_x = 0.5
        @testset "$spl_name" for (spl_name, spl) in
                                 (("HMC", HMC(0.1, 10)), ("NUTS", NUTS()))
            chain = sample(
                demo_norm(),
                spl,
                5;
                discard_adapt=false,
                initial_params=InitFromParams((x=init_x,)),
            )
            @test chain[:x][1] == init_x
            chain = sample(
                demo_norm(),
                spl,
                MCMCThreads(),
                5,
                5;
                discard_adapt=false,
                initial_params=(fill(InitFromParams((x=init_x,)), 5)),
            )
            @test all(chain[:x][1, :] .== init_x)
        end
    end

    @testset "NUTS initial parameters" begin
        @model function f()
            x ~ Normal()
            return 10 ~ Normal(x)
        end
        chn1 = sample(StableRNG(468), f(), NUTS(), 100; save_state=true)
        # chn1 should end up around x = 5.
        chn2 = sample(
            StableRNG(468),
            f(),
            NUTS(),
            10;
            nadapts=0,
            discard_adapt=false,
            initial_state=only(loadstate(chn1)),
        )
        # if chn2 uses initial_state, its first sample should be somewhere around 5. if
        # initial_state isn't used, it will be sampled from [-2, 2] so this test should fail
        @test isapprox(chn2[:x][1], 5.0; atol=2.0)
    end

    @testset "(partially) issue: #2095" begin
        @model function vector_of_dirichlet((::Type{TV})=Vector{Float64}) where {TV}
            xs = Vector{TV}(undef, 2)
            xs[1] ~ Dirichlet(ones(5))
            return xs[2] ~ Dirichlet(ones(5))
        end
        model = vector_of_dirichlet()
        chain = sample(model, NUTS(), 1_000)
        xs = vcat(stack(chain[@varname(xs[1])]), stack(chain[@varname(xs[2])]))
        @test mean(xs) ≈ 0.2
    end

    @testset "issue: #2195" begin
        @model function buggy_model()
            lb ~ Uniform(0, 1)
            ub ~ Uniform(1.5, 2)

            # HACK: Necessary to avoid NUTS failing during adaptation.
            try
                x ~ Bijectors.transformed(
                    Normal(0, 1), Bijectors.inverse(Bijectors.Logit(lb, ub))
                )
            catch e
                if e isa DomainError
                    @addlogprob! -Inf
                    return nothing
                else
                    rethrow()
                end
            end
        end

        model = buggy_model()
        num_samples = 1_000

        initial_params = InitFromParams((lb=0.5, ub=1.75, x=1.0))
        chain = sample(model, NUTS(), num_samples; initial_params=initial_params)
        chain_prior = sample(model, Prior(), num_samples)

        # Extract the `x` like this because running `generated_quantities` was how
        # the issue was discovered, hence we also want to make sure that it works.
        results = returned(model, chain)
        results_prior = returned(model, chain_prior)

        # Make sure none of the samples in the chains resulted in errors.
        @test all(!isnothing, results)

        # The discrepancies in the chains are in the tails, so we can't just compare the mean, etc.
        # KS will compare the empirical CDFs, which seems like a reasonable thing to do here.
        @test pvalue(ApproximateTwoSampleKSTest(vec(results), vec(results_prior))) > 0.001
    end

    @testset "getstepsize: Turing.jl#2400" begin
        spls = [HMC(0.1, 10), HMCDA(0.8, 0.75), NUTS(0.5), NUTS(0, 0.5)]
        @testset "$(spl)" for spl in spls
            # Construct a HMC state by taking a single step
            hmc_state = AbstractMCMC.step(
                Random.default_rng(), gdemo_default, spl; initial_params=InitFromUniform()
            )[2]
            # Check that we can obtain the current step size
            @test Turing.Inference.getstepsize(spl, hmc_state) isa Float64
        end
    end

    @testset "improved error message for initialization failures" begin
        # Model that always fails to initialize
        @model function failing_model()
            x ~ Normal()
            @addlogprob! -Inf
        end

        # Test that error message includes troubleshooting link
        @test_throws ErrorException sample(failing_model(), NUTS(), 10; progress=false)
        @test_throws "https://turinglang.org/docs/uri/initial-parameters" sample(
            failing_model(), NUTS(), 10; progress=false
        )
    end

    @testset "raw initial_params for the adapting samplers" begin
        # `NUTS`/`HMCDA` resolve `nadapts` in their own `sample` method, which copied the
        # generic body without its `_convert_initial_params` call, so a `NamedTuple` or
        # `Dict{VarName}` that `HMC` accepted raised a `TypeError` for them from the typed
        # `initial_params` keyword. The first draw is checked, not merely that nothing throws,
        # so that a conversion which quietly substituted the prior would still fail here.
        @model function two()
            s ~ InverseGamma(2, 3)
            return x ~ Normal(0, sqrt(s))
        end
        for spl in (NUTS(5, 0.65), HMCDA(5, 0.65, 1.0), HMC(0.1, 5))
            for init in ((s=1.0, x=0.5), Dict(@varname(s) => 1.0, @varname(x) => 0.5))
                chain = sample(
                    StableRNG(4),
                    two(),
                    spl,
                    10;
                    initial_params=init,
                    discard_adapt=false,
                    progress=false,
                )
                @test chain[@varname(s)][1] == 1.0
                @test chain[@varname(x)][1] == 0.5
            end
        end
    end

    @testset "check_model fails with discrete variables" begin
        @model function discrete_model()
            return x ~ Categorical([0.5, 0.5])
        end

        for spl in (HMC(0.1, 10), NUTS())
            @test_throws ArgumentError Turing._check_model(discrete_model(), spl)
            @test_throws ArgumentError sample(discrete_model(), spl, 10)
        end
    end

    @testset "momentum refreshment reuses cached log-density and gradient" begin
        @model function counted(counter)
            x ~ Normal()
            counter[] += 1
            return nothing
        end

        # Static HMC with `n_leapfrog = 3`: each transition should evaluate the gradient
        # exactly `n_leapfrog` times (not `n_leapfrog + 1` with a redundant refresh eval).
        counter = Ref(0)
        m = counted(counter)
        rng = StableRNG(123)
        spl = HMC(0.1, 3)
        _, st = AbstractMCMC.step(
            rng, m, spl; initial_params=InitFromUniform(), discard_sample=true
        )
        counter[] = 0
        for _ in 1:10
            _, st = AbstractMCMC.step(rng, m, spl, st; discard_sample=true)
        end
        @test counter[] == 30

        # In Gibbs, conditioning changes between sweeps so `gibbs_update_state!!` must
        # recompute `z.ℓπ` under the updated conditional model rather than reusing a stale value.
        @model function two_normal()
            x ~ Normal()
            return y ~ Normal(x, 1.0)
        end
        gibbs_model = two_normal()
        _, hmc_st = AbstractMCMC.step(
            StableRNG(1),
            DynamicPPL.condition(gibbs_model, (; y=0.0)),
            HMC(0.1, 2);
            initial_params=InitFromParams((; x=0.5)),
        )
        updated_st = Turing.Inference.gibbs_update_state!!(
            HMC(0.1, 2),
            hmc_st,
            DynamicPPL.condition(gibbs_model, (; y=5.0)),
            DynamicPPL.VarNamedTuple(; x=0.5, y=5.0),
        )
        expected_lp = logpdf(Normal(), 0.5) + logpdf(Normal(0.5, 1.0), 5.0)
        @test updated_st.z.ℓπ.value ≈ expected_lp
        # `∂H∂θ` stores `(-∇logp)` as `z.ℓπ.gradient`; for x=0.5, y=5.0, ∇logp = -x + (y - x) = 4.0.
        @test updated_st.z.ℓπ.gradient ≈ [-4.0]
    end
end

end
