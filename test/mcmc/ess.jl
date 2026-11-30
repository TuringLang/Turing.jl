module ESSTests

using ..Models: MoGtest, MoGtest_default, gdemo, gdemo_default
using ..NumericalTests: check_MoGtest_default, check_numerical, check_gdemo
using ..SamplerTestUtils: test_rng_respected, test_sampler_analytical
using Distributions: Normal, sample
using DynamicPPL: DynamicPPL
using Random: Random
using StableRNGs: StableRNG
using Test: @test, @testset
using Turing

@testset "ESS" begin
    @info "Starting ESS tests"

    @model function demo(x)
        m ~ Normal()
        return x ~ Normal(m, 0.5)
    end
    demo_default = demo(1.0)

    @model function demodot(x)
        m = Vector{Float64}(undef, 2)
        @. m ~ Normal()
        return x ~ Normal(m[2], 0.5)
    end
    demodot_default = demodot(1.0)

    @testset "ESS constructor" begin
        N = 10

        s1 = ESS()

        c1 = sample(demo_default, s1, N)
        c2 = sample(demodot_default, s1, N)

        s2 = Gibbs(:m => ESS(), :s => MH())
        c3 = sample(gdemo_default, s2, N)
    end

    @testset "RNG is respected" begin
        test_rng_respected(ESS())
        test_rng_respected(Gibbs(:x => ESS(), :y => MH()))
        test_rng_respected(Gibbs(:x => ESS(), :y => ESS()))
    end

    @testset "ESS inference" begin
        @info "Starting ESS inference tests"
        seed = 23

        @testset "demo_default" begin
            chain = sample(StableRNG(seed), demo_default, ESS(), 5_000)
            check_numerical(chain, [@varname(m)], [0.8]; atol=0.1)
        end

        @testset "demodot_default" begin
            chain = sample(StableRNG(seed), demodot_default, ESS(), 5_000)
            check_numerical(chain, [@varname(m[1]), @varname(m[2])], [0.0, 0.8]; atol=0.1)
        end

        @testset "gdemo with CSMC + ESS" begin
            alg = Gibbs(:s => CSMC(15), :m => ESS())
            # CSMC mixes `s` slowly, and multinomial ancestor draws in a conditional sweep are
            # noisier still: 3_000 draws leave |err| 0.212 against `atol = 0.1`, 10_000 give 0.061.
            chain = sample(StableRNG(seed), gdemo(1.5, 2.0), alg, 10_000)
            check_gdemo(chain; atol=0.1)
        end

        @testset "MoGtest_default with CSMC + ESS" begin
            alg = Gibbs(
                (@varname(z1), @varname(z2), @varname(z3), @varname(z4)) => CSMC(15),
                @varname(mu1) => ESS(),
                @varname(mu2) => ESS(),
            )
            chain = sample(StableRNG(seed), MoGtest_default, alg, 5000)
            check_MoGtest_default(chain; atol=0.1)
        end

        @testset "TestModels" begin
            # Different "equivalent" models.
            # NOTE: Because `ESS` only supports "single" variables with
            # Gaussian priors, we restrict ourselves to this subspace by conditioning
            # on the non-Gaussian variables in `DEMO_MODELS`.
            models_conditioned = map(DynamicPPL.TestUtils.DEMO_MODELS) do model
                # Condition on the non-Gaussian random variables.
                model | (s=DynamicPPL.TestUtils.posterior_mean(model).s,)
            end

            test_sampler_analytical(
                models_conditioned,
                ESS(),
                2000;
                # Filter out the varnames we've conditioned on.
                varnames_filter=vn -> DynamicPPL.getsym(vn) != :s,
            )
        end
    end

    # Test that ESS can sample multiple variables regardless of whether they are under the
    # same symbol or not.
    @testset "Multiple variables" begin
        zdist = Beta(2.0, 2.0)
        ydist = Normal(-3.0, 3.0)

        @model function xy()
            z ~ zdist
            x ~ Normal(z, 2.0)
            return y ~ ydist
        end

        @model function x12()
            z ~ zdist
            x = Vector{Float64}(undef, 2)
            x[1] ~ Normal(z, 2.0)
            return x[2] ~ ydist
        end

        num_samples = 10_000
        spl_x = Gibbs(@varname(z) => NUTS(), @varname(x) => ESS())
        spl_xy = Gibbs(@varname(z) => NUTS(), (@varname(x), @varname(y)) => ESS())

        chn1 = sample(StableRNG(23), xy(), spl_xy, num_samples)
        chn2 = sample(StableRNG(23), x12(), spl_x, num_samples)

        @test chn1[@varname(z)] == chn2[@varname(z)]
        @test chn1[@varname(x)] == chn2[@varname(x[1])]
        @test chn1[@varname(y)] == chn2[@varname(x[2])]
        @test mean(chn1[@varname(z)]) ≈ mean(zdist) atol = 0.05
        @test mean(chn1[@varname(x)]) ≈ mean(zdist) atol = 0.05
        @test mean(chn1[@varname(y)]) ≈ mean(ydist) atol = 0.1
    end

    # Centring the ellipse on each variable's prior mean at the initial values centred `x` on
    # the initial `m` rather than on the joint prior mean, and the chain then converged to the
    # wrong posterior.
    @testset "Prior depending on another ESS variable" begin
        @model function dependent(y)
            z ~ Normal()
            m ~ Normal()
            x ~ Normal(m, 1)
            return y ~ Normal(x, 1)
        end
        y = 1.5
        # `m`, `x` and `y` are jointly Gaussian, so these are the exact posterior means.
        m_mean, x_mean = y / 3, 2y / 3
        initial_params = InitFromParams((z=0.0, m=3.0, x=3.0))

        for spl in (ESS(), Gibbs(@varname(z) => MH(), (@varname(m), @varname(x)) => ESS()))
            chn = sample(StableRNG(468), dependent(y), spl, 10_000; initial_params)
            @test mean(chn[@varname(m)]) ≈ m_mean atol = 0.05
            @test mean(chn[@varname(x)]) ≈ x_mean atol = 0.05
        end

        # Nothing is evaluated at a fixed point such as the prior mean, so a branch on a null
        # set does not change the result: this has the same law as `dependent`.
        @model function null_set_branch(y)
            m ~ Normal()
            x ~ Normal(iszero(m) ? 10.0 : m, 1)
            return y ~ Normal(x, 1)
        end
        chn = sample(
            StableRNG(468),
            null_set_branch(y),
            ESS(),
            10_000;
            initial_params=InitFromParams((m=3.0, x=3.0)),
        )
        @test mean(chn[@varname(m)]) ≈ m_mean atol = 0.05
        @test mean(chn[@varname(x)]) ≈ x_mean atol = 0.05

        # The mean of a prior need not be affine in the variables it depends on.
        @model function nonaffine(y)
            m ~ Normal()
            x ~ Normal(m^2, 1)
            return y ~ Normal(x, 1)
        end
        # `y | m ~ Normal(m^2, sqrt(2))`, so the posterior of `m` is known up to a constant,
        # and `E[x | m, y] = (m^2 + y) / 2`.
        grid = range(-6, 6; length=20_001)
        w = @. exp(-grid^2 / 2 - (y - grid^2)^2 / 4)
        w ./= sum(w)
        chn = sample(StableRNG(468), nonaffine(y), ESS(), 10_000)
        @test mean(chn[@varname(m)]) ≈ 0 atol = 0.05
        @test mean(chn[@varname(x)]) ≈ sum(w .* (grid .^ 2 .+ y) ./ 2) atol = 0.05

        # The likelihood is only evaluated at proposals, never at a point such as `x = 0`
        # where `Beta(abs(x), 1)` throws.
        @model function dependent_beta(y)
            m ~ Normal()
            x ~ Normal(m, 1)
            return y ~ Beta(abs(x), 1)
        end
        chn = sample(StableRNG(468), dependent_beta(0.3), ESS(), 1_000)
        @test all(isfinite, chn[@varname(x)])
    end
end

end
