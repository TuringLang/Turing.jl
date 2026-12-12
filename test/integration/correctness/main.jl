using Distributions
using HypothesisTests: ApproximateTwoSampleKSTest, pvalue
using LinearAlgebra: I
using Random: Xoshiro
using Test
using Turing

@model function normal_model(y)
    s ~ LogNormal(0, 0.5)
    m ~ Normal(0, s)
    return y ~ Normal(m, 0.5)
end

function joint_draw(rng)
    s = rand(rng, LogNormal(0, 0.5))
    m = rand(rng, Normal(0, s))
    y = rand(rng, Normal(m, 0.5))
    return (; s, m, y)
end

# Start from the joint distribution, apply a posterior kernel conditional on y, and
# compare against independent joint draws (Geweke, 2004). Every replication starts
# afresh: a KS test on a single correlated chain would not have its stated size.
function posterior_draw(rng, sampler, initial)
    chain = sample(
        rng,
        normal_model(initial.y),
        sampler,
        2;
        initial_params=InitFromParams((; initial.s, initial.m)),
        check_model=false,
        progress=false,
        verbose=false,
    )
    return (; s=chain[@varname(s)][end], m=chain[@varname(m)][end], y=initial.y)
end

# The residual checks dependence on the observation, not just the prior marginals.
# The conditional prior residual also checks dependence between the two parameters.
statistics(draw) = (draw.s, draw.m, draw.y - draw.m, draw.m / draw.s)

function joint_statistics(rng, n; kernel=identity)
    values = Matrix{Float64}(undef, n, 4)
    for i in 1:n
        values[i, :] .= statistics(kernel(joint_draw(rng)))
    end
    return values
end

function joint_pvalues(reference, actual)
    return map(axes(reference, 2)) do j
        pvalue(ApproximateTwoSampleKSTest(view(reference, :, j), view(actual, :, j)))
    end
end

@testset "Pre-release MCMC correctness" begin
    n = 10_000
    # Four statistics for each of five kernels: the nominal union-bound budget
    # for false rejections across these checks is 20 * 1e-5 = 0.0002.
    alpha = 1e-5
    reference = joint_statistics(Xoshiro(2884), n)

    @testset "independent joint-draw control" begin
        @test all(>(alpha), joint_pvalues(reference, joint_statistics(Xoshiro(2885), n)))
    end

    @testset "incorrect prior-only kernel is detected" begin
        rng = Xoshiro(2886)
        # Drawing fresh parameters from the prior preserves their marginals, but
        # ignores y and breaks their joint distribution with the observation.
        wrong = joint_statistics(rng, n; kernel=draw -> begin
            fresh = joint_draw(rng)
            (; fresh.s, fresh.m, draw.y)
        end)
        @test joint_pvalues(reference, wrong)[3] < alpha
    end

    samplers = (
        "MH prior" => MH(),
        "MH linked random walk" => MH(0.2 * I(2)),
        "HMC" => HMC(0.15, 4),
        "Gibbs MH" => Gibbs(@varname(s) => MH(), @varname(m) => MH()),
        "Gibbs HMC" => Gibbs(@varname(s) => MH(), @varname(m) => HMC(0.15, 4)),
    )
    for (index, (name, sampler)) in enumerate(samplers)
        @testset "$name" begin
            rng = Xoshiro(2886 + index)
            actual = joint_statistics(
                rng, n; kernel=draw -> posterior_draw(rng, sampler, draw)
            )
            ps = joint_pvalues(reference, actual)
            @info "Geweke joint-distribution check" sampler = name replications = n pvalues = Tuple(
                ps
            )
            @test all(>(alpha), ps)
        end
    end
end
