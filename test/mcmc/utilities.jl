module MCMCUtilitiesTests

using ..Models: gdemo_default
using Test: @test, @testset
using Turing

@testset "Timer" begin
    chain = sample(gdemo_default, MH(), 1000)
    @test only(chain.sampling_stats).duration >= 0.0
end

end
