# Pre-release MCMC correctness checks

Before a release, run the **MCMC correctness** workflow manually from the Actions
tab, choosing the branch to be released. This supplements the ordinary test suite;
it does not publish a release or replace its other checks.

To run the same checks locally with Julia 1.11 or later, from this directory:

```sh
julia --project -e 'using Pkg; Pkg.instantiate()'
julia --project main.jl
```

The checks use independent replications of Geweke's joint-distribution test. Each
replication draws parameters and an observation from the model's joint
distribution, then runs a posterior kernel conditional on that observation. A
correct kernel preserves the joint distribution. Fresh initial states avoid
treating autocorrelated MCMC draws as independent observations in the two-sample
tests. No warmup or adaptive tuning is used.

The model includes a positive scale parameter and a dependent normal parameter.
Checks compare the scale, location, observation residual, and standardized location
against independent joint draws. A deliberately incorrect prior-only kernel must
fail the observation-residual check, even though it preserves the prior marginals.
The fixed seeds make failures reproducible; the conservative significance level
limits false rejections across the checked kernels and statistics.

This is a starting set of model/kernel combinations, not a proof of correctness
for every model or sampler. In particular, adaptation and discrete/particle
samplers need separate coverage.

Reference: Geweke (2004), “Getting it right: Joint distribution tests of posterior
simulators”, *Journal of the American Statistical Association*, 99(467), 799–804.
