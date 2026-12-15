
#!/usr/bin/env julia

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using MultiInfectionODE
using CSV
using DataFrames
using Random
using Turing

# ============================================================
# USER SETTINGS
# ============================================================

# Input data
DATA_FILE = joinpath(
    @__DIR__,
    "..",
    #"..",
    "infection-age-ww-shedding/data/simulation-data/full-100-seeds/MultiInfectionODE/sim-seed-1.csv"
)

TIME_COLUMN = :time
OBSERVATION_COLUMN = :obs_log_gene_copies1

# Simulation settings
MAX_TIME = Inf

# MCMC settings
SAMPLER = NUTS()
N_SAMPLES = 10
N_DISCARD = 10
N_CHAINS = 1
N_THINNING = 20
PROPOSAL_SD = 0.2

RANDOM_SEED = 1234

# Model configuration
N_I = 7
N_R = 2
INCLUDE_R_SHEDDING = true

SHEDDING_WEIGHTS = [
    0.05, 0.4, 0.8, 0.4, 0.2,
    0.1, 0.05, 0.025, 0.0125
]

SHEDDING_SCALE = 1e7

RT_STEPS = 7.0
RT_PRIOR = :forw   # :ibm or :forw

# ============================================================
# PRIORS
# ============================================================

priors = Dict{Symbol, Any}(
    :γ_prior => (mean=log(1/7), sd=0.05),
    :ν_prior => (mean=log(1/7), sd=0.05),
    :η_prior => (mean=log(2/18), sd=0.05),

    :σ_ww_prior => (mean=log(0.3), sd=0.05),
    :ρ_prior => (mean=log(0.000001), sd=0.15),

    :I₀_prior => (mean=log(500.0), sd=0.01),
    :E₀_prior => (mean=log(3500.0), sd=0.01),
    :R₀_prior => (mean=log(800.0), sd=0.01),

    # IBM Rt prior
    :log_R₁_prior => (mean=log(0.85), sd=0.05),
    #:σ_R₁_prior => (mean=log(0.95), sd=0.3),
    :σ_Rₜ_prior => (mean=log(0.25), sd=0.3),
    #:log_R₁_prime_prior => (mean=0.0, sd=0.01),
)

# ============================================================
# LOAD DATA
# ============================================================

println("Loading data: $DATA_FILE")

df = CSV.read(DATA_FILE, DataFrame)

times = Float64.(df[!, TIME_COLUMN])
observations = Float64.(df[!, OBSERVATION_COLUMN])

keep = times .<= MAX_TIME
times = times[keep]
observations = observations[keep]

@assert !isempty(times) "No observations loaded"
@assert length(times) == length(observations)
@assert issorted(times)

println("Observations: $(length(times))")
println("Time range: $(first(times)) - $(last(times))")

# ============================================================
# RT PRIOR
# ============================================================

rt_knots = Float64.(
    collect(
        1:RT_STEPS:
        ceil(last(times) / RT_STEPS) * RT_STEPS
    )
)

function make_rt_prior(priors, knots, mode)

    if mode == :forw
        return MultiInfectionODE.Rₜ_rw_prior_model(
            knots;
            log_R₁_prior=priors[:log_R₁_prior],
            σ_Rₜ_prior=priors[:σ_Rₜ_prior],
        )
    elseif mode == :ibm
        return MultiInfectionODE.Rₜ_ibm_prior_model_loop(
            knots;
            log_R₁_prior=priors[:log_R₁_prior],
            σ_R₁_prior=priors[:σ_R₁_prior],
            σ_Rₜ_prior=priors[:σ_Rₜ_prior],
            log_R₁_prime_prior=priors[:log_R₁_prime_prior],
        )
    else
        error("Unknown Rt prior: $mode")
    end
end

rt_model = make_rt_prior(priors, rt_knots, RT_PRIOR)

# ============================================================
# INITIAL COMPARTMENT PRIOR
# ============================================================

internals = MultiInfectionODE.custom_init_compartment_prior_model(;
    ode_config=(
        n_I=N_I,
        n_R=N_R,
        include_R_shedding=INCLUDE_R_SHEDDING,
        shedding_weights=(
            (SHEDDING_WEIGHTS ./ sum(SHEDDING_WEIGHTS)) .* SHEDDING_SCALE
        ),
    ),
    E_prior=priors[:E₀_prior],
    I_priors=priors[:I₀_prior],
    R_priors=priors[:R₀_prior],
)

# ============================================================
# INITIAL MCMC PARAMETERS
# ============================================================

init_I = (;
    (
        Symbol("init_compartment_module.I_non_centered[$i]") => 0.0
        for i in 1:N_I
    )...
)

init_R = (;
    (
        Symbol("init_compartment_module.R_non_centered[$i]") => 0.0
        for i in 1:N_R
    )...
)

if RT_PRIOR == :ibm

    rt_init = (
        var"Rₜ_module.σ_R₁_non_centered"=0.0,
        var"Rₜ_module.σ_Rₜ_non_centered"=0.0,
        var"Rₜ_module.log_R₁_non_centered"=0.0,
        var"Rₜ_module.slope₁_non_centered"=0.0,
        var"Rₜ_module.Z₁"=zeros(2),
        var"Rₜ_module.Z"=zeros(2, length(rt_knots)-1),
    )

elseif RT_PRIOR == :forw

    rt_init = (
        var"Rₜ_module.Rₜ_params_non_centered"=zeros(length(rt_knots)+1),
    )

else
    error("Unknown Rt prior: $RT_PRIOR")
end

init = merge(
    rt_init,
    init_I,
    init_R,
    (
        γ_non_centered=0.0,
        ν_non_centered=0.0,
        η_non_centered=0.0,
        σ_ww_non_centered=0.0,
        ρ_non_centered=0.0,
        var"init_compartment_module.E_non_centered"=0.0,
        var"init_compartment_module.R1_non_centered"=0.0,
    )
)

# ============================================================
# RUN MODEL
# ============================================================

println("\nStarting MultiInfectionODE fit...")
println("Rt prior: $RT_PRIOR")
println("Rt knots: $rt_knots")

Random.seed!(RANDOM_SEED)

elapsed = @elapsed begin

    result = MultiInfectionODE.MultiInfectionODE_fit_generate(
        observations,
        times,
        rt_model,
        internals,
        priors[:γ_prior],
        priors[:ν_prior],
        priors[:η_prior],
        priors[:σ_ww_prior],
        priors[:ρ_prior];

        sampler = SAMPLER,
        proposal_sd=PROPOSAL_SD,

        n_samples=N_SAMPLES,
        n_discard_initial=N_DISCARD,
        n_chains=N_CHAINS,

        seed=RANDOM_SEED,
        init_params=init,
        forecast=false,
    )

end

# ============================================================
# RESULTS
# ============================================================

println("\nFinished!")
println("Elapsed time: $(round(elapsed, digits=2)) seconds")

println("\nReturned object:")
println(typeof(result))

println("\nResult fields:")
for field in propertynames(result)
    println("  $field")
end

println("\nAcceptance rate:")
println(result.acceptance_rate)

println("\nTest completed successfully.")


