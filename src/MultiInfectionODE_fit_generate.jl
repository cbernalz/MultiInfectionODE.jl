"""
    MultiInfectionODE_fit_generate(...)

# Arguments
    - `data_wastewater`: Vector of wastewater measurements.
    - `obstime_wastewater`: Vector of observation times corresponding to the wastewater measurements.
    - `s`: Number of sub-compartments for the E and I compartments in the ODE model.
    - `Rₜ_prior_model`: Prior model for the time-varying reproduction number Rₜ.
    - `γ_prior`: Prior distribution parameters for the transition rate from E to I (mean and sd on log scale).
    - `ν_prior`: Prior distribution parameters for the transition rate from I to R (mean and sd on log scale).
    - `η_prior`: Prior distribution parameters for the transition rate from R to S (mean and sd on log scale).
    - `σ_ww_prior`: Prior distribution parameters for the standard deviation of the wastewater measurement noise (mean and sd on log scale).
    - `compartment_priors`: A named tuple containing prior distribution parameters for the initial values of each compartment (mean and sd on log scale).
    - `n_samples`: Number of posterior samples to draw. Default is 500.
    - `n_chains`: Number of MCMC chains to run. Default is 1.
    - `n_discard_initial`: Number of initial samples to discard as burn-in. Default is 0.
    - `seed`: Random seed for reproducibility. Default is 2024.
    - `init_params`: Initial parameters for MCMC sampling. Default is nothing, which will use the default initialization of the sampler.
    - `forecast`: Boolean indicating whether to generate forecasts. Default is false.
    - `forecast_days`: Number of days to forecast if `forecast` is true. Default is 14.

# Returns
    A named tuple containing the following fields:
    - `posterior_predictive`: DataFrame of posterior predictive samples.
    - `posterior_generated_quantities`: DataFrame of posterior generated quantities.
    - `posterior_samples`: DataFrame of posterior samples.
    - `prior_predictive`: DataFrame of prior predictive samples.
    - `prior_generated_quantities`: DataFrame of prior generated quantities.
    - `prior_samples`: DataFrame of prior samples.

"""
function MultiInfectionODE_fit_generate(
    data_wastewater,
    obstime_wastewater,
    Rₜ_prior_model,
    init_compartment_prior_model,
    γ_prior = (mean = log(1/7), sd = 0.25),
    ν_prior = (mean = log(1/7), sd = 0.25),
    η_prior = (mean = log(2/18), sd = 0.25),
    σ_ww_prior = (mean = log(0.1), sd = 0.25),
    ρ_prior = (mean = log(1), sd = 0.025);
    sampler = nothing,
    proposal_sd::Float64 = 0.1,
    n_samples::Int64 = 500, n_chains::Int64 = 1,
    n_discard_initial::Int64 = 0,
    seed::Int64 = 2024,
    init_params = nothing,
    forecast::Bool = false, forecast_days::Int64 = 14
)

    ## Obstime processing -----------------------------
    obstime_wastewater = convert(Vector{Float64}, obstime_wastewater)

    if forecast
        last_value = obstime_wastewater[end]

        obstime_wastewater_pred = vcat(
            obstime_wastewater,
            collect((last_value + 1):(last_value + forecast_days))
        )

        data_wastewater_fit = data_wastewater

        data_wastewater_gq = vcat(
            data_wastewater,
            repeat([data_wastewater[end]], forecast_days)
        )

        missing_data_wastewater = repeat([missing], length(obstime_wastewater_pred))
    else
        obstime_wastewater_pred = obstime_wastewater
        data_wastewater_fit = data_wastewater
        data_wastewater_gq = data_wastewater
        missing_data_wastewater = repeat([missing], length(obstime_wastewater_pred))
    end


    ## Models ------------------------------
    my_model_fit = multi_infection_ode_model(
        data_wastewater = data_wastewater_fit,
        obstime_wastewater = obstime_wastewater,
        Rₜ_prior_model = Rₜ_prior_model,
        init_compartment_prior_model = init_compartment_prior_model,
        γ_prior = γ_prior,
        ν_prior = ν_prior,
        η_prior = η_prior,
        σ_ww_prior = σ_ww_prior,
        ρ_prior = ρ_prior
    )

    my_model_gq = multi_infection_ode_model(
        data_wastewater = data_wastewater_gq,
        obstime_wastewater = obstime_wastewater_pred,
        Rₜ_prior_model = Rₜ_prior_model,
        init_compartment_prior_model = init_compartment_prior_model,
        γ_prior = γ_prior,
        ν_prior = ν_prior,
        η_prior = η_prior,
        σ_ww_prior = σ_ww_prior,
        ρ_prior = ρ_prior
    )

    my_model_predictive = multi_infection_ode_model(
        data_wastewater = missing_data_wastewater,
        obstime_wastewater = obstime_wastewater_pred,
        Rₜ_prior_model = Rₜ_prior_model,
        init_compartment_prior_model = init_compartment_prior_model,
        γ_prior = γ_prior,
        ν_prior = ν_prior,
        η_prior = η_prior,
        σ_ww_prior = σ_ww_prior,
        ρ_prior = ρ_prior
    )


    timing = Dict{Symbol, Float64}()

    ## Posterior Sampling ------------------------------
    println("Sampling from posterior...")
    Random.seed!(seed)
    # Default Sampler used if no sampler is provided
    if sampler === nothing
        println("No sampler provided. Using default MH within Gibbs sampler.")
        println("Proposals will use a random walk with proposal standard deviation: $proposal_sd.")
        parameter_names = collect(keys(rand(my_model_fit)))
        sampler = Gibbs(
            (p => MH(reshape([proposal_sd^2], 1, 1)) for p in parameter_names)...
        )
    else
        println("Using provided sampler.  Input proposal_sd will be ignored.")
    end

    timing[:posterior_sampling] = @elapsed begin
        if init_params === nothing
            samples = sample(
                my_model_fit,
                sampler,
                MCMCThreads(),
                n_samples,
                n_chains;
                discard_initial = n_discard_initial,
                chain_type = MCMCChains.Chains
            )
        else
            samples = sample(
                my_model_fit,
                sampler,
                MCMCThreads(),
                n_samples,
                n_chains;
                discard_initial = n_discard_initial,
                init_params = init_params,
                chain_type = MCMCChains.Chains
            )
        end
    end
    acceptance_rate = get_acceptance_rate(samples, sampler)
    posterior_samples_df = DataFrame(samples)
    println("Posterior sampling complete.")


    ## Posterior Predictive and Generated Quantities ------------------------------
    timing[:posterior_generation] = @elapsed begin
        posterior_gq_raw = generated_quantities(my_model_gq, samples)
        posterior_indices_to_keep = .!isnothing.(posterior_gq_raw)
        posterior_samples_keep = ChainsCustomIndex(samples, posterior_indices_to_keep)

        Random.seed!(seed)
        posterior_predictive = predict(my_model_predictive, posterior_samples_keep)

        println("Generating posterior quantities...")
        posterior_gq = generated_quantities(my_model_gq, posterior_samples_keep)
        println("Generation of posterior quantities complete.")

        chains = DataFrame(posterior_samples_keep).chain
        iters = DataFrame(posterior_samples_keep).iteration
        posterior_gq_augmented = [
            merge(posterior_gq[i], (
                chain = chains[i],
                iteration = iters[i]
            ))
            for i in eachindex(posterior_gq)
        ]
    end

    ## Prior Sampling ------------------------------
    println("Sampling from prior...")
    Random.seed!(seed)

    timing[:prior_sampling] = @elapsed begin
        prior_samples = sample(
            my_model_gq,
            Prior(),
            MCMCThreads(),
            400,
            1;
            chain_type = MCMCChains.Chains
        )
    end

    prior_samples_df = DataFrame(prior_samples)
    println("Prior sampling complete.")


    ## Prior Predictive and Generated Quantities ------------------------------
    timing[:prior_generation] = @elapsed begin
        prior_gq_raw = generated_quantities(my_model_gq, prior_samples)
        prior_indices_to_keep = .!isnothing.(prior_gq_raw)
        prior_samples_keep = ChainsCustomIndex(prior_samples, prior_indices_to_keep)

        Random.seed!(seed)
        prior_predictive = predict(my_model_predictive, prior_samples_keep)

        println("Generating prior quantities...")
        prior_gq = generated_quantities(my_model_gq, prior_samples_keep)
        println("Generation of prior quantities complete.")

        chains = DataFrame(prior_samples_keep).chain
        iters = DataFrame(prior_samples_keep).iteration
        prior_gq_augmented = [
            merge(prior_gq[i], (
                chain = chains[i],
                iteration = iters[i]
            ))
            for i in eachindex(prior_gq)
        ]
    end

    timing[:posterior_total] = timing[:posterior_sampling] + timing[:posterior_generation]
    timing[:prior_total] = timing[:prior_sampling] + timing[:prior_generation]
    timing[:total] = timing[:posterior_total] + timing[:prior_total]
    ## Return results ------------------------------
    return (
        posterior_predictive = DataFrame(posterior_predictive),
        posterior_generated_quantities = posterior_gq_augmented,
        posterior_samples = posterior_samples_df,

        prior_predictive = DataFrame(prior_predictive),
        prior_generated_quantities = prior_gq_augmented,
        prior_samples = prior_samples_df,

        timing = (; timing...),

        acceptance_rate = acceptance_rate
    )

end