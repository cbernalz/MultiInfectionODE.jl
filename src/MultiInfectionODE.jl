module MultiInfectionODE

# using
using Random
using Distributions
using Turing
using MCMCChains
using Statistics
using DynamicPPL: to_submodel
using StatsBase
using LineSearches
using AxisArrays
using Optim
using LinearAlgebra
using CSV
using DataFrames
using ForwardDiff
using OrdinaryDiffEq

# include
include("multi_i_ode.jl")
include("likelihood_helper.jl")
include("multi_infection_ode_model.jl")
include("rt_prior_models.jl")
include("helpers.jl")
include("MultiInfectionODE_fit_generate.jl")
include("init_compartment_prior_models.jl")

# export
export multi_i_ode!, setup_multi_i_ode_problem, wastewater_mean, unpack_multi_i_solution
export likelihood_helper
export multi_infection_ode_model
export MultiInfectionODE_fit_generate
export exp_init_compartment_prior_model, custom_init_compartment_prior_model
export Rₜ_rw_prior_model
export Rₜ_ibm_prior_model
export Rₜ_ibm_prior_model_loop
export ChainsCustomIndex
export get_gibbs_parameter_map, get_acceptance_rate

end