import Pkg
Pkg.activate(@__DIR__)
using MIOCP_algs

@doc raw"""
    run_example_TR(name::String; nt = nothing, β = nothing, p = nothing, seed = nothing)

Solve a predefined optimization problem specified by `name` using the trust region algorithm.
Choose the discretization by specifying the number of timesteps `nt` and modify TV parameters
`β`, `p`. Assign a `seed` for reproducable results.
"""
function run_example_TR(name::String; nt = nothing, beta = nothing, p = nothing, seed = nothing)

    # Process keyword arguments
    kwargs = Dict{Symbol,Any}()
    if !isnothing(nt)
        @assert (typeof(nt) <: Integer && nt>0) "`nt` must be a positive integer" 
        kwargs[:nt] = nt
    end
    if !isnothing(beta)
        @assert (beta≥0) "`β` needs to be positive"
        kwargs[:β] = beta
    end
    if !isnothing(p)
        @assert (p≥1) "`p` needs to be in [1,∞]"
        kwargs[:p] = p
    end

    # Choose recommended algorithm parameters depending on problem
    if name == "fishing"
        params = TR_parameters()
    elseif name == "doubletank"
        params = TR_parameters()
    elseif name == "vanderpol"
        params = TR_parameters(Δ⁰ = 1)
    elseif name == "convolution"
        params = TR_parameters(Δ⁰ = .125, Cv_bound = 1e-5)
    elseif name == "heat"
        params = TR_parameters()
    elseif name == "mixeddoubletank"
        params = TR_parameters()
    elseif name == "fuller"
        params = TR_parameters(γ0 = 10., ε_stop = 1e-6, Cu_bound = 1e-8)
    elseif name == "mixedheat"
        params = TR_parameters(ε_stop = 1e-2, γ0 = 1e-4)
    elseif name == "heat2"
        params = TR_parameters()
    elseif name == "HVAC"
        params = TR_parameters(Δ⁰ = 6.)
    elseif name == "quantumH2"
        params = TR_parameters(Δ⁰ = .5)
    elseif name == "quantumLiH"
        params = TR_parameters(Δ⁰ = 2.)
    else
        error("I do not know the problem \"$name\".")
    end

    # Run algorithm
    if isnothing(seed)
        obj = run_example(name,params,TR_alt; kwargs...)
    else
        obj = get_example(name; kwargs...)
        x0 = rand_func(obj; rng = seed)
        obj = TR_alt(obj,params;x0 = x0)
    end

    # Display and save results
    J = eval_f!(obj)
    eval_df!(obj)
    println("Objective: ", J + obj.β*TV_p(obj.x[obj.nu+1:end,:],obj.p))
    println("Objective (no TV): $J")
    println("Cv final: ", calc_Cv(obj,obj.x[obj.nu+1:end,:],obj.df[obj.nu+1:end,:], Val(obj.p)))
    plot_results(obj; name = name)
end


@doc raw"""
    run_example_prox(name::String; nt = nothing, beta = nothing, p = nothing, seed = nothing )

Solve a predefined optimization problem specified by `name` using the proximal gradient algorithm.
Choose the discretization by specifying the number of timesteps `nt` and modify TV parameters
`β`, `p`. Assign a `seed` for reproducable results.
"""
function run_example_prox(name::String; nt = nothing, beta = nothing, p = nothing, seed = nothing)

    # Process keyword arguments
    kwargs = Dict{Symbol,Any}()
    if !isnothing(nt)
        @assert (typeof(nt) <: Integer && nt>0) "`nt` must be a positive integer" 
        kwargs[:nt] = nt
    end
    if !isnothing(beta)
        @assert (beta≥0) "`β` needs to be positive"
        kwargs[:β] = beta
    end
    if !isnothing(p)
        @assert (p≥1) "`p` needs to be in [1,∞]"
        kwargs[:p] = p
    end

    # Choose recommended algorithm parameters depending on problem
    if name == "fishing"
        params = prox_parameters(τ0 = 1.)
    elseif name == "doubletank"
        params = prox_parameters()
    elseif name == "vanderpol"
        params = prox_parameters()
    elseif name == "convolution"
        params = prox_parameters(τ0 = 1000., Cv_bound = 1e-5)
    elseif name == "heat"
        params = prox_parameters()
    elseif name == "mixeddoubletank"
        params = prox_parameters()
    elseif name == "fuller"
        params = prox_parameters()
    elseif name == "mixedheat"
        params = prox_parameters(accuracy = 1e-3,γ0 = 1e-4, τ0 = 1e-6)
    elseif name == "heat2"
        params = prox_parameters()
    elseif name == "HVAC"
        params = prox_parameters(τ0 = .1)
    elseif name == "quantumH2"
        params = prox_parameters(τ0 = 5.)
    elseif name == "quantumLiH"
        params = prox_parameters(τ0 = 10.)
    else
        error("I do not know the problem \"$name\".")
    end

    # Run algorithm
    if isnothing(seed)
        obj = run_example(name,params,prox; kwargs...)
    else
        obj = get_example(name; kwargs...)
        x0 = rand_func(obj; rng = seed)
        obj = prox(obj,params;x0 = x0)
    end
    

    # Display and save results
    J = eval_f!(obj)
    println("Objective: ", J + obj.β*TV_p(obj.x[obj.nu+1:end,:],obj.p))
    println("Objective (no TV): $J")
    plot_results(obj; name = name)
end


@doc raw"""
    run_example_TRbound(name::String; nt = nothing, kappa = nothing, Gmax = nothing, seed = nothing)

Solve a predefined optimization problem specified by `name` using the trust region algorithm.
Choose the discretization by specifying the number of timesteps `nt` and choose the variation constraint
by specifying `kappa` and `Gmax`. Assign a `seed` for reproducable results.
"""
function run_example_TRbound(name::String; nt = nothing, kappa = nothing, Gmax = nothing, seed = nothing)

    # Process keyword arguments
    kwargs = Dict{Symbol,Any}()
    if !isnothing(nt)
        @assert (typeof(nt) <: Integer && nt>0) "`nt` must be a positive integer" 
        kwargs[:nt] = nt
    end
    if !isnothing(kappa)
        @assert (kappa in [1,2,3,4]) "`kappa` can only take the values in {1,2,3,4}"
        kwargs[:κ] = kappa
    end
    if !isnothing(Gmax)
        @assert Gmax>0 "`Gmax` must be positive"
        kwargs[:Gmax] = Gmax
    end

    # Choose recommended algorithm parameters depending on problem
    if name == "quantumH2bound"
        params = TR_parameters(Δ⁰ = .5)
    else
        error("Problem \"$name\" not implemented yet in the case of constrained variation.")
    end

    # Run algorithm
    if isnothing(seed)
        obj = run_example(name,params,TR_bound; kwargs...)
    else
        obj = get_example(name; kwargs...)
        x0 = rand_func_bound(obj; rng = seed)
        obj = TR_bound(obj,params;x0 = x0)
    end

    # Display and save results
    J = eval_f!(obj)
    eval_df!(obj)
    println("Objective: ", J)
    println("Variation: ", G_constr(obj, obj.x[obj.nu+1:end,:]))
    println("Cv final: ", calc_Cv(obj,obj.x[obj.nu+1:end,:],obj.df[obj.nu+1:end,:], Val(2)))
    plot_results(obj; name = name[1:end-5])
end