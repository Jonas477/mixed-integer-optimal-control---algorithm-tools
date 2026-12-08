# This script contains several functions to test the trust-region and proximal gradient algorithms of this package for different problems. The script was used
# to generate data presented in the Numerics section of the thesis *Mixed Integer Optimal Control Problems With Total Variation Regularization* 
# by Jonas Marko, Sections 6.2, 6.3

import Pkg
Pkg.activate(joinpath(@__DIR__,".."))
using MIOCP_algs

using Random
using StatsBase, Statistics
using Plots, StatsPlots
using DelimitedFiles

include("../src/Algorithms/HelpFunctions.jl")

function test_TR_params(par_A = nothing, par_B = nothing; instance = "fishing", nt = 1024, quant = 100,save = false, identifier = "testcomp" )  
    seed = 336699

    # Parameters to compare
    if isnothing(par_A)
        par_A = TR_parameters( log = false, measure_performance = true, Δ⁰ = .5, Cv_bound = 1e-5)
    end
    if isnothing(par_B)
        par_B = TR_parameters( log = false, measure_performance = true, Δ⁰ = .3, Cv_bound = 1e-5)
    end
    alg_A_vs_alg_B(TR_alt,TR_alt,par_A,par_B; test_instance = instance, test_nt = nt, test_quant = quant, 
                   save = save, identifier = identifier, seed = seed )
end

function test_prox_params(par_A = nothing, par_B = nothing; instance = "fishing", nt = 1024, quant = 100,save = false, identifier = "testcomp" )  
    seed = 336699

    # Parameters to compare
    if isnothing(par_A)
        par_A = prox_parameters( log = false, measure_performance = true, 
        accuracy = .1, 
        τ0 = 1000.,
        )
    end
    if isnothing(par_B)
        par_B = prox_parameters( log = false, measure_performance = true, 
        accuracy = 1e-4, 
        τ0 = 1000.,
        )
    end
    alg_A_vs_alg_B(prox,prox,par_A,par_B; test_instance = instance, test_nt = nt, test_quant = quant, 
                   save = save, identifier = identifier, seed = seed )
end

function compare_TR_TRalt(; instance = "mixedheat", nt = 512, quant = 100,save = true, 
    identifier = "TR_vs_TRalt", seed = 336699)

    # Parameters to compare
    par = TR_parameters( log = false, measure_performance = true, γ0 = 1e-4, ε_stop = 1e-2)

    alg_A_vs_alg_B(TR,TR_alt,par,par; test_instance = instance, test_nt = nt, test_quant = quant, 
                   save = save, identifier = identifier, seed = seed )
end

function compare_TRalt_TRsim(; instance = "mixedheat", nt = 512, quant = 100,save = true, 
    identifier = "TRalt_vs_TRsim", seed = 336699)

    # Parameters to compare
    par = TR_parameters( log = false, measure_performance = true, γ0 = 1e-4, ε_stop = 1e-2)

    alg_A_vs_alg_B(TR_alt,TR_sim,par,par; test_instance = instance, test_nt = nt, test_quant = quant, 
                   save = save, identifier = identifier, seed = seed )
end

function compare_prox_proxalt(; instance = "mixedheat", nt = 512, quant = 100,save = true, 
    identifier = "prox_vs_proxalt", seed = 336699)

    # Parameters to compare
    par = prox_parameters( log = false, measure_performance = true,
            τ0 = 1e-6, γ0 = 1e-4, accuracy = 1e-3)

    alg_A_vs_alg_B(prox,prox_alt,par,par; test_instance = instance, test_nt = nt, test_quant = quant, 
                   save = save, identifier = identifier, seed = seed )
end

function test_single_data(case = "TR"; instance = "convolution", nt = 512, quant = 100, seed = 336699)

    if instance == "fishing"
        par_A = TR_parameters(log = false, measure_performance = true)
        par_B = prox_parameters(log = false, measure_performance = true, τ0 = 1.)
    elseif instance == "convolution"
        par_A = TR_parameters(log = false, measure_performance = true, Δ⁰ = .125, Cv_bound = 1e-5)
        par_B = prox_parameters(log = false, measure_performance = true, τ0 = 1000., Cv_bound = 1e-5)
    elseif instance == "mixedheat"
        par_A = TR_parameters(log = false, measure_performance = true, ε_stop = 1e-2, γ0 = 1e-4)
        par_B = prox_parameters(log = false, measure_performance = true, accuracy = 1e-3,γ0 = 1e-4, τ0 = 1e-6)
    elseif instance == "HVAC"
        par_A = TR_parameters(log = false, measure_performance = true, Δ⁰ = 6.)
        par_B = prox_parameters(log = false, measure_performance = true, τ0 = .1)
    elseif instance == "quantumH2"
        par_A = TR_parameters(log = false, measure_performance = true, Δ⁰ = .5)
        par_B = prox_parameters(log = false, measure_performance = true, τ0 = 5.)
    else
        error("I do not know the problem \"$instance\".")
    end

    if case == "TR"
        generate_data(TR_alt,par_A;test_instance = instance, test_nt = nt, test_quant = quant, seed = seed)    
    else 
        generate_data(prox,par_B;test_instance = instance, test_nt = nt, test_quant = quant, seed = seed)    
    end

end

function get_data(instance, nt; quant = 1000, seed = 336699, save_best_x = true, identifier = "")

    if instance == "fishing"
        par_A = TR_parameters(log = false, measure_performance = true)
        par_B = prox_parameters(log = false, measure_performance = true, τ0 = 1.)
    elseif instance == "convolution"
        par_A = TR_parameters(log = false, measure_performance = true, Δ⁰ = .125, Cv_bound = 1e-5)
        par_B = prox_parameters(log = false, measure_performance = true, τ0 = 1000., Cv_bound = 1e-5)
    elseif instance == "mixedheat"
        par_A = TR_parameters(log = false, measure_performance = true, ε_stop = 1e-2, γ0 = 1e-4)
        par_B = prox_parameters(log = false, measure_performance = true, accuracy = 1e-3,γ0 = 1e-4, τ0 = 1e-6)
    elseif instance == "HVAC"
        par_A = TR_parameters(log = false, measure_performance = true, Δ⁰ = 6.)
        par_B = prox_parameters(log = false, measure_performance = true, τ0 = .1)
    elseif instance == "quantumH2"
        par_A = TR_parameters(log = false, measure_performance = true, Δ⁰ = .5)
        par_B = prox_parameters(log = false, measure_performance = true, τ0 = 5.)
    else
        error("I do not know the problem \"$instance\".")
    end

    # Save as
    name = instance*"_"*identifier*"_"*string(nt)

    alg_A_vs_alg_B(TR_alt,prox,par_A,par_B; test_instance = instance, test_nt = nt, test_quant = quant, 
                   save = true, identifier = name, seed = seed, save_best_x = save_best_x )

end

function get_a_lot_of_data()
    N1 = [512,1024,2048,4096]
    N2 = [128,256,512,1024]
    
    for N in N1
        get_data("convolution", N)
        get_data("fishing",N)
        get_data("quantumH2",N)
        # ca. 31 + 7 + 14  = 52 h
    end

    for N in N2
        get_data("HVAC",N)
        # ca 15h
    end
    get_data("mixedheat",128) # 5h
    get_data("mixedheat",256) # 14h
    get_data("mixedheat",512; quant = 100) # 10h 
    get_data("mixedheat",1024; quant = 100) # 9.5h

    # Test speed of Bellman solvers
    #= test_bellman(1)
    test_bellman(2)
    test_bellman(3)
    test_bellman(4) =#

    # Compare algorithms
    #= compare_TR_TRalt()
    compare_TRalt_TRsim()
    compare_prox_proxalt()
    
    test_Gmax("quantumH2bound", 2048) =#

    #= par = TR_parameters(log = false, measure_performance = true, Δ⁰ = .5)
    generate_data(TR_bound, par; test_instance = "quantumH2bound", test_nt = 1024,
        test_quant = 1000, save = true, identifier = "quantumH2bound_1024" , seed = 336699,
        save_best_x = true, bounded = true) =#
end

function alg_A_vs_alg_B(alg_A, alg_B, par_A, par_B; test_instance = "fishing", 
    test_nt = 1024, test_quant = 100, save = false, save_best_x = false, identifier = "testcomp" , seed = 1)
   
    Random.seed!(seed)

    # Initialize problem, algorithm, measurement vectors 
    obj = get_example(test_instance; nt = test_nt)
    nu = obj.nu
    nv = obj.nv

    t_total_A = zeros(Float64, test_quant)
    t_f_A = zeros(Float64, test_quant)
    t_df_A = zeros(Float64, test_quant)
    t_subu_A = zeros(Float64, test_quant)
    t_subv_A = zeros(Float64, test_quant)
    calls_bell_A = zeros(Int64, test_quant)
    J_A = zeros(Float64, par_A.maxiter+1, test_quant)
    if nu>0
        Cu_A = zeros(Float64, par_A.maxiter+1, test_quant)
    end
    if nv>0
        Cv_A = zeros(Float64, par_A.maxiter+1, test_quant)
    end
    iters_A = zeros(Int64, test_quant)
    TV_A = zeros(Float64, par_A.maxiter+1, test_quant)

    t_total_B = zeros(Float64, test_quant)
    t_f_B = zeros(Float64, test_quant)
    t_df_B = zeros(Float64, test_quant)
    t_subu_B = zeros(Float64, test_quant)
    t_subv_B = zeros(Float64, test_quant)
    calls_bell_B = zeros(Int64, test_quant)
    J_B = zeros(Float64, par_B.maxiter+1, test_quant)
    if obj.nu>0
        Cu_B = zeros(Float64, par_B.maxiter+1, test_quant)
    end
    if obj.nv>0
        Cv_B = zeros(Float64, par_B.maxiter+1, test_quant)
    end
    iters_B = zeros(Int64, test_quant)
    TV_B = zeros(Float64, par_B.maxiter+1, test_quant)

    initial_rngs = sample(1:10^10,test_quant,replace = false)

    # Initial runs, not part of measurements
    test_obj = get_example(test_instance; nt = 5)
    alg_A(test_obj,par_A)
    alg_B(test_obj,par_B)

    println("Iterating...")
    # Print loading bar
    print("\r")
    printstyled("║", bold=true)
    print(" "^50)
    printstyled("║", bold=true)
    print(" 0 % ")

    best_x0_A = zeros(Float64, size(obj.x))
    best_x0_B = zeros(Float64, size(obj.x))

    J_A_min = Inf
    J_B_min = Inf

    # Solve problem test_quant times with both parameter sets, record measurements in vectors
    for i=1:test_quant

        x0 = rand_func(obj; rng = initial_rngs[i])
        
        # Calculate and assign algorithm parameters
        if nu>0 && nv>0
            J_A[:,i], t_A, calls_bell_A[i], iters_A[i], Cu_A[:,i], Cv_A[:,i], TV_A[:,i] = alg_A(obj,par_A; x0 = x0) 
            J_B[:,i], t_B, calls_bell_B[i], iters_B[i], Cu_B[:,i], Cv_B[:,i], TV_B[:,i] = alg_B(obj,par_B; x0 = x0) 
        else
            # nv>0 here
            J_A[:,i], t_A, calls_bell_A[i], iters_A[i], Cv_A[:,i], TV_A[:,i] = alg_A(obj,par_A; x0 = x0) 
            J_B[:,i], t_B, calls_bell_B[i], iters_B[i], Cv_B[:,i], TV_B[:,i] = alg_B(obj,par_B; x0 = x0) 
        end
        t_total_A[i], t_f_A[i], t_df_A[i], t_subu_A[i], t_subv_A[i] = t_A
        t_total_B[i], t_f_B[i], t_df_B[i], t_subu_B[i], t_subv_B[i] = t_B


        if save_best_x
            J_A_temppad = padded_results(J_A[:,i:i], Inf)
            J_B_temppad = padded_results(J_B[:,i:i], Inf)
            TV_A_temppad = padded_results(TV_A[:,i:i],-1.)
            TV_B_temppad = padded_results(TV_A[:,i:i],-1.)

            if J_A_temppad[end,1] + obj.β* TV_A_temppad[end,1] < J_A_min
                J_A_min = J_A_temppad[end,1] + obj.β* TV_A_temppad[end,1]
                best_x0_A .= x0
            end
            if J_B_temppad[end,1] + obj.β* TV_B_temppad[end,1] < J_B_min
                J_B_min = J_B_temppad[end,1] + obj.β* TV_B_temppad[end,1]
                best_x0_B .= x0
            end
        end

        # Print loading bar
        percent = 100*i/test_quant
        perc_half = Int(floor(percent/2))
        filled = "█"^perc_half
        if percent/2 - perc_half ≥ 0.5
            filled *= "▌"
            empty = " "^(49-perc_half)
        else
            empty  = " "^(50-perc_half)
        end

        print("\r")
        printstyled("║", bold=true)
        print(filled*empty)
        printstyled("║", bold=true)
        print(" ",Int(floor(percent))," % ")
    end
    printstyled("\nFinished calculations, plotting dashboard.\n", color=:green)

    # Modify Cu, Cv
    if nu>0
        Cu_A_padded = padded_results(Cu_A, -1.)
        Cu_B_padded = padded_results(Cu_B, -1.)
    end
    Cv_A_padded = padded_results(Cv_A, -1.)
    Cv_B_padded = padded_results(Cv_B, -1.)
    J_A_padded = padded_results(J_A, Inf)
    J_B_padded = padded_results(J_B, Inf)
    TV_A_padded = padded_results(TV_A,-1.)
    TV_B_padded = padded_results(TV_B,-1.)

    # If best x should be saved, reconstruct it from the best x0
    if save_best_x
        obj2 = get_example(test_instance; nt = test_nt)
        par_A_rec = typeof(par_A)(par_A, measure_performance = false)
        par_B_rec = typeof(par_B)(par_B, measure_performance = false)
        obj_A = alg_A(obj, par_A_rec; x0 = best_x0_A)
        obj_B = alg_B(obj2, par_B_rec; x0 = best_x0_B)

        writedlm("data_files/bestcontrol_A_"*identifier*".dat", obj_A.x)
        writedlm("data_files/bestcontrol_B_"*identifier*".dat", obj_B.x)
    end


    ## Plot dashboard of results

    # Objectives - boxplots
    p_obj = boxplot(["Objective (A)" "Objective (B)"], [J_A_padded[end,:] J_B_padded[end,:]], 
        title="Final Objective J(x)", 
        ylabel="Objective Value", 
        color=[:lightblue :orange], 
        legend=false)

    # Iterations and subproblem calls - boxplots 
    p_iters = boxplot(["Iters (A)" "Iters (B)" "Bellman calls (A)" "Bellman calls (B)"], 
        [iters_A iters_B calls_bell_A calls_bell_B], 
        title="Iterations vs Bellman calls", 
        ylabel="Count", 
        color=[:lightblue :orange :lightblue :orange], 
        legend=false)

    # criticality measures - boxplots, log scale
    safe_log(x) = max(x, 1e-16) 
    if nu == 0
        p_crit = boxplot(["Cv (A)" "Cv (B)"], 
            [safe_log.(Cv_A_padded[end,:]) safe_log.(Cv_B_padded[end,:])],
            title="Final Criticality (Log Scale)", 
            ylabel="Criticality", 
            yscale=:log10,
            color=[:lightblue :orange],
            legend=false)
    else
        p_crit = boxplot(["Cu (A)" "Cu (B)" "Cv (A)" "Cv (B)"], 
            [safe_log.(Cu_A_padded[end,:]) safe_log.(Cu_B_padded[end,:]) safe_log.(Cv_A_padded[end,:]) safe_log.(Cv_B_padded[end,:])],
            title="Final Criticality (Log Scale)", 
            ylabel="Criticality", 
            yscale=:log10,
            color=[:lightblue :orange :lightblue :orange],
            legend=false)
    end

    # Total time - scatterplot
    p_time = boxplot(["Total time A" "Total time B"], [t_total_A t_total_B], 
        title="Total Time: A vs B", 
        ylabel="Time (s)", 
        color=[:lightblue :orange],
        legend=false)

    # Times - bar chart (averages)
    if nu == 0
        time_cats = ["f", "df", "subprob v"]
        avg_t_A = [mean(t_f_A), mean(t_df_A), mean(t_subv_A)]
        avg_t_B = [mean(t_f_B), mean(t_df_B), mean(t_subv_B)]
    else
        time_cats = ["f", "df", "subprob u", "subprob v"]
        avg_t_A = [mean(t_f_A), mean(t_df_A), mean(t_subu_A), mean(t_subv_A)]
        avg_t_B = [mean(t_f_B), mean(t_df_B), mean(t_subu_B), mean(t_subv_B)]
    end
        
    p_t_break = groupedbar(time_cats, [avg_t_A avg_t_B], 
        labels=["Variant A" "Variant B"], 
        title="Average Time Breakdown", 
        ylabel="Seconds", 
        bar_position=:dodge,
        color=[:lightblue :orange])


    # Times - boxplots (f + df against Bellman)
    p_t_specific = boxplot(
    ["f + df (A)" "f + df (B)" "Bellman (A)" "Bellman (B)"], 
    [(t_f_A .+ t_df_A) (t_f_B .+ t_df_B) t_subv_A t_subv_B],
    title="Time: f+df vs Bellman", 
    ylabel="Seconds",
    color=[:lightblue :orange :lightblue :orange],
    legend=false
    )

    # Dashboard
    dashboard = plot(p_obj, p_iters, 
                     p_crit, 
                     p_time, 
                     p_t_break, p_t_specific, 
                     layout=(3, 2),          
                     size=(1200, 1000),     
                     margin=6Plots.mm, # no overlapping
                     plot_title="Algorithm Comparison: Variant A vs Variant B")

    display(dashboard)

    # Save data files if desired
    if save
        t_fdf_A = t_f_A .+ t_df_A
        t_fdf_B = t_f_B .+ t_df_B

        save_latex_format(t_total_A,t_total_B,"total_time_"*identifier)
        save_latex_format(t_f_A,t_f_B,"t_f_"*identifier)
        save_latex_format(t_df_A,t_df_B,"t_df_"*identifier)
        save_latex_format(t_fdf_A,t_fdf_B,"t_fdf_"*identifier)
        save_latex_format(t_subv_A,t_subv_B,"t_subv_"*identifier)
        save_latex_format(iters_A,iters_B,"iters_"*identifier)
        save_latex_format(calls_bell_A,calls_bell_B,"subvsolves_"*identifier)
        save_latex_format(TV_A,TV_B,"TV_"*identifier)
        writedlm("data_files/CvA_"*identifier*".dat", Cv_A_padded)
        writedlm("data_files/CvB_"*identifier*".dat", Cv_B_padded)
        writedlm("data_files/J_A_"*identifier*".dat", J_A_padded)
        writedlm("data_files/J_B_"*identifier*".dat", J_B_padded)
        writedlm("data_files/TV_A_"*identifier*".dat", TV_A_padded)
        writedlm("data_files/TV_B_"*identifier*".dat", TV_B_padded)
        
        if nu>0
            save_latex_format(t_subu_A,t_subu_B,"t_subu_"*identifier)
            writedlm("data_files/CuA_"*identifier*".dat", Cu_A_padded)
            writedlm("data_files/CuB_"*identifier*".dat", Cu_B_padded) 
        end
    end

end

# Like alg_A vs alg_B but for only one algorithm
function generate_data(alg, par; test_instance = "fishing", test_nt = 1024,
    test_quant = 100, save = false, identifier = "testcomp" , seed = 1, save_best_x = false, bounded = false)
   
    Random.seed!(seed)

    # Initialize problem, algorithm, measurement vectors 
    obj = get_example(test_instance; nt = test_nt)
    nu = obj.nu
    nv = obj.nv

    t_total_A = zeros(Float64, test_quant)
    t_f_A = zeros(Float64, test_quant)
    t_df_A = zeros(Float64, test_quant)
    t_subu_A = zeros(Float64, test_quant)
    t_subv_A = zeros(Float64, test_quant)
    calls_bell_A = zeros(Int64, test_quant)
    J_A = zeros(Float64, par.maxiter+1, test_quant)
    if nu>0
        Cu_A = zeros(Float64, par.maxiter+1, test_quant)
    end
    if nv>0
        Cv_A = zeros(Float64, par.maxiter+1, test_quant)
    end
    iters_A = zeros(Int64, test_quant)
    if !bounded
        TV_A = zeros(Float64, par.maxiter+1, test_quant)
    else
        G = zeros(Float64, test_quant)
    end

    initial_rngs = sample(1:10^10,test_quant,replace = false)

    # Initial runs, not part of measurements
   
    test_obj = get_example(test_instance; nt = 10)
    if bounded
        test_obj = get_example(test_instance; nt = test_obj.Gmax + 10)
    end
    alg(test_obj,par)

    best_x0_A = zeros(Float64, size(obj.x))
    J_A_min = Inf

    println("Iterating...")
    # Print loading bar
    print("\r")
    printstyled("║", bold=true)
    print(" "^50)
    printstyled("║", bold=true)
    print(" 0 % ")

    # Solve problem test_quant times with both parameter sets, record measurements in vectors
    for i=1:test_quant
        
        # Calculate and assign algorithm parameters for A
        if !bounded
            x0 = rand_func(obj; rng = initial_rngs[i])
            if nu>0 && nv>0
                J_A[:,i], t, calls_bell_A[i], iters_A[i], Cu_A[:,i], Cv_A[:,i], TV_A[:,i] = alg(obj,par; x0 = x0) 
            else # nv>0 here
                J_A[:,i], t, calls_bell_A[i], iters_A[i], Cv_A[:,i], TV_A[:,i] = alg(obj,par; x0 = x0) 
            end
        else
            x0 = rand_func_bound(obj; rng = initial_rngs[i])
            if nu>0 && nv>0
                J_A[:,i], t, calls_bell_A[i], iters_A[i], Cu_A[:,i], Cv_A[:,i], G[i] = alg(obj,par; x0 = x0) 
            else # nv>0 here
                J_A[:,i], t, calls_bell_A[i], iters_A[i], Cv_A[:,i], G[i] = alg(obj,par; x0 = x0) 
            end
        end
    
        t_total_A[i], t_f_A[i], t_df_A[i], t_subu_A[i], t_subv_A[i] = t


        if save_best_x
            J_A_temppad = padded_results(J_A[:,i:i], Inf)

            if !bounded
                TV_A_temppad = padded_results(TV_A[:,i:i],-1.)

                if J_A_temppad[end,1] + obj.β* TV_A_temppad[end,1] < J_A_min
                    J_A_min = J_A_temppad[end,1] + obj.β* TV_A_temppad[end,1]
                    best_x0_A .= x0
                end
            else
                if J_A_temppad[end,1] < J_A_min
                    J_A_min = J_A_temppad[end,1]
                    best_x0_A .= x0
                end
            end
        end

        # Print loading bar
        percent = 100*i/test_quant
        perc_half = Int(floor(percent/2))
        filled = "█"^perc_half
        if percent/2 - perc_half ≥ 0.5
            filled *= "▌"
            empty = " "^(49-perc_half)
        else
            empty  = " "^(50-perc_half)
        end

        print("\r")
        printstyled("║", bold=true)
        print(filled*empty)
        printstyled("║", bold=true)
        print(" ",Int(floor(percent))," % ")
    end
    printstyled("\nFinished calculations, plotting dashboard.\n", color=:green)

    if nu>0
        Cu_A_padded = padded_results(Cu_A, -1.)
    end
    Cv_A_padded = padded_results(Cv_A, -1.)
    J_A_padded = padded_results(J_A,Inf)
    if !bounded
        TV_A_padded = padded_results(TV_A,-1.)
    end

    ## Plot dashboard of results
    if save_best_x
        par_A_rec = typeof(par)(par, measure_performance = false)
        obj_A = alg(obj, par_A_rec; x0 = best_x0_A)

        writedlm("data_files/bestcontrol_A_"*identifier*".dat", obj_A.x)
    end

    # Objectives - boxplots
    p_obj = boxplot(["Objective"], [J_A_padded[end,:]], 
        title="Final Objective J(x)", 
        ylabel="Objective Value", 
        color=[:lightblue], 
        legend=false)

    # Iterations and subproblem calls - boxplots 
    p_iters = boxplot(["Iters" "Bellman calls"], 
        [iters_A calls_bell_A ], 
        title="Iterations vs Bellman calls", 
        ylabel="Count", 
        color=[:lightblue :orange], 
        legend=false)

    # criticality measures - boxplots, log scale
    safe_log(x) = max(x, 1e-16) 
    if nu == 0
        p_crit = boxplot(["Cv"], 
        [safe_log.(Cv_A_padded[end,:])],
        title="Final Criticality (Log Scale)", 
        ylabel="Criticality", 
        yscale=:log10,
        color=[:lightblue :orange],
        legend=false)
    else
        p_crit = boxplot(["Cu" "Cv"], 
            [safe_log.(Cu_A_padded[end,:]) safe_log.(Cv_A_padded[end,:])],
            title="Final Criticality (Log Scale)", 
            ylabel="Criticality", 
            yscale=:log10,
            color=[:lightblue :orange],
            legend=false)
    end

    # Total time - scatterplot
    p_time = boxplot(["Total time"], [t_total_A], 
        title="Total Time", 
        ylabel="Time (s)", 
        color=[:lightblue],
        legend=false)

    # Times - bar chart (averages)
    if nu == 0
        time_cats = ["f", "df", "subprob v"]
        avg_t_A = [mean(t_f_A), mean(t_df_A), mean(t_subv_A)]
    else
        time_cats = ["f", "df", "subprob u", "subprob v"]
        avg_t_A = [mean(t_f_A), mean(t_df_A), mean(t_subu_A), mean(t_subv_A)]
    end
        
    p_t_break = bar(time_cats, avg_t_A, 
        labels="times", 
        title="Average Time Breakdown", 
        ylabel="Seconds", 
        color=:lightblue)


    # Times - boxplots (f + df against Bellman)
    p_t_specific = boxplot(
    ["f + df" "Bellman"], 
    [(t_f_A .+ t_df_A) t_subv_A],
    title="Time: f+df vs Bellman", 
    ylabel="Seconds",
    color=[:lightblue :orange],
    legend=false
    )

    # Dashboard
    dashboard = plot(p_obj, p_iters, 
                     p_crit, p_time, 
                     p_t_break, p_t_specific, 
                     layout=(3, 2),          
                     size=(1200, 1000),     
                     margin=6Plots.mm, # no overlapping
                     plot_title="Algorithm Comparison: Variant A vs Variant B")

    display(dashboard)

    # Save data files if desired
    if save
        t_fdf_A = t_f_A .+ t_df_A

        save_data(t_total_A,"total_time_"*identifier)
        save_data(t_f_A,"t_f_"*identifier)
        save_data(t_df_A,"t_df_"*identifier)
        save_data(t_fdf_A,"t_fdf_"*identifier)
        save_data(t_subv_A,"t_subv_"*identifier)
        save_data(iters_A,"iters_"*identifier)
        writedlm("data_files/Cv_"*identifier*".dat", Cv_A_padded)
        writedlm("data_files/J_A_"*identifier*".dat", J_A_padded)
        if !bounded
            writedlm("data_files/TV_A_"*identifier*".dat", TV_A_padded)
        else
            writedlm("data_files/G_"*identifier*".dat", G)
        end

        if nu>0
            save_data(t_subu_A,"t_subu_"*identifier)
            writedlm("data_files/Cu_"*identifier*".dat", Cu_A_padded)
        end
    end

end

# Compare solution objective values with initial values
function start_vs_end(instance, N, quant, seed = 336699)
    if instance == "fishing"
        par = TR_parameters(log = false, measure_performance = true)
    elseif instance == "convolution"
        par = TR_parameters(log = false, measure_performance = true, Δ⁰ = .125, Cv_bound = 1e-5)
    elseif instance == "mixedheat"
        par = TR_parameters(log = false, measure_performance = true, ε_stop = 1e-2, γ0 = 1e-4)
    elseif instance == "HVAC"
        par = TR_parameters(log = false, measure_performance = true, Δ⁰ = 6.)
    elseif instance == "quantumH2"
        par = TR_parameters(log = false, measure_performance = true, Δ⁰ = .5)
    else
        error("I do not know the problem \"$instance\".")
    end

    obj = get_example(instance; nt = N)
    Random.seed!(seed)
    initial_rngs = sample(1:10^10,quant,replace = false)
    x = obj.x
    objx0 = zeros(Float64, quant)
    objxend = zeros(Float64,quant)

    Ns = string(N)
    Jend = readdlm("data_files/"*"J_A_"*instance*"_"*Ns*".dat", '\t', Float64)[end,:]
    TVend = readdlm("data_files/"*"TV_A_"*instance*"_"*Ns*".dat", '\t', Float64)[end,:]
    for i=1:quant
        x0 = rand_func(obj; rng = initial_rngs[i])
        x .= x0
        Ji = eval_f!(obj)
        objx0[i] = Ji + obj.β * TV_p(x0[obj.nu+1:end,:], obj.p)

        objxend[i] = Jend[i] + obj.β*TVend[i]
    end
    save_latex_format(objx0,objxend,"J_x0_vs_xend_"*instance*"_"*Ns)

end

# test different values of p
function test_ps(N)
    ps = [1,2,4,Inf]
    obj = get_example("HVAC"; nt = N)
    beta = obj.β
    par = TR_parameters(log = false, measure_performance = false, Δ⁰ = 6.)
    x0 = rand_func(obj; rng = 2)
    Js = zeros(Float64, 4)
    TVs = zeros(Float64, 4)
    Cvs = zeros(Float64,4)
    Cvs1 = copy(Cvs)
    objs = zeros(Float64, 4)

    for i=1:4
        betap = i==1 ? beta : i==2 ? beta*sqrt(2) : i==3 ? beta*2/(2^(0.25)) : beta*2
        obj = get_example("HVAC"; nt = N, p = ps[i], β = betap)
        obj = TR_alt(obj,par;x0 = x0)

        Js[i] = eval_f!(obj)
        TVs[i] = TV_p(obj.x,ps[i])
        eval_df!(obj)
        Cvs[i] = calc_Cv(obj,obj.x,obj.df,Val(2))
        Cvs1[i] = calc_Cv(obj,obj.x,obj.df,Val(1))
        objs[i] = Js[i] + betap*TVs[i]

        if i == 4
            writedlm("data_files/HVAC_p_Inf.dat", obj.x)
        else
            writedlm("data_files/HVAC_p_"*string(Int64(ps[i]))*".dat", obj.x)
        end
    end

    for i=1:4
        println("p = ",ps[i],": F = ", Js[i],", TV = ", TVs[i],", Cv = ", Cvs[i],", Cv1 = ", Cvs1[i],", Obj. = ", objs[i])
    end
end

# Test different values of β
function test_betas(instance, N = 4096, betas = [1e-6,5e-6,1e-5,5e-5,1e-4,5e-4,1e-3])
    if instance == "fishing"
        par = TR_parameters(log = false, measure_performance = true)
    elseif instance == "convolution"
        par = TR_parameters(log = false, measure_performance = true, Δ⁰ = .125, maxiter = 1000)
    elseif instance == "mixedheat"
        par = TR_parameters(log = false, measure_performance = true, ε_stop = 1e-2, γ0 = 1e-4)
    elseif instance == "HVAC"
        par = TR_parameters(log = false, measure_performance = true, Δ⁰ = 6.)
    elseif instance == "quantumH2"
        par = TR_parameters(log = false, measure_performance = true, Δ⁰ = .5)
    else
        error("I do not know the problem \"$instance\".")
    end

    nbeta = length(betas)
    Js = zeros(Float64, par.maxiter+1,nbeta)
    TVs = zeros(Float64, par.maxiter+1,nbeta)
    Cvs = zeros(Float64, par.maxiter+1,nbeta)
    calls_bell = zeros(Float64, nbeta)
    iters = zeros(Float64, nbeta)
    t_total = zeros(Float64, nbeta)
    t_f = zeros(Float64, nbeta)
    t_df = zeros(Float64, nbeta)
    t_subv = zeros(Float64, nbeta)

    par2 = typeof(par)(par, measure_performance = false)
    obj_temp = get_example(instance; nt = N)

    x0 = rand_func(obj_temp; rng = 0)

    for i=1:nbeta
        obj = get_example(instance; nt = N, β = betas[i])
        obj2 = get_example(instance; nt = N, β = betas[i])
        Js[:,i], t, calls_bell[i], iters[i], Cvs[:,i], TVs[:,i] = TR_alt(obj,par;x0 = x0)
        t_total[i], t_f[i], t_df[i], t_subv[i] = t

        # Save v
        obj2 = TR_alt(obj,par2;x0 = x0)
        writedlm("data_files/sol_beta_$i"*"_"*instance*".dat", obj2.x)
    end

    Cv_padded = padded_results(Cvs, -1.)
    J_padded = padded_results(Js,Inf)
    TV_padded = padded_results(TVs,-1.)
    objs = zeros(Float64, nbeta)
    for i=1:nbeta
        objs[i] = J_padded[end,i] + betas[i]*TV_padded[end,i]
    end

    save_latex_format(Cv_padded[end,:], objs,"Betatest_Cv_vs_obj_"*instance)
    save_latex_format(J_padded[end,:], TV_padded[end,:],"Betatest_J_vs_TV_"*instance)
    save_latex_format(iters, calls_bell,"Betatest_iters_vs_subvsolves_"*instance)
    save_latex_format(t_f .+ t_df, t_subv,"Betatest_t_fdf_vs_t_subv_"*instance)
    save_latex_format(t_total, t_total,"Betatest_total_time_"*instance)

end

# Test different choices of Gmax
function test_Gmax(instance, N = 4096, Gvals = [4,8,12,16,20])
    if instance == "quantumH2bound"
        par = TR_parameters(log = false, measure_performance = true, Δ⁰ = .5)
    else
        error("I do not know the problem \"$instance\".")
    end

    nG = length(Gvals)
    Js = zeros(Float64, par.maxiter+1,nG)
    Gs = zeros(Float64, par.maxiter+1,nG)
    Cvs = zeros(Float64, par.maxiter+1,nG)
    iters = zeros(Float64, nG)
    t_total = zeros(Float64, nG)
    t_subv = zeros(Float64, nG)

    par2 = typeof(par)(par, measure_performance = false)

    for i = 1:nG
        obj = get_example(instance; nt = N, Gmax = Gvals[i])
        obj2 = get_example(instance;  nt = N, Gmax = Gvals[i])
        x0 = rand_func_bound(obj; rng = 0)
        Js[:,i], t, _, iters[i], Cvs[:,i], Gs[i] = TR_bound(obj,par; x0 = x0)
        t_total[i], _, _, t_subv[i] = t

        # Save v
        obj2 = TR_bound(obj,par2;x0 = x0)
        writedlm("data_files/sol_beta_$i"*"_"*instance*".dat", obj2.x)
    end

    Cv_padded = padded_results(Cvs, -1.)
    J_padded = padded_results(Js,Inf)

    save_latex_format(Cv_padded[end,:], Gs,"Gtest_Cv_vs_G_"*instance)
    save_latex_format(J_padded[end,:],t_total,"Gtest_J_vs_total_time_"*instance)
    save_latex_format(iters, t_subv,"Gtest_iters_vs_t_subv_"*instance)

end
    
# Helper to pad results with given `fillval`
function padded_results(C, fillval)
    maxiter, quant = size(C)
    C_padded = copy(C)
    idmax = 1
    for i = 1:quant
        col = @view C_padded[:, i]  
        idx = findfirst(==(fillval), col)    # Find the index of the first fillval
        if !isnothing(idx)
            col[idx:end] .= col[idx - 1]
            if idx>idmax
                idmax = idx
            end
        else
            idmax = maxiter + 1
        end
    end

    return C_padded[1:idmax-1,:]
end

# Test subproblem solver runtime for choices of `d` and climbing `n`, starting at 256
function test_bellman(d::Int = 2, n::Int = 256)
	# Size of Test set
	@assert d >	0 && d < 7
	real_d = (d+1)^2

	xs = Array{Int64}(undef,0)
	ts = Array{Float64}(undef,0)
    ts2 = copy(ts)

	while n < 5000
		println(n)
		(x,t,t2) = @time measure_runtime(n, 50, d+1)
        
		push!(xs, x)
		push!(ts, t)
        push!(ts2,t2)

		n *= 2
	end

	open("data_files/runtimes_TR_d_$d.dat", "w") do io
		for i=1:maximum(size(xs))
			print(io, real_d*xs[i])
			print(io, " ")
			println(io,ts[i])
		end
	end
    open("data_files/runtimes_prox_d_$d.dat", "w") do io
		for i=1:maximum(size(xs))
			print(io, real_d*sqrt(xs[i]))
			print(io, " ")
			println(io,ts2[i])
		end
	end

	return (xs, ts)
end

function measure_runtime(n, nums, d) # d between 2 and 6
	
	nv = 2
	p = 2
	nu::Vector{Vector{Int64}} = [[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]]
	iterator = Iterators.product([1:d,1:d]...)
	coll_iterator = vec(collect(iterator))
    tau = 1
	# Δ⁰ = 1/2
	B = Int64( n / 2 )
	Δt = 1 / n
	# thus T = 1

	# Initialize U, Φ
	dims = zeros(Int64,nv+3)
	dims[1] = nv
	dims[2] = B+1
	dims[3:nv+2] .= [length(nu[m]) for m = 1:nv]
	dims[nv+3] = n-1
	U = zeros(Int64,dims...)
	Φ = zeros(Float64,dims[2:nv+2]...,2)

    dims[2:nv+1] .= [length(nu[m]) for m = 1:nv]
    dims[nv+2] = n-1
    U2 = zeros(Int64,dims[1:nv+2]...)
    Φ2 = zeros(Float64,dims[2:nv+1]...,2)


	# @printf("%e\n", n*B)
	t = 0.0
    t2 = 0.0
    err = 0.
    for i = 1:nums
		# Create a random instance
		β = rand()

		u_old = zeros(Float64, nv, n)
		u = copy(u_old)
        u2 = copy(u)

        TV_costs = [β * calc_p_norm(nu, j, l, nv, Val(p)) for j in coll_iterator, l in coll_iterator]

		for j = 1:n
			l = rand(coll_iterator)
			u_old[:,j] = [nu[m][l[m]] for m = 1:nv]
		end

		∇f = randn(nv,n)

		# Solve
		# t += @elapsed do_the_work_TR(u, ∇f, u_old, β, Δt, nu, U, Φ, B, p, iterator)
        t += @elapsed do_the_work_TR_par(u2, ∇f, u_old, TV_costs, Δt, nu, U, Φ, B, coll_iterator)
        # t2 += @elapsed do_the_work_prox(u, ∇f, u_old, β, Δt, nu, U2, Φ2, tau, p, iterator)
        t2 += @elapsed do_the_work_prox_par(u2, ∇f, u_old, TV_costs, Δt, nu, U2, Φ2, tau, coll_iterator)

        #err += norm(u .- u2)

	end
	# @printf("%e\n", t/nums)
    #println("Error: $err")
	return (n, t/nums, t2/nums)
end

function do_the_work_TR(u, ∇f, u_old, β, Δt, nu, U, Φ, B, p, iterator)
	bellman_TR_old!(∇f, u_old, B, β, p, Δt, nu, U, Φ, iterator)
    eval_v_TR!(u,u_old,U,Φ,B,nu)
end

function do_the_work_TR_par(u, ∇f, u_old, TV_costs, Δt, nu, U, Φ, B, iterator)
	bellman_TR!(∇f, u_old, B, TV_costs, Δt, nu, U, Φ, iterator)
    eval_v_TR!(u,u_old,U,Φ,B,nu)
end

function do_the_work_TRbound(u, ∇f, u_old, TV_costs, Δt, nu, U, Φ, B, iterator)
	bellman_TR!(∇f, u_old, B, TV_costs, Δt, nu, U, Φ, iterator)
    eval_v_TR!(u,u_old,U,Φ,B,nu)
end

function do_the_work_prox(u, ∇f, u_old, β, Δt, nu, U, Φ, tau, p, iterator)
    w = u_old .- tau*∇f
	bellman_prox_old!(tau, w, β, Δt, p, nu, U, Φ, iterator)
    eval_v_prox!(u,U,Φ,nu)
end

function do_the_work_prox_par(u, ∇f, u_old, TV_costs, Δt, nu, U, Φ, tau, iterator)
    w = u_old .- tau*∇f
	bellman_prox!(tau, w, TV_costs, Δt, nu, U, Φ, iterator)
    eval_v_prox!(u,U,Φ,nu)
end