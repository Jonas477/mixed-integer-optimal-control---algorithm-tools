module MIOCP_algs

function __init__()
    Threads.nthreads() == 1 &&
    @warn "Only 1 thread available; start Julia with `julia -t auto` for parallel speedup."
end

# Main Modules
include("Main/OptBundle.jl")
include("Main/julia_fem/FEMBundle.jl")
using .OptBundle, .FEMBundle

# Derived Modules
include("Main/ODEObjective.jl")
include("Main/PDEObjective.jl")
using .ODEObjective, .PDEObjective

# Auxiliary functions used in algorithms
include("Algorithms/HelpFunctions.jl")

# Algorithms
include("Algorithms/trust-region.jl")
include("Algorithms/prox-grad.jl")
include("Algorithms/plot_results.jl")

# Example Registry and examples
include("Examples/Registry.jl")
example_dir = joinpath(@__DIR__, "Examples")
example_files = filter(readdir(example_dir)) do f
    startswith(f, "example_") && endswith(f, ".jl")
end
for file in example_files
    include(joinpath(example_dir, file))
end

# Export basic scripts
export run_example, get_example, list_examples, eval_f, eval_f!, eval_df!

# Export algorithms and adjacent functionality
export TR_alt, TR_sim, TR, TR_bound, TR_parameters, prox, prox_alt, prox_parameters, plot_results
export test_df, test_df_pointwise, test_dF, test_dG, TV_p, calc_Cu, calc_Cv, G_constr

# Export functionality from OptBundle
export rand_func, rand_func_bound, import_from_latex_format, save_latex_format, import_data, save_data, reduce_size

end

