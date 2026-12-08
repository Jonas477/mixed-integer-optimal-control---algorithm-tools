module OptBundle

# Objectives
export AbstractObjective, AbstractObjectiveAAO, AbstractObjectiveLazy, Solver_params

# Evaluation routines
export eval_f, eval_f!, eval_df, eval_df!, eval_fdf!

# Iterators over admissible controls
export product_iterator, bounded_sum_iterator

# Other helpful functions
export TV_p, rand_func, rand_func_bound, import_from_latex_format, save_latex_format, import_data, save_data, reduce_size

# The actual implementations
include("AbstractObjective.jl")
include("AdmissibleIterators.jl")
include("AuxiliaryFunctions.jl")

end