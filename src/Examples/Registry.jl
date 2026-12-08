# Registry to assign strings to example objects
const EXAMPLE_REGISTRY = Dict{String, Function}()

@doc raw"""
	register_example!(name::String, constructor::Function)
Register an example struct in the registry under `name`.
"""
function register_example!(name::String, constructor::Function)
    EXAMPLE_REGISTRY[name] = constructor
end

@doc raw"""
	get_example(name::String; kwargs...)
Retrieve example object from `name` string. Optionally modify fields in object using `kwargs`.
"""
function get_example(name::String; kwargs...)
    if !haskey(EXAMPLE_REGISTRY, name)
        error("Example '$name' not found. Available examples: $(keys(EXAMPLE_REGISTRY))")
    end
    # Call the stored function to generate the generic example struct
    T = EXAMPLE_REGISTRY[name]()

    return T(;kwargs...)
end

@doc raw"""
	list_examples()
Return a list of all examples currently contained in the registry. 
"""
function list_examples()
    return sort(collect(keys(EXAMPLE_REGISTRY)))
end

@doc raw"""
	run_example(example_name::String, algorithm, params; kwargs...)
Run `algorithm` on example object given by `name` string using algorithmic parameters `params`.
Optionally modify fields in object using `kwargs`.
"""
function run_example(example_name::String, params, algorithm; kwargs...)
    example = get_example(example_name; kwargs...)

    return algorithm(example, params)
end

@doc raw"""
	test_df(name::String)
Run a finite difference test for the example object given by the string `name`.
"""
function test_df(name::String)
    println("Testing derivative")

	# Specify problem
	obj = get_example(name)
	x = obj.x
	x .= randn(size(x))
	h = randn(size(x))

	# Evaluate derivative in direction h
	# First evaluate f to calculate possible states
	_ = eval_f!( obj )

	eval_df!(obj)
    t1 = @elapsed eval_df!(obj)

	println("Calculation Time (derivative):     $t1","s")
	println("----------------------------------------")

	df = obj.df
	dfh = 0.

	for i=1:obj.nt
		dfh += df[:,i]'*h[:,i]
	end
	dfh *= obj.tau

	# Compare with finite differences
	t = 10 .^ range(-10, 0, length=11)
	err = zero(t)

	for j in eachindex(t)
		fnew_right = eval_f(obj,x.+t[j]*h)
		fnew_left = eval_f(obj, x.-t[j]*h)
		temp = (fnew_right-fnew_left)/(2*t[j]) - dfh
		err[j] = abs(temp)

		println(t[j],", ",err[j])
	end
end

@doc raw"""
	test_df_pointwise(name::String)
Run a finite difference test for the example object given by the string `name` at every time step.
Plot the error per timestep.
"""
function test_df_pointwise(name::String)
    println("Testing derivative")

	# Specify problem
	obj = get_example(name)
	x = obj.x
	x .= randn(size(x))

	# Evaluate derivative in direction h
	fval = eval_f!( obj )
	eval_df!(obj)
	t = 10 .^ range(-10, 0, length=11)
	min_err = zeros(obj.nt)     # best (minimum) FD error per component k
    best_t  = zeros(obj.nt)

	for k=1:obj.nt
		h = zeros(size(x))
		h[:,k] .= randn(obj.nx)

		dfh = obj.tau*obj.df[:,k]'*h[:,k]

		# Compare with finite differences
		err = zeros(length(t))

		for j in eachindex(t)
			fnew_right = eval_f(obj,x.+t[j]*h)
			fnew_left = eval_f(obj, x.-t[j]*h)
			temp = (fnew_right-fnew_left)/(2*t[j]) - dfh
			err[j] = abs(temp)
		end

		min_err[k], idx = findmin(err)
        best_t[k] = t[idx]

		println("k = $k:  min err = $(min_err[k])  at t = $(best_t[k])")
	end

	p = plot(collect(1:obj.nt), min_err,
        yscale = :log10,
        xlabel = "timestep k",
        ylabel = "min FD error (log scale)",
        marker = :circle,
        legend = false)

    display(p)
end

@doc raw"""
	test_dF(name::String)
Run a finite difference test for the derivatives of the right hand side of an ODE-constrained problem for 
the example object given by the string `name`.
"""
function test_dF(name::String)
	println("Testing derivatives of right hand side F")

	# Specify problem
	obj = get_example(name)
	if !(typeof(obj) <: AbstractODEObjective)
		error("The problem is not constrained by an ODE, cannot test the derivatives of its right hand side!")
	end

	x = obj.x
	x .= randn(size(x))
	h = randn(obj.nx)
	h ./= norm(h)
	
	fval = eval_f!( obj )
	y = obj.state
	hy = randn(obj.ny)#
	hy ./= norm(hy)

	idx = rand(1:obj.nt)
	y_idx = y[:, idx]
	x_idx = x[:, idx]

	# Calculate derivative of right hand side w.r.t. y at random t_i in direction hy
	dF_y = zeros(Float64,obj.ny,obj.ny)
 	Fy!(obj, dF_y, idx, y_idx , x_idx )
	dFyh = dF_y * hy
	# Calculate derivative of right hand side w.r.t. x at random t_i in direction h
	dF_x = zeros(Float64, obj.ny, obj.nx)
	Fx!(obj, dF_x, idx, y_idx , x_idx )
	dFxh = dF_x * h

	# Compare with finite differences
	t = 10 .^ range(-10, 0, length=11)
	err_y = zero(t)
	err_x = zero(t)
	F_val = zeros(Float64, obj.ny)
	F_x_fwd = zeros(Float64, obj.ny)
	F_y_fwd = copy(F_x_fwd)
	F_x_bwd = copy(F_x_fwd)
	F_y_bwd = copy(F_x_fwd)

	@printf "    t    |  error Fy  |  error Fx   \n"
	@printf "------------------------------------\n"

	for j in eachindex(t)
		F!(obj, F_y_fwd, idx, y_idx  .+ t[j]*hy, x_idx )
		F!(obj, F_x_fwd, idx, y_idx , x_idx  .+ t[j]*h)
		F!(obj, F_y_bwd, idx, y_idx  .- t[j]*hy, x_idx )
		F!(obj, F_x_bwd, idx, y_idx , x_idx  .- t[j]*h)

		f_diff_y = (F_y_fwd .- F_y_bwd)./(2*t[j])
		err_y[j] = norm(f_diff_y .- dFyh)
		f_diff_x = (F_x_fwd - F_x_bwd)./(2*t[j])
		err_x[j] = norm(f_diff_x .- dFxh)

		@printf " %.1e | % .3e | % .3e \n" t[j] err_y[j] err_x[j]
	end
end

@doc raw"""
	test_dF(name::String)
Run a finite difference test for the derivatives of the objective of an ODE-constrained problem for the example 
object given by the string `name`.
"""
function test_dG(name::String)
	println("Testing derivatives of Objective G")

	# Specify problem
	obj = get_example(name)
	if !(typeof(obj) <: AbstractODEObjective)
		error("The problem is not constrained by an ODE, cannot test the derivatives!")
	end

	# Initialize random control and get state
	x = obj.x
	x .= randn(size(x))
	fval = eval_f!(obj) # Calculates state
	y = obj.state
	
	idx = rand(1:obj.nt)
	y_cur = y[:, idx]
	x_cur = x[:, idx]

	# Create and normalize random perturbation directions
	hy = randn(obj.ny)
	hy ./= norm(hy)
	
	h = randn(obj.nx)
	h ./= norm(h)

	# Calculate derivative of objective w.r.t. y
	dG_y = zeros(Float64, obj.ny)
 	ODEObjective.Gy!(obj, dG_y, idx, y_cur, x_cur)
	dGyh = dG_y' * hy
	
	# Calculate derivative of objective w.r.t. x
	dG_x = zeros(Float64, obj.nx)
	ODEObjective.Gx!(obj, dG_x, idx, y_cur, x_cur)
	dGxh = dG_x' * h

	# Compare with CENTRAL finite differences
	t = 10 .^ range(-10, 0, length=11)
	err_y = zero(t)
	err_x = zero(t)
	
	G_y_fwd = 0.
	G_y_bwd = 0.
	G_x_fwd = 0.
	G_x_bwd = 0.

	@printf "    t    |  error Gy  |  error Gx   \n"
	@printf "------------------------------------\n"

	for j in eachindex(t)
		# Central difference for y
		G_y_fwd = ODEObjective.G(obj, idx, y_cur .+ t[j]*hy, x_cur)
		G_y_bwd = ODEObjective.G(obj, idx, y_cur .- t[j]*hy, x_cur)
		g_diff_y = (G_y_fwd - G_y_bwd) / (2 * t[j])
		err_y[j] = abs(g_diff_y - dGyh)

		# Central difference for x
		G_x_fwd = ODEObjective.G(obj, idx, y_cur, x_cur .+ t[j]*h)
		G_x_bwd = ODEObjective.G(obj, idx, y_cur, x_cur .- t[j]*h)
		g_diff_x = (G_x_fwd - G_x_bwd) / (2 * t[j])
		err_x[j] = norm(g_diff_x - dGxh)

		@printf " %.1e | % .3e | % .3e \n" t[j] err_y[j] err_x[j]
	end
end