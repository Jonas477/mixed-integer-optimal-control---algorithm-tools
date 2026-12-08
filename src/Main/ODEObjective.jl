# ODEObjective.jl
# This file defines an abstract type for ODE-constrained optimal control problems.

module ODEObjective

using ..OptBundle

using LinearAlgebra
using Printf

export AbstractODEObjective

# Evaluation routines to be implemented
export G, Gy!, Gx!, F!, Fy!, Fx!

# Helper routines
export i2t, t2i, trange0, trange


@doc raw"""
	abstract type AbstractODEObjective{T} <: AbstractObjectiveLazy{T}

An abstract ODE-based optimization objective. 

# Fields
- `T0`::Float64: Start time.
- `T1`::Float64: End time.
- `nt`::UInt64: Number of time steps.
- `nx`::UInt64: Number of controls.
- `ny`::UInt64: Dimension of the state vector.
- `tau`::Float64: Time step.
- `x`::Matrix{Float64}: Optimization variable (control).
- `state`::Matrix{Float64}: Matrix to store the state at each time step.
- `adjoint`::Matrix{Float64}: Matrix to store the adjoint variables.
- `state0`::Vector{Float64}: Initial state.
- `f`::Base.RefValue{Float64}: Cached objective value.
- `df`::Matrix{Float64}: Gradient of the objective w.r.t. `x`.
- `df_valid`::Base.RefValue{Bool}: Indicates whether `df` is up-to-date.
- `f_evals`::Base.RefValue{Int}: Counter for objective evaluations.
- `df_evals`::Base.RefValue{Int}: Counter for gradient evaluations.

It is assumed that the optimization problem has the following structure: 
		Min ∫_Ω G(`x`,y) dt
		s.t. y' = F(`x`,y)
			 y(`T0`) = `state0`
Here, y corresponds to `state` and Ω = [`T0`,`T1`] is discretized by an equidistant grid {tᵢ} with tᵢ = `T0` + i⋅`tau` for i = 0,...,`nt`.

Several functions need to be implemented:
	function G( obj, i, state, x_i )
		Evaluates G at tᵢ and returns the value.
	function Gy!( obj, Gyval, i, state_i, x_i )
		Evaluates derivative of G w.r.t. the state y at tᵢ and stores it in Gyval.
	function Gx!( obj, Gxval, i, state_i, x_i ) end
		Evaluates derivative of G w.r.t. the control x at tᵢ and stores it in Gxval.
	function F!( obj, Fval, i, state_i, x_i )
		Evaluates the right-hand side of the ODE F at tᵢ and stores the value in Fval.
	function Fy!( obj, Fyval, i, state_i, x_i)
		Evaluates the Jacobian of F w.r.t. the state y at tᵢ and stores it in Fyval.
	function Fx!( obj, Fxval, i, state_i, x_i)
		Evaluates the Jacobian of F w.r.t. the control x at tᵢ and stores it in Fxval.
"""
abstract type AbstractODEObjective{T} <: AbstractObjectiveLazy{T}
end

@doc raw"""
		function i2t( obj::AbstractODEObjective, i )
Convert a time step index to the corresponding time.

# Arguments
- `obj::AbstractODEObjective`: The ODE objective object.
- `i`: Time step index.

# Returns
- Time corresponding to the time step index `i`.
"""
function i2t( obj::AbstractODEObjective, i )
	return obj.T0 + i*obj.tau
end

@doc raw"""
		function t2i( obj::AbstractODEObjective, t )
Convert a time to the corresponding time step index.

# Arguments
- `obj::AbstractODEObjective`: The ODE objective object.
- `t`: Time.

# Returns
- Time step index corresponding to the time `t`.
"""
function t2i( obj::AbstractODEObjective, t )
	return UInt64( (t - obj.T0) / obj.tau )
end


@doc raw"""
		function trange0( obj::AbstractODEObjective )
Returns the range from `T0` to `T1` with `nt+1` equidistant steps of distance `tau`.

# Arguments
- `obj::AbstractODEObjective`: The ODE objective object.

# Returns
- A range covering time from `T0` to `T1`.
"""
function trange0( obj::AbstractODEObjective )
	return range(obj.T0,obj.T1,length=obj.nt+1)
end

@doc raw"""
		function trange( obj::AbstractODEObjective )
Returns the range from `T0 + tau` to `T1` with `nt` equidistant steps steps of distance `tau`.

# Arguments
- `obj::AbstractODEObjective`: The ODE objective object.

# Returns
- A range covering time from `T0 + tau` to `T1`.
"""
function trange( obj::AbstractODEObjective )
	return range(obj.T0+obj.tau,obj.T1,length=obj.nt)
end

# Implements eval_f_helper for AbstractODEObjectives
function OptBundle.eval_f_helper( obj::AbstractODEObjective, x, cache_me::Val{X}) where X
	Fval = Vector{Float64}(undef, obj.ny)
	state = copy(obj.state0)
	nt, tau = obj.nt, obj.tau

	# Evaluate objective, trapezoidal rule
	@views fval = .5 * G(obj, 0, obj.state0, x[:,1] )

	# Forward Euler
	@views for i in 0:nt-1
		F!( obj, Fval, i, state, x[:,i+1])
		@. state += tau * Fval

		X && (obj.state[:,i+1] .= state)

		# Evaluate objective, trapezoidal rule
		w = i < nt-1 ? 1.0 : 0.5
        ii = i < nt-1 ? i+2 : nt
        fval += w * G(obj, min(i+1, nt-1), state, x[:,ii])
	end

	return fval * tau
end

# Implements eval_df_helper for AbstractODEObjectives
function OptBundle.eval_df_helper( obj::AbstractODEObjective )

	nt, tau = obj.nt, obj.tau
	Fyval = Matrix{Float64}(undef, obj.ny, obj.ny)
	Gyval = Vector{Float64}(undef, obj.ny)
	Fxval = Matrix{Float64}(undef, obj.ny, obj.nx)
	Gxval = Vector{Float64}(undef, obj.nx)
	Gyval .= 0.
	Gxval .= 0.
	Fyval .= 0.
	Fxval .= 0.

	@views begin
		# Terminal condition
		Gy!( obj, Gyval, nt-1, obj.state[:,nt], obj.x[:,nt])
		@. obj.adjoint[:,nt] = -.5 * tau * Gyval
	
		# Forward Euler for the adjoint
		for i = nt-1:-1:1
			Gy!( obj, Gyval, i, obj.state[:,i], obj.x[:,i+1])
			Fy!( obj, Fyval, i, obj.state[:,i], obj.x[:,i+1])
			obj.adjoint[:,i] .= obj.adjoint[:,i+1] + tau * (Fyval'*obj.adjoint[:,i+1] - Gyval)
		end

		obj.df .= 0.

		for i = 1:nt
			state = (i==1) ? obj.state0 : obj.state[:,i-1]
			Fx!(obj, Fxval, i-1, state, obj.x[:,i])
			Gx!(obj, Gxval, i-1, state, obj.x[:,i])
			obj.df[:,i] .-= Fxval' * obj.adjoint[:,i]
			obj.df[:,i] .+= (i==1) ? .5 *Gxval : Gxval
		end

		# x[:,nt] appears twice in eval_f (end of time interval in trapezoidal rule) -> contribution
		# to df must be added
		Gx!(obj, Gxval, nt-1, obj.state[:,nt], obj.x[:,nt])
		obj.df[:,nt] .+= .5 .* Gxval
	end
end

function G end
function Gy! end
function Gx! end
function F! end
function Fy! end
function Fx! end

end
