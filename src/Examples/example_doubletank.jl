using Parameters
using LinearAlgebra

export DTMObj

@doc raw"""
An implementation of the Double tank multimode problem, see <https://mintoc.de/index.php/Double_Tank_multimode_problem>.
"""
@with_kw struct DTMObj <: AbstractODEObjective{ Matrix{Float64} }
	T0::Float64 = 0.
	T1::Float64 = 10.
	nt::UInt64 = 2048
	nu::UInt64 = 0 # Number of non-integer Controls

	# Admissible control values for each control
	𝓥::Vector{Vector{Int64}} = [[0, 1], [0, 1], [0, 1]]
	# Iterator containing admissible control combinations at any timestep
	iterator = OptBundle.bounded_sum_iterator(𝓥, 1, 1) # Exactly one active control at each timestep

	# Initial value for ODE
	state0::Vector{Float64} = [2.,2.]

	# TV parameters
	β::Float64 = .00001
	p = Inf

	# Other Parameters
	k1::Float64 = 2.
    k2::Float64 = 3.
    c = [1.,.5,2.]

	# Fields for ODEObjective, do not modify
	nv::UInt64 = length(𝓥) # Number of integer Controls
    ny::UInt64 = length(state0) # Number of states
	nx::UInt64 = nu + nv # Total number of controls
	tau::Float64 = (T1 - T0) / nt
	x::Matrix{Float64} = Matrix{Float64}(undef, nx, nt)
	f::Base.RefValue{Float64} = Ref(0.)
	f_evals::Base.RefValue{Int} = Ref(0)
	df::Matrix{Float64} = Matrix{Float64}(undef, nx, nt)
	df_valid::Base.RefValue{Bool} = Ref(false)
	df_evals::Base.RefValue{Int} = Ref(0)
	state::Matrix{Float64} = Matrix{Float64}(undef, ny, nt)
	adjoint::Matrix{Float64} = Matrix{Float64}(undef, ny, nt)
end

function ODEObjective.F!( obj::DTMObj, Fval, i, y, x )

	Fval[1] = obj.c'*x - sqrt(y[1])
	Fval[2] = sqrt(y[1]) - sqrt(y[2])
	return nothing
end

function ODEObjective.Fy!( obj::DTMObj, Fyval, i, y, x)
	Fyval[1,1] = -1/(2*sqrt(y[1]))
	Fyval[1,2] = 0
	Fyval[2,1] = 1/(2*sqrt(y[1]))
	Fyval[2,2] = -1/(2*sqrt(y[2]))
	
	return nothing
end

function ODEObjective.Fx!( obj::DTMObj, Fxval, i, y, x )
	Fxval .= [obj.c';0 0 0]
	return nothing
end

# Objective from Sager
function ODEObjective.G( obj::DTMObj, i, y, x )
	return obj.k1*(y[2]-obj.k2)^2
end

function ODEObjective.Gy!( obj::DTMObj, Gyval, i, y, x )
	Gyval[1] = 0.
	Gyval[2] = 2*obj.k1*(y[2] - obj.k2)
	return nothing
end

function ODEObjective.Gx!( obj::DTMObj, Gxval, i, y, x)
	# Do nothing.
end

register_example!("doubletank",() -> DTMObj)
