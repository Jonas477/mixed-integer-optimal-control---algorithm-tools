using Parameters

export VPOObj

@doc raw"""
An implementation of the Van der Pol Oscillator problem, see <https://mintoc.de/index.php/Van_der_Pol_Oscillator_(binary_variant)>.
"""
@with_kw struct VPOObj <: AbstractODEObjective{ Matrix{Float64} }
	T0::Float64 = 0.
	T1::Float64 = 20.
	nt::UInt64 = 2048
	nu::UInt64 = 0 # Number of non-integer Controls

	# Admissible control values for each control
	𝓥::Vector{Vector{Int64}} = [[0, 1], [0, 1], [0, 1]]
	# Iterator containing admissible control combinations at any timestep
	iterator = OptBundle.bounded_sum_iterator(𝓥, 1, 1) # Exactly one active control at each timestep
	
	# Initial value for ODE
	state0::Vector{Float64} = [1.,0.]

	# TV parameters
	β::Float64 = .1
	p = Inf

	# Other Parameters
	k1::Float64 = 2.
    k2::Float64 = 3.
    c = [-1.,.75,-2.]
	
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

function ODEObjective.F!( obj::VPOObj, Fval, i, y, x )
	Fval[1] = y[2]
	Fval[2] = (1-y[1]^2)*y[2]*sum(obj.c'*x) - y[1]
	return nothing
end

function ODEObjective.Fy!( obj::VPOObj, Fyval, i, y, x )
	Fyval[1,1] = 0
	Fyval[1,2] = 1
	Fyval[2,1] = -2*y[1]*y[2]*sum(obj.c'*x) - 1
	Fyval[2,2] = (1-y[1]^2)*sum(obj.c'*x) 

	return nothing
end

function ODEObjective.Fx!( obj::VPOObj, Fxval, i, y, x )
	Fxval .= [0 0 0; obj.c' * (1-y[1]^2)*y[2]]
	return nothing
end

# Objective from Sager
function ODEObjective.G( obj::VPOObj, i, y, x )
	return y[1]^2+y[2]^2
end

function ODEObjective.Gy!( obj::VPOObj, Gyval, i, y, x )
	Gyval[1] = 2*y[1]
	Gyval[2] = 2*y[2]
	return nothing
end

function ODEObjective.Gx!( obj::VPOObj, Gxval, i, y, x )
	# Do nothing.
end

register_example!("vanderpol",() -> VPOObj)