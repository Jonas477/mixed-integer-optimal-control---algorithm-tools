using Parameters

export FullerObj

@doc raw"""
An implementation of Fullers problem with non-integer valued control:
	Min		∫ y^2(t) dt
	s.t.  	y''(t) = u(t)
			u(t) ∈ [-1,1] ∀t∈(0,3.5)
"""
@with_kw struct FullerObj <: AbstractODEObjective{ Matrix{Float64} }
	# Problem specification: Interval and discretization, number of controls and states
	T0::Float64 = 0.
	T1::Float64 = 3.5
	nt::UInt64 = 2048

	# no integer control
	𝓥::Vector{Vector{Int64}} = []
	# Iterator containing admissible control combinations at any timestep
	iterator = OptBundle.product_iterator(𝓥)

	# Bounds for non-integer control
	umin::Matrix{Float64} = -1 .*ones(Float64,1,nt)
	umax::Matrix{Float64} = ones(Float64,1,nt)

	# Initial value for ODE
	state0::Vector{Float64} = [0.,1.]

	# no integer control, beta and p do not matter
	β::Float64 = 0.
	p = 1

	# Fields for ODEObjective, do not modify
	nu = size(umin,1)
	nv = length(𝓥) # Number of integer Controls
	ny = length(state0) # Number of states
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

# u = x[1]; v = x[2] in the following
function ODEObjective.F!( obj::FullerObj, Fval, i, y, x )
    Fval[1] = y[2]
    Fval[2] = x[1]

	return nothing
end

function ODEObjective.Fy!( obj::FullerObj, Fyval, i, y, x )
    Fyval .= 0.
    Fyval[1,2] = 1.

	return nothing
end

function ODEObjective.Fx!( obj::FullerObj, Fxval, i, y, x)
	Fxval .= 0.
    Fxval[2] = 1.
	return nothing
end

function ODEObjective.G( obj::FullerObj, i, y, x )
	return y[1]^2
end

function ODEObjective.Gy!( obj::FullerObj, Gyval, i, y, x )
	Gyval[1] = 2*y[1]
	return nothing
end

function ODEObjective.Gx!( obj::FullerObj, Gxval, i, y, x )
    return nothing
end

register_example!("fuller",() -> FullerObj)
