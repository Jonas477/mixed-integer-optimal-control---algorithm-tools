using Parameters

export DTMIObj

@doc raw"""
A variant of the Double Tank multimode problem (`example_doubletank.jl`), where the
inflow to the lower tank is controlled by a non-integer valued control.
"""
@with_kw struct DTMIObj <: AbstractODEObjective{ Matrix{Float64} }
	# Problem specification: Interval and discretization, number of controls and states
	T0::Float64 = 0.
	T1::Float64 = 10.
	nt::UInt64 = 2048

	# Admissible control values for each integer control
	𝓥::Vector{Vector{Int64}} = [[1, 2]]
	# Iterator containing admissible control combinations at any timestep
	iterator = OptBundle.product_iterator(𝓥) # No restrictions on integer control

	# Bounds for non-integer control
	umin::Matrix{Float64} = .5 .*ones(Float64,1,nt)
	umax::Matrix{Float64} = 2. .*ones(Float64,1,nt)

	# Initial value for ODE
	state0::Vector{Float64} = [2.,2.]

	# TV parameters
	β::Float64 = .00001
	p = 2

	# Other Parameters
	k1::Float64 = 2.
    k2::Float64 = 3.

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
function ODEObjective.F!( obj::DTMIObj, Fval, i, y, x )
    Fval[1] = x[2] - x[1]*sqrt(y[1])
	Fval[2] = x[1]*sqrt(y[1]) - sqrt(y[2])

	return nothing
end

function ODEObjective.Fy!( obj::DTMIObj, Fyval, i, y, x )
	Fyval[1,1] = -x[1]/(2*sqrt(y[1]))
	Fyval[1,2] = 0
	Fyval[2,1] = x[1]/(2*sqrt(y[1]))
	Fyval[2,2] = -1/(2*sqrt(y[2]))

	return nothing
end

function ODEObjective.Fx!( obj::DTMIObj, Fxval, i, y, x)
	Fxval[1,1] = -sqrt(y[1])
	Fxval[1,2] = 1.
	Fxval[2,1] = sqrt(y[1])
	Fxval[2,2] = 0.

	return nothing
end

function ODEObjective.G( obj::DTMIObj, i, y, x )
	return obj.k1*(y[2]-obj.k2)^2
end

function ODEObjective.Gy!( obj::DTMIObj, Gyval, i, y, x )
	Gyval[1] = 0.
	Gyval[2] = 2*obj.k1*(y[2] - obj.k2)
	return nothing
end

function ODEObjective.Gx!( obj::DTMIObj, Gxval, i, y, x )
	# nothing 
end

register_example!("mixeddoubletank",() -> DTMIObj)