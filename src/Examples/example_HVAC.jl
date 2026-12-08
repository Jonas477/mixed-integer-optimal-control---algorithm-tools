
using Graphs
using Parameters

export HVACObj

@doc raw"""
An implementation of a HVAC precooling problem using an RC network approach, motivated by
<https://ieeexplore.ieee.org/document/8847368>.
"""
@with_kw struct HVACObj <: AbstractODEObjective{ Matrix{Float64} }
	
	# Problem specification: Interval and discretization, number of controls and states
	T0::Float64 = 0.
	T1::Float64 = 24.
	nt::UInt64 = 512

	# Admissible control values for each control
	𝓥::Vector{Vector{Int64}} = [[0, 1, 2], [0, 1, 2], [0, 1, 2]]
	# Iterator containing admissible control combinations at any timestep
	iterator = OptBundle.product_iterator(𝓥)
	# Initial value for ODE
	state0::Vector{Float64} = 22*ones(Float64, 13) + 4*append!([0,0,0],ones(Float64,10))

    # Network defining the ODE
    capacitances = [1395, 4650, 1395, 2625, 2625, 2625, 2625, 3937.5, 3937.5, 
                    10125, 10125,3937.5, 3937.5, Inf] # note that here, exterior is node 14
	net_data = build_network(capacitances)
    network::SimpleGraph = net_data[1]
	resistances::Dict{Tuple{Int, Int}, Float64} = net_data[2]
    
	# TV parameters
	β::Float64 = 5.
	p = 1

	# Other Parameters
	alpha::Float64 = .8
	Q = t -> (t ≥ 10) ? [3,10,3] : [0.06,0.2,0.06]
    T_d =  [22,22,22]
    T_0 = t -> 10*cos(pi/12*(t-16)) + 28
    c = t -> 0.1*cos(pi/6*(t+2)) + 0.25
    P_cool = [2,6,2]
	E_cool = P_cool ./3


	# Fields for ODEObjective, do not modify
	nu::UInt64 = 0 # Number of non-integer Controls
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

function build_network(capacitances)
    network = SimpleGraph(length(capacitances))
	resistances = Dict{Tuple{Int, Int}, Float64}()

	# Define edges
	add_connection!(network, resistances, 1, 4, 14.286)
    add_connection!(network, resistances, 4, 5, 28.571)
    add_connection!(network, resistances, 5, 2, 14.286)
    add_connection!(network, resistances, 1, 6, 14.286)
    add_connection!(network, resistances, 6, 7, 28.571)
    add_connection!(network, resistances, 7, 3, 14.286)
    add_connection!(network, resistances, 1, 8, 11.905)
    add_connection!(network, resistances, 8, 9, 23.81)
    add_connection!(network, resistances, 9, 14, 11.905)
    add_connection!(network, resistances, 3, 12, 11.905)
    add_connection!(network, resistances, 12, 13, 23.81)
    add_connection!(network, resistances, 13, 14, 11.905)
    add_connection!(network, resistances, 2, 10, 5.556)
    add_connection!(network, resistances, 10, 11, 11.111)
    add_connection!(network, resistances, 11, 14, 5.556) 

    return network, resistances
end

# Assign edges to net and resistances to dict
function add_connection!(net,dict,u,v,r)
	add_edge!(net,u,v)
	dict[minmax(u,v)] = r
end

function ODEObjective.F!( obj::HVACObj, Fval, i, y, x )
	net = obj.network
	Fval .= 0
	for j=1:obj.ny
		
		for bor in neighbors(net,j)
			if bor == 14 # Outside node
				Fval[j] += (obj.T_0(obj.tau*i) - y[j])/obj.resistances[minmax(j,bor)]
			else
				Fval[j] += (y[bor] - y[j])/obj.resistances[minmax(j,bor)]
			end
		end
		if j ≤ obj.nv
			Fval[j] += obj.Q(obj.tau*i)[j] - obj.P_cool[j]*x[j]
		end

		Fval[j] *= 1/obj.capacitances[j]
	end

	Fval .*= 3600

	return nothing
end

function ODEObjective.Fy!( obj::HVACObj, Fyval, i, y, x)
	net = obj.network
	Fyval .= 0

	for row = 1:obj.ny
		bors = neighbors(net,row)
		for col = 1:obj.ny
			if col == row
				for bor in bors
					Fyval[row,row] -= 1/(obj.capacitances[row]*obj.resistances[minmax(row,bor)])
				end
			elseif col ∈ bors # If col is a neighbor of row
				Fyval[row,col] = 1/(obj.capacitances[row]*obj.resistances[minmax(row,col)])
			end
		end
	end

	Fyval .*= 3600
	
	return nothing
end

function ODEObjective.Fx!( obj::HVACObj, Fxval, i, y, x )
	Fxval .= 0
	for j = 1:obj.nv
		Fxval[j,j] = -obj.P_cool[j]/obj.capacitances[j]
	end

	Fxval .*= 3600
	return nothing
end

function ODEObjective.G( obj::HVACObj, i, y, x )
    val = (1-obj.alpha)*sum(obj.E_cool .* x * obj.c(obj.tau*i))
    if obj.tau*i ≥ 10
        val += obj.alpha*sum((y[1:3] .- obj.T_d).^2)
	end
	return val
end

function ODEObjective.Gy!( obj::HVACObj, Gyval, i, y, x )
    Gyval .= 0
    if obj.tau*i ≥ 10
	    Gyval[1:3] .= 2*obj.alpha * (y[1:3] .- obj.T_d)
	end
	return nothing
end

function ODEObjective.Gx!( obj::HVACObj, Gxval, i, y, x)
	Gxval .= (1-obj.alpha)*obj.c(obj.tau*i)*obj.E_cool
end

register_example!("HVAC",() -> HVACObj)