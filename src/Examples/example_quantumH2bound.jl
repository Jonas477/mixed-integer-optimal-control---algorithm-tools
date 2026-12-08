using Parameters
using LinearAlgebra
export QuaH2bObj

@doc raw"""
An implementation of the Quantum optimal control problem from 
<https://quantum-journal.org/papers/q-2023-01-04-892/>, example 4,
using an H2 molecule, with a constraint on the number of switches.
"""
@with_kw struct QuaH2bObj <: AbstractObjectiveLazy{ Matrix{ Float64} }
	
	# Problem specification: Interval and discretization, number of controls and states
	T0::Float64 = 0.
	T1::Float64 = 4.
	nt::UInt64 = 1024

	# Admissible control values for each control
	𝓥::Vector{Vector{Int64}} = [[0, 1], [0, 1], [0, 1], [0,1], [0,1]]
	# Iterator containing admissible control combinations at any timestep
	iterator = OptBundle.bounded_sum_iterator(𝓥, 1, 1) # Exactly one active control at each timestep

    # Bound parameters
	κ = 1
	Gmax = 10

    # Number of qbits, constants
    q = 2
    J_c = 0.2*pi
    J_f = 3*pi
    J_e = 0.1*pi

	# Initial value for ODE
	X0 = Matrix{ComplexF64}(I,2^q,2^q)
    # target state
    X_target = ComplexF64.([0  1  0  0;
                            1  0  0  0;
                            0  0  0  1;
                            0  0  1  0]) 

    # Auxilliary Matrices
    I2 = [1.0 0.0; 0.0 1.0]
    σˣ = [0.0 1.0; 1.0 0.0]
    P = [0.0 0.0; 0.0 1.0]
    
    # Hamiltonians
    H_0 = zeros(4,4)
    H_1 = J_c*kron(σˣ,I2) # kron realizes tensor product
    H_2 = J_f*kron(P,I2)
    H_3 = J_c*kron(I2,σˣ)
    H_4 = J_f*kron(I2,P)
    H_5 = J_e*kron(σˣ,σˣ)

    H = [H_0, H_1, H_2, H_3, H_4, H_5]

    # saved values from forwards solve
    trace::Base.RefValue{ComplexF64} = Ref(0.0 + 0.0im)
    ana_X_saved = Vector{Matrix{ComplexF64}}(undef, nt)
    X_saved = Vector{Matrix{ComplexF64}}(undef, nt)

	nu::UInt64 = 0 # Number of non-integer Controls
	nv::UInt64 = length(𝓥) # Number of integer Controls
	nx::UInt64 = nu + nv # Total number of controls
	tau::Float64 = (T1 - T0) / nt
	x::Matrix{Float64} = Matrix{Float64}(undef, nx, nt)
	f::Base.RefValue{Float64} = Ref(0.)
	f_evals::Base.RefValue{Int} = Ref(0)
	df::Matrix{Float64} = Matrix{Float64}(undef, nx, nt)
	df_valid::Base.RefValue{Bool} = Ref(false)
	df_evals::Base.RefValue{Int} = Ref(0)
end

# Calculation from paper, equations (3b)...(3d)
function OptBundle.eval_f_helper( obj::QuaH2bObj,  x::Matrix{Float64}, cache)
	
    X = Matrix{ComplexF64}(I,2^obj.q,2^obj.q)
    
    # Calculate X(t_f)
    for k=1:obj.nt
        # Calculate Hamiltonian
        H_k = zeros(ComplexF64,2^obj.q,2^obj.q)
        for j=1:obj.nv
            H_k .+= x[j,k] .* obj.H[j+1]
        end
        H_k .+= obj.H[1]

        # Next iterate X_k
        ana_X = exp(-1im * obj.tau* H_k) 
        X = ana_X * X

        # Save values
        obj.ana_X_saved[k] = ana_X
        obj.X_saved[k] = X
    end

    obj.trace[] = tr(obj.X_target'*X)

	return 1. - 1/(2^obj.q)*abs(obj.trace[])
end

# Calculation from paper, equations (14)...(16)
function OptBundle.eval_df_helper( obj::QuaH2bObj )
    obj.df .= 0
    arg = angle(obj.trace[])

    λ = copy(obj.X_target)

    for k=obj.nt:-1:1

        for j=1:obj.nv
            term1 = tr(λ'*obj.H[j+1]*obj.X_saved[k])
            # no Δt term - df is assumed without obj.tau "baked in"
            obj.df[j,k] = 1/(2^obj.q)*real( 1im * term1 * exp(-1im*arg))
        end

        λ = obj.ana_X_saved[k]' * λ
    end
end

register_example!("quantumH2bound",() -> QuaH2bObj)
