using Parameters
using LinearAlgebra
using SparseArrays

export MHeatObj

@doc raw"""
The heat distribution problem from the thesis *Mixed Integer Optimal Control Problems With 
Total Variation Regularization* by Jonas Marko, Section 6.1.5.
"""
@with_kw struct MHeatObj <: AbstractPDEObjective{ Matrix{Float64} }
	
    ## FEM Data

	# Construct mesh using function below
	mesh = construct_mesh(Val(:MHeatObj))
	# Designate finite element type
	fe = FE_Lagrange(2)

	# Quadrature order, A - Area integrals, B - boundary integrals
	QuadOrderA::Int64 = 3
	QuadOrderB::Int64 = 1

	# Problem data
    T0::Float64 = 0.
	T1::Float64 = 10.
	nt::UInt64 = 512
    nu::UInt64 = 1 # Number of non-integer Controls

	# TV parameters
	β::Float64 = 10.
	p = 2

	# Admissible control values for each integer control
	𝓥::Vector{Vector{Int64}} = [[0, 1], [0, 1]]
	# Iterator containing admissible control combinations at any timestep
	iterator = OptBundle.product_iterator(𝓥) # No restrictions on integer control
	# Bounds on non-integer control
	umin::Matrix{Float64} = zeros(Float64,1,nt)
	umax::Matrix{Float64} = ones(Float64,1,nt)

	# Other Parameters
    alpha = 30.
	# Coefficient for boundary condition
	κ = .8
	# Outside temperature
	Tout = 0.
	temp0::Float64 = 10.
	tempT::Float64 = 20.
	γ::Float64 = 10.

	# Coefficients for Heater strengths
	c1 = 1200.
	c2 = 800.
	c3 = 800.
	# Placement of electric heater
	x1 = [0.,10.]

    # Designate functions describing coefficient functions aᵢⱼ, bⱼ, c, g, alpha from
	# ∂y/∂t + ∑ᵢⱼ aᵢⱼ DᵢDⱼy + ∑ⱼ bⱼ Dⱼy + c y = ∑ᵢfᵢ`xᵢ`(t) on Ω×(`T0`,`T1`)
	# ∂y/∂n + g y = α on Γ×(`T0`,`T1`)

    h_A = x -> alpha*[1. 0.; 0. 1.]
    h_b = nothing
    h_c = nothing
	h_g = κ*Tout
	h_alpha = κ
	# State at t=0
	y0 = x -> temp0
	# Functions on right hand side
	rhs = [x -> (norm(x.-x1) <= 2) ? c1 : 0,
		  x -> (x[1] >= -9 && x[1] <= -6 && x[2] <= -9 ) ? c2 : 0,
		  x -> (x[1] >= 6 && x[1] <= 9 && x[2] <= -9 ) ? c3 : 0]

	# Fields for PDEObjective, do not modify
	#------------------------------------------------------------------
	quad = quadrature_unit_triangle_area(QuadOrderA)
	bquad = edge -> quadrature_unit_triangle_bdry(edge,QuadOrderB)
	Nglobal_dofs = ndofs(fe,mesh)
	nquad = length(quad)
	nv = length(𝓥)
	nx = nu + nv
	tau::Float64 = (T1 - T0) / nt
	x::Matrix{Float64} = Matrix{Float64}(undef, nx, nt)
	state::Matrix{Float64} = Matrix{Float64}(undef, Nglobal_dofs, nt+1)
	adjoint::Matrix{Float64} = Matrix{Float64}(undef, Nglobal_dofs, nt+1)
	f::Base.RefValue{Float64} = Ref(0.)
	df::Matrix{Float64} = Matrix{Float64}(undef, nx, nt)
	df_valid::Base.RefValue{Bool} = Ref(false)
	f_evals::Base.RefValue{Int} = Ref(0)
	df_evals::Base.RefValue{Int} = Ref(0)
	#------------------------------------------------------------------
	
	# Assemble target temperature distribution
	yd = assemble_yd(Val(:MHeatObj),mesh,fe,quad,Nglobal_dofs,nt,tempT)

	# Assemble PDE Matrices using routines below, should not be necessary to modify them
	K = assemble_stiffness(Val(:MHeatObj),mesh,fe,quad,bquad,h_A,h_b,h_c,h_alpha)
	M = assemble_mass(Val(:MHeatObj),mesh,fe,quad)
	MpdtK = M + tau*K
	MpdtKT = M + tau*K'
	F = assemble_rhs(Val(:MHeatObj),mesh,fe,quad,bquad,h_g,rhs,nx)	
	state0 = assemble_state0(Val(:MHeatObj),mesh,fe,quad,M,y0)

	# Precalculations for implicit Euler, do not modify
	SystemMat = lu(MpdtK)
	SystemMatT = lu(MpdtKT)
end


# Get nice mesh by refining (or not)
function construct_mesh(::Val{:MHeatObj}) 
	vertices = [-10 -10; 10 -10; 10 10; -10 10]

	# mesh = init_mesh(vertices, 2.)
	mesh = init_mesh(vertices, .5)
	# mesh = refine_all_cells(mesh)
	#= for i=1:3
		mesh = refine_all_cells(mesh)
	end =#

	return mesh 
end

# Desired temperature = tempT
function assemble_yd(::Val{:MHeatObj},mesh,fe,quad,Nglobal_dofs,nt,tempT)
	return tempT*ones(Float64,Nglobal_dofs,nt+1)
end

# Returns value of G(y,x,t) where state vector resulting from FEM is already calculated
function PDEObjective.G( obj::MHeatObj, i, x)

	vec = obj.state[:,i] - obj.yd[:,i]

	return .5*vec'*obj.M*vec
end

# γ ∑ᵢ ∫ xᵢ(t) dt 
function PDEObjective.G_t( obj::MHeatObj, i, x)
	return obj.γ*sum(x)
	# return 0.
end

# Derivative w.r.t. obj.state =: U, meaning w.r.t. coefficient vector on mesh.
# We have dG/dUⱼ = 0.5* d/dUⱼ ∑_K ∫ (∑_i (Uᵢ-ydᵢ)φᵢ(x))^2 dx, differentiation 
# and pulling the sum out of the integral leads to ∑_i (Uᵢ-ydᵢ) ∑_K ∫_K φᵢφⱼ dx, 
# where the last sum amounts to the mass matrix.
# Use obj.x[:,i] if control is involved
function PDEObjective.Gy!( obj::MHeatObj, Gyval, i)

	Gyval .= obj.M*(obj.state[:,i] - obj.yd[:,i])
	return nothing
end

function PDEObjective.Gx!(obj::MHeatObj, Gxval, i)

	Gxval .= obj.γ*ones(Float64,obj.nx)
	return nothing
end

## Do not change the following routines
#-------------------------------------------------------------------------------
function assemble_stiffness(::Val{:MHeatObj},mesh,fe,quad,bquad,h_A,h_beta,h_c0,h_alpha)
	# Stiffness Matrix
	A, _ = area_integrator(mesh, fe, quad, h_A, h_beta, h_c0, nothing)
	Q, _ = bdry_integrator(mesh,fe,bquad,h_alpha,nothing)
	return A+Q
end

function assemble_mass(::Val{:MHeatObj},mesh,fe,quad)
	# Mass Matrix
	M, _ = area_integrator(mesh, fe, quad, nothing, nothing, 1., nothing)
	return M
end

# If rhs is Σ fᵢ(x)⋅zᵢ(t), evaluates the vector [f₁(x),…,fₙ(x)]
function assemble_rhs(::Val{:MHeatObj},mesh,fe,quad,bquad,h_g,f,nx)

	# Right hand side functions, every column is a function in the sum
	F = zeros(Float64, ndofs(fe,mesh), nx)
	_,G = bdry_integrator(mesh,fe,bquad,nothing, h_g)

	for i = 1:nx
		_, F[:,i] = area_integrator(mesh, fe, quad, nothing, nothing, nothing, f[i])
		F[:,i] += G
	end

	return F
end

# Value of y at t=0
function assemble_state0(::Val{:MHeatObj},mesh,fe,quad,M,y0)
	_, Y0 = area_integrator(mesh, fe, quad, nothing, nothing, nothing, y0)
	return M \ Y0
end

register_example!("mixedheat",() -> MHeatObj)