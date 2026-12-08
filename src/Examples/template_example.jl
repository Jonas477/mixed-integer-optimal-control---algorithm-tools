using Parameters, LinearAlgebra
using SparseArrays

export ExampleObj

@with_kw struct ExampleObj <: AbstractObjectiveLazy{ Matrix{Float64} }
	
    # Construct mesh using function below
	mesh = construct_mesh_ex()
	# Designate finite element type
	fe = # ToDo

	# Quadrature order, A - Area integrals, B - boundary integrals
	QuadOrderA::Int64 = # ToDo
	QuadOrderB::Int64 = # ToDo
    
    # Problem specification: Interval and discretization, number of controls and states
	T0::Float64 = # ToDo
	T1::Float64 = # ToDo
	nt::UInt64 = # ToDo
	nu::UInt64 = # ToDo

	# TV parameters
	β::Float64 = # ToDo
	p = # ToDo

	# Admissible control values for each control
	𝓥::Vector{Vector{Int64}} = # ToDo
	iterator = OptBundle.product_iterator(𝓥)

    h_A = # ToDo
    h_b = # ToDo
    h_c = # ToDo
	h_g = # ToDo
	h_alpha = # ToDo
	# State at t=0
	y0 = x -> # ToDo
	# Functions on right hand side
	rhs = # ToDo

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

	# Assemble PDE Matrices using routines below, should not be necessary to modify them
    K = assemble_stiffness(mesh,fe,quad,bquad,h_A,h_b,h_c,h_alpha)
	M = assemble_mass(mesh,fe,quad)
	MpdtK = M + tau*K
	MpdtKT = M + tau*K'
	F = assemble_rhs(mesh,fe,quad,bquad,h_g,rhs,nx)	
	state0 = assemble_state0(mesh,fe,quad,M,y0)

	# Precalculations for implicit Euler, do not modify
	SystemMat = lu(MpdtK)
	SystemMatT = lu(MpdtKT)
end

function construct_mesh_ex()
	# ToDo
	return mesh
end

# Returns value of G(y,u,t) where state vector resulting from FEM is already calculated
function PDEObjective.G( obj::ExampleObj, i, x)
	return # ToDo
end

function PDEObjective.G_t( obj::ExampleObj, i, x)
	return # ToDo
end

function PDEObjective.Gy!( obj::ExampleObj, Gyval, i)
	# ToDo
	return nothing
end

function PDEObjective.Gx!( obj::ExampleObj, Gxval, i)
    # ToDo
    return nothing
end

## Do not change the following routines
#-------------------------------------------------------------------------------
function assemble_stiffness(mesh,fe,quad,bquad,h_A,h_beta,h_c0,h_alpha)
	# Stiffness Matrix
	A, _ = area_integrator(mesh, fe, quad, h_A, h_beta, h_c0, nothing)
	Q, _ = bdry_integrator(mesh,fe,bquad,h_alpha,nothing)
	return A+Q
end

function assemble_mass(mesh,fe,quad)
	# Stiffness Matrix
	M, _ = area_integrator(mesh, fe, quad, nothing, nothing, 1., nothing)
	return M
end

# If rhs is Σ fᵢ(x)⋅uᵢ(t), evaluates the vector [f₁(x),…,fₙ(x)]
function assemble_rhs(mesh,fe,quad,bquad,h_g,f,nx)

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
function assemble_state0(mesh,fe,quad,M,y0)
	_, Y0 = area_integrator(mesh, fe, quad, nothing, nothing, nothing, y0)
	return M \ Y0
end