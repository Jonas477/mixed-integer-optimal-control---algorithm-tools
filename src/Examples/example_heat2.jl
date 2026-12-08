using Parameters
using LinearAlgebra
using SparseArrays

export Heat2Obj


@doc raw"""
A variant of the heat distribution problem (`example_heat.jl`), where there
is an additional heater controlled by a non-integer control. The integer controls
may only take the values 0 and 1.
"""
@with_kw struct Heat2Obj <: AbstractPDEObjective{ Matrix{Float64} }
	
	## FEM Data

	# Construct mesh using function below
	mesh = construct_mesh(Val(:Heat2Obj))
	# Designate finite element type
	fe = FE_Lagrange(2)

	# Quadrature order, A - Area integrals, B - boundary integrals
	QuadOrderA::Int64 = 3
	QuadOrderB::Int64 = 1

	# Problem data
	T0::Float64 = 0.
	T1::Float64 = 10.
	nt::UInt64 = 512
    nu::UInt64 = 1

	# TV parameters
	β::Float64 = 5.
	p = 2
	
	# Admissible control values for each integer control
	𝓥::Vector{Vector{Int64}} = [[0, 1], [0, 1]]
	# Iterator containing admissible control combinations at any timestep
	iterator = OptBundle.product_iterator(𝓥) # No restrictions on integer control
    # Bounds on non-integer control
	umin::Matrix{Float64} = zeros(Float64,1,nt)
	umax::Matrix{Float64} = ones(Float64,1,nt)

	## Other Parameters
	# Coefficient for Heat Dispersion
	alpha = .5
	# Coefficients for Heater, c1 -> range of Heater (Large values mean smaller range),
	# c2 -> strength of heating
	c1 = [10.,10.,10.]
	c2 = [150.,120.,120.]

	# Coefficient for boundary condition
	κ = .12
	# Outside temperature
	Tout = 0.
	temp0::Float64 = 10.
	tempT::Float64 = 20.
	# Weight for cost of heating
	γ::Float64 = 1.

	# Placement of Heaters
	x1 = [-1,0]
	x2 = [.5,-1]
    x3 = [.5,1]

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
	rhs = [x -> c2[1]*exp.(-c1[1]*sum((x.-x1).^2, dims=1)),
		 x -> c2[2]*exp.(-c1[2]*sum((x.-x2).^2, dims=1)),
         x -> c2[3]*exp.(-c1[3]*sum((x.-x3).^2, dims=1))]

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
	yd = assemble_yd(Val(:Heat2Obj),mesh,fe,quad,Nglobal_dofs,nt,tempT)

	# Assemble PDE Matrices using routines below, should not be necessary to modify them
	K = assemble_stiffness(Val(:Heat2Obj),mesh,fe,quad,bquad,h_A,h_b,h_c,h_alpha)
	M = assemble_mass(Val(:Heat2Obj),mesh,fe,quad)
	MpdtK = M + tau*K
	MpdtKT = M + tau*K'
	F = assemble_rhs(Val(:Heat2Obj),mesh,fe,quad,bquad,h_g,rhs,nx)	
	state0 = assemble_state0(Val(:Heat2Obj),mesh,fe,quad,M,y0)

	# Precalculations for implicit Euler, do not modify
	SystemMat = lu(MpdtK)
	SystemMatT = lu(MpdtKT)

end

# Get nice mesh by refining
function construct_mesh(::Val{:Heat2Obj})
	mesh = mesh_library("squareg", 1.)
	for i=1:3
		mesh = refine_all_cells(mesh)
	end

	return mesh
end

# Desired temperature = tempT
function assemble_yd(::Val{:Heat2Obj},mesh,fe,quad,Nglobal_dofs,nt,tempT)
	return tempT*ones(Float64,Nglobal_dofs,nt+1)
end

# Returns value of G(y,u,t) where state vector resulting from FEM is already calculated
function PDEObjective.G( obj::Heat2Obj, i, u)

	vec = obj.state[:,i] - obj.yd[:,i]

	return .5*vec'*obj.M*vec
end

# γ ∑ᵢ ∫ xᵢ(t) dt 
function PDEObjective.G_t( obj::Heat2Obj, i, x)
	return obj.γ*sum(x)
	# return 0.
end

# Derivative w.r.t. obj.state =: U, meaning w.r.t. coefficient vector on mesh.
# We have dG/dUⱼ = 0.5* d/dUⱼ ∑_K ∫ (∑_i (Uᵢ-ydᵢ)φᵢ(x))^2 dx, differentiation 
# and pulling the sum out of the integral leads to ∑_i (Uᵢ-ydᵢ) ∑_K ∫_K φᵢφⱼ dx, 
# where the last sum amounts to the mass matrix.
# Use obj.x[:,i] if control is involved
function PDEObjective.Gy!( obj::Heat2Obj, Gyval, i)
	Gyval .= obj.M*(obj.state[:,i] - obj.yd[:,i])
	return nothing
end

function PDEObjective.Gx!(obj::Heat2Obj, Gxval, i)
	Gxval .= obj.γ*ones(Float64,obj.nx)
	return nothing
end

function test_f(::Val{:Heat2Obj},n = 100)
	t1 = time()
	obj = Heat2Obj(nt = n)

	println("Global dofs: ",obj.Nglobal_dofs)
	time_assembly = (time() - t1)
	println("Assembly:       $time_assembly","s")
	x = obj.x
	x .= 0
	for i = 1:n
		x[1,i] = i/100
	end
	x[2,1:Int(obj.nt/2)] .= 1
	x[3,Int(obj.nt/2)+1:end] .= 1

	fval = eval_f(obj,x)
	time_final = (time() - t1)
	println("Total Time:     $time_final","s")
	println("---------------------------------")
	println("Objective value: $fval\n")
	color_min = minimum(obj.state)
    color_max = maximum(obj.state)
    println("Minimum: $color_min, Maximum: $color_max")
	animate_solution(obj.mesh,obj.state,obj.tau; u = x[1,:], v = x[2:3,:])
end

## Do not change the following routines
#-------------------------------------------------------------------------------
function assemble_stiffness(::Val{:Heat2Obj},mesh,fe,quad,bquad,h_A,h_beta,h_c0,h_alpha)
	# Stiffness Matrix
	A, _ = area_integrator(mesh, fe, quad, h_A, h_beta, h_c0, nothing)
	Q, _ = bdry_integrator(mesh,fe,bquad,h_alpha,nothing)
	return A+Q
end

function assemble_mass(::Val{:Heat2Obj},mesh,fe,quad)
	# Mass Matrix
	M, _ = area_integrator(mesh, fe, quad, nothing, nothing, 1., nothing)
	return M
end

# If rhs is Σ fᵢ(x)⋅uᵢ(t), evaluates the vector [f₁(x),…,fₙ(x)]
function assemble_rhs(::Val{:Heat2Obj},mesh,fe,quad,bquad,h_g,f,nx)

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
function assemble_state0(::Val{:Heat2Obj},mesh,fe,quad,M,y0)
	_, Y0 = area_integrator(mesh, fe, quad, nothing, nothing, nothing, y0)
	return M \ Y0
end

register_example!("heat2",() -> Heat2Obj)
