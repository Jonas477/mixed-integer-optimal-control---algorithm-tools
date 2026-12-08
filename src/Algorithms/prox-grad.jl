# prox-grad.jl
# Contains proximal gradient based algorithms for mixed-integer optimal control problems. 
using Printf
using Parameters

@with_kw struct prox_parameters <: Solver_params
    η::Float64 = 1e-4 # parameter for decrease condition
    τ0::Float64 = 1. # initial τ
    γ0::Float64 = 1. # initial τ for u in prox_alt
    θ::Float64 = .5 # Change ratio for τ
    kmax_inc::UInt64 = 10 # Maximum number of increases of τ
    kmax_dec::UInt64 = 100 # Maximum number of decreases of τ
    maxiter::UInt64 = 500 # Maximum number of outer iterations
    log::Bool = true # Show information about process during runtime
    accuracy::Float64 = 1e-4 # Algorithm terminates if iterates change less than `accuracy`
    Cu_bound::Float64 = 1e-6 # Terminate if criticality measure w.r.t. u is below bound
    Cv_bound::Float64 = 0 # Terminate if criticality measure w.r.t. v is below bound
    measure_performance = false # Measure calculation time and calls of different parts of the algorithm
end
 
 
# Documentation
@doc raw"""
    prox(obj::AbstractObjective, par::prox_parameters = prox_parameters(); x0 = rand_func(obj))

Computes an approximated solution for the problem specified in `obj` using a Proximal-Gradient algorithm and 
the Bellman-principle. The algorithm uses parameters stored in the struct `par`. Setting `log = true` 
enables the output of monitor-parameters. It is possible to specify a starting control `x₀` using `x0 = x₀`.
"""
function prox(obj::AbstractObjective, par::prox_parameters = prox_parameters(); x0 = rand_func(obj))

# Unpack Parameters
n = obj.nt
β = obj.β
p = obj.p
Δt = obj.tau
nu = obj.nu
nv = obj.nv

@unpack η, τ0, θ, kmax_inc, kmax_dec, maxiter, accuracy, Cu_bound, Cv_bound = par

# Activate time measurements based on flag
get_f = par.measure_performance ? TrackFunction(eval_f!) : eval_f!
get_df = par.measure_performance ? TrackFunction(eval_df!) : eval_df!
get_eval_v = par.measure_performance ? TrackFunction(eval_v_prox!) : eval_v_prox!
get_bellman = par.measure_performance ? TrackFunction(bellman_prox!) : bellman_prox!
J_vec = zeros(Float64, maxiter+1)
TV_vec = zeros(Float64, maxiter+1)
J_vec .= Inf
TV_vec .= -1.

if par.measure_performance  
    # Initialize vectors to save Cu, Cv. Fill with -1 so that final Cu, Cv value is clear.
    if nu>0
       Cu_vec = zeros(Float64, maxiter+1)
       Cu_vec .= -1
    end
    if nv>0
       Cv_vec = zeros(Float64, maxiter+1)
       Cv_vec .= -1
    end
end
t_start = time_ns()
t_subprob_u = 0

# Designate Control and initial derivatives
x = obj.x
x .= x0
# Define starting values for algorithm
J_old = get_f(obj)
J_vec[1] = J_old
get_df(obj)
J = J_old

if nu>0
    u_old = copy(x[1:nu,:])
    u = copy(u_old)
    u_temp = copy(u)
    ∇f_u = copy(obj.df[1:nu,:])
    Cu = calc_Cu(obj,u,∇f_u)
    Cu_small = (Cu ≤ Cu_bound)
    if par.measure_performance
        Cu_vec[1] = Cu
     end
 else
    u = nothing
    ∇f_u = nothing
    Cu_small = true
end
if nv > 0
    v_old = copy(x[nu+1:end,:])
    v = copy(v_old)
    v_temp = copy(v)
    w = copy(v)
    ∇f_v = copy(obj.df[nu+1:end,:])
    Cv = calc_Cv(obj,v,∇f_v, Val(p))
    Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)
    TV_old = TV_p(v,p)
    TV_new = TV_old
    if par.measure_performance
        Cv_vec[1] = Cv
     end
else
    v = nothing
    ∇f_v = nothing
    Cv_small = true
    TV_old = 0.
    TV_new = 0.
end
TV_vec[1] = TV_old

dims = zeros(Int64,nv+2)
dims[1] = nv
dims[2:nv+1] .= [length(obj.𝓥[m]) for m = 1:nv]
dims[nv+2] = n-1
Φ = zeros(Int64,dims...)
V = zeros(Float64,dims[2:nv+1]...,2)
iterator = obj.iterator
coll_iterator = vec(collect(iterator))

# preallocate β * ‖ν_j - ν_l‖_p for all j,l
TV_costs = [β * calc_p_norm(obj.𝓥, j, l, nv, Val(p)) for j in coll_iterator, l in coll_iterator]

change = accuracy + 1
iter = 1



# Initialize table
if par.log
    if nu>0 && nv>0
        @printf " Iter |  k  |     τ    | τ-change | u,v-change |     Cu    |     Cv    |      J      \n"
        @printf "-------------------------------------------------------------------------------------\n"
        @printf "%5i |%3i | % .2e |     %s    | %.4e | % .2e | % .2e | %.5e  \n" 0 0 0 " " 0 Cu Cv J_old+β*TV_p(v_old,p)
    elseif nu>0
        @printf " Iter |  k  |     τ    | τ-change |  u-change  |     Cu    |      J      \n"
        @printf "-------------------------------------------------------------------------\n"
        @printf "%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" 0 0 0 " " 0 Cu J_old
    else
        @printf " Iter |  k  |     τ    | τ-change |  v-change  |     Cv    |      J      \n"
        @printf "-------------------------------------------------------------------------\n"
        @printf "%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" 0 0 0 " " 0 Cv J_old+β*TV_p(v_old,p)
    end
end

# Stop if x_k+1 ≈ x_k or maxiter exceeded or criticality almost reached
while change > accuracy && (iter ≤ maxiter) && !(Cu_small && Cv_small)

    # Set change to 0 to enter next loop
    change = 0.
    k = 1
    τ0_change = "⇑"

    # increase τ and test results of subproblems 
    while ((J_old+β*TV_old)-(J+β*TV_new) ≥ η*change) && (k ≤ kmax_inc)
        change = 0.

        # Choose τ
        τ = τ0 * θ^(-k+1)
        if nu > 0
            # Save previous u that satisfied decrease condition
            u .= u_temp

            t1 = time_ns()
            # Calculate solution u
            @. u_temp = u_old - τ * ∇f_u
            # project to [u_a,u_b]
            @inbounds for i = 1:n
                for j = 1:nu
                    if u_temp[j, i] > obj.umax[j,i]
                        u_temp[j, i] = obj.umax[j,i]
                    end
                    if u_temp[j, i] < obj.umin[j,i]
                        u_temp[j, i] = obj.umin[j,i]
                    end
                end
            end
            t_subprob_u += time_ns() - t1
            change += sum((u_temp-u_old).^2)
            x[1:nu,:] .= u_temp

        end
        if nv > 0
            # Save previous v that satisfied decrease condition
            v .= v_temp

            # Calculate solution v
            w .= v_old - τ * ∇f_v
            get_bellman(τ, w, TV_costs, Δt, obj.𝓥, Φ, V, coll_iterator)
            get_eval_v(v_temp,Φ,V,obj.𝓥)

            change += sum((v_temp-v_old).^2)
            TV_new = TV_p(v_temp,p)
            x[nu+1:end,:] .= v_temp
        end

        change *= Δt
        
        J = get_f(obj)

        if par.log
            if nu>0 && nv>0
                @printf"%5i |%3i | % .2e |     %s    | %.4e | % .2e | % .2e | %.5e  \n" iter k τ τ0_change change Cu Cv J+β*TV_new
            elseif nu>0
                @printf"%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" iter k τ τ0_change change Cu J
            else
                @printf"%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" iter k τ τ0_change change Cv J+β*TV_new
            end
        end

        k += 1
    end

    # Reset temp vals
    if nu>0
        u_temp .= u
        x[1:nu,:] .= u
    end
    if nv>0
        v_temp .= v
        x[nu+1:end,:] .= v
    end
    
    # If no τ above was successful
    if k == 2
        # Reset J, TV_new to old values, set change to 1 to enter next loop
        change = 1.
        J = J_old
        TV_new = TV_old
        τ0_change = "⇓"
        k = 1

        # decrease τ and test results of subproblems
        while ((J_old+β*TV_old)-(J+β*TV_new) < η*change) && k ≤ kmax_dec

            change = 0.
            τ = τ0 * θ^(k-1)

            if nu > 0
                t1 = time_ns()
                # Calculate solution u
                @. u = u_old - τ * ∇f_u
                # project to [u_a,u_b]
                @inbounds for i = 1:n
                    for j = 1:nu
                        if u[j, i] > obj.umax[j,i]
                            u[j, i] = obj.umax[j,i]
                        end
                        if u[j, i] < obj.umin[j,i]
                            u[j, i] = obj.umin[j,i]
                        end
                    end
                end
                t_subprob_u = time_ns() - t1
                change += sum((u-u_old).^2)
                x[1:nu,:] .= u

            end
            if nv > 0
                # Calculate solution v
                w .= v_old - τ * ∇f_v
                get_bellman(τ, w, TV_costs, Δt, obj.𝓥, Φ, V,coll_iterator)
                get_eval_v(v,Φ,V,obj.𝓥)
        
                change += sum((v-v_old).^2)
                TV_new = TV_p(v,p)
                x[nu+1:end,:] .= v

            end

            change *= Δt
            J = get_f(obj)

            if par.log
                if nu>0 && nv>0
                    @printf"%5i |%3i | % .2e |     %s    | %.4e | % .2e | % .2e | %.5e  \n" iter k τ τ0_change change Cu Cv J+β*TV_new
                elseif nu>0
                    @printf"%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" iter k τ τ0_change change Cu J
                else
                    @printf"%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" iter k τ τ0_change change Cv J+β*TV_new
                end
            end

            k += 1
        end

        if k > kmax_dec
            change = 0.
            println("Algorithm could not find solution of subproblem with sufficient decrease. Aborting.\n")
            break
        end

    else
        # Calculate J, TV_new from last successful step in previous loop
        J = eval_f!(obj)
        TV_new = TV_p(v,p)
        # Recalculate change from last successful step
        change = 0.
        if nu>0
            change += sum((u-u_old).^2)
        end
        if nv>0
            change += sum((v-v_old).^2)
        end
        change *= Δt
    end

    # A step was accepted - calculate gradient and update values
    J_old = J
    TV_old = TV_new
    get_df(obj)
    if nu>0
        ∇f_u .= obj.df[1:nu,:]
        u_old .= u
        Cu = calc_Cu(obj,u,∇f_u)
        Cu_small = (Cu ≤ Cu_bound)
    end
    if nv>0
        ∇f_v .= obj.df[nu+1:end,:]
        v_old .= v
        Cv = calc_Cv(obj,v,∇f_v, Val(p))
        Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)  
    end

    if par.measure_performance
        J_vec[iter+1] = J_old
        TV_vec[iter+1] = TV_old
        if nu>0
           Cu_vec[iter+1] = Cu
        end
        if nv>0
           Cv_vec[iter+1] = Cv
        end
     end
    iter += 1
end

t_alg_total = time_ns() - t_start

# Display stopping condition
if par.log
    print("Stopped")
    if change ≤ accuracy
        print(", x_k+1 ≈ x_k")
    end
    if Cu_small && Cv_small
        print(", criticalities below bounds")
    end   
    if iter > maxiter
        print(", `maxiter` exceeded")
    end
    print(".\n")
end

if par.measure_performance
    calc_f_time = get_f.time_ns / 1e9
    calc_df_time = get_df.time_ns / 1e9
    calc_subu = t_subprob_u / 1e9
    calc_subv = (get_bellman.time_ns + get_eval_v.time_ns)/ 1e9
    total_time = t_alg_total / 1e9
 
    t = [total_time,calc_f_time,calc_df_time,calc_subu,calc_subv]
    if nu>0 && nv>0
        return J_vec, t, get_eval_v.calls, iter, Cu_vec, Cv_vec, TV_vec
     elseif nu>0
        return J_vec, t, get_eval_v.calls, iter, Cu_vec
     else
        return J_vec, t, get_eval_v.calls, iter, Cv_vec, TV_vec
     end
end


return obj
end


# =================================================================================================================================================#
# =================================================================================================================================================#
# =================================================================================================================================================#


# Documentation
@doc raw"""
    prox_alt(obj::AbstractObjective, par::prox_parameters = prox_parameters(); x0 = rand_func(obj))

Computes an approximated solution for the problem specified in `obj` using a Proximal-Gradient algorithm and 
the Bellman-principle. Steps w.r.t. u and v are performed alternating. The algorithm uses parameters stored in
the struct `par`. Setting `log = true` enables the output of monitor-parameters. It is possible to specify a 
starting control `x₀` using `x0 = x₀`.
"""
function prox_alt(obj::AbstractObjective, par::prox_parameters = prox_parameters(); x0 = rand_func(obj))

# Unpack Parameters
n = obj.nt
β = obj.β
p = obj.p
Δt = obj.tau
nu = obj.nu
nv = obj.nv

@unpack η, τ0, γ0, θ, kmax_inc, kmax_dec, maxiter, accuracy, Cu_bound, Cv_bound = par


# Activate time measurements based on flag
get_f = par.measure_performance ? TrackFunction(eval_f!) : eval_f!
get_df = par.measure_performance ? TrackFunction(eval_df!) : eval_df!
get_eval_v = par.measure_performance ? TrackFunction(eval_v_prox!) : eval_v_prox!
get_bellman = par.measure_performance ? TrackFunction(bellman_prox!) : bellman_prox!
J_vec = zeros(Float64, maxiter+1)
J_vec .= Inf
TV_vec = zeros(Float64, maxiter+1)
TV_vec .= -1.

if par.measure_performance  
    # Initialize vectors to save Cu, Cv. Fill with -1 so that final Cu, Cv value is clear.
    if nu>0
       Cu_vec = zeros(Float64, maxiter+1)
       Cu_vec .= -1
    end
    if nv>0
       Cv_vec = zeros(Float64, maxiter+1)
       Cv_vec .= -1
    end
end
t_start = time_ns()
t_subprob_u = 0

# Designate Control and initial derivatives
x = obj.x
x .= x0
# Define starting values for algorithm
J_old = get_f(obj)
J_vec[1] = J_old
get_df(obj)
J = J_old

if nu>0
    u_old = copy(x[1:nu,:])
    u = copy(u_old)
    u_temp = copy(u)
    ∇f_u = copy(obj.df[1:nu,:])
    Cu = calc_Cu(obj,u,∇f_u)
    Cu_small = (Cu ≤ Cu_bound)
    if par.measure_performance
        Cu_vec[1] = Cu
     end
 else
    u = nothing
    ∇f_u = nothing
    Cu_small = true
end
if nv > 0
    v_old = copy(x[nu+1:end,:])
    v = copy(v_old)
    v_temp = copy(v)
    w = copy(v)
    ∇f_v = copy(obj.df[nu+1:end,:])
    Cv = calc_Cv(obj,v,∇f_v, Val(p))
    Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)
    TV_old = TV_p(v,p)
    TV_new = TV_old
    if par.measure_performance
        Cv_vec[1] = Cv
     end
else
    v = nothing
    ∇f_v = nothing
    Cv_small = true
    TV_old = 0.
    TV_new = 0.
end
TV_vec[1] = TV_old


dims = zeros(Int64,nv+2)
dims[1] = nv
dims[2:nv+1] .= [length(obj.𝓥[m]) for m = 1:nv]
dims[nv+2] = n-1
Φ = zeros(Int64,dims...)
V = zeros(Float64,dims[2:nv+1]...,2)
iterator = obj.iterator
coll_iterator = vec(collect(iterator))

# preallocate β * ‖ν_j - ν_l‖_p for all j,l
TV_costs = [β * calc_p_norm(obj.𝓥, j, l, nv, Val(p)) for j in coll_iterator, l in coll_iterator]

change_u = (nu>0) ? accuracy + 1 : 0
change_v = (nv>0) ? accuracy + 1 : 0
iter = 1

# Initialize table
if par.log
    if nu>0 && nv>0
        @printf " Iter |  k  |    τ/γ   | τ-change |  u,v-change |     Cu    |     Cv    |      J      \n"
        @printf "--------------------------------------------------------------------------------------\n"
        @printf "%5i |%3i | % .2e |     %s    | %s | % .2e | % .2e | %.5e  \n" 0 0 0 " " "     0     " Cu Cv J_old+β*TV_p(v_old,p)
    elseif nu>0
        @printf " Iter |  k  |     γ    | τ-change |  u-change  |     Cu    |      J      \n"
        @printf "-------------------------------------------------------------------------\n"
        @printf "%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" 0 0 0 " " 0 Cu J_old
    else
        @printf " Iter |  k  |     τ    | τ-change |  v-change  |     Cv    |      J      \n"
        @printf "-------------------------------------------------------------------------\n"
        @printf "%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" 0 0 0 " " 0 Cv J_old+β*TV_p(v_old,p)
    end
end

# Stop if x_k+1 ≈ x_k or maxiter exceeded or criticality almost reached
while abs(change_u) + abs(change_v) > accuracy && (iter ≤ maxiter) && !(Cu_small && Cv_small)

    # Step w.r.t. u
    if iter % 2 == 0 && nu > 0
        # increase τ and test results of subproblems 
        change_u = 0
        k = 1
        τ0_change = "⇑"
        
        while ((J_old-J) ≥ η*change_u) && (k ≤ kmax_inc)
            # Choose τ
            τ = γ0 * θ^(-k+1)
            # Save previous u that satisfied decrease condition
            u .= u_temp

            t1 = time_ns()
            # Calculate solution u
            @. u_temp = u_old - τ * ∇f_u
            # project to [u_a,u_b]
            @inbounds for i = 1:n
                for j = 1:nu
                    if u_temp[j, i] > obj.umax[j,i]
                        u_temp[j, i] = obj.umax[j,i]
                    end
                    if u_temp[j, i] < obj.umin[j,i]
                        u_temp[j, i] = obj.umin[j,i]
                    end
                end
            end
            t_subprob_u += time_ns() - t1
            change_u = Δt*sum((u_temp-u_old).^2)
            x[1:nu,:] .= u_temp
            J = get_f(obj)

            if par.log
                if nv>0
                    changestr = @sprintf("u: %.2e", change_u)
                    @printf"%5i |%3i | % .2e |     %s    | %s | % .2e | % .2e | %.5e  \n" iter k τ τ0_change changestr Cu Cv J+β*TV_new
                else
                    @printf"%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" iter k τ τ0_change change_u Cu J
                end
            end
            k += 1
        end

        # Reset temp vals
        u_temp .= u
        x[1:nu,:] .= u
        
        # If no τ above was successful
        if k == 2
            # Reset J, TV_new to old values, set change to 1 to enter next loop
            change_u = 1.
            J = J_old
            TV_new = TV_old
            τ0_change = "⇓"
            k = 1

            # decrease τ and test results of subproblems
            while ((J_old-J) < η*change_u) && k ≤ kmax_dec

                τ = γ0 * θ^(k-1)

                t1 = time_ns()
                # Calculate solution u
                @. u = u_old - τ * ∇f_u
                # project to [u_a,u_b]
                @inbounds for i = 1:n
                    for j = 1:nu
                        if u[j, i] > obj.umax[j,i]
                            u[j, i] = obj.umax[j,i]
                        end
                        if u[j, i] < obj.umin[j,i]
                            u[j, i] = obj.umin[j,i]
                        end
                    end
                end
                t_subprob_u = time_ns() - t1
                change_u = Δt*sum((u-u_old).^2)
                x[1:nu,:] .= u
                J = get_f(obj)

                if par.log
                    if nv>0
                        changestr = @sprintf("u: %.2e", change_u)
                        @printf"%5i |%3i | % .2e |     %s    | %s | % .2e | % .2e | %.5e  \n" iter k τ τ0_change changestr Cu Cv J+β*TV_new
                    else
                        @printf"%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" iter k τ τ0_change change_u Cu J
                    end
                end

                k += 1
            end
            if k > kmax_dec
                change_u = 0.
                println("Algorithm could not find solution of subproblem with sufficient decrease w.r.t. u. Aborting.\n")
                break
            end
        else
            # Calculate J, TV_new from last successful step in previous loop
            J = eval_f!(obj)
            # Recalculate change from last successful step
            change_u = Δt * sum((u-u_old).^2)
        end

    elseif nv>0
        # increase τ and test results of subproblems 

        change_v = 0
        k = 1
        τ0_change = "⇑"

        while ((J_old+β*TV_old)-(J+β*TV_new) ≥ η*change_v) && (k ≤ kmax_inc)
            
            # Choose τ
            τ = τ0 * θ^(-k+1)
    
            # Save previous v that satisfied decrease condition
            v .= v_temp

            # Calculate solution v
            w .= v_old - τ * ∇f_v
            get_bellman(τ, w, TV_costs, Δt, obj.𝓥, Φ, V,coll_iterator)
            get_eval_v(v_temp,Φ,V,obj.𝓥)
            
            change_v = Δt*sum((v_temp-v_old).^2)
            TV_new = TV_p(v_temp,p)
            x[nu+1:end,:] .= v_temp
            J = get_f(obj)

            if par.log
                if nu>0
                    changestr = @sprintf("v: %.2e", change_v)
                    @printf"%5i |%3i | % .2e |     %s    | %s | % .2e | % .2e | %.5e  \n" iter k τ τ0_change changestr Cu Cv J+β*TV_new
                else
                    @printf"%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" iter k τ τ0_change change_v Cv J+β*TV_new
                end
            end
            k += 1
        end

        # Reset temp val
        v_temp .= v
        x[nu+1:end,:] .= v

        # If no τ above was successful
        if k == 2
            
            # Reset J, TV_new to old values, set change to 1 to enter next loop
            change_v = 1.
            J = J_old
            TV_new = TV_old
            τ0_change = "⇓"
            k = 1

            # decrease τ and test results of subproblems
            while ((J_old+β*TV_old)-(J+β*TV_new) < η*change_v) && k ≤ kmax_dec

                τ = τ0 * θ^(k-1)

                # Calculate solution v
                w .= v_old - τ * ∇f_v
                get_bellman(τ, w, TV_costs, Δt, obj.𝓥, Φ, V,coll_iterator)
                get_eval_v(v,Φ,V,obj.𝓥)

                x[nu+1:end,:] .= v
                change_v = Δt*sum((v-v_old).^2)
                TV_new = TV_p(v,p)
                J = get_f(obj)

                if par.log
                    if nu>0
                        changestr = @sprintf("v: %.2e", change_v)
                        @printf"%5i |%3i | % .2e |     %s    | %s | % .2e | % .2e | %.5e  \n" iter k τ τ0_change changestr Cu Cv J+β*TV_new
                    else
                        @printf"%5i |%3i | % .2e |     %s    | %.4e | % .2e | %.5e  \n" iter k τ τ0_change change_v Cv J+β*TV_new
                    end
                end

                k += 1
            end
            if k > kmax_dec
                change_v = 0.
                println("Algorithm could not find solution of subproblem with sufficient decrease. Aborting.\n")
                break
            end
        else
            # Calculate J, TV_new from last successful step in previous loop
            J = eval_f!(obj)
            TV_new = TV_p(v,p)
            # Recalculate change from last successful step
            change_v = Δt*sum((v-v_old).^2)
        end
    end

    # A step was accepted - calculate gradient and update values
    J_old = J
    TV_old = TV_new
    get_df(obj)
    if nu>0
        ∇f_u .= obj.df[1:nu,:]
        u_old .= u
        Cu = calc_Cu(obj,u,∇f_u)
        Cu_small = (Cu ≤ Cu_bound)
    end
    if nv>0
        ∇f_v .= obj.df[nu+1:end,:]
        v_old .= v
        Cv = calc_Cv(obj,v,∇f_v, Val(p))
        Cv_small = (Cv ≤ Cv_bound) && !is_constant(v) 
    end

    if par.measure_performance
        J_vec[iter+1] = J_old
        TV_vec[iter+1] = TV_old

        if nu>0
           Cu_vec[iter+1] = Cu
        end
        if nv>0
           Cv_vec[iter+1] = Cv
        end
    end
    iter += 1
end

t_alg_total = time_ns() - t_start

# Display stopping condition
if par.log
    print("Stopped")
    if abs(change_u) + abs(change_v) ≤ accuracy
        print(", x_k+1 ≈ x_k")
    end
    if Cu_small && Cv_small
        print(", criticalities below bounds")
    end   
    if iter > maxiter
        print(", `maxiter` exceeded")
    end
    print(".\n")
end

if par.measure_performance
    calc_f_time = get_f.time_ns / 1e9
    calc_df_time = get_df.time_ns / 1e9
    calc_subu = t_subprob_u / 1e9
    calc_subv = (get_bellman.time_ns + get_eval_v.time_ns)/ 1e9
    total_time = t_alg_total / 1e9
 
    t = [total_time,calc_f_time,calc_df_time,calc_subu,calc_subv]
    if nu>0 && nv>0
        return J_vec, t, get_eval_v.calls, iter, Cu_vec, Cv_vec, TV_vec
     elseif nu>0
        return J_vec, t, get_eval_v.calls, iter, Cu_vec
     else
        return J_vec, t, get_eval_v.calls, iter, Cv_vec, TV_vec
     end 
end


return obj
end