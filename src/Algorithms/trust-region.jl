# trust-region.jl
# Contains trust-region based algorithms for mixed-integer optimal control problems. 
using Printf
using Parameters
using LinearAlgebra

# Algorithmic parameters
@with_kw struct TR_parameters <: Solver_params
   Δ⁰::Float64 = 2. # Initial trust region radius
   σ::Float64 = .5 # Desired rate of actual reduction w.r.t. predicted reduction
   γ0::Float64 = .1 # Initial proximal gradient parameter for TR_alt
   ε_stop::Float64 = 0 # stop iteration w.r.t. integer control if pred ≤ ε_stop
   γ_mult::Float64 = 0.5 # Rate of decrease for γ if actual reduction is too small for TR_alt
   kmax::UInt64 = 50 # Maximum number of increases of γ / decreases of Δᵏ
   maxiter::UInt64 = 500 # Maximum number of outer iterations
   log::Bool = true # Show information about process during runtime
   Cu_bound::Float64 = 1e-6 # Terminate if criticality measure w.r.t. u is below bound
   Cv_bound::Float64 = 0 # Terminate if criticality measure w.r.t. v is below bound
   accuracy::Float64 = 0 # Algorithm terminates if objectives change less than `accuracy`
   measure_performance = false # Measure performance metrics of algorithms
end


# Documentation
@doc raw"""
   TR_alt(obj::AbstractObjective, par::TR_parameters = TR_parameters(); x0 = rand_func(obj))

Computes an approximated solution for the problem specified in `obj` using a Trust-Region algorithm with an inner proximal gradient
method and the Bellman-principle. The iterations are performed alternating for u and v, where the algorithm terminates when both predicted
reductions are smaller than ε_stop. The algorithm uses parameters stored in the struct `par`. Setting `par.log = true` 
enables the output of monitor-parameters. It is possible to specify a starting control `x₀` using `x0 = x₀`.
"""
function TR_alt(obj::AbstractObjective, par::TR_parameters = TR_parameters(); x0 = rand_func(obj))

# Unpack Parameters
n = obj.nt
p = obj.p
β = obj.β
nu = obj.nu
nv = obj.nv
Δt = obj.tau
@unpack Δ⁰,σ,γ0,γ_mult,ε_stop,kmax,maxiter,Cu_bound,Cv_bound,accuracy = par
Δᵏ = Δ⁰

# Activate time measurements based on flag
get_f = par.measure_performance ? TrackFunction(eval_f!) : eval_f!
get_df = par.measure_performance ? TrackFunction(eval_df!) : eval_df!
get_eval_v = par.measure_performance ? TrackFunction(eval_v_TR!) : eval_v_TR!
get_bellman = par.measure_performance ? TrackFunction(bellman_TR!) : bellman_TR!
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
get_df(obj)
J_new = J_old
J_vec[1] = J_old
J = Inf
iter = 1
iterator = obj.iterator
coll_iterator = vec(collect(iterator))

if nu > 0
   u_old = copy(x[1:nu,:])
   u = copy(u_old)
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
   TV_old = 0
   TV_new = 0
end
if nv > 0
   v_old = copy(x[nu+1:end,:])
   v = copy(v_old)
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
   Cv_small = false
end
TV_vec[1] = TV_old

# Initialize stopping conditions
stop_u = (nu==0)
stop_v = (nv==0)
change_u = (nu>0) ? accuracy + 1 : 0
change_v = (nv>0) ? accuracy + 1 : 0

# Define Vectors and Matrices for algorithm
B = Int64(floor(Δ⁰/Δt)) 

dims = zeros(Int64,nv+3)
dims[1] = nv
dims[2] = B+1
dims[3:nv+2] .= [length(obj.𝓥[m]) for m = 1:nv]
dims[nv+3] = n-1
Φ = zeros(Int64,dims...)
V = zeros(Float64,dims[2:nv+2]...,2)
# preallocate β * ‖ν_j - ν_l‖_p for all j,l
TV_costs = [β * calc_p_norm(obj.𝓥, j, l, nv, Val(p)) for j in coll_iterator, l in coll_iterator]

# Initialize table
if par.log
   if nu>0 && nv>0
      @printf " Iter |  k | Step |   Δᵏ/γ   |      J     |    pred   |    ared   |     Cu    |     Cv    |   step            \n"
      @printf "--------------------------------------------------------------------------------------------------------------\n"
      @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" 0 0 "  " Δ⁰ J_old+β*TV_p(v,p) 0 0 Cu Cv "Initial Value"
   elseif nu>0
      @printf " Iter |  k |    γ    |      J     |    pred   |    ared   |     Cu    |   step            \n"
      @printf "---------------------------------------------------------------------------------------\n"
      @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" 0 0 Δ⁰ J_old+β*TV_p(v,p) 0 0 Cu "Initial Value"
   else
      @printf " Iter |  k |    Δᵏ   |      J     |    pred   |    ared   |     Cv    |   step            \n"
      @printf "---------------------------------------------------------------------------------------\n"
      @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" 0 0 Δ⁰ J_old+β*TV_p(v,p) 0 0 Cv "Initial Value"
   end
end

# Terminate if predicted reduction of any step is 0 or criticality measures are 
# sufficiently small or no changes in u,v occur
while ( !(stop_u && stop_v) && !(stop_u && Cv_small) && !(Cu_small && stop_v)
      && (iter ≤ maxiter) && (abs(change_u) + abs(change_v) > accuracy) )

   ared = 0.
   pred = 1.
   k = 1
   
   # Proximal gradient step
   if iter % 2 == 0 && nu > 0

      γ = γ0

      while (ared < σ * pred) && (k ≤ kmax)

         t1 = time_ns()
         # Compute minimizer of convex problem
         @. u = u_old - γ * ∇f_u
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
         # Take measurements
         t_subprob_u += time_ns() - t1

         # Calculate pred
         int_val = 0.0
         prox_term = 0.0
         @inbounds for j = 1:n
            int_val += ∇f_u[:, j]' * (u_old[:, j] - u[:, j])
            prox_term += norm(u[:, j] - u_old[:, j], 2)^2
         end
         int_val *= Δt
         prox_term *= 1 / (2*γ) * Δt

         pred = int_val - prox_term

         # Calculate ared
         x[1:nu, :] .= u
         J_new = get_f(obj)
         ared = J_old - J_new

         # Adapt Δᵏ or terminate
         if pred ≤ ε_stop
            x[1:nu, :] .= u_old
            J = J_old
            stop_u = true
            change_u = 0.
            if par.log
               if nv>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "PG" γ J_old+β*TV_old pred ared Cu Cv "optimal w.r.t. u"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k γ J_old pred ared Cu "optimal w.r.t. u"
               end
            end
            break

         elseif ared < σ * pred
            # Increase Prox penalty
            γ *= γ_mult
            if par.log
               if nv>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "PG" γ J_old+β*TV_old pred ared Cu Cv "bad step, decreased γ"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k  γ J_old pred ared Cu "bad step, decreased γ"
               end
            end

         else
            # Move to next step
            u_old .= u
            change_u = J_old - J_new
            J_old = J_new
            J = J_new
            stop_u = false

            get_df(obj)
            ∇f_u .= obj.df[1:nu,:]
            if nv>0
               ∇f_v .= obj.df[nu+1:end,:]
            end
            Cu = calc_Cu(obj,u,∇f_u)
            Cu_small = (Cu < Cu_bound)

            if par.log
               if nv>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "PG" γ J_new+β*TV_old pred ared Cu Cv "good step w.r.t. u"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k γ J_old pred ared Cu "good step w.r.t. u"
               end
            end
         end

         k += 1
      end

      # If maximum number of inner iterations is reached, only accept step if it provides reduction 
      if k > kmax
         stop_u = true

         if ared > 0
            u_old .= u
            change_u = J_old - J_new
            J_old = J_new
            J = J_new

            get_df(obj)
            ∇f_u .= obj.df[1:nu,:]
            ∇f_v .= obj.df[nu+1:end,:]
            Cu = calc_Cu(obj,u,∇f_u)
            Cu_small = (Cu ≤ Cu_bound)
         else 
            change_u = 0
            x[1:nu, :] .= u_old
         end
      end

   # Trust region step
   elseif nv > 0

      # Reset parameters
      Δᵏ = Δ⁰
      halved = false
      TV_old = TV_p(v, p)

      while (ared < σ * pred) && (k ≤ kmax)

         # Solve subproblem for v
         if halved
            B_neu = convert(Int64, floor(Δᵏ / Δt))
            get_eval_v(v, v_old, Φ, V, B_neu, obj.𝓥)
         else
            get_bellman(∇f_v, v_old, B, TV_costs, Δt, obj.𝓥, Φ, V, coll_iterator)
            get_eval_v(v, v_old, Φ, V, B, obj.𝓥)
         end

         # Calculate pred
         int_val = 0.
         @inbounds for j = 1:n
            int_val += ∇f_v[:, j]' * (v_old[:, j] - v[:, j])
         end
         int_val *= Δt
         TV_new = TV_p(v, p)
         pred = int_val + β * (TV_old - TV_new)

         # Calculate ared
         x[nu+1:end, :] .= v
         J_new = get_f(obj)
         ared = J_old - J_new + β * (TV_old - TV_new)

         # Adapt Δᵏ or terminate
         if pred ≤ ε_stop
            x[nu+1:end, :] .= v_old
            J = J_old
            change_v = 0
            stop_v = true
            if par.log
               if nu>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "TR" Δᵏ J_old+β*TV_old pred ared Cu Cv "optimal w.r.t. v"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old+β*TV_old pred ared Cv "optimal w.r.t. v"
               end
            end
            break

         elseif ared < σ * pred
            # Decrease Trust Region
            Δᵏ = Δᵏ / 2
            halved = true
            if par.log
               if nu>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "TR" Δᵏ J_old+β*TV_old pred ared Cu Cv "bad step, halved Δᵏ"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old+β*TV_old pred ared Cv "bad step, halved Δᵏ"
               end
            end

         else
            # Move to next step
            # Δᵏ = min(Δ⁰, 2*Δᵏ)
            v_old .= v
            change_v = J_old - J_new
            J_old = J_new
            J = J_new
            stop_v = false

            get_df(obj)
            if nu>0
               ∇f_u .= obj.df[1:nu,:]
            end
            ∇f_v .= obj.df[nu+1:end,:]
            Cv = calc_Cv(obj,v,∇f_v, Val(p))
            Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)

            if par.log
               if nu>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "TR" Δᵏ J_old + β * TV_new pred ared Cu Cv "good step w.r.t. v"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old+β*TV_old pred ared Cv "good step w.r.t. v"
               end
            end
         end
         k += 1
      end
      
      # If maximum number of inner iterations is reached, only accept step if it provides reduction 
      if k > kmax
         stop_v = true

         if ared > σ * ε_stop
            v_old .= v
            change_v = J_old - J_new
            J_old = J_new
            J = J_new

            get_df(obj)
            ∇f_u .= obj.df[1:nu,:]
            ∇f_v .= obj.df[nu+1:end,:]
            Cv = calc_Cv(obj,v,∇f_v, Val(p))
            Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)
         else
            change_v = 0
            x[nu+1:nu+nv, :] .= v_old
         end
      end
   end

   if par.measure_performance
      J_vec[iter+1] = J_old
      TV_vec[iter+1] = TV_p(v_old,p)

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
   if stop_u && nu>0
      print(", `stop_u` is true")
   end
   if stop_v && nv>0
      print(", `stop_v` is true")
   end
   if Cu_small && nu>0
      print(", criticality below bound w.r.t. u")
   end   
   if Cv_small && nv>0
      print(", criticality below bound w.r.t. v")
   end 
   if abs(change_u) + abs(change_v) > accuracy && accuracy > 0
      print(", iterates changed less than `accuracy`")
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


@doc raw"""
    TR_sim(obj::AbstractObjective, par::TR_parameters = TR_parameters(); x0 = rand_func(obj))

Computes an approximated solution for the problem specified in `obj` using a Trust-Region algorithm with an inner proximal gradient
method and the Bellman-principle. The iterations are performed simultaneously for u and v, where either γ or Δ is adapted based on which
function is suggested to change the most. The algorithm uses parameters stored in the struct `par`. Setting `par.log = true` 
enables the output of monitor-parameters. It is possible to specify a starting control `x₀` using `x0 = x₀`.
```
"""
function TR_sim(obj::AbstractObjective, par::TR_parameters = TR_parameters(); x0 = rand_func(obj))

   # Unpack Parameters
   n = obj.nt
   p = obj.p
   β = obj.β
   nu = obj.nu
   nv = obj.nv
   Δt = obj.tau

   @unpack Δ⁰,σ,γ0,γ_mult,ε_stop,kmax,maxiter,Cu_bound,Cv_bound,accuracy = par

   # Activate time measurements based on flag
   get_f = par.measure_performance ? TrackFunction(eval_f!) : eval_f!
   get_df = par.measure_performance ? TrackFunction(eval_df!) : eval_df!
   get_eval_v = par.measure_performance ? TrackFunction(eval_v_TR!) : eval_v_TR!
   get_bellman = par.measure_performance ? TrackFunction(bellman_TR!) : bellman_TR!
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

   # Define Vectors and Matrices for algorithm
   x = obj.x
   x .= x0

   J_old = get_f(obj)
   J_new = J_old
   J_vec[1] = J_old
   get_df(obj)
   iterator = obj.iterator
   coll_iterator = vec(collect(iterator))

   if nu > 0
      u_old = copy(x[1:nu,:])
      u = copy(u_old)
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
      Cv_small = false
      TV_old = 0
      TV_new = 0
   end
   TV_vec[1] = TV_old

   B = Int64(floor(Δ⁰/Δt)) 

   dims = zeros(Int64,nv+3)
   dims[1] = nv
   dims[2] = B+1
   dims[3:nv+2] .= [length(obj.𝓥[m]) for m = 1:nv]
   dims[nv+3] = n-1
   Φ = zeros(Int64,dims...)
   V = zeros(Float64,dims[2:nv+2]...,2)
   # preallocate β * ‖ν_j - ν_l‖_p for all j,l
   TV_costs = [β * calc_p_norm(obj.𝓥, j, l, nv, Val(p)) for j in coll_iterator, l in coll_iterator]

   # Define starting values for algorithm
   J = Inf
   iter = 1
   stop = false
   calc_u = true
   calc_v = true
   change = accuracy + 1

   int_val_u = 0.
   int_val_v = 0.
   prox_term = 0.
   dist_u = 0.
   dist_v = 0.

   # Initialize table
   if par.log
      if nu>0 && nv>0
         @printf " Iter |  k |   Δᵏ  |    γ    |     J      |    pred   |    ared   | change u | change v |   step            \n"
      @printf "--------------------------------------------------------------------------------------------------------------\n"
      @printf "%5i |%3i | %2.3f | %.2e | % .3e | % .2e | % .2e | %.2e | %.2e | %s   \n" 0 0 Δ⁰ γ0 J_old+β*TV_p(v,p) 0 0 0 0 "Initial Value"
   elseif nu>0
         @printf " Iter |  k |    γ   |      J     |    pred   |    ared   | change u |   step            \n"
         @printf "---------------------------------------------------------------------------------------\n"
         @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | %.2e | %s   \n" 0 0 Δ⁰ J_old+β*TV_p(v,p) 0 0 0 "Initial Value"
      else
         @printf " Iter |  k |    Δᵏ   |      J     |    pred   |    ared   | change v |   step            \n"
         @printf "---------------------------------------------------------------------------------------\n"
         @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | %.2e | %s   \n" 0 0 Δ⁰ J_old+β*TV_p(v,p) 0 0 0 "Initial Value"
      end
   end

   while !stop && (iter ≤ maxiter) && !(Cu_small && Cv_small) && (abs(change) > accuracy)

      # Reset parameters
      Δᵏ = Δ⁰
      γ = γ0
      ared = 0.
      pred = 1.
      k = 1
      halved = false
      TV_old = TV_p(v,p)

      while (ared < σ * pred) && (k ≤ kmax)

         # Compute minimizer of convex problem
         if calc_u && nu>0
            t1 = time_ns()
            @. u = u_old - γ * ∇f_u
            # project to [a,b]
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
            # Measure time
            t_subprob_u += time_ns() - t1

            int_val_u = 0.
            prox_term = 0.
            @inbounds for j = 1:n
               int_val_u += ∇f_u[:,j]' * (u_old[:,j] - u[:,j])
               prox_term += norm(u[:,j]-u_old[:,j],2)^2
            end
            x[1:nu,:] .= u
            prox_term *= 1/(2*γ) * Δt

            dist_u = 0.
            @inbounds for j = 1:n
               dist_u += norm(u_old[:,j] - u[:,j],1)
            end
            dist_u *= Δt
         end

         # Solve subproblem for v
         if calc_v && nv>0
            if halved
               B_neu = convert(Int64,floor(Δᵏ/Δt))
               get_eval_v(v,v_old,Φ,V,B_neu,obj.𝓥)
            else
               get_bellman(∇f_v, v_old, B, TV_costs, Δt, obj.𝓥, Φ, V, coll_iterator)
               get_eval_v(v,v_old,Φ,V,B,obj.𝓥)
            end
         
            int_val_v = 0.
            @inbounds for j = 1:n
               int_val_v += ∇f_v[:,j]' * (v_old[:,j] - v[:,j])
            end
            TV_new = TV_p(v,p)
            x[nu+1:end,:] .= v

            dist_v = 0.
            @inbounds for j = 1:n
               dist_v += norm(v_old[:,j] - v[:,j],1)
            end
            dist_v *= Δt

         end

         # Calculate pred and ared
         int_val = Δt*(int_val_u + int_val_v)

         J_new = get_f(obj)
         
         # 1/2γ||v-v_old||²_L² zu pred
         pred = int_val + β*(TV_old-TV_new) - prox_term
         ared = J_old - J_new + β*(TV_old-TV_new)

         # Adapt Δᵏ or terminate
         if pred ≤ ε_stop || k ≥ kmax
            if nu>0
               x[1:nu,:] .= u_old
            end
            if nv>0
               x[nu+1:end,:] .= v_old
            end
            J = J_old
            stop = true

            if par.log
               if nu>0 && nv>0
                  @printf "%5i |%3i | %2.3f | %.2e | % .3e | % .2e | % .2e | %.2e | %.2e | %s   \n" iter k Δᵏ γ J_old+β*TV_p(v,p) pred ared dist_u dist_v "optimal solution found"
               elseif nu>0
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | %.2e | %s   \n" iter k γ J_old pred ared dist_u "optimal solution found"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | %.2e | %s   \n" iter k Δᵏ J_old+β*TV_p(v,p) pred ared dist_v "optimal solution found"
               end
            end
            break

         elseif ared < σ*pred

            # If we moved more w.r.t. continuous control, increase penalty to moving
            if dist_u > dist_v
               calc_u = true
               calc_v = false
               γ *= γ_mult
               if par.log
                  if nu>0 && nv>0
                     @printf "%5i |%3i | %2.3f | %.2e | % .3e | % .2e | % .2e | %.2e | %.2e | %s   \n" iter k Δᵏ γ J_old+β*TV_old pred ared dist_u dist_v "bad step, γ decreased"
                  elseif nu>0
                     @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | %.2e | %s   \n" iter k γ J_old pred ared dist_u "bad step, Δᵏ halved"
                  else
                     @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | %.2e | %s   \n" iter k Δᵏ J_old+β*TV_old pred ared dist_v "bad step, Δᵏ halved"
                  end
               end
            # Else decrease Trust Region
            else
               calc_u = false
               calc_v = true
               Δᵏ = Δᵏ/2
               halved = true
               if par.log
                  if nu>0 && nv>0
                     @printf "%5i |%3i | %2.3f | %.2e | % .3e | % .2e | % .2e | %.2e | %.2e | %s   \n" iter k Δᵏ γ J_old+β*TV_old pred ared dist_u dist_v "bad step, γ decreased"
                  elseif nu>0
                     @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | %.2e | %s   \n" iter k γ J_old pred ared dist_u "bad step, Δᵏ halved"
                  else
                     @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | %.2e | %s   \n" iter k Δᵏ J_old+β*TV_old pred ared dist_v "bad step, Δᵏ halved"
                  end            end
            end 

         else
            # Move to next step
            change = J_old - J_new
            J_old = J_new
            TV_old = TV_new
            calc_u = true
            calc_v = true
            J = J_new

            # Calculate gradient and criticality measure for next iterate
            get_df(obj)
            if nu>0
               u_old .= u
               ∇f_u .= obj.df[1:nu,:]
               Cu = calc_Cu(obj,u,∇f_u)
                  Cu_small = (Cu ≤ Cu_bound)
            end
            if nv>0
               v_old .= v
               ∇f_v .= obj.df[nu+1:end,:]
               Cv = calc_Cv(obj,v,∇f_v, Val(p))
               Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)
            end

            
            if par.log
               if nu>0 && nv>0
                  @printf "%5i |%3i | %2.3f | %.2e | % .3e | % .2e | % .2e | %.2e | %.2e | %s   \n" iter k Δᵏ γ J_new+β*TV_new pred ared dist_u dist_v "good step"
               elseif nu>0
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | %.2e | %s   \n" iter k γ J_new pred ared dist_u "good step"   
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | %.2e | %s   \n" iter k Δᵏ J_new+β*TV_new pred ared dist_v "good step"   
               end
            end

         end
         k += 1 

         # If maximum number of inner iterations is reached, only accept step if it provides reduction 
         if k > kmax
            if ared > σ * ε_stop
               stop = false
               u_old .= u
               v_old .= v
               change = J_old - J_new
               J_old = J_new
               TV_old = TV_new
               calc_u = true
               calc_v = true
               J = J_new

               # Calculate gradient and criticality measure for next iterate
               get_df(obj)
               if nu>0
                  ∇f_u .= obj.df[1:nu,:]
                  Cu = calc_Cu(obj,u,∇f_u)
                     Cu_small = (Cu ≤ Cu_bound)
               end
               if nv>0
                  ∇f_v .= obj.df[nu+1:end,:]
                  Cv = calc_Cv(obj,v,∇f_v, Val(p))
                  Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)
               end
            else
               stop = true
               x[1:nu,:] .= u_old
               x[nu+1:nu+nv, :] .= v_old
            end
         end
   end

   if par.measure_performance
      J_vec[iter+1] = J_old
      TV_vec[iter+1] = TV_p(v_old,p)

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
      if stop
         print(", `stop` is true")
      end
      if Cu_small && Cv_small
         print(", criticalities below bounds")
      end   
      if abs(change) > accuracy && accuracy > 0
         print(", iterates changed less than `accuracy`")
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
    TR(obj::AbstractObjective, par::TR_parameters = TR_parameters(); x0 = rand_func(obj))

Computes an approximated solution for the problem specified in `obj` using a Trust-Region algorithm with an inner proximal gradient
method and the Bellman-principle. The iterations w.r.t. u and v use the same parameter Δ. The algorithm uses parameters stored in the struct 
`par`. Setting `par.log = true` enables the output of monitor-parameters. It is possible to specify a starting control `x₀` using `x0 = x₀`.
```
"""
function TR(obj::AbstractObjective, par::TR_parameters = TR_parameters(); x0 = rand_func(obj))

# Unpack Parameters
n = obj.nt
p = obj.p
β = obj.β
nu = obj.nu
nv = obj.nv
Δt = obj.tau

@unpack Δ⁰,σ,γ0,γ_mult,ε_stop,kmax,maxiter,Cu_bound,Cv_bound,accuracy = par

# Activate time measurements based on flag
get_f = par.measure_performance ? TrackFunction(eval_f!) : eval_f!
get_df = par.measure_performance ? TrackFunction(eval_df!) : eval_df!
get_eval_v = par.measure_performance ? TrackFunction(eval_v_TR!) : eval_v_TR!
get_bellman = par.measure_performance ? TrackFunction(bellman_TR!) : bellman_TR!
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

# Define Vectors and Matrices for algorithm
x = obj.x
x .= x0

J_old = get_f(obj)
J_new = J_old
J_vec[1] = J_old
get_df(obj)
iterator = obj.iterator
coll_iterator = vec(collect(iterator))

if nu > 0
   u_old = copy(x[1:nu,:])
   u = copy(u_old)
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
   Cv_small = false
   TV_old = 0
   TV_new = 0
end
TV_vec[1] = TV_old

B = Int64(floor(Δ⁰/Δt)) 
iterator = obj.iterator

dims = zeros(Int64,nv+3)
dims[1] = nv
dims[2] = B+1
dims[3:nv+2] .= [length(obj.𝓥[m]) for m = 1:nv]
dims[nv+3] = n-1
Φ = zeros(Int64,dims...)
V = zeros(Float64,dims[2:nv+2]...,2)
# preallocate β * ‖ν_j - ν_l‖_p for all j,l
TV_costs = [β * calc_p_norm(obj.𝓥, j, l, nv, Val(p)) for j in coll_iterator, l in coll_iterator]

# Define starting values for algorithm
J = Inf
iter = 1
stop = false
change = accuracy + 1

int_val_u = 0.
int_val_v = 0.
prox_term = 0.

# Initialize table
if par.log
   if nu>0 && nv>0
      @printf " Iter |  k |    Δᵏ   |     J      |    pred   |    ared   |     Cu    |     Cv    |   step            \n"
      @printf "--------------------------------------------------------------------------------------------------------------\n"
      @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" 0 0 Δ⁰ J_old+β*TV_p(v,p) 0 0 Cu Cv "Initial Value"
   elseif nu>0
      @printf " Iter |  k |    Δᵏ   |     J      |    pred   |    ared   |     Cu    |   step            \n"
      @printf "--------------------------------------------------------------------------------------------------------------\n"
      @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" 0 0 Δ⁰ J_old+β*TV_p(v,p) 0 0 Cu "Initial Value"
   else
      @printf " Iter |  k |    Δᵏ   |     J      |    pred   |    ared   |     Cv    |   step            \n"
      @printf "--------------------------------------------------------------------------------------------------------------\n"
      @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" 0 0 Δ⁰ J_old+β*TV_p(v,p) 0 0 Cv "Initial Value"
   end
end

while !stop && (iter ≤ maxiter) && !(Cu_small && Cv_small) && (abs(change) > accuracy)
   
   # Reset parameters
   Δᵏ = Δ⁰
   ared = 0.
   pred = 1.
   k = 1
   halved = false
   TV_old = TV_p(v,p)

   while (ared < σ * pred) && (k ≤ kmax)
      # Compute minimizer of convex problem
      if nu>0
         t1 = time_ns()
         @. u = u_old - Δᵏ * ∇f_u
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
         # Measure time
         t_subprob_u += time_ns() - t1

         int_val_u = 0.
         prox_term = 0.
         @inbounds for j = 1:n
            int_val_u += ∇f_u[:,j]' * (u_old[:,j] - u[:,j])
            prox_term += norm(u[:,j]-u_old[:,j],2)^2
         end
         x[1:nu,:] .= u
         prox_term *= 1/(2*Δᵏ) * Δt
      end

      # Solve subproblem for v
      if nv>0
         if halved
            B_neu = convert(Int64,floor(Δᵏ/Δt))
            get_eval_v(v,v_old,Φ,V,B_neu,obj.𝓥)
         else
            get_bellman(∇f_v, v_old, B, TV_costs, Δt, obj.𝓥, Φ, V, coll_iterator)
            get_eval_v(v,v_old,Φ,V,B,obj.𝓥)
         end
      
         int_val_v = 0.
         @inbounds for j = 1:n
            int_val_v += ∇f_v[:,j]' * (v_old[:,j] - v[:,j])
         end
         TV_new = TV_p(v,p)
         x[nu+1:end,:] .= v
      end

      # Calculate pred and ared
      int_val = Δt*(int_val_u + int_val_v)

      J_new = get_f(obj)
      
      # 1/2Δ||v-v_old||²_L² zu pred
      pred = int_val + β*(TV_old-TV_new) - prox_term
      ared = J_old - J_new + β*(TV_old-TV_new)

      # Adapt Δᵏ or terminate
      if pred ≤ ε_stop || k ≥ kmax
         if nu>0
            x[1:nu,:] .= u_old
         end
         if nv>0
            x[nu+1:end,:] .= v_old
         end
         J = J_old
         stop = true

         if par.log
            if nu>0 && nv>0
               @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old+β*TV_p(v,p) pred ared Cu Cv "optimal solution found"
            elseif nu>0
               @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old+β*TV_p(v,p) pred ared Cu "optimal solution found"
            else
               @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old+β*TV_p(v,p) pred ared Cv "optimal solution found"
            end
         end
         break

      elseif ared < σ*pred

         Δᵏ = Δᵏ/2
         halved = true
         if par.log
            if nu>0 && nv>0
               @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old+β*TV_old pred ared Cu Cv "bad step, Δᵏ halved"
            elseif nu>0
               @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old+β*TV_old pred ared Cu "bad step, Δᵏ halved"
            else
               @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old+β*TV_old pred ared Cv "bad step, Δᵏ halved"
            end
         end
      else
         # Move to next step
         change = J_old - J_new
         J_old = J_new
         TV_old = TV_new
         J = J_new

         # Calculate gradient and criticality measure for next iterate
         get_df(obj)
         if nu>0
            u_old .= u
            ∇f_u .= obj.df[1:nu,:]
            Cu = calc_Cu(obj,u,∇f_u)
            Cu_small = (Cu ≤ Cu_bound)
         end
         if nv>0
            v_old .= v
            ∇f_v .= obj.df[nu+1:end,:]
            Cv = calc_Cv(obj,v,∇f_v, Val(p))
            Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)
         end

         
         if par.log
            if nu>0 && nv>0
               @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_new+β*TV_new pred ared Cu Cv "good step"
            elseif nu>0
               @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_new+β*TV_new pred ared Cu "good step"   
            else
               @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_new+β*TV_new pred ared Cv "good step"   
            end
         end
      end
      k += 1 

      # If maximum number of inner iterations is reached, only accept step if it provides reduction 
      if k > kmax
         if ared > σ * ε_stop
            stop = false
            u_old .= u
            v_old .= v
            change = J_old - J_new
            J_old = J_new
            TV_old = TV_new
            J = J_new

            # Calculate gradient and criticality measure for next iterate
            get_df(obj)
            if nu>0
               ∇f_u .= obj.df[1:nu,:]
               Cu = calc_Cu(obj,u,∇f_u)
               Cu_small = (Cu ≤ Cu_bound)
            end
            if nv>0
               ∇f_v .= obj.df[nu+1:end,:]
               Cv = calc_Cv(obj,v,∇f_v, Val(p))
               Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)
            end
         else
            stop = true
            x[1:nu,:] .= u_old
            x[nu+1:nu+nv, :] .= v_old
         end
      end
   end

if par.measure_performance
   J_vec[iter+1] = J_old
   TV_vec[iter+1] = TV_p(v_old,p)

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
   if stop
      print(", `stop` is true")
   end
   if Cu_small && Cv_small
      print(", criticalities below bounds")
   end   
   if abs(change) ≤ accuracy && accuracy > 0
      print(", objectives changed less than `accuracy`")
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
   TR_bound(obj::AbstractObjective, par::TR_parameters = TR_parameters(); x0 = rand_func_bound(obj))

Computes an approximated solution for the problem specified in `obj` with constrained variation using a Trust-Region algorithm with an inner proximal gradient
method and the Bellman-principle. The iterations are performed alternating for u and v, where the algorithm terminates when both predicted
reductions are smaller than ε_stop. The algorithm uses parameters stored in the struct `par`. Setting `par.log = true` 
enables the output of monitor-parameters. It is possible to specify a starting control `x₀` using `x0 = x₀`.
"""
function TR_bound(obj::AbstractObjective, par::TR_parameters = TR_parameters(); x0 = rand_func_bound(obj))

# Unpack Parameters
n = obj.nt
nu = obj.nu
nv = obj.nv
Δt = obj.tau
@unpack Δ⁰,σ,γ0,γ_mult,ε_stop,kmax,maxiter,Cu_bound,Cv_bound,accuracy = par
Δᵏ = Δ⁰

# Activate time measurements based on flag
get_f = par.measure_performance ? TrackFunction(eval_f!) : eval_f!
get_df = par.measure_performance ? TrackFunction(eval_df!) : eval_df!
get_eval_v = par.measure_performance ? TrackFunction(eval_v_TRbound!) : eval_v_TRbound!
get_bellman = par.measure_performance ? TrackFunction(bellman_TRbound!) : bellman_TRbound!
J_vec = zeros(Float64, maxiter+1)
J_vec .= Inf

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
get_df(obj)
J_new = J_old
J_vec[1] = J_old
J = Inf
iter = 1
iterator = obj.iterator
coll_iterator = vec(collect(iterator))

if nu > 0
   u_old = copy(x[1:nu,:])
   u = copy(u_old)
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
   ∇f_v = copy(obj.df[nu+1:end,:])
   Cv = calc_Cv(obj,v,∇f_v, Val(2))
   Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)
   if par.measure_performance
      Cv_vec[1] = Cv
   end
else
   v = nothing
   ∇f_v = nothing
   Cv_small = false
end

# Initialize stopping conditions
stop_u = (nu==0)
stop_v = (nv==0)
change_u = (nu>0) ? accuracy + 1 : 0
change_v = (nv>0) ? accuracy + 1 : 0

 
# Preallocate all possible constraint values depending on κ
Gmax = obj.Gmax
G_costs = [calc_G(obj.𝓥,j,l,nv,Val(obj.κ)) for j in coll_iterator, l in coll_iterator]
# Define Vectors and Matrices for algorithm
B = Int64(floor(Δ⁰/Δt))

dims = zeros(Int64,nv+4)
dims[1] = nv
dims[2] = Gmax+1
dims[3] = B+1
dims[4:nv+3] .= [length(obj.𝓥[m]) for m = 1:nv]
dims[nv+4] = n-1

Φ = zeros(Int64,dims...)
V = zeros(Float64,dims[2:nv+3]...,2)

# Initialize table
if par.log
   if nu>0 && nv>0
      @printf " Iter |  k | Step |   Δᵏ/γ   |      J     |    pred   |    ared   |     Cu    |     Cv    |   step            \n"
      @printf "---------------------------------------------------------------------------------------\n"
      @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" 0 0 "  " Δ⁰ J_old 0 0 Cu Cv "Initial Value"
   elseif nu>0
      @printf " Iter |  k |    γ    |      J     |    pred   |    ared   |     Cu    |   step            \n"
      @printf "---------------------------------------------------------------------------------------\n"
      @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" 0 0 Δ⁰ J_old 0 0 Cu "Initial Value"
   else
      @printf " Iter |  k |    Δᵏ   |      J     |    pred   |    ared   |     Cv    |   step            \n"
      @printf "---------------------------------------------------------------------------------------\n"
      @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" 0 0 Δ⁰ J_old 0 0 Cv "Initial Value"
   end
end

# Terminate if predicted reduction of any step is 0 or criticality measures are 
# sufficiently small or no changes in u,v occur
while ( !(stop_u && stop_v) && !(stop_u && Cv_small) && !(Cu_small && stop_v)
      && (iter ≤ maxiter) && (abs(change_u) + abs(change_v) > accuracy) )

   ared = 0.
   pred = 1.
   k = 1
   
   # Proximal gradient step
   if iter % 2 == 0 && nu > 0

      γ = γ0

      while (ared < σ * pred) && (k ≤ kmax)

         t1 = time_ns()
         # Compute minimizer of convex problem
         @. u = u_old - γ * ∇f_u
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
         # Take measurements
         t_subprob_u += time_ns() - t1

         # Calculate pred
         int_val = 0.0
         prox_term = 0.0
         @inbounds for j = 1:n
            int_val += ∇f_u[:, j]' * (u_old[:, j] - u[:, j])
            prox_term += norm(u[:, j] - u_old[:, j], 2)^2
         end
         int_val *= Δt
         prox_term *= 1 / (2*γ) * Δt

         pred = int_val - prox_term

         # Calculate ared
         x[1:nu, :] .= u
         J_new = get_f(obj)
         ared = J_old - J_new

         # Adapt Δᵏ or terminate
         if pred ≤ ε_stop
            x[1:nu, :] .= u_old
            J = J_old
            stop_u = true
            change_u = 0.
            if par.log
               if nv>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "PG" γ J_old pred ared Cu Cv "optimal w.r.t. u"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k γ J_old pred ared Cu "optimal w.r.t. u"
               end
            end
            break

         elseif ared < σ * pred
            # Increase Prox penalty
            γ *= γ_mult
            if par.log
               if nv>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "PG" γ J_old pred ared Cu Cv "bad step, decreased γ"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k  γ J_old pred ared Cu "bad step, decreased γ"
               end
            end

         else
            # Move to next step
            u_old .= u
            change_u = J_old - J_new
            J_old = J_new
            J = J_new
            stop_u = false

            get_df(obj)
            ∇f_u .= obj.df[1:nu,:]
            if nv>0
               ∇f_v .= obj.df[nu+1:end,:]
            end
            Cu = calc_Cu(obj,u,∇f_u)
            Cu_small = (Cu < Cu_bound)

            if par.log
               if nv>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "PG" γ J_new pred ared Cu Cv "good step w.r.t. u"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k γ J_old pred ared Cu "good step w.r.t. u"
               end
            end
         end

         k += 1
      end

      # If maximum number of inner iterations is reached, only accept step if it provides reduction 
      if k > kmax
         stop_u = true

         if ared > 0
            u_old .= u
            change_u = J_old - J_new
            J_old = J_new
            J = J_new

            get_df(obj)
            ∇f_u .= obj.df[1:nu,:]
            ∇f_v .= obj.df[nu+1:end,:]
            Cu = calc_Cu(obj,u,∇f_u)
            Cu_small = (Cu ≤ Cu_bound)
         else 
            change_u = 0
            x[1:nu, :] .= u_old
         end
      end

   # Trust region step
   elseif nv > 0

      # Reset parameters
      Δᵏ = Δ⁰
      halved = false

      while (ared < σ * pred) && (k ≤ kmax)

         # Solve subproblem for v
         if halved
            B_neu = convert(Int64, floor(Δᵏ / Δt))
            get_eval_v(v, v_old, Φ, V, B_neu, Gmax, obj.κ, obj.𝓥)
         else
            get_bellman(∇f_v, v_old, B, Gmax, G_costs, Δt, obj.𝓥, Φ, V, coll_iterator)
            get_eval_v(v, v_old, Φ, V, B, Gmax, obj.κ, obj.𝓥)
         end

         # Calculate pred
         int_val = 0.
         @inbounds for j = 1:n
            int_val += ∇f_v[:, j]' * (v_old[:, j] - v[:, j])
         end
         pred = Δt*int_val

         # Calculate ared
         x[nu+1:end, :] .= v
         J_new = get_f(obj)
         ared = J_old - J_new

         # Adapt Δᵏ or terminate
         if pred ≤ ε_stop
            x[nu+1:end, :] .= v_old
            J = J_old
            change_v = 0
            stop_v = true
            if par.log
               if nu>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "TR" Δᵏ J_old pred ared Cu Cv "optimal w.r.t. v"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old pred ared Cv "optimal w.r.t. v"
               end
            end
            break

         elseif ared < σ * pred
            # Decrease Trust Region
            Δᵏ = Δᵏ / 2
            halved = true
            if par.log
               if nu>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "TR" Δᵏ J_old pred ared Cu Cv "bad step, halved Δᵏ"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old pred ared Cv "bad step, halved Δᵏ"
               end
            end

         else
            # Move to next step
            # Δᵏ = min(Δ⁰, 2*Δᵏ)
            v_old .= v
            change_v = J_old - J_new
            J_old = J_new
            J = J_new
            stop_v = false

            get_df(obj)
            if nu>0
               ∇f_u .= obj.df[1:nu,:]
            end
            ∇f_v .= obj.df[nu+1:end,:]
            Cv = calc_Cv(obj,v,∇f_v, Val(2))
            Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)

            if par.log
               if nu>0
                  @printf "%5i |%3i |  %s  | %.2e | % .3e | % .2e | % .2e | % .2e | % .2e | %s   \n" iter k "TR" Δᵏ J_old pred ared Cu Cv "good step w.r.t. v"
               else
                  @printf "%5i |%3i | %.1e | % .3e | % .2e | % .2e | % .2e | %s   \n" iter k Δᵏ J_old pred ared Cv "good step w.r.t. v"
               end
            end
         end
         k += 1
      end
      
      # If maximum number of inner iterations is reached, only accept step if it provides reduction 
      if k > kmax
         stop_v = true

         if ared > σ * ε_stop
            v_old .= v
            change_v = J_old - J_new
            J_old = J_new
            J = J_new

            get_df(obj)
            ∇f_u .= obj.df[1:nu,:]
            ∇f_v .= obj.df[nu+1:end,:]
            Cv = calc_Cv(obj,v,∇f_v, Val(2))
            Cv_small = (Cv ≤ Cv_bound) && !is_constant(v)
         else
            change_v = 0
            x[nu+1:nu+nv, :] .= v_old
         end
      end
   end

   if par.measure_performance
      J_vec[iter+1] = J_old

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
   if stop_u && nu>0
      print(", `stop_u` is true")
   end
   if stop_v && nv>0
      print(", `stop_v` is true")
   end
   if Cu_small && nu>0
      print(", criticality below bound w.r.t. u")
   end   
   if Cv_small && nv>0
      print(", criticality below bound w.r.t. v")
   end 
   if abs(change_u) + abs(change_v) > accuracy && accuracy > 0
      print(", iterates changed less than `accuracy`")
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
      return J_vec, t, get_eval_v.calls, iter, Cu_vec, Cv_vec, G_constr(obj,obj.x[nu+1:end,:])
   elseif nu>0
      return J_vec, t, get_eval_v.calls, iter, Cu_vec
   else
      return J_vec, t, get_eval_v.calls, iter, Cv_vec, G_constr(obj,obj.x[nu+1:end,:])
   end

end

return obj
end