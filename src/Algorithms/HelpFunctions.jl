# Auxilliary functions used in algorithms
using LinearAlgebra
using Base.Threads

@doc raw"""
    bellman_TR!(∇f, v_old, B, TV_costs, Δt, nu, Φ, V, iterator)

Generates Matrices `Φ` and `V`, where `Φ(:,b,l,i)` represents the best Index set for `nu` 
with the cost `b` at the discrete time-step `i`, assuming the value of the optimal 
solution at the previous timestep `i-1` is `nu(l)`. `V` saves the 
corresponding target values for the trust-region subproblem specified by `∇f` with 
the TV costs preallocated in `TV_costs`. The distance of the discrete time-steps `Δt` and the
trust-region `Δ` are used to calculate the Budget `B`, which dictates the maximum
deviation of solutions in `Φ` from the previous solution `v_old`. Finally, `iterator`
denotes all allowed combinations of control levels. Uses parallelization.
"""
function bellman_TR!(∇f, v_old, B, TV_costs, Δt, nu, Φ, V, iterator)
    nv, n = size(v_old)
    Inds = CartesianIndices(size(V)[1:end-1])
    d = length(iterator)

    V[Inds, (n+1)%2+1] .= Inf
    @inbounds for l in iterator
		
        # Calculate ν_l = [nu[m][l[m]] for m=1:nv] and b = norm(ν_l - v_old[:, n],1) with few allocations
		b = Int64(0)
        temp_val_1 = 0.
        for m = 1:nv
            numl = nu[m][l[m]]
            temp_val_1 += Δt * ∇f[m,n] * numl
            b += convert(Int64, abs(numl - v_old[m, n]))
        end

        if b <= B
            V[b+1,l..., (n+1)%2+1] = temp_val_1
        end
    end

    # Buffer tempval and bt
    tempval1 = Vector{Float64}(undef, d)
    bt  = Vector{Int}(undef, d)

    for i = n-1:-1:1
        cur  = (i+1)%2+1
        prev = i%2+1
        V[Inds, cur] .= Inf

        # calculate tempval1 and b̃ for every i before parallelization
        for (ll, l) in enumerate(iterator)
            tempval1ll = 0.0
            b̃ = 0
            for m = 1:nv
                numl = nu[m][l[m]]
                tempval1ll += Δt * ∇f[m,i] * numl
                b̃ += convert(Int64, abs(numl - v_old[m,i]))
            end
            tempval1[ll] = tempval1ll
            bt[ll]  = b̃
        end

        # parallelize over all (l, c) pairs, c = b + b̃
        @threads :dynamic for idx in 1:d*(B+1)
            ll = (idx-1) % d + 1
            c  = (idx-1) ÷ d          # target index, 0:B
            b̃  = bt[ll]
            c < b̃ && continue
            b  = c - b̃
            l  = iterator[ll]
            @inbounds begin
                best  = V[c+1, l..., cur]     # Inf at this point
                bestj = 0
                for jj = 1:d
                    j = iterator[jj]
                    val = (tempval1[ll] + TV_costs[jj, ll]) + V[b+1, j..., prev]
                    if best > val
                        best  = val
                        bestj = jj
                    end
                end
                if bestj != 0
                    j = iterator[bestj]
                    for m = 1:nv
                        Φ[m, c+1, l..., i] = j[m]
                    end
                    V[c+1, l..., cur] = best
                end
            end
        end
    end
end

@doc raw"""
    bellman_TR_old!(∇f, v_old, B, β, p, Δt, nu, Φ, V, iterator)

Generates Matrices `Φ` and `V`, where `Φ(:,b,l,i)` represents the best Index set for `nu` 
with the cost `b` at the discrete time-step `i`, assuming the value of the optimal 
solution at the previous timestep `i-1` is `nu(l)`. `V` saves the 
corresponding target values for the trust-region subproblem specified by `∇f` with 
the TV weight-parameter `β`. The distance of the discrete time-steps `Δt` and the
trust-region `Δ` are used to calculate the Budget `B`, which dictates the maximum
deviation of solutions in `Φ` from the previous solution `v_old`. Finally, `iterator`
denotes all allowed combinations of control levels.
"""
function bellman_TR_old!(∇f, v_old, B, β, p, Δt, nu, Φ, V, iterator)

    # Get dimensions
    nv, n = size(v_old)
	Inds = CartesianIndices(size(V)[1:end-1])

    # Initialize V
    V[Inds, (n+1)%2+1] .= Inf

	@inbounds for l in iterator
		
        # Calculate ν_l = [nu[m][l[m]] for m=1:nv] and b = norm(ν_l - v_old[:, n],1) with few allocations
		b = Int64(0)
        temp_val_1 = 0.
        for m = 1:nv
            numl = nu[m][l[m]]
            temp_val_1 += Δt * ∇f[m,n] * numl
            b += convert(Int64, abs(numl - v_old[m, n]))
        end

        if b <= B
            V[b+1,l..., (n+1)%2+1] = temp_val_1
        end
    end

    @inbounds for i = n-1:-1:1

        V[Inds, (i+1)%2+1] .= Inf

        for l in iterator

            # The next contribution is independent of j and b
			temp_val_1 = 0.
            b̃ = Int64(0)
            for m = 1:nv
                numl = nu[m][l[m]]
                temp_val_1 += Δt * ∇f[m,i] * numl
                b̃ += convert(Int64, abs(numl - v_old[m, i]))
            end

            for j in iterator

                # The next contribution is independent of b
                temp_val_2 = temp_val_1 + β * calc_p_norm(nu,j,l,nv,Val(p))

                for b = 0:B-b̃

                    val = temp_val_2 + V[b+1, j..., i%2+1]
					
                    if V[b+b̃+1, l..., (i+1)%2+1] > val
                        Φ[:,b+b̃+1, l..., i] .= j
                        V[b+b̃+1, l..., (i+1)%2+1] = val
                    end

                end

            end
        end
    end
end

@doc raw"""
    bellman_prox!(τ, w, TV_costs, Δt, nu, Φ, V, iterator)

Generates Matrices `Φ` and `V`, where `Φ(:,l,i)` represents the best Index set for `nu` 
at the discrete time-step `i`, assuming the value of the optimal solution at the previous 
timestep `i-1` is `nu(l)`. `V` saves the corresponding target values for the proximal-
gradient subproblem specified by `w` with the TV costs preallocated in `TV_costs`. The distance of 
the discrete time-steps `Δt` is used to calculate the discrete approximations of the 
occuring integrals. Finally, `iterator` denotes all allowed combinations of control levels.
"""
function bellman_prox!(γ, w, TV_costs, Δt, nu, Φ, V, iterator)

    # Get dimensions
    nv, n = size(w)
    coeff = Δt / (2*γ)
    d = length(iterator)
    tempval1 = Vector{Float64}(undef, d)
   
    Inds = CartesianIndices(size(V)[1:end-1])
    cur = (n+1)%2 + 1
    V[Inds, cur] .= Inf

    @inbounds for ll = 1:d
        l = iterator[ll]
        temp = 0.0
        for m = 1:nv
            numl = nu[m][l[m]]
            temp += (numl - w[m,n])^2
        end
        V[l..., cur] = coeff * temp
    end

    @inbounds for i = n-1:-1:1
        cur  = (i+1)%2 + 1
        prev = i%2 + 1

        V[Inds, cur] .= Inf

        # preallocate for each l
        for ll = 1:d
            l = iterator[ll]
            temp = 0.0
            for m = 1:nv
                numl = nu[m][l[m]]
                temp += (numl - w[m,i])^2
            end
            tempval1[ll] = temp * coeff
        end

        # min over j for each l
        for ll = 1:d
            l = iterator[ll]
            t = tempval1[ll]
            best  = Inf
            bestj = 0
            for jj = 1:d
                val = (t + TV_costs[jj, ll]) + V[iterator[jj]..., prev]
                if best > val
                    best  = val
                    bestj = jj
                end
            end
            if bestj != 0
                j = iterator[bestj]
                for m = 1:nv
                    Φ[m, l..., i] = j[m]
                end
            end
            V[l..., cur] = best
        end
    end
end


@doc raw"""
    bellman_prox_old!(τ, w, β, Δt, p, nu, Φ, V, iterator)

Generates Matrices `Φ` and `V`, where `Φ(:,l,i)` represents the best Index set for `nu` 
at the discrete time-step `i`, assuming the value of the optimal solution at the previous 
timestep `i-1` is `nu(l)`. `V` saves the corresponding target values for the proximal-
gradient subproblem specified by `w` with the TV weight-parameter `β` and `p`-norm. The distance of 
the discrete time-steps `Δt` is used to calculate the discrete approximations of the 
occuring integrals. Finally, `iterator` denotes all allowed combinations of control levels.
"""
function bellman_prox_old!(γ, w, β, Δt, p, nu, Φ, V, iterator)

    # Get dimensions
    nv, n = size(w)
    coeff = Δt / (2*γ)
    # Initialize V
    Inds = CartesianIndices(size(V)[1:end-1])

    V[Inds, (n+1)%2+1] .= Inf

    @inbounds for l in iterator
		
        # Calculate ν_l = [nu[m][l[m]] for m=1:nv] with few allocations
        temp_val_1 = 0.
        for m = 1:nv
            numl = nu[m][l[m]]
            temp_val_1 +=  (numl - w[m,n])^2
        end

        V[l..., (n+1)%2+1] = coeff*temp_val_1
    end

    @inbounds for i = n-1:-1:1

        V[Inds, (i+1)%2+1] .= Inf

        for l in iterator

            # The next contribution is independent of j
			temp_val_1 = 0.
            for m = 1:nv
                numl = nu[m][l[m]]
                temp_val_1 += (numl - w[m,i])^2
            end
            temp_val_1 *= coeff

            for j in iterator

                temp_val_2 = temp_val_1 + β * calc_p_norm(nu,j,l,nv,Val(p))
                val = temp_val_2 + V[j..., i%2+1]
                
                if V[l..., (i+1)%2+1] > val
                    Φ[:, l..., i] .= j
                    V[l..., (i+1)%2+1] = val
                end

            end
        end
    end
end

@doc raw"""
    bellman_TRbound!(∇f, v_old, B, G_costs, Δt, nu, Φ, V, iterator)

Generates Matrices `Φ` and `V`, where `Φ(:,b,l,i,g)` represents the best Index set for `nu` 
with the budget cost `b` and constraint cost `g` at the discrete time-step `i`, assuming the value 
of the optimal solution at the previous timestep `i-1` is `nu(l)`. `V` saves the 
corresponding target values for the trust-region subproblem specified by `∇f` with 
the constraint values preallocated in `G_costs`. The distance of the discrete time-steps `Δt` and the
trust-region `Δ` are used to calculate the Budget `B`, which dictates the maximum
deviation of solutions in `Φ` from the previous solution `v_old`. Finally, `iterator`
denotes all allowed combinations of control levels. Uses parallelization.
"""
function bellman_TRbound!(∇f, v_old, B, Gmax, G_costs, Δt, nu, Φ, V, iterator)
    nv, n = size(v_old)
    Inds = CartesianIndices(size(V)[1:end-1])
    d = length(iterator)

    V[Inds, (n+1)%2+1] .= Inf
    @inbounds for l in iterator
		
        # Calculate ν_l = [nu[m][l[m]] for m=1:nv] and b = norm(ν_l - v_old[:, n],1) with few allocations
		b = Int64(0)
        temp_val_1 = 0.
        for m = 1:nv
            numl = nu[m][l[m]]
            temp_val_1 += Δt * ∇f[m,n] * numl
            b += convert(Int64, abs(numl - v_old[m, n]))
        end

        if b <= B
            V[1,b+1,l..., (n+1)%2+1] = temp_val_1
        end
    end

    # Buffer tempval and bt
    tempval1 = Vector{Float64}(undef, d)
    bt  = Vector{Int}(undef, d)

    for i = n-1:-1:1
        cur  = (i+1)%2+1
        prev = i%2+1
        V[Inds, cur] .= Inf

        # calculate tempval1 and b̃ for every i before parallelization
        for (ll, l) in enumerate(iterator)
            tempval1ll = 0.0
            b̃ = 0
            for m = 1:nv
                numl = nu[m][l[m]]
                tempval1ll += Δt * ∇f[m,i] * numl
                b̃ += convert(Int64, abs(numl - v_old[m,i]))
            end
            tempval1[ll] = tempval1ll
            bt[ll]  = b̃
        end

        # parallelize over all (l, c, g) pairs, c = b + b̃
        @threads :dynamic for idx in 1:d*(B+1)*(Gmax+1)
            k = idx - 1
            g = k % (Gmax + 1)
            k ÷= Gmax + 1
            c = k % (B+1)
            k ÷= (B+1)
            ll = k+1         

            b̃  = bt[ll]
            c < b̃ && continue
            b  = c - b̃
            l  = iterator[ll]

            @inbounds begin
                best  = V[g+1, c+1, l..., cur]     # Inf at this point
                bestj = 0
                for jj = 1:d
                    j = iterator[jj]
                    G = G_costs[jj,ll]
                    G > g && continue # if variation exceeds available budget, do not consider jj
                    val = (tempval1[ll]) + V[g-G+1, b+1, j..., prev]
                    if best > val
                        best  = val
                        bestj = jj
                    end
                end
                if bestj != 0
                    j = iterator[bestj]
                    for m = 1:nv
                        Φ[m, g+1, c+1, l..., i] = j[m]
                    end
                    V[g+1, c+1, l..., cur] = best
                end
            end
        end
    end
end

@doc raw"""
    eval_v_TR!(v,v_old,Φ,V,B,nu)

Computes a discrete solution `v` from the trust-region subproblem using the Matrices `Φ` and `V` generated in the function `bellman_TR`.

# Arguments
- `v`: Vector where the solution will be stored.
- `v_old`: Vector representing the previous solution with the same length as `v`.
- `Φ`: Matrix generated by `bellman_TR`
- `V`: Matrix generated by `bellman_TR`
- `B`: Budget representing the maximum total deviation of `v` and `v_old`
- `nu`: Vector containing the possible integer values of `v`.
"""
function eval_v_TR!(v, v_old, Φ, V, B, nu)

    # calculate u with given Φ and Phi

    nv, n = size(v_old)
	
	Inds = CartesianIndices(size(V)[2:end-1])

    index = argmin(@view V[1:B+1,Inds,1]) 

    l = [index[m+1] for m=1:nv]
    b = index[1] - 1
    @inbounds for m = 1:nv
        v[m, 1] = nu[m][l[m]]
    end

    @inbounds for i = 1:n-1
        l = Φ[:,b+1, l..., i]
        for m = 1:nv
            v[m, i+1] = nu[m][l[m]]
        end

        b = convert(Int64, b - norm(v[:,i] - v_old[:,i],1))
    end

end

@doc raw"""
    eval_v_prox!(v,Φ,V,nu)

Computes a discrete solution `v` from the proximal gradient subproblem using the Matrices `Φ` and `V` generated in the function `bellman_prox`.

# Arguments
- `v`: Vector where the solution will be stored.
- `Φ`: Matrix generated by `bellman_prox`
- `V`: Matrix generated by `bellman_prox`
- `nu`: Vector containing the possible integer values of `v`.
"""
function eval_v_prox!(v,Φ,V,nu)

    nv, n = size(v)

    Inds = CartesianIndices(size(V)[1:end-1])

    l = Tuple(argmin(@view V[Inds,1]))

    @inbounds for m = 1:nv
        v[m, 1] = nu[m][l[m]]
    end
    @inbounds for i = 1:n-1
        l = Φ[:, l..., i]
        for m = 1:nv
            v[m, i+1] = nu[m][l[m]]
        end
    end

end

@doc raw"""
    eval_v_TRbound!(v,v_old,Φ,V,B,nu)

Computes a discrete solution `v` from the trust-region subproblem using the Matrices `Φ` and `V` generated in the function `bellman_TRbound`.

# Arguments
- `v`: Vector where the solution will be stored.
- `v_old`: Vector representing the previous solution with the same length as `v`.
- `Φ`: Matrix generated by `bellman_TR`
- `V`: Matrix generated by `bellman_TR`
- `B`: Budget representing the maximum total deviation of `v` and `v_old`
- `nu`: Vector containing the possible integer values of `v`.
"""
function eval_v_TRbound!(v, v_old, Φ, V, B, Gmax, κ, nu)

    # calculate u with given Φ and Phi

    nv, n = size(v_old)
	
	Inds = CartesianIndices(size(V)[3:end-1])
    index = argmin(@view V[1:Gmax+1,1:B+1,Inds,1]) 

    l = [index[m+2] for m=1:nv]
    b = index[2] - 1
    g = index[1] - 1
    @inbounds for m = 1:nv
        v[m, 1] = nu[m][l[m]]
    end

    @inbounds for i = 1:n-1
        l_old = l
        l = Φ[:,g+1,b+1, l..., i]
        for m = 1:nv
            v[m, i+1] = nu[m][l[m]]
        end

        b = convert(Int64, b - norm(v[:,i] - v_old[:,i],1))
        g -= calc_G(nu,l_old,l,nv,Val(κ))
    end

end

@doc raw"""
Helper functions to calculate p-norm. One function handles the choice p == Inf, decision for a case made in compile time.
"""
function calc_p_norm(nu,j,l,nv, ::Val{Inf}) # Case P == Inf
    max_val = 0.
    @inbounds for m = 1:nv
        diff = float(abs(nu[m][j[m]] - nu[m][l[m]]))
        max_val = max(max_val, diff)
    end
    return max_val
end

function calc_p_norm(nu,j,l,nv, ::Val{P}) where {P} # Case P < Inf
    val = 0.
    for m = 1:nv
        val += abs(nu[m][j[m]] - nu[m][l[m]])^P
    end
    return P==1 ? val : P==2 ? sqrt(val) : val^(1/P)
end

@doc raw"""
    calc_Cu(obj, u, ∇Fu)

Calculate criticality measure Cᵘ(u,v) given the problem `obj`, the real-valued control `u`
and the nᵤ gradient components w.r.t. u `∇Fu`.
"""
function calc_Cu(obj, u, ∇Fu)
    Cu = 0
    u_temp = u - ∇Fu
    # project to [a,b]
    for ii = 1:obj.nt
       for j = 1:obj.nu
          if u_temp[j, ii] > obj.umax[j,ii]
             u_temp[j, ii] = obj.umax[j,ii]
          end
          if u_temp[j, ii] < obj.umin[j,ii]
             u_temp[j, ii] = obj.umin[j,ii]
          end
       end
    end
 
    u_temp2 = u-u_temp
    for ii=1:obj.nt
       Cu += norm(u_temp2[:,ii],2)^2
    end
    Cu *= obj.tau/2
    return Cu
 end
 
@doc raw"""
    calc_Cv(obj, v, ∇Fv)

Calculate criticality measure Cᵛ(u,v) given the problem `obj`, the integer-valued control `v`
and the nᵥ gradient components w.r.t. v `∇Fv`. One function handles the choice p == 1, decision 
for a case made in compile time.
"""
function calc_Cv(obj,v,∇Fv,::Val{P}) where {P} # case p>1
 
    a_temp = copy(v[:,1])
    Cv = 0
    for ii = 2:obj.nt
       if v[:,ii] != a_temp
          Cv += abs((v[:,ii] - a_temp)'*∇Fv[:,ii])
          a_temp .= v[:,ii]
       end
    end
 
    return Cv
end

function calc_Cv(obj,v,∇Fv,::Val{1}) # case p=1
 
    Cv = 0
    for ii = 2:obj.nt
        for jj = 1:obj.nv
            Cv += abs((v[jj,ii]-v[jj,ii-1]) * ∇Fv[jj,ii])
        end
    end
 
    return Cv
end

@doc raw"""
Helper functions to calculate constraint values G, decision for a case made in compile time.
"""
function calc_G(nu,j,l,nv,::Val{1}) 
 
    for m = 1:nv
        if nu[m][j[m]] != nu[m][l[m]]
            return 1
        end
    end
    return 0
end
function calc_G(nu,j,l,nv,::Val{2}) 
    val = 0
    for m = 1:nv
        if nu[m][j[m]] != nu[m][l[m]]
            val += 1
        end
    end
    return val
end
function calc_G(nu,j,l,nv,::Val{3}) 
    return Int64(calc_p_norm(nu,j,l,nv, Val(1)))
end
function calc_G(nu,j,l,nv,::Val{4}) 
    return Int64(calc_p_norm(nu,j,l,nv, Val(Inf)))
end

@doc raw"""
Helper functions to calculate constraint value G for a whole control v.
"""
function G_constr(obj, v)
    nv, n = size(v)
    val = 0
    for i=1:n-1
        if obj.κ == 1
            if v[:,i] != v[:,i+1]
                val += 1
            end
        elseif obj.κ == 2
            for m = 1:nv
                if v[m,i] != v[m,i+1]
                    val += 1
                end
            end 
        elseif obj.κ == 3
            val += sum(abs.(v[:,i+1] - v[:,i]))
        else
            max_val = 0
            for m = 1:nv
                diff = abs(v[m,i] - v[m,i+1])
                max_val = max(max_val, diff)
            end
            val += max_val
        end
    end
    return val
end

@doc raw"""
    is_constant(v)

Returns true if components of function v (represented by rows of matrix) do not change, false otherwise.
"""
function is_constant(v)
    return allequal(eachcol(v))
end

@doc raw"""
    mutable struct TrackFunction{F}

Enable measurement of time and calls for specific function
"""
 mutable struct TrackFunction{F}
    f::F            # the function
    calls::Int      # how many times is f called
    time_ns::UInt64 # time in nanoseconds
end

# Convenience constructor
TrackFunction(f) = TrackFunction(f, 0, UInt64(0))

# Functor to call struct
function (tf::TrackFunction)(x...)
    t0 = time_ns()
    val = tf.f(x...)
    tf.time_ns += time_ns() - t0
    tf.calls += 1
    return val
end
