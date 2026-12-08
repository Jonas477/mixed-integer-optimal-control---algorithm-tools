using DSP
using Random
using StatsBase

@doc raw"""
    rand_func(obj;rng=rand(1:10^10), jumps::Int=Int(floor(obj.nt/10)), σ = 100.)

Generates a random admissible control `x0` for mixed-integer optimal control problems specified in `obj`.
For the non-integer part, a Gaussian kernel with width `σ` is used to construct a continuous function 
from random noise by convolution. For the integer part, the `jumps`-many switching times and values inbetween 
are generated randomly from the feasible set specified in the structure `obj`. 

Optionally specify a seed `rng` for randomization.
"""
function rand_func(obj;rng=rand(1:10^10), jumps::Int=Int(floor(obj.nt/10)), σ = 100.)
    
    x0 = zeros(Float64, obj.nx, obj.nt) 

    if obj.nu > 0
        x0[1:obj.nu,:] .= rand_func_cont(obj;rng = rng,σ=σ)
    end
    if obj.nv > 0
        x0[obj.nu+1:obj.nx, :] .= rand_func_int(obj;rng = rng,jumps = jumps)
    end
    
    return x0
end

@doc raw"""
    rand_func_cont(obj; rng=rand(1:10^10), σ = 100.)

Generates a random continuous function `u0` of dimension `obj.nu` that is admissible, i.e. satisfies `obj.umin[i,j]` ≤ `u0[i,j]` ≤ `obj.umax[i,j]`
for i = 1,...,`obj.nu`, j = 1,...,`obj.nt`. A Gaussian kernel with width `σ` is used to construct a continuous function from random noise by convolution.  

Optionally specify a seed `rng` for randomization.
"""
function rand_func_cont(obj; rng=rand(1:10^10), σ = 100.)
    r = MersenneTwister(Int(rng))
	# Generate noise
	ξ = randn(r, Float64, (Int64(obj.nu),Int64(obj.nt)))
	# Generate Gaussian kernel
	Gaussian = [exp(-((i-obj.nt/2)^2)/(2*σ^2)) for i in 1:obj.nt]
	Gaussian .= Gaussian ./ sum(Gaussian)
	# Convolute Noise and Kernel
	u0 = zeros(Float64, obj.nu, obj.nt)
	for i = 1:obj.nu
		full_conv = conv(ξ[i,:],Gaussian)
		start_idx = Int(floor((length(full_conv)-obj.nt)/2) + 1)
		end_idx = start_idx + obj.nt - 1
		u0[i,:] = full_conv[start_idx:end_idx]
	end

    # Normalize to range [min_range, max_range]
    min_range = minimum(obj.umin, dims = 2)
    max_range = maximum(obj.umax, dims = 2)
    u0 = min_range .+ (max_range - min_range) .* (u0 .- minimum(u0, dims = 2)) ./ (maximum(u0, dims = 2) - minimum(u0, dims = 2))
	
    # Now, there might be some points where u0 is not in [umin,umax], since these are pointwise bounds.
    # We project u0 to a function that satisfies these pointwise bounds
    for i = 1:obj.nt
        for j = 1:obj.nu
           if u0[j, i] > obj.umax[j,i]
              u0[j, i] = obj.umax[j,i]
           end
           if u0[j, i] < obj.umin[j,i]
              u0[j, i] = obj.umin[j,i]
           end
        end
    end

	return u0
end

@doc raw"""
    rand_func_int(obj; rng=rand(1:10^10), jumps::Int=Int(floor(obj.nt/10)))

Generates a piecewise constant function of dimension `obj.nv`. The amount of switching times is 
specified by the variable `jumps`. The values between the switching times are generated randomly 
from the feasible set specified in the structure `obj`. 

Optionally specify a seed `rng` for randomization.
"""
function rand_func_int(obj; rng=rand(1:10^10), jumps::Int=Int(floor(obj.nt/10)))
    
    r = MersenneTwister(Int(rng))
    # jump times
    t = sample(r, range(2, obj.nt, step=1), jumps, replace=false, ordered=true) 
	
	# Initialize start function u
    v0 = zeros(Float64, obj.nv, obj.nt) 
	j = 1

	# Assign new values at jumps
	l = rand(r,collect(obj.iterator))
    for i = 1:obj.nt
        if j ≤ jumps && i ≥ t[j]
            j += 1
			l = rand(r,collect(obj.iterator))
        end
        v0[:,i] = [obj.𝓥[m][l[m]] for m = 1:obj.nv]
    end

    return v0
end

@doc raw"""
    rand_func_bound(obj;rng=rand(1:10^10), jumps = obj.Gmax, σ = 100.)

Generates a random admissible control `x0` for mixed-integer optimal control problems specified in `obj` with 
integer control bounded by Gκ(v) ≤ `obj.Gmax`. `Gmax` and `κ` are assumed to be specified in `obj`.
For the non-integer part, a Gaussian kernel with width `σ` is used to construct a continuous function 
from random noise by convolution. For the integer part, the maximum number of switches (given by the bound `jumps`)
are chosen randomly from the feasible set specified in the structure `obj`. 

Optionally specify a seed `rng` for randomization.
"""
function rand_func_bound(obj;rng=rand(1:10^10), jumps = obj.Gmax, σ = 100.)
    nu, nv, nt = obj.nu, obj.nv, obj.nt
    x0 = zeros(Float64, nu + nv, nt) 
    r = MersenneTwister(Int(rng))

    if nu > 0
        x0[1:nu,:] .= rand_func_cont(obj;rng = rng,σ=σ)
    end
    if nv > 0
        if obj.κ == 1
            @assert jumps ≤ obj.Gmax "Number of jumps for initial control exceeds jumpbound `Gmax`"
            x0[nu+1:nu+nv, :] .= rand_func_int(obj;rng = rng,jumps = jumps)
        elseif obj.κ == 2
            mindiff = Inf
            for (j,l) in (obj.iterator, obj.iterator)
                nuj = [obj.𝓥[m][j[m]] for m=1:nv]
                nul = [obj.𝓥[m][l[m]] for m=1:nv]
                diff = sum(sign.(abs.(nuj - nul)))
                mindiff = min(mindiff, diff)
            end
            # Try maximum possible jumps and reduce if constraint does not hold
            jumppp = Int64(floor(jumps/mindiff))
            while true
                v0 = rand_func_int(obj; rng = rng, jumps = jumppp)
                G = 0
                for i = 1 : nt-1
                    G += sum(sign.(abs.(v0[:,i+1]-v0[:,i])))
                end
                if G ≤ obj.Gmax
                    x0[nu+1:nu+nv, :] .= v0
                    return x0
                    break
                else
                    jumppp -= 1
                end
            end
        elseif obj.κ == 3
            mindiff = Inf
            for (j,l) in (obj.iterator, obj.iterator)
                nuj = [obj.𝓥[m][j[m]] for m=1:nv]
                nul = [obj.𝓥[m][l[m]] for m=1:nv]
                diff = sum(abs.(nuj - nul))
                mindiff = min(mindiff, diff)
            end
            # Try maximum possible jumps and reduce if constraint does not hold
            jumppp = Int64(floor(jumps/mindiff))
            while true
                v0 = rand_func_int(obj; rng = rng, jumps = jumppp)
                G = 0
                for i = 1 : nt-1
                    G += sum(abs.(v0[:,i+1]-v0[:,i]))
                end
                if G ≤ obj.Gmax
                    x0[nu+1:nu+nv, :] .= v0
                    return x0
                    break
                else
                    jumppp -= 1
                end
            end
        else
            mindiff = Inf
            for (j,l) in (obj.iterator, obj.iterator)
                nuj = [obj.𝓥[m][j[m]] for m=1:nv]
                nul = [obj.𝓥[m][l[m]] for m=1:nv]
                diff = maximum(abs.(nuj - nul))
                mindiff = min(mindiff, diff)
            end
            # Try maximum possible jumps and reduce if constraint does not hold
            jumppp = Int64(floor(jumps/mindiff))
            while true
                v0 = rand_func_int(obj; rng = rng, jumps = jumppp)
                G = 0
                for i = 1 : nt-1
                    G += maximum(abs.(v0[:,i+1]-v0[:,i]))
                end
                if G ≤ obj.Gmax
                    x0[nu+1:nu+nv, :] .= v0
                    return x0
                    break
                else
                    jumppp -= 1
                end
            end
        end
    end
    
    return x0
end

@doc raw"""
    TV_p(u::AbstractMatrix{T},p::Int64) where T

Computes a measure of variation of a function represented by the vector `u` using the `p`-Norm. 
`p = Inf` corresponds to the `∞`-Norm.

# Examples

```julia-repl
julia> v = [1 -1 1; 3 3 0; 2 2 1]
3×3 Matrix{Int64}:
 1  -1  1
 3   3  0
 2   2  1
julia> TV_p(v,1)
8

julia> TV_p(v,2)
5.741657386773941

julia> TV_p(v,Inf)
5
```
"""
function TV_p(v::AbstractMatrix{T},p) where T
	_, n = size(v)
	val = zero(T)

	if p == Inf
		for i = 2:n
			val += maximum(abs.(v[:,i] - v[:,i-1]))
		end
	elseif p ≥ 1
		for i = 2:n
			val += sum(@. abs(v[:,i] - v[:,i-1])^p)^(1/p)
		end
	else
		error("Only p ∈ [1,∞] are accepted!")
	end
	
	return val
end

# Catch case that there is no integer control with multiple dispatch
function TV_p(u::Nothing,p)
	return 0.
end

@doc raw"""
         function save_latex_format(x,y,name)

Save the function with value `y[i]` for input `x[i]` for given Vectors `x`, `y` into a file `name`.dat in a format that can be imported by pgfplots in Latex.
"""
function save_latex_format(x,y,name)
   open("data_files/"*name*".dat", "w") do io
      println(io, "x    y")
      for i in eachindex(x)
		print(io, x[i])
		print(io, " ")
		println(io, y[i])
      end
   end
end

@doc raw"""
         import_from_latex_format(name)

Given a .dat file in a format accepted by pgfplots in Latex, recovers the function (or the representative vector) the file `name`.dat.
"""
function import_from_latex_format(name)
   file = open("data_files/"*name*".dat", "r")
   x = Float64[]
   y = Float64[]
   
   # Read and process the file line by line
   for line in eachline(file)
      # Split each line into columns using whitespace as the delimiter
      columns = split(line)
      
      # Check if the line has at least two columns (x and y)
      if length(columns) >= 2 && columns[1] != "x"
         # Parse the second column (y) as a Float64 and append it to the vector u
         try 
			xi = parse(Float64,columns[1])
            yi = parse(Float64, columns[2])
			push!(x, xi)
            push!(y, yi)
         catch
			error("Could not parse entries of the following line to Float64:\n"*line)
         end
      end
   end

   # Close the file
   close(file)
   return x, y
end

@doc raw"""
         function save_data(x,name)

Save the data from `x` into a file `name`.dat.
"""
function save_data(x,name)
   open("data_files/"*name*".dat", "w") do io
      for i in eachindex(x)
		println(io, x[i])
      end
   end
end

@doc raw"""
         import_data(name)

Given a .dat file, import data into a vector.
"""
function import_data(name)
   file = open("data_files/"*name*".dat", "r")
   x = Float64[]
   
   # Read and process the file line by line
   for line in eachline(file)
        try 
            xi = parse(Float64,line)
            push!(x, xi)
        catch
            error("Could not parse entry of the following line to Float64:\n"*line)
        end
   end

   # Close the file
   close(file)
   return x
end

@doc raw"""
        reduce_size(name, divby = 4)

Reduce the number of points of a function in the file `name`.dat, by the factor `divby`.
"""
function reduce_size(name, divby = 4)
    x, y = import_from_latex_format(name)
    x2 = Float64[]
    y2 = Float64[]
    for i = 1 : length(y)
        if (i-1)%divby == 0
            push!(x2,x[i])
            push!(y2,u[i])
        end
    end
 
    save_latex_format(x2,y2,name*"_red")
 end