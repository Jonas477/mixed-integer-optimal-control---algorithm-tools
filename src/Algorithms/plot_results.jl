using Plots

@doc raw"""
    plot_results(obj, x, state, df)

Plot control `x`, state `state` and scaled derivative `df` corresponding to problem specified in `obj`.
Plotting takes specific problems into account, depending on the choice of `name`. Also, saves results under this name. 
"""
function plot_results(obj; name = "problem")

    x = obj.x
    nu = obj.nu
    nv = obj.nv
    n = obj.nt
    t_range = range(obj.T0,obj.T1,length=Int(n))
    eval_f!(obj)
    eval_df!(obj)

    if typeof(obj) <: AbstractODEObjective
        state = [obj.state0 obj.state[:,1:end-1]]
        if name == "HVAC"
            state = state[1:3, :]
        end
        if nv > 0 && nu > 0
            layout = @layout [ 
                grid(max(nu, nv), 2)
                b
                ]
            fig = plot(layout = layout)
            plot!(fig, collect(t_range), state', subplot = max(nu,nv)*2+1, title = "States", lw = 2)
        else
            numplots = max(nu,nv) + 1
            fig = plot(layout = (numplots,1))
            plot!(fig, collect(t_range), state', subplot = numplots, title = "States", lw = 2)

        end
        
        # Save results in pgfplots-Format
        for i=1:obj.ny
            if name == "HVAC" && i > 3
                continue
            end
            save_latex_format(t_range,state[i,:],name*"_y($i)")
        end
    elseif typeof(obj) <: AbstractPDEObjective
        println("Animating Solution, this could take a few seconds")
        # Determine minimal and maximal u,v for better plot
        if nu > 0
            umin = minimum(x[1:nu,:])
            umax = maximum(x[1:nu,:])
        else 
            umin = Inf
            umax = -Inf
        end

        if nv > 0
            vmin = minimum(obj.𝓥[1])
            vmax = maximum(obj.𝓥[1])
            for i=2:obj.nv
                if minimum(obj.𝓥[i]) < vmin
                    vmin = minimum(obj.𝓥[i])
                end
                if maximum(obj.𝓥[i]) > vmax
                    vmax = maximum(obj.𝓥[i])
                end
            end
        else
            vmin = Inf
            vmax = -Inf
        end
        
        # Run solution animation function from FEMBundle
        animate_solution(obj.mesh,obj.state,obj.tau,name*"_final-state"; u = x[1:nu,:], v = x[nu+1:nu+nv,:], 
                            u_range = [umin,umax], v_range = [vmin,vmax+.1]) 
                                    
        if nv > 0 && nu > 0
            fig = plot(layout = (max(nu,nv),2))
        else
            fig = plot(layout = (max(nu,nv),1))
        end
    elseif name == "convolution"
        Kv = obj.K*obj.x'
        f = obj.fvec

        fig = plot(layout = (2,1))
        plot!(fig, append!(collect(t_range),t_range[end]), Kv,subplot = 2, label = "convoluted control")
        plot!(fig, append!(collect(t_range),t_range[end]),f,subplot = 2, label = "target function")
    elseif name == "quantumLiH"
        to_plot = []
        for i=1:nv
            if norm(x[i,:]) > 1e-7
                push!(to_plot,i)
            end
        end
        
        fig = plot(layout = (length(to_plot),1))
        
        plot_∇f = abs.(copy(obj.df))
        max_∇f = maximum(plot_∇f)
        max_∇f = max_∇f==0 ? 1 : max_∇f
        @. plot_∇f = obj.df / max_∇f
        
        j = 1
        for i in to_plot
            plot!(fig, collect(t_range), x[i,:], label = "v$i", subplot = j, lw = 2, lc=:green, seriestype=:steppost)
            plot!(fig, collect(t_range),plot_∇f[i,:], label = "∇fᵥ$i", subplot = j, lw = 2, lc=:red) 
            j += 1
        end

        for i=1:nv
            save_latex_format(t_range[1:end],x[nu+i,:],name*"_v($i)")
            save_latex_format(t_range[1:end],plot_∇f[nu+i,:],name*"_nabla_f_v($i)")
        end

        plot!(legend=:outerright)
        display(fig)

        return nothing
    else
        if nv>0 && nu>0
            fig = plot(layout = (max(nu,nv),2))
        else
            fig = plot(layout = (max(nu,nv),1))
        end
    end

    # Plot u, df
    # Scale ∇f, i.e. divide by largest entry
    plot_∇f = abs.(copy(obj.df))
    max_∇f = maximum(plot_∇f)
    max_∇f = max_∇f==0 ? 1 : max_∇f
    @. plot_∇f = obj.df / max_∇f

    # Plot all components of u, v, ∇f seperately
    for i = 1:nu
        if nv>0
            subplotnum = 2*i-1
        else
            subplotnum = i
        end
        plot!(fig, collect(t_range), x[i,:], label = "u$i", subplot = subplotnum, lw = 2, lc=:green)
        plot!(fig, collect(t_range),plot_∇f[i,:], label = "∇fᵤ$i", subplot = subplotnum, lw = 2, lc=:red)         
    end
    for i = 1:nv
        if nu>0
            subplotnum = 2*i
        else
            subplotnum = i
        end
        plot!(fig, collect(t_range), x[nu+i,:], label = "v$i", subplot = subplotnum, lw = 2, lc=:green, seriestype=:steppost)
        plot!(fig, collect(t_range),plot_∇f[nu+i,:], label = "∇fᵥ$i", subplot = subplotnum, lw = 2, lc=:red) 
    end

    plot!(legend=:outerright)
    display(fig)
    
    # Save results in pgfplots-Format
    for i=1:nu
        save_latex_format(t_range[1:end],x[i,:],name*"_u($i)")
        save_latex_format(t_range[1:end],plot_∇f[i,:],name*"_nabla_f_u($i)")
    end
    for i=1:nv
        save_latex_format(t_range[1:end],x[nu+i,:],name*"_v($i)")
        save_latex_format(t_range[1:end],plot_∇f[nu+i,:],name*"_nabla_f_v($i)")
    end
end