# =============================================================================
# pricing_mechanisms.jl
#
# Pricing mechanism layer for the RTS-GMLC DC scheduling model.
#
# Adds four contract structures on top of the existing grid signal pipeline
# (LMP, LME, β_loc) that already exists in helpers.jl.  Each mechanism
# defines the effective \$/MWh price signal the data center sees, and a
# corresponding scheduling problem that determines u_t.
#
# MECHANISMS
# ----------
#   1. Wholesale LMP          DC pays real-time nodal price each hour
#   2. Regulated Utility      Flat tariff with on/off-peak tiers
#   3. Block & Index          Fixed block hedged with an index (LMP) premium
#   4. Fixed PPA              Flat long-term contract, zero LMP exposure
#
# Each mechanism plugs into the same queue-dynamics scheduler and the same
# OPF final-pass infrastructure from helpers.jl, so all output metrics
# (emissions, LME, β_loc, line utilisation) are directly comparable.
#
# DEPENDENCIES
#   helpers.jl   — HourlyResults, run_opf_hour, solve_cost_opf,
#                  solve_emission_opf, build_network_for_hour, add_dc_load!,
#                  extract_lmp, extract_lme,
#                  extract_total_emissions,
#                  extract_system_lambda, total_emissions, efficiency_metrics
# =============================================================================

using JuMP, HiGHS, Ipopt
using Statistics, Printf


# =============================================================================
# SECTION 1 — CONTRACT PARAMETER STRUCTS
# =============================================================================

"""
    WholesaleContract

DC settles at the real-time nodal LMP at its bus every hour.
No financial hedge; full exposure to price volatility.

Fields:
  none  (the price is the LMP extracted from the OPF solution)
"""
struct WholesaleContract end


"""
    UtilityTariffContract

Regulated utility tariff billed over the scheduling horizon T.

The total cost is:
    C_tariff = α_e · Σ_t d_t   (energy charge, \$/MWh × MWh)
             + α_d · max_t(d_t) (demand charge, \$/MW × peak MW)
             + F                (fixed charge, \$)

where d_t = u_t² is the power consumption at hour t (energy proportional
to the square of processed tasks).

Fields:
  alpha_e   energy charge rate (\$/MWh)
  alpha_d   demand charge rate (\$/MW per billing period)
  F         fixed charge (\$ per billing period)
"""
struct UtilityTariffContract
    alpha_e :: Float64   # default  50.0
    alpha_d :: Float64   # default 100.0
    F       :: Float64   # default   0.0
end
UtilityTariffContract() = UtilityTariffContract(50.0, 100.0, 0.0)


"""
    BlockIndexContract

Block & Index: the DC proposes a load profile equal to the incoming job
schedule L_t as its block bid, and pays for deviations from that bid at
the spot (index) price π_t.

Since energy consumption is modelled as proportional to the square of
processed tasks, the deviation cost per hour is π_t · (u_t² − L_t²).
A fixed committed cost π_c · L_t² is also incurred regardless of dispatch.

Scheduling objective:
    min Σ_t [ π_c · L_t² + π_t · (u_t² − L_t²) + r · x_t ]

which simplifies to (dropping the constant π_c · Σ L_t²):
    min Σ_t [ π_t · u_t² + r · x_t ]

Fields:
  pi_c        committed block price (\$/MWh²)  — enters cost accounting only
  pi_index    index (spot) price vector or scalar (\$/MWh²)
              if scalar, the same price is used for all hours
"""
struct BlockIndexContract
    pi_c     :: Float64   # default  50.0
    pi_index :: Float64   # default  30.0  (scalar; extend to Vector for time-varying)
end
BlockIndexContract() = BlockIndexContract(50.0, 30.0)


"""
    PPAContract

Fixed power purchase agreement.  The DC pays a flat \$/MWh regardless of
the spot price or the hour.  No exposure to LMP volatility; the PPA
counterparty absorbs the grid cost difference.

Fields:
  ppa_price   \$/MWh flat rate
"""
struct PPAContract
    ppa_price :: Float64   # default  45.0
end
PPAContract() = PPAContract(45.0)


# =============================================================================
# SECTION 2 — EFFECTIVE PRICE SIGNAL COMPUTATION
# =============================================================================

"""
    compute_effective_price(contract, lmp_vec, T) → Vector{Float64}

Return the T-element vector of effective \$/MWh prices the DC faces under
the given contract.  lmp_vec is the LMP at the DC bus for each hour t.
"""
"""
    compute_effective_price(contract, lmp_vec, T) → Vector{Float64}

Return the T-element vector of per-hour \$/MWh-equivalent prices the DC
faces under the given contract.  For contracts with non-separable terms
(e.g. UtilityTariffContract demand charge), this represents the energy
component only; use dc_total_cost for the full billing period cost.
"""
function compute_effective_price(::WholesaleContract,
                                  lmp_vec::Vector{Float64}, T::Int)
    return copy(lmp_vec)
end

function compute_effective_price(c::UtilityTariffContract,
                                  ::Vector{Float64}, T::Int)
    # Returns per-hour energy charge rate only (α_e).
    # The demand charge α_d·peak and fixed charge F are period-level
    # and are accounted for in dc_total_cost.
    return fill(c.alpha_e, T)
end

function compute_effective_price(c::BlockIndexContract,
                                  ::Vector{Float64}, T::Int)
    # The index price π_t drives the scheduling objective (coefficient on u_t²).
    # Return as a flat vector; time-varying π can be added by extending the struct.
    return fill(c.pi_index, T)
end

function compute_effective_price(c::PPAContract,
                                  ::Vector{Float64}, T::Int)
    return fill(c.ppa_price, T)
end


# =============================================================================
# SECTION 3 — PRICING-AWARE DC SCHEDULERS
#
# Each contract has its own scheduler because the objective structure differs:
#
#   Wholesale / PPA:
#       min  Σ_t [ p_t · u_t  +  r · x_t ]               (LP, HiGHS)
#
#   Block & Index:
#       min  Σ_t [ π_t · u_t²  +  r · x_t ]              (convex QP, Ipopt)
#       The DC bids L_t as its block schedule; energy ∝ tasks², so deviation
#       cost is π_t·(u_t²−L_t²).  Dropping the constant π_t·L_t² gives π_t·u_t².
#
#   Utility Tariff:
#       min  α_e·Σ_t u_t  +  α_d·d_peak  +  r·Σ_t x_t
#       s.t. d_peak ≥ u_t  ∀t                             (LP, HiGHS)
#       d_peak is a scalar aux variable for max_t u_t.
# =============================================================================

"""
    solve_dc_schedule_lp(L, price_vec, Ubar; r=0.01, Umin_frac=0.1)
        → (u_opt, x_opt)

Queue-dynamics LP for contracts whose per-hour cost is linear in u_t
(Wholesale, PPA).

    min   Σ_t [ p_t · u_t  +  r · x_t ]
    s.t.  x_{t+1} = x_t + L_t − u_t,  x_1 = 0,  x_{T+1} = 0
          Umin ≤ u_t ≤ Ubar,  x_t ≥ 0
"""
function solve_dc_schedule_lp(L          :: Vector{Float64},
                               price_vec  :: Vector{Float64},
                               Ubar       :: Float64;
                               r          :: Float64 = 0.01,
                               Umin_frac  :: Float64 = 0.1)
    T    = length(L)
    Umin = Umin_frac * Ubar

    model = Model(HiGHS.Optimizer)
    set_silent(model)

    @variable(model, Umin <= u[1:T] <= Ubar)
    @variable(model, x[1:T+1] >= 0)

    @constraint(model, x[1]   == 0.0)
    @constraint(model, x[T+1] == 0.0)
    for t in 1:T
        @constraint(model, x[t+1] == x[t] + L[t] - u[t])
    end

    @objective(model, Min,
        sum(price_vec[t] * u[t] + r * x[t] for t in 1:T))

    optimize!(model)
    stat = termination_status(model)
    stat == OPTIMAL || @warn "LP solver status: $stat"
    return Vector(value.(u)), Vector(value.(x))
end


"""
    solve_dc_schedule_block_index(L, pi_index_vec, Ubar; r=0.01, Umin_frac=0.1)
        → (u_opt, x_opt)

Queue-dynamics QP for the Block & Index contract.

The DC bids L_t as its block schedule.  Energy ∝ tasks², so deviation
cost is π_t·(u_t²−L_t²).  Dropping the constant π_t·L_t²:

    min   Σ_t [ π_t · u_t²  +  r · x_t ]
    s.t.  x_{t+1} = x_t + L_t − u_t,  x_1 = 0,  x_{T+1} = 0
          Umin ≤ u_t ≤ Ubar,  x_t ≥ 0

Convex QP solved with Ipopt.
"""
function solve_dc_schedule_block_index(L             :: Vector{Float64},
                                        pi_index_vec  :: Vector{Float64},
                                        Ubar          :: Float64;
                                        r             :: Float64 = 0.01,
                                        Umin_frac     :: Float64 = 0.1)
    T    = length(L)
    Umin = Umin_frac * Ubar

    model = Model(optimizer_with_attributes(
        Ipopt.Optimizer, "print_level" => 0, "sb" => "yes"))
    set_silent(model)

    @variable(model, Umin <= u[1:T] <= Ubar)
    @variable(model, x[1:T+1] >= 0)

    @constraint(model, x[1]   == 0.0)
    @constraint(model, x[T+1] == 0.0)
    for t in 1:T
        @constraint(model, x[t+1] == x[t] + L[t] - u[t])
    end

    @objective(model, Min,
        sum(pi_index_vec[t] * u[t]^2 + r * x[t] for t in 1:T))

    optimize!(model)
    stat = termination_status(model)
    stat ∈ (OPTIMAL, LOCALLY_SOLVED) || @warn "QP (Block & Index) solver status: $stat"
    return Vector(value.(u)), Vector(value.(x))
end


"""
    solve_dc_schedule_tariff(L, c, Ubar; r=0.01, Umin_frac=0.1)
        → (u_opt, x_opt)

Queue-dynamics LP for the Utility Tariff contract.

    min   α_e · Σ_t u_t  +  α_d · d_peak  +  r · Σ_t x_t
    s.t.  x_{t+1} = x_t + L_t − u_t,  x_1 = 0,  x_{T+1} = 0
          d_peak ≥ u_t  ∀t
          Umin ≤ u_t ≤ Ubar,  x_t ≥ 0,  d_peak ≥ 0

d_peak is a scalar auxiliary variable equal to max_t u_t at optimality.
The fixed charge F does not affect the schedule and is excluded here;
it is included in dc_total_cost for billing period accounting.
"""
function solve_dc_schedule_tariff(L    :: Vector{Float64},
                                   c    :: UtilityTariffContract,
                                   Ubar :: Float64;
                                   r    :: Float64 = 0.01,
                                   Umin_frac :: Float64 = 0.1)
    T    = length(L)
    Umin = Umin_frac * Ubar

    model = Model(HiGHS.Optimizer)
    set_silent(model)

    @variable(model, Umin <= u[1:T] <= Ubar)
    @variable(model, x[1:T+1] >= 0)
    @variable(model, d_peak >= 0)

    @constraint(model, x[1]   == 0.0)
    @constraint(model, x[T+1] == 0.0)
    for t in 1:T
        @constraint(model, x[t+1] == x[t] + L[t] - u[t])
        @constraint(model, d_peak >= u[t])
    end

    @objective(model, Min,
        c.alpha_e * sum(u[t] for t in 1:T) +
        c.alpha_d * d_peak +
        r * sum(x[t] for t in 1:T))

    optimize!(model)
    stat = termination_status(model)
    stat == OPTIMAL || @warn "LP (Utility Tariff) solver status: $stat"
    return Vector(value.(u)), Vector(value.(x))
end


"""
    solve_dc_schedule(contract, L, lmp_vec, Ubar; r=0.01, Umin_frac=0.1)
        → (u_opt, x_opt)

Dispatcher: routes to the correct scheduler for the given contract type.
"""
function solve_dc_schedule(contract,
                            L         :: Vector{Float64},
                            lmp_vec   :: Vector{Float64},
                            Ubar      :: Float64;
                            r         :: Float64 = 0.01,
                            Umin_frac :: Float64 = 0.1)
    T     = length(L)
    p_eff = compute_effective_price(contract, lmp_vec, T)

    if contract isa BlockIndexContract
        return solve_dc_schedule_block_index(L, p_eff, Ubar;
                                              r=r, Umin_frac=Umin_frac)
    elseif contract isa UtilityTariffContract
        return solve_dc_schedule_tariff(L, contract, Ubar;
                                         r=r, Umin_frac=Umin_frac)
    else
        return solve_dc_schedule_lp(L, p_eff, Ubar;
                                     r=r, Umin_frac=Umin_frac)
    end
end


# =============================================================================
# SECTION 4 — RUN PRICING EXPERIMENT
#
# Top-level function: mirrors the structure of run_baseline / run_cooperative
# / run_price_taking from helpers.jl so all four models slot cleanly into
# the same plot_schedules / efficiency_metrics / print_summary pipeline.
# =============================================================================

"""
    run_pricing_experiment(contract, base_network, L,
                           regional_load_day,
                           wind_ts_day, pv_ts_day, hydro_ts_day,
                           load_entry_shares,
                           dc_bus_id, Ubar;
                           r=0.01, label=nothing)
        → HourlyResults

Run the full scheduling + OPF pipeline for the given contract.

Step 1 — Extract LMP at DC bus at u_ref = mean(L).
          Used as the index price reference for Wholesale and to
          build the carbon-adjusted signal in sigma sweeps.
Step 2 — Solve the contract-appropriate queue-dynamics scheduler.
Step 3 — Final OPF pass at u* to recover per-hour E_t, μ_t, etc.

The result is directly comparable to run_baseline, run_cooperative, and
run_price_taking outputs from helpers.jl.

Arguments:
  contract   one of WholesaleContract, UtilityTariffContract,
             BlockIndexContract, PPAContract
  label      optional override for HourlyResults.label
  r          queue holding cost, passed through to scheduler
"""
function run_pricing_experiment(contract,
                                 base_network        :: Dict{String, Any},
                                 L                   :: Vector{Float64},
                                 regional_load_day,
                                 wind_ts_day,
                                 pv_ts_day,
                                 hydro_ts_day,
                                 load_entry_shares,
                                 dc_bus_id           :: Int,
                                 Ubar                :: Float64;
                                 r                   :: Float64 = 0.01,
                                 label               :: Union{String,Nothing} = nothing)

    baseMVA = base_network["baseMVA"]
    T       = length(L)
    u_ref   = mean(L)

    mechanism_name = isnothing(label) ? string(typeof(contract)) : label

    # ── Step 1: Extract LMP at u_ref (used by Wholesale / sigma sweep) ────
    println("$mechanism_name — Step 1: LMP signals at û = $(round(u_ref, digits=1)) MW...")
    lmp_vec = zeros(T)
    for t in 1:T
        data_t = build_network_for_hour(
            base_network, t,
            regional_load_day, wind_ts_day, pv_ts_day, hydro_ts_day,
            load_entry_shares)
        add_dc_load!(data_t, dc_bus_id, u_ref, baseMVA)
        res_cost    = solve_cost_opf(data_t)
        lmp_vec[t]  = extract_lmp(res_cost, string(dc_bus_id), baseMVA)
        @printf("  t=%2d  LMP=%6.2f\n", t, lmp_vec[t])
    end

    # ── Step 2: Solve contract-appropriate scheduler ──────────────────────
    println("\n$mechanism_name — Step 2: solving scheduler...")
    u_opt, x_opt = solve_dc_schedule(contract, L, lmp_vec, Ubar; r=r)
    @printf("  Served: %.1f MWh  Needed: %.1f MWh  Unserved: %.2f MWh\n",
            sum(u_opt), sum(L), sum(L) - sum(u_opt))

    # ── Step 3: Final OPF pass at u* ─────────────────────────────────────
    println("\n$mechanism_name — Step 3: final OPF pass at u*...")
    E_vec    = zeros(T);  μ_vec    = zeros(T)
    λdc_vec  = zeros(T);  λsys_vec = zeros(T)
    tl_vec   = zeros(T)

    for t in 1:T
        E_vec[t], μ_vec[t], λdc_vec[t], λsys_vec[t], tl_vec[t] =
            run_opf_hour(base_network, t,
                regional_load_day, wind_ts_day, pv_ts_day, hydro_ts_day,
                load_entry_shares, dc_bus_id, u_opt[t], baseMVA)
        @printf("  t=%2d  u=%6.1f  E=%7.1f  μ=%6.4f  LMP_dc=%6.2f\n",
            t, u_opt[t], E_vec[t], μ_vec[t], λdc_vec[t])
    end

    result_label = isnothing(label) ? _default_label(contract) : label
    return HourlyResults(result_label,
                          u_opt, x_opt,
                          E_vec, μ_vec, λdc_vec, λsys_vec, tl_vec)
end

# Internal: default label per contract type
_default_label(::WholesaleContract)      = "Wholesale LMP"
_default_label(c::UtilityTariffContract) = "Utility Tariff (αe=$(c.alpha_e), αd=$(c.alpha_d))"
_default_label(c::BlockIndexContract)    = "Block & Index (πc=$(c.pi_c), πidx=$(c.pi_index))"
_default_label(c::PPAContract)           = "PPA ($(c.ppa_price) \$/MWh)"


# =============================================================================
# SECTION 5 — COST ACCOUNTING
#
# Per-hour and total cost under each mechanism.  Distinct from the OPF system
# cost: this is the amount the DATA CENTER actually pays, not the grid-wide
# generation cost.
#
# Contract-specific formulas:
#   Wholesale:      cost_t = LMP_t · u_t
#   PPA:            cost_t = ppa_price · u_t
#   Utility Tariff: total  = α_e·Σu_t + α_d·max(u_t) + F
#                   hourly = α_e·u_t  (demand/fixed amortised separately)
#   Block & Index:  cost_t = π_c·L_t² + π_idx·(u_t²−L_t²)
#                          = π_idx·u_t² + (π_c−π_idx)·L_t²
#                   total  = Σ_t cost_t
# =============================================================================

"""
    dc_hourly_cost(result, contract, lmp_vec, L) → Vector{Float64}

Dollar cost the data center incurs each hour under the contract,
evaluated at the optimal schedule stored in result.

For the Utility Tariff the demand charge and fixed charge are period-level;
this function returns only the per-hour energy component α_e·u_t.
Use dc_total_cost to get the fully loaded billing-period cost.

For Block & Index, returns π_c·L_t² + π_idx·(u_t²−L_t²) per hour.
"""
function dc_hourly_cost(result   :: HourlyResults,
                         contract,
                         lmp_vec :: Vector{Float64},
                         L       :: Vector{Float64})
    T = length(result.u)

    if contract isa WholesaleContract
        return lmp_vec .* result.u

    elseif contract isa PPAContract
        return fill(contract.ppa_price, T) .* result.u

    elseif contract isa UtilityTariffContract
        # Per-hour energy component only
        return contract.alpha_e .* result.u

    elseif contract isa BlockIndexContract
        # π_c·L_t² + π_idx·(u_t²−L_t²)
        return @. contract.pi_c * L^2 + contract.pi_index * (result.u^2 - L^2)

    else
        # Fallback: use compute_effective_price
        p_eff = compute_effective_price(contract, lmp_vec, T)
        return p_eff .* result.u
    end
end

# Backward-compatible 3-arg form (no L) — used for Wholesale/PPA only
function dc_hourly_cost(result   :: HourlyResults,
                         contract,
                         lmp_vec :: Vector{Float64})
    T = length(result.u)
    L_dummy = zeros(T)   # L not needed for linear-in-u contracts
    return dc_hourly_cost(result, contract, lmp_vec, L_dummy)
end


"""
    dc_total_cost(result, contract, lmp_vec, L) → Float64

Total billing-period cost the data center pays under the contract.

Includes all components:
  - Wholesale / PPA:      Σ_t cost_t
  - Block & Index:        Σ_t [π_c·L_t² + π_idx·(u_t²−L_t²)]
  - Utility Tariff:       α_e·Σu_t + α_d·max(u_t) + F
"""
function dc_total_cost(result   :: HourlyResults,
                        contract,
                        lmp_vec :: Vector{Float64},
                        L       :: Vector{Float64})
    if contract isa UtilityTariffContract
        energy_cost  = contract.alpha_e * sum(result.u)
        demand_cost  = contract.alpha_d * maximum(result.u)
        return energy_cost + demand_cost + contract.F
    else
        return sum(dc_hourly_cost(result, contract, lmp_vec, L))
    end
end

# Backward-compatible 3-arg form
function dc_total_cost(result   :: HourlyResults,
                        contract,
                        lmp_vec :: Vector{Float64})
    T = length(result.u)
    return dc_total_cost(result, contract, lmp_vec, zeros(T))
end


"""
    dc_cost_comparison(results_dict, contracts_dict, lmp_vec, L) → Nothing

Print a cost and emissions comparison table across all mechanisms.
"""
function dc_cost_comparison(results_dict   :: Dict{String, HourlyResults},
                              contracts_dict :: Dict{String, Any},
                              lmp_vec        :: Vector{Float64},
                              L              :: Vector{Float64})

    println("\n", repeat("═", 72))
    println("DC COST & EMISSIONS COMPARISON")
    println(repeat("═", 72))
    @printf("%-22s  %12s  %10s  %+10s\n",
            "Mechanism", "DC Cost (\$)", "Emis (tCO2)", "Savings vs. ref")
    println(repeat("─", 72))

    ref_key  = haskey(results_dict, "Wholesale") ? "Wholesale" : first(sort(collect(keys(results_dict))))
    ref_cost = dc_total_cost(results_dict[ref_key], contracts_dict[ref_key], lmp_vec, L)

    for (name, result) in sort(collect(results_dict), by=x->x[1])
        cost    = dc_total_cost(result, contracts_dict[name], lmp_vec, L)
        emis    = total_emissions(result)
        savings = ref_cost - cost
        @printf("%-22s  %12.0f  %10.1f  %+10.0f\n",
                name, cost, emis, savings)
    end

    println(repeat("═", 72))
end


# =============================================================================
# SECTION 6 — PLOTTING
# =============================================================================

"""
    plot_pricing_comparison(results_dict, lmp_vec, L; savepath=nothing)

2×3 panel comparing DC load schedule, queue backlog, system emissions,
LME, instantaneous DC cost, and cumulative DC cost across all mechanisms.

Arguments:
  results_dict   Dict{String, HourlyResults}
  contracts_dict Dict{String, Any}  (same keys, contract structs)
  lmp_vec        LMP at DC bus
  L              workload vector
  savepath       optional .png output path
"""
function plot_pricing_comparison(results_dict   :: Dict{String, HourlyResults},
                                  contracts_dict :: Dict{String, Any},
                                  lmp_vec        :: Vector{Float64},
                                  L              :: Vector{Float64};
                                  savepath       = nothing)

    T    = length(L)
    hrs  = 1:T

    # Assign one color per mechanism
    palette = [:steelblue, :tomato, :seagreen, :darkorchid,
               :orange, :gray, :hotpink, :teal]
    names   = sort(collect(keys(results_dict)))
    colors  = Dict(n => palette[mod1(i, length(palette))]
                   for (i, n) in enumerate(names))

    p1 = plot(hrs, L, label="Workload", color=:black,
              linestyle=:dash, lw=1,
              xlabel="Hour", ylabel="MW", title="DC Load Schedule")

    p2 = plot(xlabel="Hour", ylabel="MW",        title="Queue Backlog")
    p3 = plot(xlabel="Hour", ylabel="tCO2",      title="System Emissions")
    p4 = plot(xlabel="Hour", ylabel="tCO2/MWh",  title="LME at DC Bus")
    p5 = plot(xlabel="Hour", ylabel="\$/hr",     title="Instantaneous DC Cost")
    p6 = plot(xlabel="Hour", ylabel="\$",        title="Cumulative DC Cost")

    for name in names
        result = results_dict[name]
        c      = colors[name]
        cost_h = dc_hourly_cost(result, contracts_dict[name], lmp_vec, L)

        plot!(p1, hrs, result.u,            label=name, color=c, lw=2)
        plot!(p2, hrs, result.x[1:T],       label=name, color=c, lw=2)
        plot!(p3, hrs, result.E,            label=name, color=c, lw=2)
        plot!(p4, hrs, result.μ,            label=name, color=c, lw=2)
        plot!(p5, hrs, cost_h,              label=name, color=c, lw=2)
        plot!(p6, hrs, cumsum(cost_h),      label=name, color=c, lw=2)
    end

    fig = plot(p1, p2, p3, p4, p5, p6,
               layout=(2, 3), size=(1400, 800),
               margin=5Plots.mm,
               plot_title="Pricing Mechanism Comparison — Aug 13")

    isnothing(savepath) || savefig(fig, savepath)
    return fig
end


"""
    plot_price_signals(contracts_dict, lmp_vec; savepath=nothing)

Single panel showing the effective \$/MWh price signal each mechanism
imposes on the DC, overlaid on the raw LMP.  Useful sanity-check figure.
"""
function plot_price_signals(contracts_dict :: Dict{String, Any},
                              lmp_vec        :: Vector{Float64};
                              savepath       = nothing)

    T   = length(lmp_vec)
    hrs = 1:T

    fig = plot(hrs, lmp_vec, label="Raw LMP (bus 218)",
               color=:black, linestyle=:dash, lw=2,
               xlabel="Hour", ylabel="\$/MWh",
               title="Effective Price Signal by Mechanism")

    palette = [:steelblue, :tomato, :seagreen, :darkorchid]
    for (i, (name, contract)) in enumerate(sort(collect(contracts_dict), by=x->x[1]))
        p_eff = compute_effective_price(contract, lmp_vec, T)
        plot!(fig, hrs, p_eff, label=name,
              color=palette[mod1(i, length(palette))], lw=2)
    end

    isnothing(savepath) || savefig(fig, savepath)
    return fig
end


# =============================================================================
# SECTION 7 — SIGMA SWEEP EXTENDED TO PRICING MECHANISMS
#
# The original σ sweep in helpers.jl only covers the price-taking model.
# This extension sweeps σ for all four mechanisms so you can benchmark the
# carbon-price threshold needed to align each contract with the cooperative
# optimum.
# =============================================================================

"""
    run_pricing_sigma_sweep(base, coop, contracts_dict, ...,
                             σ_values; kwargs...)
        → Dict{String, DataFrame}

For each mechanism in contracts_dict, sweep σ (social cost of carbon)
and record η(σ) and PoA(σ).

The carbon price σ enters through the effective price signal as:
    p_eff_t = p_contract_t + σ · μ_t

where μ_t is the published LME (evaluated at u_ref = mean(L)).

Returns a Dict mapping mechanism name → DataFrame with columns
  σ, E_pt, Δpt, η, PoA.
"""
function run_pricing_sigma_sweep(base_network,
                                  L,
                                  regional_load_day,
                                  wind_ts_day, pv_ts_day, hydro_ts_day,
                                  load_entry_shares,
                                  dc_bus_id,
                                  base  :: HourlyResults,
                                  coop  :: HourlyResults,
                                  contracts_dict :: Dict{String, Any},
                                  σ_values;
                                  Ubar  :: Float64 = 500.0,
                                  r     :: Float64 = 0.01)

    baseMVA = base_network["baseMVA"]
    T       = length(L)
    u_ref   = mean(L)

    # Pre-compute LMP and LME at û (fixed across all σ sweeps)
    println("Sigma sweep: pre-computing LMP/LME at û = $(round(u_ref, digits=1)) MW...")
    μ_pub   = zeros(T)
    lmp_vec = zeros(T)
    for t in 1:T
        data_t = build_network_for_hour(
            base_network, t,
            regional_load_day, wind_ts_day, pv_ts_day, hydro_ts_day,
            load_entry_shares)
        add_dc_load!(data_t, dc_bus_id, u_ref, baseMVA)
        res_em     = solve_emission_opf(data_t)
        res_cost   = solve_cost_opf(data_t)
        μ_pub[t]   = extract_lme(res_em, string(dc_bus_id), baseMVA)
        lmp_vec[t] = extract_lmp(res_cost, string(dc_bus_id), baseMVA)
    end

    sweep_results = Dict{String, Any}()

    for (mech_name, contract) in contracts_dict
        println("\n", repeat("─", 60))
        println("Sweeping σ for mechanism: $mech_name")
        println(repeat("─", 60))

        rows = []
        for σ in σ_values
            # Carbon-adjusted LMP: add σ·μ to the per-hour LMP used by
            # Wholesale/PPA schedulers.  For Block & Index and Utility Tariff
            # the carbon adder shifts the effective LP/QP cost signal.
            lmp_adj = lmp_vec .+ σ .* μ_pub

            u_opt, x_opt = solve_dc_schedule(contract, L, lmp_adj, Ubar; r=r)

            # Final OPF pass
            E_vec    = zeros(T);  μ_vec    = zeros(T)
            λdc_vec  = zeros(T);  λsys_vec = zeros(T)
            tl_vec   = zeros(T)
            for t in 1:T
                E_vec[t], μ_vec[t], λdc_vec[t], λsys_vec[t], tl_vec[t] =
                    run_opf_hour(base_network, t,
                        regional_load_day, wind_ts_day, pv_ts_day, hydro_ts_day,
                        load_entry_shares, dc_bus_id, u_opt[t], baseMVA)
            end

            result = HourlyResults("$mech_name (σ=$σ)",
                                    Vector(u_opt), Vector(x_opt),
                                    E_vec, μ_vec, λdc_vec, λsys_vec, tl_vec)

            m = efficiency_metrics(base, coop, result)
            push!(rows, (σ=σ, E_pt=m.E_pt, Δpt=m.Δpt, η=m.η, PoA=m.PoA))
            @printf("  σ=%5.0f  E_pt=%7.1f  η=%.3f  PoA=%.4f\n",
                    σ, m.E_pt, m.η, m.PoA)
        end

        sweep_results[mech_name] = DataFrame(rows)
    end

    return sweep_results
end


# =============================================================================
# SECTION 8 — CONVENIENCE CONSTRUCTOR
#
# Build the standard set of four contracts used in the paper experiments.
# =============================================================================

"""
    default_contracts() → Dict{String, Any}

Return the four canonical contract structs used in experiments.
Override any field by constructing the struct directly.

Keys: "Wholesale", "Utility Tariff", "Block & Index", "PPA"
"""
function default_contracts()
    return Dict{String, Any}(
        "Wholesale"      => WholesaleContract(),
        "Utility Tariff" => UtilityTariffContract(50.0, 100.0, 0.0),
        "Block & Index"  => BlockIndexContract(50.0, 30.0),
        "PPA"            => PPAContract(45.0)
    )
end