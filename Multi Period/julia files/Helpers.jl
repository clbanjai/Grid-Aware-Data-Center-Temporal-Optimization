# =============================================================================
# helpers.jl
#
# RESEARCH GOAL
# -------------
# Quantify how much CO2 a price-taking data center (DC) avoids through
# temporal load shifting on the RTS-GMLC 73-bus network, and how that
# compares to the theoretical maximum achievable under full coordination.
#
# Central question: at what social cost of carbon σ does a self-interested
# DC, responding to locational marginal emission (LME) signals published by
# the ISO, recover α of the cooperative emission reduction?
#
# THREE MODELS
# ------------
# 1. Baseline          u_t = L_t at every hour.  No shifting.  Anchor.
#
# 2. Cooperative       Social planner minimises ΣE_t directly.
#    Optimum           Theoretical ceiling.  Not a realistic market outcome.
#                      Implemented via: linearise E_t(u) at n points → LP.
#
# 3. Price-Taking      DC minimises own cost taking grid signals as fixed:
#    Equilibrium         min Σ_t [ π u_t + σ μ_t u_t + r x_t ]
#                      μ_t   = LME at DC bus (tCO2/MWh)     ← from ISO
#                      Signals fixed at û_t = mean(L) (price-taking).
#
# EFFICIENCY METRICS
# ------------------
# Δcoop = E_base − E_coop          cooperative potential
# η(σ)  = (E_base − E_pt(σ)) / Δcoop   fraction recovered
# PoA(σ) = E_pt(σ) / E_coop        price of anarchy
# σ*    = inf{σ : η(σ) ≥ α}        carbon price threshold (α=0.5 default)
#
# LME COMPUTATION (Lindberg et al. 2021, eq. 5-6, Remark 1)
# -----------------------------------------------------------
# λ_CO2 = g · B  where B = last |G| rows, first |N| cols of A⁻¹ (LP basis).
# Equivalently (Remark 1): solve OPF with emission objective g^T P_g;
# the dual variables on nodal balance ARE the nodal LMEs.
# One extra OPF solve per hour at the operating point.  Exact, not FD.
#
# NETWORK / DATA
# --------------
# RTS-GMLC, 73 buses, 120 branches, 158 generators.
# August 13 (24-hour horizon).  DC at bus 218, capacity 500 MW.
# =============================================================================
cd(@__DIR__)

using PowerModels, JuMP, Ipopt, HiGHS
using Statistics, LinearAlgebra
using CSV, DataFrames, Plots, Printf
import Logging
Logging.disable_logging(Logging.Warn)


# =============================================================================
# SECTION 1 — DATA LOADING AND NETWORK SETUP
# =============================================================================

"""
    filter_day(df; month=8, day=13)

Filter a time-series DataFrame to a single day.
"""
function filter_day(df; month=8, day=13)
    return df[(df.Month .== month) .& (df.Day .== day), :]
end


"""
    assign_emission_rates!(network)

Attach CO2 emission rates (tCO2/MWh) to every generator in-place.
Rates by fuel type: Wind/Solar/Hydro → 0.0, Gas → 0.4, Coal → 0.9,
other → 0.5 (conservative default for Nuclear/Oil/Unknown).
"""
function assign_emission_rates!(network)
    for (_, gen) in network["gen"]
        fuel = get(gen, "fuel", "")
        gen["emissions"] =
            fuel in ["Wind", "Solar", "Hydro", "Nuclear", "Sync_Cond"] ? 0.0 :
            fuel in ["Gas", "NG"]                                       ? 0.4 :
            fuel == "Coal"                                              ? 0.9 :
            fuel == "Oil"                                               ? 0.65 :
            fuel == "Storage"                                           ? 0.0 : 0.5
    end
end

"""
    compute_load_shares(network, bus_df) → Dict{Int, Tuple{Int,Float64}}

For each load entry in the network, compute its area and fractional share
of that area's total base-case load.  Used to scale regional hourly load
data to individual buses proportionally.

Returns: load_index → (area, share)
"""
function compute_load_shares(network, bus_df)
    baseMVA = network["baseMVA"]

    # Collect raw MW and area for each load entry
    load_info    = Dict{Int, Tuple{Int, Float64}}()   # idx → (area, pd_mw)
    area_totals  = Dict{Int, Float64}()                # area → total_mw

    for (i_str, ld) in network["load"]
        bus_id = ld["load_bus"]
        pd_mw  = ld["pd"] * baseMVA
        row    = bus_df[bus_df[!, "Bus ID"] .== bus_id, :]
        isempty(row) && continue
        area   = Int(row.Area[1])
        idx    = parse(Int, i_str)
        load_info[idx]    = (area, pd_mw)
        area_totals[area] = get(area_totals, area, 0.0) + pd_mw
    end

    # Convert to fractional shares
    load_shares = Dict{Int, Tuple{Int, Float64}}()
    for (idx, (area, pd_mw)) in load_info
        load_shares[idx] = (area, pd_mw / area_totals[area])
    end
    return load_shares
end


"""
    load_dc_workload(filepath, capacity_mw, T) → Vector{Float64}

Load CPU utilisation trace from CSV and scale to MW.
Returns a vector of length T.
"""
function load_dc_workload(filepath, capacity_mw, T)
    df  = CSV.read(filepath, DataFrame)
    cpu = df.cpu_load[1:T]
    return capacity_mw .* cpu
end


# =============================================================================
# SECTION 2 — NETWORK CONSTRUCTION PER HOUR
# =============================================================================

"""
    build_network_for_hour(base_network, t, regional_load_day,
                           wind_ts_day, pv_ts_day, hydro_ts_day,
                           load_entry_shares) → data_t

Deep-copy the base network and scale loads and renewable generation
to their hour-t values.

Load scaling: for each load entry, the base-case pd is replaced by
  pd_new = (area_total_t / area_total_base) × pd_base
where area_total_t comes from the regional load time series.

Renewable scaling: generator pmax is replaced by the hour-t value
from the corresponding time series (wind, PV, hydro), keyed by
`gen["name"]` (RTS-GMLC names such as `317_WIND_1`, matching DAY_AHEAD CSV
headers).  If the time series value is missing or zero, pmax is set to zero.
"""
function build_network_for_hour(base_network, t,
                                regional_load_day,
                                wind_ts_day, pv_ts_day, hydro_ts_day,
                                load_entry_shares)
    data_t  = deepcopy(base_network)
    baseMVA = data_t["baseMVA"]

    # ── Scale loads ────────────────────────────────────────────────────────
    # Row corresponding to hour t
    row_t = regional_load_day[regional_load_day.Period .== t, :][1, :]

    area_load_t = Dict{Int, Float64}()

    # Columns "1","2","3" correspond to RTS-GMLC load areas
    for area in 1:3
        area_load_t[area] = Float64(row_t[Symbol(area)])
    end

    for (i_str, ld) in data_t["load"]
        idx = parse(Int, i_str)
        haskey(load_entry_shares, idx) || continue
        area, share = load_entry_shares[idx]
        haskey(area_load_t, area)      || continue
        ld["pd"] = share * area_load_t[area] / baseMVA
    end

    # ── Scale renewable generation ─────────────────────────────────────────
    for (i_str, gen) in data_t["gen"]
        fuel = get(gen, "fuel", "")
        ts_row = nothing
        if fuel == "Wind"
            ts_row = wind_ts_day
        elseif fuel == "Solar"
            ts_row = pv_ts_day
        elseif fuel == "Hydro"
            ts_row = hydro_ts_day
        end
        isnothing(ts_row) && continue

        # DAY_AHEAD_*.csv columns match RTS-GMLC mpc.gen_name strings (e.g. "317_WIND_1").
        # PowerModels `source_id` is an InfrastructureModels ref like ["gen", 155], not the CSV name.
        ts_name = get(gen, "name", nothing)
        if isnothing(ts_name) || ts_name == ""
            sid = get(gen, "source_id", nothing)
            ts_name = sid isa AbstractString ? sid : nothing
        end
        isnothing(ts_name) && continue

        col = Symbol(ts_name)
        sub = ts_row[ts_row.Period .== t, :]
        nrow(sub) == 1 || continue
        row_t = sub[1, :]
        if hasproperty(ts_row, col)
            new_max = Float64(row_t[col]) / baseMVA
            gen["pmax"] = max(new_max, 0.0)
        else
            gen["pmax"] = 0.0
        end
    end

    return data_t
end


"""
    add_dc_load!(data_t, dc_bus_id, u_mw, baseMVA)

Inject u_mw (MW) of DC load at dc_bus_id by incrementing all load
entries attached to that bus.  Mutates data_t in place.
"""
function add_dc_load!(data_t, dc_bus_id, u_mw, baseMVA)
    for (_, ld) in data_t["load"]
        if ld["load_bus"] == dc_bus_id
            ld["pd"] += u_mw / baseMVA
        end
    end
end


# =============================================================================
# SECTION 3 — OPF SOLVERS
# =============================================================================

"""
    solve_cost_opf(data_t) → result

Standard DC OPF minimising generation cost c^T P_g.
Duals are requested so LMPs can be extracted from the solution.
"""
function solve_cost_opf(data_t)
    return PowerModels.solve_dc_opf(
        data_t,
        optimizer_with_attributes(Ipopt.Optimizer,
            "print_level" => 0, "sb" => "yes"),
        setting = Dict("output" => Dict("duals" => true))
    )
end


"""
    solve_emission_opf(data_t) → result

DC OPF with the emission objective g^T P_g instead of cost.
All network constraints are identical to the cost OPF.

The dual variables on the nodal balance constraints of this
problem equal the locational marginal emissions (LMEs):
    μ_k = ∂(Σ_g e_g P_g) / ∂P^d_k  at the optimal basis.

This is Lindberg et al. (2021) Remark 1: the LME at each bus
can be read as the nodal dual of an emission-minimising OPF.
Exact (no finite differences), one extra solve per hour.
"""
function solve_emission_opf(data_t)
    data_em = deepcopy(data_t)
    baseMVA = data_em["baseMVA"]
    for (_, gen) in data_em["gen"]
        e = get(gen, "emissions", 0.0)
        # rewrite cost as single linear term in per-unit power
        gen["cost"]  = [0.0, e * baseMVA, 0.0]
        gen["ncost"] = 3
        gen["model"] = 2
    end
    return PowerModels.solve_dc_opf(
        data_em,
        optimizer_with_attributes(HiGHS.Optimizer, "output_flag" => false),
        setting = Dict("output" => Dict("duals" => true))
    )
end

# =============================================================================
# SECTION 4 — SIGNAL EXTRACTION
# =============================================================================

"""
    extract_total_emissions(result, data_t, baseMVA) → Float64

Total system emissions E_t = Σ_g e_g P_g (tCO2) from cost OPF solution.
"""
function extract_total_emissions(result, data_t, baseMVA)
    E = 0.0
    for (g_str, gen_sol) in result["solution"]["gen"]
        pg   = gen_sol["pg"] * baseMVA
        rate = get(data_t["gen"][g_str], "emissions_rate",
                   get(data_t["gen"][g_str], "emissions", 0.0))
        E   += pg * rate
    end
    return E
end


"""
    extract_lme(result_em, bus_id_str, baseMVA) → Float64

Locational marginal emission μ_k (tCO2/MWh) at bus bus_id_str,
read from the dual variable of the nodal balance constraint in an
emission-minimising OPF (result_em = solve_emission_opf(data_t)).

Analytically: μ_k = g^T B e_k  where B is the LP basis sensitivity
matrix (Lindberg et al. 2021, eq. 5–6).  Reading the dual is exact
and equivalent; no perturbation needed.
"""
function extract_lme(result_em, bus_id_str, baseMVA)
    return -get(result_em["solution"]["bus"][bus_id_str],
                "lam_kcl_r", 0.0) / baseMVA
end


"""
    extract_lmp(result, bus_id_str, baseMVA) → Float64

Nodal LMP λ_k (\$/MWh) from the cost OPF dual.
"""
function extract_lmp(result, bus_id_str, baseMVA)
    return -get(result["solution"]["bus"][bus_id_str],
                "lam_kcl_r", 0.0) / baseMVA
end


# =============================================================================
# SECTION 3b — LMCE via KKT matrix inversion (Lindberg et al. 2021)
#
# Replaces the dual-based solve_emission_opf approach entirely.
# Solves the cost OPF once, assembles the KKT basis matrix A analytically,
# inverts it, and reads off emission sensitivities.
#
# A is (Nb + Ng) × (Nb + Ng):
#   [ B_dc   | -Cg  ]   ← Nb nodal balance rows
#   [ Cg^T   |  D   ]   ← Ng generator KKT rows
#
# where B_dc = PTDF-weighted susceptance matrix (Nb×Nb)
#       Cg   = generator incidence matrix (Nb×Ng)
#       D    = diagonal of marginal costs for interior generators,
#              large penalty M for generators at their bounds
#
# B = A⁻¹[Nb+1:end, 1:Nb]  ← generator response to nodal injections
# LME_k = Σ_g  e_g · B[g,k]
# =============================================================================

function build_kkt_matrix(data_t, result)
    baseMVA = data_t["baseMVA"]
    bus_ids = sort(collect(keys(data_t["bus"])),    by=x->parse(Int,x))
    gen_ids = sort(collect(keys(data_t["gen"])),    by=x->parse(Int,x))
    br_ids  = sort(collect(keys(data_t["branch"])), by=x->parse(Int,x))

    # find the reference (slack) bus
    ref_bus_str = ""
    for (b_str, b) in data_t["bus"]
        if b["bus_type"] == 3
            ref_bus_str = b_str
            break
        end
    end

    # build bus list WITHOUT the reference bus
    free_bus_ids = filter(b -> b != ref_bus_str, bus_ids)
    Nb = length(free_bus_ids)   # reduced system
    Ng = length(gen_ids)

    bus_idx = Dict(b => i for (i,b) in enumerate(free_bus_ids))
    gen_idx = Dict(g => i for (i,g) in enumerate(gen_ids))

    # ── B_dc (Nb × Nb) — reduced, ref bus excluded ────────────────────────
    B_dc = zeros(Nb, Nb)
    for br_str in br_ids
        br = data_t["branch"][br_str]
        br["br_status"] == 0 && continue
        from = string(br["f_bus"])
        to   = string(br["t_bus"])
        b    = 1.0 / br["br_x"]
        # contributions only from free buses
        if haskey(bus_idx, from)
            B_dc[bus_idx[from], bus_idx[from]] += b
        end
        if haskey(bus_idx, to)
            B_dc[bus_idx[to], bus_idx[to]] += b
        end
        if haskey(bus_idx, from) && haskey(bus_idx, to)
            i, j = bus_idx[from], bus_idx[to]
            B_dc[i,j] -= b
            B_dc[j,i] -= b
        end
    end

    # ── Cg (Nb × Ng) — only rows for free buses ───────────────────────────
    Cg = zeros(Nb, Ng)
    for (g_str, gen) in data_t["gen"]
        bus_str = string(gen["gen_bus"])
        (!haskey(bus_idx, bus_str) || !haskey(gen_idx, g_str)) && continue
        Cg[bus_idx[bus_str], gen_idx[g_str]] = 1.0
    end

    # ── D (Ng × Ng) ───────────────────────────────────────────────────────
    M = 1e6
    D = zeros(Ng, Ng)
    for g_str in gen_ids
        gen = data_t["gen"][g_str]
        !haskey(result["solution"]["gen"], g_str) && continue
        pg_pu   = result["solution"]["gen"][g_str]["pg"]
        pmin_pu = gen["pmin"]
        pmax_pu = gen["pmax"]
        j       = gen_idx[g_str]
        interior = pg_pu > pmin_pu + 1e-4 && pg_pu < pmax_pu - 1e-4
        D[j,j]   = interior ? gen["cost"][end-1] : M
    end

    # ── Assemble and invert ───────────────────────────────────────────────
    A = [B_dc  -Cg;
         Cg'    D ]

    return A, gen_ids, free_bus_ids, ref_bus_str
end


function compute_lme(data_t)
    baseMVA = data_t["baseMVA"]

    result = PowerModels.solve_dc_opf(
        data_t,
        optimizer_with_attributes(HiGHS.Optimizer,
            "output_flag" => false,
            "presolve"    => "off"),
        setting = Dict("output" => Dict("duals" => true))
    )

    status = string(result["termination_status"])
    if !(status in ["LOCALLY_SOLVED", "OPTIMAL"])
        @warn "OPF did not converge: $status"
        return Dict{String,Float64}()
    end

    A, gen_ids, free_bus_ids, ref_bus_str = build_kkt_matrix(data_t, result)

    Nb = length(free_bus_ids)
    Ng = length(gen_ids)

    A_inv = inv(A)

    # B = last Ng rows, first Nb cols
    B = A_inv[Nb+1:end, 1:Nb]

    # weight by emission rates
    for (j, g_str) in enumerate(gen_ids)
        e = get(data_t["gen"][g_str], "emissions", 0.0)
        B[j, :] .*= e
    end

    bus_lme = vec(sum(B, dims=1))

    # free buses get computed LME; ref bus gets zero (slack, sets price)
    lme_map = Dict(free_bus_ids[k] => bus_lme[k] for k in 1:Nb)
    lme_map[ref_bus_str] = 0.0

    return lme_map
end

function compute_lmp(data_t)
    baseMVA = data_t["baseMVA"]
    result  = solve_cost_opf(data_t)
    LMP_map = Dict{String, Float64}()
    for (bus_str, _) in result["solution"]["bus"]
        LMP_map[bus_str] = extract_lmp(result, bus_str, baseMVA)
    end
return LMP_map
end


"""
    linearize_costs!(network)

Convert any piecewise-linear (model=1) generator cost to a single linear
term (model=2) by taking the slope of the most expensive segment.
calculate_LMCE asserts no duplicate costs, so all gens must be model=2.
"""
function linearize_costs!(network)
    for (id, gen) in network["gen"]
        if get(gen, "model", 2) == 1
            pts = gen["cost"]
            n   = gen["ncost"]
            slopes = Float64[]
            for k in 1:n-1
                x1 = pts[2k - 1];  y1 = pts[2k]
                x2 = pts[2k + 1];  y2 = pts[2k + 2]
                dx = x2 - x1
                dx > 1e-10 && push!(slopes, (y2 - y1) / dx)
            end
            slope = isempty(slopes) ? 1.0 : maximum(slopes)
            gen["model"] = 2
            gen["ncost"] = 2
            gen["cost"]  = [slope, 0.0]
        end
    end

    # After converting all gens, add unique jitter per bus to break duplicates.
    # calculate_LMCE asserts _no_duplicate_costs_at_bus — even tiny differences satisfy it.
    by_bus = Dict{Int, Vector{String}}()
    for (id, gen) in network["gen"]
        bus = gen["gen_bus"]
        push!(get!(by_bus, bus, String[]), id)
    end

    for (bus, ids) in by_bus
        for (rank, id) in enumerate(sort(ids, by=x->parse(Int,x)))
            network["gen"][id]["cost"][1] += rank * 1e-6
        end
    end
end
# =============================================================================
# WORKLOAD — loaded once on include
# =============================================================================
const L = load_dc_workload("GoogleClusteData_CPU_Data_Hourly_1.csv", 500.0, 24)