# =============================================================================
# ShareVaryingCovariance.jl
#
# For each target VRE energy share s ∈ {10%, 20%, 50%, 70%}, run hourly
# DC-OPF + LME sweeps over August and write one CSV per share with LMP and
# LME at every bus.
#
# Output per share:
#   bus_signals_share_<SS>.csv
#   columns: Day, Hour, lmp_<bus_id>..., lme_<bus_id>...
#
# Definition of the share (NREL/ReEDS convention):
#   s  =  annual VRE availability  /  annual electricity demand
#      =  α · ΣΣ R_t  /  ΣΣ L_t
#   where
#     ΣΣ R_t is the horizon-total upper-envelope availability of
#                 Wind + Solar + Hydro from the DAY_AHEAD_* CSVs (MW·h),
#     ΣΣ L_t is the horizon-total regional load over the same hours (MW·h).
#   Inverting:
#     α(s) = s · ΣΣ L_t / ΣΣ R_t.
#   This matches how ReEDS, the IEA, and the Levin et al. (2020) RTS-GMLC
#   pricing study label VRE penetration (generation-over-demand fraction),
#   rather than the earlier "availability over thermal-capacity × hours"
#   form which inflated the denominator and mis-stated the label.
#
# Scaling strategy (keeps feasibility):
#   - Conventional generators are left at their case-file pmax (full thermal
#     capacity remains available, so load is always serviceable).
#   - Wind / Solar / Hydro time-series pmax values are multiplied by the
#     horizon-constant factor α(s).  This preserves the temporal shape of
#     wind / PV / hydro and only rescales their magnitude.
#
# Realized vs. target share:
#   `s` is a target share on *availability*.  The realized share on
#   *dispatched* energy
#       s_real = Σ P_ren / Σ L
#   can differ because of curtailment, transmission congestion, and
#   thermal min-gen constraints.  We track and report both per sweep, so
#   plots can be labeled with the realized number that reviewers expect.
# =============================================================================

cd(@__DIR__)
include("Helpers.jl")
include("LoadData.jl")

using CSV, DataFrames, Printf, Statistics
using ElectricityEmissions, HiGHS
import Logging; Logging.disable_logging(Logging.Warn)
import Memento; Memento.setlevel!(PowerModels._LOGGER, "error")

# Max error messages printed per share (keeps the progress bar readable but
# still surfaces what went wrong if every hour fails).
const MAX_ERR_PRINTS = 1

"""
    remove_zero_capacity_gens!(data_t)

Delete generators whose active-power limits are both zero. `calculate_LMCE`
(and several PowerModels solvers) choke on degenerate zero-capacity units,
so we strip them before solving. Mirrors `temp.jl`.
"""
function remove_zero_capacity_gens!(data_t)
    to_delete = [id for (id, gen) in data_t["gen"]
                 if gen["pmax"] <= 0.0 && gen["pmin"] <= 0.0]
    for id in to_delete
        delete!(data_t["gen"], id)
    end
end

# ── Configuration ────────────────────────────────────────────────────────────
# Denser share grid: finer near the low end where the mix flips from thermal-
# dominated to VRE-dominated fastest.  Existing CSVs (10/20/50/70) are reused
# via the SKIP_EXISTING flag below, so re-running this script only computes
# the shares whose output file is missing.
const TARGET_SHARES = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
                       0.40, 0.50, 0.60, 0.70, 0.80]
const MONTH         = 8
const DAYS          = 1:31
const T             = 24
const SKIP_EXISTING = true   # set to false to force-regenerate every share

# ── Load base data once ──────────────────────────────────────────────────────
base_network = PowerModels.parse_file("RTS_GMLC.m")
PowerModels.standardize_cost_terms!(base_network, order=2)
assign_emission_rates!(base_network)
baseMVA = base_network["baseMVA"]

bus_df             = CSV.read("bus.csv",                      DataFrame)
regional_load_full = CSV.read("DAY_AHEAD_regional_Load.csv",  DataFrame)
wind_full          = CSV.read("DAY_AHEAD_wind.csv",           DataFrame)
pv_full            = CSV.read("DAY_AHEAD_pv.csv",             DataFrame)
hydro_full         = CSV.read("DAY_AHEAD_hydro.csv",          DataFrame)

load_shares = compute_load_shares(base_network, bus_df)
all_bus_ids = sort([parse(Int, k) for k in keys(base_network["bus"])])

# ── Generator classification ─────────────────────────────────────────────────
is_ts_renewable(g) = get(g, "fuel", "") in ("Wind", "Solar", "Hydro")

# Conventional capacity is retained as a *feasibility backstop*; its pmax is
# never modified.  Reported only for context — no longer enters α(s).
conv_cap_mw = sum(g["pmax"] * baseMVA
                  for (_, g) in base_network["gen"] if !is_ts_renewable(g))

# ── Horizon-total renewable availability from the raw time series (MW·h) ─────
function horizon_renewable_total_mw(days, T)
    total = 0.0
    for d in days
        for df in (wind_full, pv_full, hydro_full)
            sub = filter_day(df; month = MONTH, day = d)
            nrow(sub) == T || continue
            for c in propertynames(sub)
                c in (:Year, :Month, :Day, :Period) && continue
                total += sum(Float64.(sub[!, c]))
            end
        end
    end
    return total
end

# ── Horizon-total electricity demand from the regional load CSV (MW·h) ───────
# Regional load columns are the three RTS-GMLC area totals ("1","2","3"); the
# sum across areas at each hour is the system-wide load.
function horizon_total_load_mw(days, T)
    total = 0.0
    for d in days
        sub = filter_day(regional_load_full; month = MONTH, day = d)
        nrow(sub) == T || continue
        for c in propertynames(sub)
            c in (:Year, :Month, :Day, :Period) && continue
            total += sum(Float64.(sub[!, c]))
        end
    end
    return total
end

const R_BASE = horizon_renewable_total_mw(DAYS, T)
const L_TOT  = horizon_total_load_mw(DAYS, T)
const H      = length(DAYS) * T
alpha_for_share(s) = s * L_TOT / R_BASE

# Baseline (α = 1) availability share, i.e. what the native WWSIS-2 time
# series already deliver relative to demand.  For RTS-GMLC this is in the
# ballpark of 25–30% and sets a useful reference point for the sweep.
const S_BASE = R_BASE / L_TOT

@printf("Conventional capacity (feasibility backstop) = %.1f MW\n", conv_cap_mw)
@printf("Σ renewable availability R_base = %.1f MW·h over %d hours\n", R_BASE, H)
@printf("Σ electricity demand    L_tot   = %.1f MW·h over %d hours\n", L_TOT,  H)
@printf("Native (α = 1) availability share = %.1f%% of demand\n", 100 * S_BASE)

# ── Dispatch extraction from the cost OPF ────────────────────────────────────
# `compute_lmp` (Helpers.jl) solves a cost DC-OPF internally but only returns
# the LMP map.  We reproduce that solve locally so we can also read off the
# per-generator dispatch, which is needed for the realized-penetration metric.
function solve_cost_opf_with_dispatch(data_t)
    result = PowerModels.solve_dc_opf(
        data_t,
        optimizer_with_attributes(HiGHS.Optimizer,
            "output_flag" => false,
            "presolve"    => "off"),
        setting = Dict("output" => Dict("duals" => true))
    )
    status = string(result["termination_status"])
    if !(status in ["LOCALLY_SOLVED", "OPTIMAL"])
        return nothing
    end
    return result
end

function dispatched_totals(data_t, result)
    bMVA = data_t["baseMVA"]
    ren = 0.0
    ld  = 0.0
    for (g_str, gsol) in result["solution"]["gen"]
        pg = Float64(gsol["pg"]) * bMVA
        g  = data_t["gen"][g_str]
        if is_ts_renewable(g)
            ren += pg
        end
    end
    for (_, l) in data_t["load"]
        ld += Float64(l["pd"]) * bMVA
    end
    return ren, ld
end

# ── Main sweep ───────────────────────────────────────────────────────────────
function run_share_sweep()
    summaries = Vector{NamedTuple}()

    for share in TARGET_SHARES
        α = alpha_for_share(share)
        fname = @sprintf("bus_signals_share_%02d.csv", round(Int, share * 100))

        if SKIP_EXISTING && isfile(fname)
            @printf("\n=== Target availability share %.0f%%  →  α = %.4f  ===\n",
                    share * 100, α)
            @printf("  %s already exists, skipping.\n", fname)
            push!(summaries, (share = share, α = α,
                              realized_share = NaN,
                              curtailment    = NaN,
                              hours_solved   = 0,
                              status         = :skipped))
            continue
        end

        @printf("\n=== Target availability share %.0f%%  →  α = %.4f ===\n",
                share * 100, α)

        rows = Vector{NamedTuple}()
        err_count = 0

        # Horizon accumulators for realized penetration.
        ren_gen_mwh     = 0.0
        load_served_mwh = 0.0
        hours_solved    = 0

        for d in DAYS
            day_load  = filter_day(regional_load_full; month = MONTH, day = d)
            nrow(day_load) == T || continue
            wind_day  = filter_day(wind_full;  month = MONTH, day = d)
            pv_day    = filter_day(pv_full;    month = MONTH, day = d)
            hydro_day = filter_day(hydro_full; month = MONTH, day = d)

            print("Day $d: ")
            for t in 1:T
                data_t = build_network_for_hour(
                    base_network, t,
                    day_load, wind_day, pv_day, hydro_day,
                    load_shares,
                )

                # Apply share-targeting factor to time-series renewables only.
                for (_, g) in data_t["gen"]
                    if is_ts_renewable(g)
                        g["pmax"] = α * g["pmax"]
                    end
                end

                remove_zero_capacity_gens!(data_t)
                linearize_costs!(data_t)

                ok = true
                lmp_map    = Dict{String, Float64}()
                lme_by_bus = Dict{Int, Float64}()

                # Cost OPF: gives us LMPs *and* dispatch in a single solve.
                opf_result = nothing
                try
                    opf_result = solve_cost_opf_with_dispatch(data_t)
                    if opf_result === nothing
                        ok = false
                    else
                        for (bus_str, _) in opf_result["solution"]["bus"]
                            lmp_map[bus_str] = extract_lmp(opf_result, bus_str, baseMVA)
                        end
                    end
                catch e
                    ok = false
                    if err_count < MAX_ERR_PRINTS
                        err_count += 1
                        println("\n  [LMP error @ day=$d hr=$t] ", sprint(showerror, e))
                    end
                end

                try
                    lmce = calculate_LMCE(data_t,
                        optimizer_with_attributes(HiGHS.Optimizer,
                            "output_flag" => false,
                            "presolve"    => "off"))
                    for (i, nid) in enumerate(lmce.node_ids)
                        lme_by_bus[Int(nid)] = Float64(lmce.emissions_intensity[i])
                    end
                catch e
                    ok = false
                    if err_count < MAX_ERR_PRINTS
                        err_count += 1
                        println("\n  [LME error @ day=$d hr=$t] ", sprint(showerror, e))
                    end
                end

                if isempty(lmp_map) || isempty(lme_by_bus)
                    ok = false
                end

                # Accumulate realized-share totals only for hours where the
                # cost OPF actually solved; LME failures alone don't invalidate
                # the physical dispatch.
                if opf_result !== nothing
                    ren_t, load_t = dispatched_totals(data_t, opf_result)
                    ren_gen_mwh     += ren_t
                    load_served_mwh += load_t
                    hours_solved    += 1
                end

                entry = Dict{Symbol, Any}(:Day => d, :Hour => t)
                for b in all_bus_ids
                    bs = string(b)
                    entry[Symbol("lmp_$b")] = get(lmp_map, bs, NaN)
                    entry[Symbol("lme_$b")] = get(lme_by_bus, b, NaN)
                end
                push!(rows, NamedTuple(entry))
                print(ok ? "." : "x")
            end
            println()
        end

        df = DataFrame(rows)
        ordered = Symbol[:Day, :Hour]
        for b in all_bus_ids
            push!(ordered, Symbol("lmp_$b"))
            push!(ordered, Symbol("lme_$b"))
        end
        df = df[:, ordered]

        CSV.write(fname, df)

        realized = load_served_mwh > 0 ? ren_gen_mwh / load_served_mwh : NaN
        curtailed = α * R_BASE > 0 ? 1 - ren_gen_mwh / (α * R_BASE) : NaN

        @printf("Wrote %s  (%d rows × %d cols)\n", fname, nrow(df), ncol(df))
        @printf("  target availability share : %5.1f%%\n", 100 * share)
        @printf("  realized dispatch share   : %5.1f%%  (ΣP_ren / ΣL over %d solved hr)\n",
                100 * realized, hours_solved)
        @printf("  implied curtailment       : %5.1f%%  (1 − ΣP_ren / (α·R_base))\n",
                100 * curtailed)

        push!(summaries, (share = share, α = α,
                          realized_share = realized,
                          curtailment    = curtailed,
                          hours_solved   = hours_solved,
                          status         = :computed))
    end

    # ── Summary table across the whole sweep ────────────────────────────────
    println("\n=== Sweep summary ===")
    @printf("%-8s %-8s %-12s %-12s %-10s %-10s\n",
            "target", "α", "realized", "curtail", "hrs", "status")
    for s in summaries
        if s.status == :skipped
            @printf("%6.0f%% %8.4f %12s %12s %10s %-10s\n",
                    100 * s.share, s.α, "—", "—", "—", "skipped")
        else
            @printf("%6.0f%% %8.4f %11.1f%% %11.1f%% %10d %-10s\n",
                    100 * s.share, s.α, 100 * s.realized_share,
                    100 * s.curtailment, s.hours_solved, string(s.status))
        end
    end

    return summaries
end

run_share_sweep()
