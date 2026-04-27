cd(@__DIR__)
include("Helpers.jl")
include("LoadData.jl")

using ElectricityEmissions, HiGHS, Statistics, Printf, JLD2, CSV, DataFrames
import Logging; Logging.disable_logging(Logging.Warn)
import Memento
Memento.setlevel!(PowerModels._LOGGER, "error")

base_network = PowerModels.parse_file("RTS_GMLC.m")
PowerModels.standardize_cost_terms!(base_network, order=2)
assign_emission_rates!(base_network)
baseMVA = base_network["baseMVA"]

bus_df             = CSV.read("bus.csv", DataFrame)
regional_load_full = CSV.read("DAY_AHEAD_regional_Load.csv", DataFrame)
wind_full          = CSV.read("DAY_AHEAD_wind.csv", DataFrame)
pv_full            = CSV.read("DAY_AHEAD_pv.csv", DataFrame)
hydro_full         = CSV.read("DAY_AHEAD_hydro.csv", DataFrame)

function remove_zero_capacity_gens!(data_t)
    to_delete = [id for (id, gen) in data_t["gen"]
                 if gen["pmax"] <= 0.0 && gen["pmin"] <= 0.0]
    for id in to_delete; delete!(data_t["gen"], id); end
end

function lmce_at_bus(lmce::LMCE, bus_id::Int)
    idx = findfirst(==(bus_id), lmce.node_ids)
    isnothing(idx) && return NaN
    return Float64(lmce.emissions_intensity[idx])
end

TARGET_BUS    = "101"
TARGET_BUS_ID = 101
T             = 24
AUGUST_DAYS   = 1:31

rows = []

for d in AUGUST_DAYS
    # skip days with no data
    day_load = filter_day(regional_load_full, month=8, day=d)
    nrow(day_load) == T || continue

    regional_load_day = day_load
    wind_ts_day       = filter_day(wind_full,  month=8, day=d)
    pv_ts_day         = filter_day(pv_full,    month=8, day=d)
    hydro_ts_day      = filter_day(hydro_full, month=8, day=d)
    load_shares       = compute_load_shares(base_network, bus_df)
    assign_emission_rates!(base_network)

    print("Aug $d: ")

    for t in 1:T
        data_t = build_network_for_hour(
            base_network, t,
            regional_load_day, wind_ts_day, pv_ts_day, hydro_ts_day,
            load_shares
        )
        # remove_zero_capacity_gens!(data_t)
        linearize_costs!(data_t)

        # ── node load at bus 218 (MW) ──────────────────────────────────
        node_load_mw = sum(
            ld["pd"] * baseMVA
            for (_, ld) in data_t["load"]
            if ld["load_bus"] == TARGET_BUS_ID;
            init = 0.0
        )

        # ── system load (MW) ──────────────────────────────────────────
        system_load_mw = sum(
            ld["pd"] * baseMVA
            for (_, ld) in data_t["load"];
            init = 0.0
        )

        try
            # ── LME ───────────────────────────────────────────────────
            lmce    = calculate_LMCE(data_t,
                          optimizer_with_attributes(HiGHS.Optimizer,
                              "output_flag" => false,
                              "presolve"    => "off"))
            lme_val = lmce_at_bus(lmce, TARGET_BUS_ID)

            # ── LMP ───────────────────────────────────────────────────
            lmp_t   = compute_lmp(data_t)
            lmp_val = get(lmp_t, TARGET_BUS, NaN)

            # ── total system emissions (tCO2) ─────────────────────────
            result  = PowerModels.solve_dc_opf(
                          data_t,
                          optimizer_with_attributes(HiGHS.Optimizer,
                              "output_flag" => false),
                          setting = Dict("output" => Dict("duals" => true))
                      )
            total_emissions = sum(
                result["solution"]["gen"][g]["pg"] * baseMVA *
                get(data_t["gen"][g], "emissions", 0.0)
                for g in keys(data_t["gen"])
                if haskey(result["solution"]["gen"], g);
                init = 0.0
            )

            push!(rows, (
                day        = d,
                hour       = t,
                lmp        = lmp_val,
                lme        = lme_val,
                node_load  = node_load_mw,
                system_load = system_load_mw,
                total_emissions = total_emissions,
                status     = "ok"
            ))
            print(".")

        catch e
            push!(rows, (
                day        = d,
                hour       = t,
                lmp        = NaN,
                lme        = NaN,
                node_load  = node_load_mw,
                system_load = system_load_mw,
                total_emissions = NaN,
                status     = "error: " * string(e)[1:min(60,length(string(e)))]
            ))
            print("x")
        end
    end
    println()
end

df = DataFrame(rows)
CSV.write("2bus101_august.csv", df)

# ── quick summary ─────────────────────────────────────────────────────────
ok   = df[df.status .== "ok", :]
fail = nrow(df) - nrow(ok)
println("\nDone. $(nrow(ok)) hours solved, $fail skipped.")
println("CSV saved: bus218_august.csv")
@printf("Bus 218 — mean LMP: %.4f  mean LME: %.6f  corr(LMP,LME): %.4f\n",
        mean(ok.lmp), mean(ok.lme), cor(ok.lmp, ok.lme))