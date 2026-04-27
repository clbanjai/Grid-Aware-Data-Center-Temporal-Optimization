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

T           = 24
AUGUST_DAYS = 1:31

# ── collect all bus IDs from the network ─────────────────────────────────
all_bus_ids = sort([parse(Int, k) for k in keys(base_network["bus"])])
println("Found $(length(all_bus_ids)) buses: $(first(all_bus_ids)) … $(last(all_bus_ids))")

# Storage: bus_id => vectors of (lmp, lme) across solved hours
bus_lmp = Dict(b => Float64[] for b in all_bus_ids)
bus_lme = Dict(b => Float64[] for b in all_bus_ids)

# ── main loop: one OPF + LMCE solve per hour, extract all buses ──────────
for d in AUGUST_DAYS
    day_load = filter_day(regional_load_full, month=8, day=d)
    nrow(day_load) == T || continue

    regional_load_day = day_load
    wind_ts_day       = filter_day(wind_full,  month=8, day=d)
    pv_ts_day         = filter_day(pv_full,    month=8, day=d)
    hydro_ts_day      = filter_day(hydro_full, month=8, day=d)
    load_shares       = compute_load_shares(base_network, bus_df)
    assign_emission_rates!(base_network)
    renewables = 0
    total_gen = 0

    
    # break
# end
    print("Aug $d: ")
    # println("wind_ts_day : $wind_ts_day |  pv_ts_day: $pv_ts_day | hydro_ts_day: $hydro_ts_day")
    for t in 1:T
        data_t = build_network_for_hour(
            base_network, t,
            regional_load_day, wind_ts_day, pv_ts_day, hydro_ts_day,
            load_shares
        )
        linearize_costs!(data_t)
        # println("Computing grid at time $t and day $d")
        # println(keys(data_t["gen"]["32"]))
        # renewables = 0
        # total_gen = 0
        # for (_, gen) in data_t["gen"]
        #     if gen["emissions"]==0
        #         renewables+=gen["pmax"]
        #     end
        #     total_gen+=gen["pmax"]
        # end
        # println(renewables)
        # println(total_gen)
        # print("Renewable share: ")
        # println(renewables/total_gen*100)
#         break



#     end
#     break
# end
        try
            # ── single LMCE solve → all buses ─────────────────────────
            lmce = calculate_LMCE(data_t,
                       optimizer_with_attributes(HiGHS.Optimizer,
                           "output_flag" => false,
                           "presolve"    => "off"))

            # ── single LMP solve → all buses ──────────────────────────
            lmp_t = compute_lmp(data_t)   # Dict: bus_id_str => lmp_value

            # ── store per-bus values ───────────────────────────────────
            for b in all_bus_ids
                b_str = string(b)

                lmp_val = get(lmp_t, b_str, NaN)

                lme_idx = findfirst(==(b), lmce.node_ids)
                lme_val = isnothing(lme_idx) ? NaN : Float64(lmce.emissions_intensity[lme_idx])

                if !isnan(lmp_val) && !isnan(lme_val)
                    push!(bus_lmp[b], lmp_val)
                    push!(bus_lme[b], lme_val)
                end
            end

            print(".")

        catch e
            print("x")
        end
    end
    println()
end

# ── aggregate per-bus statistics into output DataFrame ───────────────────
cov_rows = []

for b in all_bus_ids
    lmps = bus_lmp[b]
    lmes = bus_lme[b]
    n    = length(lmps)

    if n >= 2
        push!(cov_rows, (
            bus_id      = b,
            n_hours     = n,
            mean_lmp    = mean(lmps),
            mean_lme    = mean(lmes),
            std_lmp     = std(lmps),
            std_lme     = std(lmes),
            cov_lmp_lme = cov(lmps, lmes),
            corr_lmp_lme = cor(lmps, lmes),
        ))
    else
        push!(cov_rows, (
            bus_id      = b,
            n_hours     = n,
            mean_lmp    = NaN,
            mean_lme    = NaN,
            std_lmp     = NaN,
            std_lme     = NaN,
            cov_lmp_lme = NaN,
            corr_lmp_lme = NaN,
        ))
    end
end

cov_df = DataFrame(cov_rows)
CSV.write("bus_covariances_august.csv", cov_df)

# ── summary ───────────────────────────────────────────────────────────────
valid = cov_df[.!isnan.(cov_df.corr_lmp_lme), :]
println("\nDone. $(nrow(valid))/$(nrow(cov_df)) buses with valid covariance.")
println("CSV saved: bus_covariances_august.csv")
@printf("Network-wide mean corr(LMP, LME): %.4f\n", mean(valid.corr_lmp_lme))
@printf("Most  positive corr: bus %d  (%.4f)\n",
        valid.bus_id[argmax(valid.corr_lmp_lme)], maximum(valid.corr_lmp_lme))
@printf("Most  negative corr: bus %d  (%.4f)\n",
        valid.bus_id[argmin(valid.corr_lmp_lme)], minimum(valid.corr_lmp_lme))