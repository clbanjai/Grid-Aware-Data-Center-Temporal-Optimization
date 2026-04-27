# =============================================================================
# run_experiments.jl
# =============================================================================

using PowerModels, JuMP, Ipopt, HiGHS
using Statistics, CSV, DataFrames, Plots, Printf, JLD2
import Logging; Logging.disable_logging(Logging.Warn)


mkpath("results")

const DC_BUS = 218
const UBAR   = 500.0


# =============================================================================
# SECTION 1 — LOAD DATA
# =============================================================================

nd = load_data()

L = load_dc_workload("GoogleClusteData_CPU_Data_Hourly_1.csv", UBAR, nd.T)

@printf("Workload: T=%d h  total=%.1f MWh  peak=%.1f MW (h%d)  min=%.1f MW\n",
        nd.T, sum(L), maximum(L), argmax(L), minimum(L))

# Positional args that run_pricing_experiment expects, unpacked from NetworkData
_net_args = (
    nd.base_network, L,
    nd.regional_load_day, nd.wind_ts_day, nd.pv_ts_day, nd.hydro_ts_day,
    nd.load_entry_shares,
    DC_BUS, UBAR,
)


# =============================================================================
# SECTION 2 — DEFINE CONTRACTS
# =============================================================================

contracts = default_contracts()
# To override defaults, replace above with e.g.:
# contracts = Dict{String,Any}(
#     "Wholesale"      => WholesaleContract(),
#     "Utility Tariff" => UtilityTariffContract(75.0, 55.0, 35.0),
#     "Block & Index"  => BlockIndexContract(50.0, 0.3),
#     "PPA"            => PPAContract(45.0),
# )


# =============================================================================
# SECTION 3 — RUN EACH PRICING EXPERIMENT
# =============================================================================

results = Dict{String, HourlyResults}()

for (name, contract) in sort(collect(contracts), by = x -> x[1])
    println("\n", repeat("=", 60))
    println("CONTRACT: $name")
    println(repeat("=", 60))

    results[name] = run_pricing_experiment(contract, _net_args...; label=name)

    jldsave("results/$(replace(name, " " => "_", "&" => "and")).jld2";
            result = results[name])
    println("Saved results/$name")
end


# =============================================================================
# SECTION 4 — COST & EMISSIONS SUMMARY TABLE
# =============================================================================

# lmp_dc is stored on every HourlyResults from the final OPF pass
lmp_vec = results[first(sort(collect(keys(results))))].lmp_dc

dc_cost_comparison(results, contracts, lmp_vec, L)


# =============================================================================
# SECTION 5 — PLOTS
# =============================================================================

T   = nd.T
hrs = 1:T

palette = Dict(
    "Wholesale"      => :steelblue,
    "Utility Tariff" => :tomato,
    "Block & Index"  => :seagreen,
    "PPA"            => :darkorchid,
)

# -- 5a: Effective price signal overlay ---------------------------------------
fig_prices = plot_price_signals(contracts, lmp_vec)
savefig(fig_prices, "results/price_signals.png")
println("Saved results/price_signals.png")
display(fig_prices)

# -- 5b: Per-mechanism 6-panel figure -----------------------------------------
for (name, res) in sort(collect(results), by = x -> x[1])
    contract = contracts[name]
    cost_h   = dc_hourly_cost(res, contract, lmp_vec, L)
    p_eff    = compute_effective_price(contract, lmp_vec, T)
    c        = get(palette, name, :gray)

    p1 = plot(hrs, L,     label="Workload", color=:black,
              linestyle=:dash, lw=1,
              xlabel="Hour", ylabel="MW",       title="DC Load  (u_t = L_t, no flex)")
    plot!(p1, hrs, res.u, label="u_t",      color=c, lw=2)

    p2 = plot(hrs, p_eff,   label="p_eff",   color=c,      lw=2,
              xlabel="Hour", ylabel="\$/MWh", title="Effective Price Signal")
    plot!(p2, hrs, lmp_vec, label="Raw LMP", color=:black, linestyle=:dash, lw=1)

    p3 = bar(hrs, res.E,    label="Emissions", color=c, alpha=0.8,
             xlabel="Hour", ylabel="tCO2",     title="System Emissions")

    p4 = plot(hrs, res.mu,   label="LME mu_t",  color=:darkorange, lw=2,
              xlabel="Hour", ylabel="tCO2/MWh", title="Locational Marginal Emission")

    p5 = plot(hrs, cost_h,         label="Hourly cost",     color=c, lw=2,
              xlabel="Hour",       ylabel="\$/hr",           title="DC Hourly Cost")

    p6 = plot(hrs, cumsum(cost_h), label="Cumulative cost", color=c, lw=2,
              xlabel="Hour",       ylabel="\$",              title="DC Cumulative Cost")

    fig = plot(p1, p2, p3, p4, p5, p6,
               layout=(2, 3), size=(1400, 800),
               margin=5Plots.mm,
               plot_title=name)

    fname = "results/$(replace(name, " " => "_", "&" => "and")).png"
    savefig(fig, fname)
    println("Saved $fname")
    display(fig)
end

# -- 5c: All-mechanism comparison ---------------------------------------------
names_sorted = sort(collect(keys(results)))

cmp_load = plot(hrs, L, label="Workload", color=:black,
                linestyle=:dash, lw=1,
                xlabel="Hour", ylabel="MW",       title="DC Load (u_t = L_t)")
cmp_p    = plot(hrs, lmp_vec, label="Raw LMP",    color=:black,
                linestyle=:dash, lw=1,
                xlabel="Hour", ylabel="\$/MWh",   title="Effective Price")
cmp_e    = plot(xlabel="Hour", ylabel="tCO2",     title="System Emissions")
cmp_mu   = plot(xlabel="Hour", ylabel="tCO2/MWh", title="LME at DC Bus")
cmp_cost = plot(xlabel="Hour", ylabel="\$/hr",    title="Hourly DC Cost")
cmp_cum  = plot(xlabel="Hour", ylabel="\$",       title="Cumulative DC Cost")

for name in names_sorted
    res      = results[name]
    contract = contracts[name]
    c        = get(palette, name, :gray)
    cost_h   = dc_hourly_cost(res, contract, lmp_vec, L)
    p_eff    = compute_effective_price(contract, lmp_vec, T)

    plot!(cmp_load, hrs, res.u,          label=name, color=c, lw=2)
    plot!(cmp_p,    hrs, p_eff,          label=name, color=c, lw=2)
    plot!(cmp_e,    hrs, res.E,          label=name, color=c, lw=2)
    plot!(cmp_mu,   hrs, res.mu,         label=name, color=c, lw=2)
    plot!(cmp_cost, hrs, cost_h,         label=name, color=c, lw=2)
    plot!(cmp_cum,  hrs, cumsum(cost_h), label=name, color=c, lw=2)
end

fig_cmp = plot(cmp_load, cmp_p, cmp_e, cmp_mu, cmp_cost, cmp_cum,
               layout=(2, 3), size=(1400, 800),
               margin=5Plots.mm,
               plot_title="Pricing Mechanism Comparison -- Aug 13")

savefig(fig_cmp, "results/comparison.png")
println("Saved results/comparison.png")
display(fig_cmp)