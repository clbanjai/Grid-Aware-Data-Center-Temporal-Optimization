# =============================================================================
# load_data.jl
# =============================================================================

using PowerModels, CSV, DataFrames


# ---------------------------------------------------------------------------
# Output struct
# ---------------------------------------------------------------------------

"""
    NetworkData

Everything produced by load_data. Pass this to any downstream function
instead of carrying the individual variables around.

Fields:
  base_network        parsed PowerModels network dict (baseMVA attached)
  baseMVA             Float64 convenience accessor
  bus_df              bus.csv with share column added
  load_entry_shares   Dict{Int, Tuple{Int,Float64}} — load idx → (area, share)
  regional_load_day   regional load DataFrame filtered to the requested day
  wind_ts_day         wind  time-series filtered to the requested day
  pv_ts_day           PV    time-series filtered to the requested day
  hydro_ts_day        hydro time-series filtered to the requested day
  T                   number of hours in the filtered day
"""
struct NetworkData
    base_network      :: Dict{String, Any}
    baseMVA           :: Float64
    bus_df            :: DataFrame
    load_entry_shares :: Dict{Int, Tuple{Int, Float64}}
    regional_load_day :: DataFrame
    wind_ts_day       :: DataFrame
    pv_ts_day         :: DataFrame
    hydro_ts_day      :: DataFrame
    T                 :: Int
end


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

"""
    load_data(; network_file, load_file, wind_file, pv_file,
                hydro_file, bus_file, month, day)  →  NetworkData

Parse the RTS-GMLC network and load all time-series CSVs, filter to the
requested day, and pre-compute the nodal load shares used to distribute
regional load across individual buses.

Keyword arguments (all have defaults matching the notebook):
  network_file   path to the MATPOWER .m file         ("RTS_GMLC.m")
  load_file      regional load CSV                     ("DAY_AHEAD_regional_Load.csv")
  wind_file      wind generation CSV                   ("DAY_AHEAD_wind.csv")
  pv_file        PV generation CSV                     ("DAY_AHEAD_pv.csv")
  hydro_file     hydro generation CSV                  ("DAY_AHEAD_hydro.csv")
  bus_file       bus metadata CSV                      ("bus.csv")
  month          calendar month to filter              (8)
  day            calendar day to filter                (13)
"""
function load_data(;
    network_file :: String = "RTS_GMLC.m",
    load_file    :: String = "DAY_AHEAD_regional_Load.csv",
    wind_file    :: String = "DAY_AHEAD_wind.csv",
    pv_file      :: String = "DAY_AHEAD_pv.csv",
    hydro_file   :: String = "DAY_AHEAD_hydro.csv",
    bus_file     :: String = "bus.csv",
    month        :: Int    = 8,
    day          :: Int    = 13,
)

    # ── 1. Network ────────────────────────────────────────────────────────
    base_network = PowerModels.parse_file(network_file)
    baseMVA      = base_network["baseMVA"]
    println("Loaded network. baseMVA = $baseMVA")

    # ── 2. Time-series CSVs ───────────────────────────────────────────────
    regional_load = CSV.read(load_file,    DataFrame)
    wind_ts       = CSV.read(wind_file,    DataFrame)
    pv_ts         = CSV.read(pv_file,      DataFrame)
    hydro_ts      = CSV.read(hydro_file,   DataFrame)
    println("Loaded time series data.")

    # ── 3. Bus shares ─────────────────────────────────────────────────────
    bus_df = CSV.read(bus_file, DataFrame)

    region_totals = combine(
        groupby(bus_df, :Area),
        :"MW Load" => sum => :RegionTotal
    )
    bus_df = leftjoin(bus_df, region_totals, on = :Area)
    bus_df.share = bus_df[!, :"MW Load"] ./ bus_df.RegionTotal

    # load_entry_shares: load index → (area, fractional share of area total)
    # Built from the network's load dict cross-referenced with bus_df.
    # This is the same loop used in the multi-period OPF cell of the notebook.
    load_entry_info    = Dict{Int, Tuple{Int, Float64}}()
    region_totals_load = Dict{Int, Float64}()

    for (i_str, ld) in base_network["load"]
        bus_id = ld["load_bus"]
        pd_mw  = ld["pd"] * baseMVA

        row = bus_df[bus_df[!, "Bus ID"] .== bus_id, :]
        isempty(row) && continue

        area = Int(row.Area[1])
        idx  = parse(Int, i_str)

        load_entry_info[idx]       = (area, pd_mw)
        region_totals_load[area]   = get(region_totals_load, area, 0.0) + pd_mw
    end

    load_entry_shares = Dict{Int, Tuple{Int, Float64}}()
    for (idx, (area, pd_mw)) in load_entry_info
        load_entry_shares[idx] = (area, pd_mw / region_totals_load[area])
    end

    println("Load entries: $(length(load_entry_shares)) | " *
            "Regional base totals: $region_totals_load")

    # ── 4. Filter to requested day ────────────────────────────────────────
    day_filter(df) = df[(df.Month .== month) .& (df.Day .== day), :]

    regional_load_day = day_filter(regional_load)
    wind_ts_day       = day_filter(wind_ts)
    pv_ts_day         = day_filter(pv_ts)
    hydro_ts_day      = day_filter(hydro_ts)

    T = nrow(regional_load_day)
    println("Rows for $month/$day: $T")

    return NetworkData(
        base_network,
        baseMVA,
        bus_df,
        load_entry_shares,
        regional_load_day,
        wind_ts_day,
        pv_ts_day,
        hydro_ts_day,
        T,
    )
end