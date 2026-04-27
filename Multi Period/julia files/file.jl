using Pkg

# 1. Activate the local project directory (where your .jl files are)
# If you don't have a Project.toml there, this just uses the global env.
Pkg.activate(".") 

# 2. Add the required dependencies listed in your script
Pkg.add(["PowerModels", "JuMP", "Ipopt", "HiGHS", "CSV", "DataFrames", "Plots"])

# 3. Explicitly build the solvers to trigger the artifact download
Pkg.build("Ipopt")
Pkg.build("HiGHS")

# 4. Now try to include your helper file
include("Helpers.jl")