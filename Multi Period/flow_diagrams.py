from graphviz import Digraph

FONT = "Helvetica"

g = Digraph("dc_opf", format="png")

g.attr(
    dpi="300",
    rankdir="TB",
    fontname=FONT,
    fontsize="14",
    nodesep="0.6",
    ranksep="0.7"
)

g.attr("node", fontname=FONT, shape="box", style="rounded")

# ------------------------------------------------
# Decision variables (floating)
# ------------------------------------------------

g.node(
    "vars",
    "Decision variables\nPg  generator dispatch\nθ  voltage angles",
    style="rounded,dashed",
    color="gray40"
)

# ------------------------------------------------
# Inputs
# ------------------------------------------------

g.node("load", "Grid demand")
g.node("dc", "Data center load")
g.node("gen", "Generators")

# ------------------------------------------------
# DC OPF node with objective inside
# ------------------------------------------------

g.node(
    "opf",
    "DC OPF\n\nmin electricity cost",
    shape="circle",
    width="1.8",
    fixedsize="true",
    style="filled",
    fillcolor="gray85"
)

# ------------------------------------------------
# Outputs
# ------------------------------------------------

g.node(
    "signals",
    "Grid signals\nμ emissions\nλ price\nβ congestion"
)

# ------------------------------------------------
# Edges
# ------------------------------------------------

g.edge("load", "opf")
g.edge("dc", "opf")
g.edge("gen", "opf")

g.edge("vars", "opf", style="dashed")

g.edge("opf", "signals")

# ------------------------------------------------
# Render
# ------------------------------------------------

g.render("dc_opf_flow", view=False)

print("Generated: dc_opf_flow.png")
# =====================================================
# DATA CENTER SCHEDULER FLOW
# =====================================================



sched = Digraph("dc_scheduler", format="png")

sched.attr(
    dpi="300",
    rankdir="TB",
    fontname=FONT,
    fontsize="14",
    nodesep="0.6",
    ranksep="0.7"
)

sched.attr("node", fontname=FONT, shape="box", style="rounded")

# Decision variable (floating)
sched.node(
    "vars",
    "Decision variable\nu(t) compute power",
    style="rounded,dashed",
    color="gray40"
)

# Inputs
sched.node("jobs", "Incoming jobs\nL(t)")
sched.node("queue", "Queue\nx(t)")
sched.node("signals", "Grid signals\nmu  lambda  beta")

# Scheduler node
sched.node(
    "scheduler",
    "Job Scheduler\n\nmin cost + emissions",
    shape="circle",
    width="2",
    fixedsize="true",
    style="filled",
    fillcolor="gray85"
)

# Output
sched.node("power", "Data center load\nu(t)")

# Edges
sched.edge("jobs", "queue")
sched.edge("queue", "scheduler")
sched.edge("signals", "scheduler")

sched.edge("vars", "scheduler", style="dashed")

sched.edge("scheduler", "power")

# Render
sched.render("dc_scheduler_flow", view=False)

print("Generated: dc_scheduler_flow.png")