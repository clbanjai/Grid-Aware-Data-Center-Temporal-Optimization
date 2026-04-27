import re
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np

# ── 1. Parse .m file ──────────────────────────────────────────────────────────
def parse_mpc_section(text, section):
    pattern = rf'mpc\.{section}\s*=\s*\[(.*?)\];'
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        return []
    rows = []
    for line in match.group(1).strip().split('\n'):
        line = line.split('%')[0].strip()
        if line:
            try:
                rows.append([float(x) for x in line.split()])
            except ValueError:
                continue
    return rows

with open('RTS_GMLC.m', 'r') as f:
    raw = f.read()

buses  = parse_mpc_section(raw, 'bus')
branch = parse_mpc_section(raw, 'branch')
gen    = parse_mpc_section(raw, 'gen')

# ── 2. Build graph ────────────────────────────────────────────────────────────
# MATPOWER bus cols: [id, type, Pd, Qd, Gs, Bs, area, Vm, Va, baseKV, zone, Vmax, Vmin]
G = nx.Graph()
bus_info = {}
for row in buses:
    bid   = int(row[0])
    btype = int(row[1])   # 1=PQ, 2=PV, 3=slack
    load  = row[2]        # Pd MW
    area  = int(row[6])
    kv    = row[9]
    bus_info[bid] = {'type': btype, 'load': load, 'area': area, 'kv': kv}
    G.add_node(bid, **bus_info[bid])

gen_buses = set(int(row[0]) for row in gen)

for row in branch:
    fb, tb = int(row[0]), int(row[1])
    rating = row[5] if len(row) > 5 else 100  # MVA rating
    G.add_edge(fb, tb, rating=rating)

# ── 3. Layout ─────────────────────────────────────────────────────────────────
# RTS-GMLC has 3 areas arranged roughly left-center-right
# Use Kamada-Kawai then nudge by area for cleaner separation
pos = nx.kamada_kawai_layout(G, scale=2)

# Slightly separate the three areas
area_offset = {1: np.array([-0.6, 0.0]),
               2: np.array([0.0,  0.5]),
               3: np.array([0.6,  0.0])}
for node in G.nodes():
    a = G.nodes[node]['area']
    pos[node] = pos[node] + area_offset.get(a, np.array([0, 0]))

# ── 4. Visual mappings ────────────────────────────────────────────────────────
AREA_COLORS = {1: '#2196F3', 2: '#4CAF50', 3: '#FF5722'}   # blue / green / orange
SLACK_COLOR  = '#FFD600'
EDGE_COLOR   = '#546E7A'
BG_COLOR     = '#0F1923'
TEXT_COLOR   = '#ECEFF1'

node_colors, node_sizes, node_shapes_pq, node_shapes_gen = [], [], [], []

pq_nodes  = [n for n in G.nodes() if n not in gen_buses]
gen_nodes = [n for n in G.nodes() if n in gen_buses]

pq_colors  = [AREA_COLORS.get(G.nodes[n]['area'], '#90A4AE') for n in pq_nodes]
gen_colors = [SLACK_COLOR if G.nodes[n]['type'] == 3
              else AREA_COLORS.get(G.nodes[n]['area'], '#90A4AE')
              for n in gen_nodes]

pq_sizes  = [120 + G.nodes[n]['load'] * 0.8 for n in pq_nodes]
gen_sizes = [280 for n in gen_nodes]

# Edge widths by voltage level (baseKV of from-bus)
edge_widths = []
for u, v in G.edges():
    kv = max(G.nodes[u]['kv'], G.nodes[v]['kv'])
    edge_widths.append(2.5 if kv >= 230 else 1.2)

# ── 5. Draw ───────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 10))
fig.patch.set_facecolor(BG_COLOR)
ax.set_facecolor(BG_COLOR)

# Edges
nx.draw_networkx_edges(G, pos, ax=ax,
                       edge_color=EDGE_COLOR,
                       width=edge_widths,
                       alpha=0.6)

# PQ buses — circles
nx.draw_networkx_nodes(G, pos, ax=ax,
                       nodelist=pq_nodes,
                       node_color=pq_colors,
                       node_size=pq_sizes,
                       node_shape='o',
                       alpha=0.92)

# Generator buses — squares
nx.draw_networkx_nodes(G, pos, ax=ax,
                       nodelist=gen_nodes,
                       node_color=gen_colors,
                       node_size=gen_sizes,
                       node_shape='s',
                       alpha=0.95)

# Labels — only show bus IDs, small font
nx.draw_networkx_labels(G, pos, ax=ax,
                        font_size=5.5,
                        font_color=TEXT_COLOR,
                        font_family='monospace')

# ── 6. Legend ─────────────────────────────────────────────────────────────────
legend_elements = [
    mpatches.Patch(color=AREA_COLORS[1], label='Area 1'),
    mpatches.Patch(color=AREA_COLORS[2], label='Area 2'),
    mpatches.Patch(color=AREA_COLORS[3], label='Area 3'),
    mlines.Line2D([0], [0], marker='o', color='none', markerfacecolor='#90A4AE',
                  markersize=8, label='Load bus (PQ)'),
    mlines.Line2D([0], [0], marker='s', color='none', markerfacecolor='#90A4AE',
                  markersize=8, label='Generator bus (PV)'),
    mlines.Line2D([0], [0], marker='s', color='none', markerfacecolor=SLACK_COLOR,
                  markersize=8, label='Slack bus'),
    mlines.Line2D([0], [0], color=EDGE_COLOR, linewidth=2.5, label='≥230 kV'),
    mlines.Line2D([0], [0], color=EDGE_COLOR, linewidth=1.2, label='<230 kV'),
]

legend = ax.legend(handles=legend_elements,
                   loc='lower left',
                   framealpha=0.25,
                   facecolor='#1C2833',
                   edgecolor='#546E7A',
                   labelcolor=TEXT_COLOR,
                   fontsize=8,
                   title='Legend',
                   title_fontsize=9)
legend.get_title().set_color(TEXT_COLOR)

# ── 7. Title & annotations ────────────────────────────────────────────────────
ax.set_title('RTS-GMLC — IEEE Reliability Test System\n73-Bus, 3-Area Transmission Network',
             fontsize=13, color=TEXT_COLOR, pad=14, fontfamily='monospace')

# Area labels
for area, offset in area_offset.items():
    # find centroid of area nodes
    area_nodes = [n for n in G.nodes() if G.nodes[n]['area'] == area]
    xs = [pos[n][0] for n in area_nodes]
    ys = [pos[n][1] for n in area_nodes]
    cx, cy = np.mean(xs), np.mean(ys)
    ax.text(cx, cy + 0.55, f'Area {area}',
            ha='center', va='bottom',
            fontsize=9, color=AREA_COLORS[area],
            fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.3',
                      facecolor=BG_COLOR,
                      edgecolor=AREA_COLORS[area],
                      alpha=0.7))

# Stats annotation
n_buses = len(buses)
n_lines = len(branch)
n_gens  = len(gen)
stats   = f'{n_buses} buses  ·  {n_lines} branches  ·  {n_gens} generators'
ax.text(0.99, 0.01, stats,
        transform=ax.transAxes,
        ha='right', va='bottom',
        fontsize=7.5, color='#78909C',
        fontfamily='monospace')

ax.axis('off')
plt.tight_layout()
plt.savefig('rts_gmlc_network.png', dpi=180, bbox_inches='tight',
            facecolor=BG_COLOR)
print("Saved to rts_gmlc_network.png")
plt.show()