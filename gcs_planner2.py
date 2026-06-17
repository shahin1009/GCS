"""
Graph of Convex Sets (GCS) motion planning in 2D.

Pipeline:
  1. Define a 2D scene with polygonal obstacles, a start and a goal.
  2. Use IRIS (Iterative Regional Inflation by Semidefinite programming) to
     grow large convex, collision-free polytopes ("regions") seeded from
     points scattered through free space.
  3. Build a graph whose nodes are these convex regions, with an edge
     between any two regions whose polytopes overlap. Connect the start
     and goal to every region that contains them.
  4. Search a few short region-sequences (graph topologies) from start to
     goal, and for each one solve a convex (second-order cone) program that
     finds the shortest path of waypoints, one per region transition, each
     constrained to lie in the intersection of consecutive regions. Keep
     the best.

Note on scope: the GCS shortest-path framework of Marcucci et al. solves the
topology search (which regions/edges to use) and the continuous trajectory
jointly, as a single (mixed-integer) convex program, and typically
optimizes piecewise-Bezier curves rather than straight segments. Here the
two stages are split for clarity/tractability: a combinatorial search over
candidate region sequences, followed by a convex (SOCP) refinement of a
polyline through those regions. Every refined segment is guaranteed
collision-free because it lies entirely within one convex region.

Dependencies: numpy, scipy, matplotlib, networkx, cvxpy
    pip install numpy scipy matplotlib networkx cvxpy
"""

import numpy as np
import cvxpy as cp
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from scipy.spatial import HalfspaceIntersection, ConvexHull


# ============================================================
# 1. Scene definition
# ============================================================



# ============================================================
# 1. Scene definition
# ============================================================

BOUNDS = ((0.0, 10.0), (0.0, 10.0))  # (xmin, xmax), (ymin, ymax)

START = np.array([0.5, 0.5])
GOAL = np.array([6.5, 9.5])

np.random.seed(42)  
OBSTACLES = []
NUM_OBSTACLES = 30

for _ in range(NUM_OBSTACLES):
    cx = np.random.uniform(0.5, 9.5)
    cy = np.random.uniform(0.5, 9.5)
    
    # Keep obstacles a safe distance away from START and GOAL 
    # to ensure the IRIS algorithm can seed properly.
    if np.linalg.norm([cx - START[0], cy - START[1]]) < 1.0:
        continue
    if np.linalg.norm([cx - GOAL[0], cy - GOAL[1]]) < 1.0:
        continue
        
    # Define a small random square
    r = np.random.uniform(0.15, 0.35) # Size of the obstacle
    obs = np.array([
        [cx - r, cy - r],
        [cx + r, cy - r],
        [cx + r, cy + r],
        [cx - r, cy + r]
    ])
    OBSTACLES.append(obs)



# OBSTACLES = [
#     np.array([[2, 1], [4, 1], [4, 4], [2, 4]]),          # square
#     np.array([[6, 2], [8, 2], [8, 5], [6, 5]]),          # square
#     np.array([[1, 6], [3, 6], [3, 9], [1, 9]]),          # square
#     np.array([[5, 5.5], [7, 6.5], [9, 5.5], [8, 9], [5, 9]]),  # pentagon
# ]

# OBSTACLES = [
#     np.array([[3, 3], [7, 3], [7, 4], [3, 4]]),  # Bottom wall
#     np.array([[6, 4], [7, 4], [7, 7], [6, 7]]),  # Right wall (the trap base)
#     np.array([[3, 6], [7, 6], [7, 7], [3, 7]]),  # Top wall
# ]

# OBSTACLES = [
#     np.array([[0, 2], [6, 2], [6, 3], [0, 3]]),
#     np.array([[4, 5], [10, 5], [10, 6], [4, 6]]),
#     np.array([[0, 8], [6, 8], [6, 9], [0, 9]]),
# ]


# ============================================================
# 2. IRIS algorithm
# ============================================================

def bounding_box_halfspaces(bounds):
    (xmin, xmax), (ymin, ymax) = bounds
    A = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
    b = np.array([xmax, -xmin, ymax, -ymin], dtype=float)
    return A, b


def closest_point_on_polygon(C, d, vertices):
    """Closest point to d, in the metric ||C^{-1}(x-d)||, on a convex polygon."""
    n = vertices.shape[0]
    lam = cp.Variable(n, nonneg=True)
    x = vertices.T @ lam
    Cinv = np.linalg.inv(C)
    obj = cp.Minimize(cp.sum_squares(Cinv @ (x - d)))
    constraints = [cp.sum(lam) == 1]
    prob = cp.Problem(obj, constraints)
    prob.solve(solver=cp.CLARABEL)
    return x.value


def separating_hyperplane(C, d, x_star):
    """Hyperplane a^T x <= b separating ellipsoid {Cu+d : ||u||<=1} from x_star."""
    Cinv = np.linalg.inv(C)
    y = Cinv @ (x_star - d)
    norm_y = np.linalg.norm(y)
    if norm_y < 1e-9:
        return None
    
    a = (Cinv @ Cinv) @ (x_star - d) / norm_y
    b = a @ x_star 
    
    return a, b


def maximum_volume_ellipse(A, b):
    """Largest ellipsoid {Cu+d : ||u||<=1} inscribed in {x : Ax <= b}."""
    n = A.shape[1]
    C = cp.Variable((n, n), PSD=True)
    d = cp.Variable(n)
    constraints = []
    for i in range(A.shape[0]):
        constraints.append(cp.norm(C @ A[i, :]) + A[i, :] @ d <= b[i])
    prob = cp.Problem(cp.Maximize(cp.log_det(C)), constraints)
    prob.solve(solver=cp.CLARABEL)
    return C.value, d.value



def ccw(A, B, C):
    """Utility for line segment intersection: checks if A, B, C are counter-clockwise."""
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

def segments_intersect(A, B, C, D):
    """Returns True if line segment AB intersects line segment CD."""
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

def is_occluded(d, x_star, target_obs_idx, obstacles):
    """
    Raycast from center `d` to the closest point `x_star`.
    If the ray hits an edge of another obstacle, the target is occluded.
    """
    for i, obs in enumerate(obstacles):
        if i == target_obs_idx:
            continue
            
        n_verts = len(obs)
        for j in range(n_verts):
            C_pt = obs[j]
            D_pt = obs[(j + 1) % n_verts]
            
            # If our ray (d -> x_star) crosses an obstacle edge (C_pt -> D_pt), it is shadowed.
            if segments_intersect(d, x_star, C_pt, D_pt):
                return True
                
    return False

def iris(seed, obstacles, bounds, init_radius=0.2, max_iters=6, tol=1e-3):
    """Grow a convex, obstacle-free polytope around `seed` with raycast culling."""
    d = seed.astype(float)
    C = init_radius * np.eye(2)

    A_bounds, b_bounds = bounding_box_halfspaces(bounds)

    prev_logdet = -np.inf
    A, b = A_bounds, b_bounds
    for _ in range(max_iters):
        # --- separating hyperplanes against each obstacle ---
        A_obs, b_obs = [], []
        
        for i, obs in enumerate(obstacles):
            x_star = closest_point_on_polygon(C, d, obs)
            
            # --- NEW: Raycasting / Line-of-sight check ---
            if is_occluded(d, x_star, i, obstacles):
                continue # Skip this obstacle, it's shadowed by another one!
                
            hp = separating_hyperplane(C, d, x_star)
            if hp is None:
                continue
            a_i, b_i = hp
            A_obs.append(a_i)
            b_obs.append(b_i)

        if A_obs:
            A = np.vstack([A_bounds, np.array(A_obs)])
            b = np.concatenate([b_bounds, np.array(b_obs)])
        else:
            A, b = A_bounds, b_bounds

        # --- max-volume inscribed ellipse ---
        C_new, d_new = maximum_volume_ellipse(A, b)
        logdet = np.log(np.linalg.det(C_new))

        C, d = C_new, d_new
        if abs(logdet - prev_logdet) < tol:
            break
        prev_logdet = logdet

    return A, b, C, d

# ============================================================
# 3. Seeding & helper geometry
# ============================================================

def point_in_obstacle(p, obstacles):
    return any(MplPath(obs).contains_point(p) for obs in obstacles)


def point_in_polytope(p, A, b, tol=1e-6):
    return np.all(A @ p <= b + tol)


def generate_seeds(bounds, obstacles, spacing=2.0):
    (xmin, xmax), (ymin, ymax) = bounds
    xs = np.arange(xmin + spacing / 2, xmax, spacing)
    ys = np.arange(ymin + spacing / 2, ymax, spacing)
    seeds = []
    for x in xs:
        for y in ys:
            p = np.array([x, y])
            if not point_in_obstacle(p, obstacles):
                seeds.append(p)
    return seeds


def polytope_vertices(A, b, interior_point):
    """Vertices (in CCW order) of the polytope {x: Ax<=b}, for plotting."""
    halfspaces = np.hstack([A, -b.reshape(-1, 1)])
    hs = HalfspaceIntersection(halfspaces, interior_point)
    pts = hs.intersections
    hull = ConvexHull(pts)
    return pts[hull.vertices]


# ============================================================
# 4. Graph of convex sets
# ============================================================

def regions_intersect(region_i, region_j):
    A1, b1, _, _ = region_i
    A2, b2, _, _ = region_j
    x = cp.Variable(2)
    prob = cp.Problem(cp.Minimize(0), [A1 @ x <= b1, A2 @ x <= b2])
    prob.solve(solver=cp.CLARABEL)
    return prob.status == cp.OPTIMAL


def build_graph(regions, start, goal):
    G = nx.Graph()
    n = len(regions)
    for i in range(n):
        G.add_node(i)

    for i in range(n):
        for j in range(i + 1, n):
            if regions_intersect(regions[i], regions[j]):
                ci, cj = regions[i][3], regions[j][3]
                G.add_edge(i, j, weight=np.linalg.norm(ci - cj))

    G.add_node("start")
    G.add_node("goal")
    for i in range(n):
        A, b, C, d = regions[i]
        if point_in_polytope(start, A, b):
            G.add_edge("start", i, weight=np.linalg.norm(start - d))
        if point_in_polytope(goal, A, b):
            G.add_edge("goal", i, weight=np.linalg.norm(goal - d))

    return G


# ============================================================
# 5. Convex optimization for the shortest path
# ============================================================

def optimize_path(start, goal, region_path, regions):
    """Given a sequence of region indices, find waypoints minimizing length.

    One waypoint is introduced per transition between consecutive regions,
    constrained to lie in the intersection of both regions. The first
    point is `start`, the last is `goal`.
    """
    n = len(region_path)
    transition_vars = [cp.Variable(2) for _ in range(n - 1)]

    constraints = []
    for i in range(n - 1):
        A1, b1, _, _ = regions[region_path[i]]
        A2, b2, _, _ = regions[region_path[i + 1]]
        t = transition_vars[i]
        constraints += [A1 @ t <= b1, A2 @ t <= b2]

    points = [start] + transition_vars + [goal]
    cost = sum(cp.norm(points[k + 1] - points[k]) for k in range(len(points) - 1))

    prob = cp.Problem(cp.Minimize(cost), constraints)
    prob.solve(solver=cp.CLARABEL)

    path = [start] + [v.value for v in transition_vars] + [goal]
    return np.array(path), prob.value




print("Generating seed points and growing IRIS regions...")
seeds = generate_seeds(BOUNDS, OBSTACLES, spacing=2.2)
seeds += [START, GOAL]

regions = []
for s in seeds:
    if point_in_obstacle(s, OBSTACLES):
        continue
    region = iris(s, OBSTACLES, BOUNDS)
    regions.append(region)
print(f"Grew {len(regions)} convex regions from {len(seeds)} seeds.")

print("Building graph of convex sets...")
G = build_graph(regions, START, GOAL)
print(f"Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

print("Searching for candidate region sequences (start -> goal)...")
path_generator = nx.shortest_simple_paths(G, "start", "goal", weight="weight")

best_path, best_length, best_region_path = None, np.inf, None
for k, node_path in enumerate(path_generator):
    if k >= 2: 
        break
    region_path = [n for n in node_path if isinstance(n, int)]
    path, length = optimize_path(START, GOAL, region_path, regions)
    print(f"  candidate {k}: regions {region_path} -> length {length:.3f}")
    if length < best_length:
        best_path, best_length, best_region_path = path, length, region_path

path, length, region_path = best_path, best_length, best_region_path
print(f"Chosen region sequence: {region_path}")
print(f"Path length: {length:.3f}")

# ---- plotting ----
fig, ax = plt.subplots(figsize=(8, 8))

for obs in OBSTACLES:
    ax.fill(obs[:, 0], obs[:, 1], color="0.3", zorder=3)

for region in regions:
    A, b, C, d = region
    try:
        verts = polytope_vertices(A, b, d)
        ax.fill(verts[:, 0], verts[:, 1], alpha=0.25, edgecolor="k",
                linewidth=0.5, zorder=1)
    except Exception as e:
        print("Could not plot a region:", e)

for i in region_path:
    A, b, C, d = regions[i]
    verts = polytope_vertices(A, b, d)
    ax.fill(verts[:, 0], verts[:, 1], alpha=0.35, color="tab:blue",
            edgecolor="navy", linewidth=1.5, zorder=2)

ax.plot(path[:, 0], path[:, 1], "-o", color="red", linewidth=2,
        markersize=5, zorder=4, label="GCS path")
ax.plot(*START, "g*", markersize=18, zorder=5, label="start")
ax.plot(*GOAL, "b*", markersize=18, zorder=5, label="goal")

ax.set_xlim(BOUNDS[0])
ax.set_ylim(BOUNDS[1])
ax.set_aspect("equal")
ax.set_title("Graph of Convex Sets: IRIS regions + shortest convex path")
ax.legend(loc="lower right")

fig.tight_layout()
out_path = "gcs_planner_output.png"
fig.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")

