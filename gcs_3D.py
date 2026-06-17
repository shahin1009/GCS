"""
Graph of Convex Sets (GCS) motion planning extended to 3D.
"""

import numpy as np
import cvxpy as cp
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import HalfspaceIntersection, ConvexHull, Delaunay

# ============================================================
# 1. Scene definition (3D)
# ============================================================

BOUNDS = ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0))  # (xmin, xmax), (ymin, ymax), (zmin, zmax)

START = np.array([0.5, 0.5, 0.5])
GOAL = np.array([9.5, 9.5, 9.5])

# np.random.seed(42)  
OBSTACLES = []
NUM_OBSTACLES = 5

for _ in range(NUM_OBSTACLES):
    cx = np.random.uniform(1.0, 9.0)
    cy = np.random.uniform(1.0, 9.0)
    cz = np.random.uniform(1.0, 9.0)
    
    if np.linalg.norm([cx - START[0], cy - START[1], cz - START[2]]) < 1.5:
        continue
    if np.linalg.norm([cx - GOAL[0], cy - GOAL[1], cz - GOAL[2]]) < 1.5:
        continue
        
    # Define a small random 3D box (represented by its 8 vertices)
    r = np.random.uniform(0.5, 1.75) 
    obs = np.array([
        [cx - r, cy - r, cz - r], [cx + r, cy - r, cz - r],
        [cx + r, cy + r, cz - r], [cx - r, cy + r, cz - r],
        [cx - r, cy - r, cz + r], [cx + r, cy - r, cz + r],
        [cx + r, cy + r, cz + r], [cx - r, cy + r, cz + r]
    ])
    OBSTACLES.append(obs)

# Precompute Delaunay triangulations for faster collision checking in 3D
OBS_DELAUNAYS = [Delaunay(obs) for obs in OBSTACLES]


# ============================================================
# 2. IRIS algorithm (N-Dimensional logic)
# ============================================================

def bounding_box_halfspaces(bounds):
    (xmin, xmax), (ymin, ymax), (zmin, zmax) = bounds
    A = np.array([
        [1, 0, 0], [-1, 0, 0], 
        [0, 1, 0], [0, -1, 0], 
        [0, 0, 1], [0, 0, -1]
    ], dtype=float)
    b = np.array([xmax, -xmin, ymax, -ymin, zmax, -zmin], dtype=float)
    return A, b

def closest_point_on_polyhedron(C, d, vertices):
    """Closest point to d, in the metric ||C^{-1}(x-d)||, on a convex polyhedron."""
    n_verts, n_dim = vertices.shape
    lam = cp.Variable(n_verts, nonneg=True)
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
    n_dim = A.shape[1]
    C = cp.Variable((n_dim, n_dim), PSD=True)
    d = cp.Variable(n_dim)
    constraints = []
    for i in range(A.shape[0]):
        constraints.append(cp.norm(C @ A[i, :]) + A[i, :] @ d <= b[i])
    prob = cp.Problem(cp.Maximize(cp.log_det(C)), constraints)
    prob.solve(solver=cp.CLARABEL)
    return C.value, d.value

def iris(seed, obstacles, bounds, init_radius=0.2, max_iters=5, tol=1e-3):
    """Grow a convex, obstacle-free polytope around `seed`."""
    n_dim = len(seed)
    d = seed.astype(float)
    C = init_radius * np.eye(n_dim)

    A_bounds, b_bounds = bounding_box_halfspaces(bounds)

    prev_logdet = -np.inf
    A, b = A_bounds, b_bounds
    for _ in range(max_iters):
        A_obs, b_obs = [], []
        for obs in obstacles:
            x_star = closest_point_on_polyhedron(C, d, obs)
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

        C_new, d_new = maximum_volume_ellipse(A, b)
        logdet = np.log(np.linalg.det(C_new))

        C, d = C_new, d_new
        if abs(logdet - prev_logdet) < tol:
            break
        prev_logdet = logdet

    return A, b, C, d

# ============================================================
# 3. Seeding & helper geometry (3D)
# ============================================================

def point_in_obstacle(p):
    return any(d.find_simplex(p) >= 0 for d in OBS_DELAUNAYS)

def point_in_polytope(p, A, b, tol=1e-6):
    return np.all(A @ p <= b + tol)

def generate_seeds(bounds, spacing=3.0):
    (xmin, xmax), (ymin, ymax), (zmin, zmax) = bounds
    xs = np.arange(xmin + spacing / 2, xmax, spacing)
    ys = np.arange(ymin + spacing / 2, ymax, spacing)
    zs = np.arange(zmin + spacing / 2, zmax, spacing)
    seeds = []
    for x in xs:
        for y in ys:
            for z in zs:
                p = np.array([x, y, z])
                if not point_in_obstacle(p):
                    seeds.append(p)
    return seeds

def get_polytope_faces(A, b, interior_point):
    """Returns the 3D faces (lists of vertices) for plotting a polytope."""
    halfspaces = np.hstack([A, -b.reshape(-1, 1)])
    hs = HalfspaceIntersection(halfspaces, interior_point)
    pts = hs.intersections
    hull = ConvexHull(pts)
    return [pts[s] for s in hull.simplices]

# ============================================================
# 4. Graph of convex sets
# ============================================================

def regions_intersect(region_i, region_j):
    A1, b1, _, _ = region_i
    A2, b2, _, _ = region_j
    n_dim = A1.shape[1]
    x = cp.Variable(n_dim)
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
    n = len(region_path)
    n_dim = len(start)
    transition_vars = [cp.Variable(n_dim) for _ in range(n - 1)]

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

# ============================================================
# Main Execution Pipeline
# ============================================================

if __name__ == "__main__":
    print("Generating seed points and growing IRIS regions...")
    seeds = generate_seeds(BOUNDS, spacing=2)
    seeds += [START, GOAL]

    regions = []
    for s in seeds:
        if point_in_obstacle(s):
            continue
        region = iris(s, OBSTACLES, BOUNDS)
        regions.append(region)
    print(f"Grew {len(regions)} convex regions from {len(seeds)} valid seeds.")

    print("Building graph of convex sets...")
    G = build_graph(regions, START, GOAL)
    print(f"Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

    print("Searching for candidate region sequences (start -> goal)...")
    try:
        path_generator = nx.shortest_simple_paths(G, "start", "goal", weight="weight")
    except nx.NetworkXNoPath:
        print("No path found! Try increasing seed density.")
        exit()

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

    # ============================================================
    # 6. Plotting (3D)
    # ============================================================
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot obstacles
    for obs in OBSTACLES:
        hull = ConvexHull(obs)
        faces = [obs[s] for s in hull.simplices]
        ax.add_collection3d(Poly3DCollection(faces, facecolors='0.3', alpha=0.6, edgecolors='k', linewidths=0.5))

    # Plot the active regions forming the path
    for i in region_path:
        A, b, C, d = regions[i]
        try:
            faces = get_polytope_faces(A, b, d)
            ax.add_collection3d(Poly3DCollection(faces, facecolors='tab:blue', alpha=0.15, edgecolors='navy', linewidths=1))
        except Exception as e:
            print("Could not plot an active region face:", e)

    # Plot the path waypoints and lines
    ax.plot(path[:, 0], path[:, 1], path[:, 2], "-o", color="red", linewidth=2.5, markersize=5, label="GCS path")
    ax.plot([START[0]], [START[1]], [START[2]], "g*", markersize=12, label="start")
    ax.plot([GOAL[0]], [GOAL[1]], [GOAL[2]], "b*", markersize=12, label="goal")

    ax.set_xlim(BOUNDS[0])
    ax.set_ylim(BOUNDS[1])
    ax.set_zlim(BOUNDS[2])
    ax.set_box_aspect([1, 1, 1])
    ax.set_title("Graph of Convex Sets (3D): IRIS regions + shortest convex path")
    ax.legend(loc="upper left")

    plt.tight_layout()
    out_path = "gcs_planner_3d_output.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")
    plt.show()