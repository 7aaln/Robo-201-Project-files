import matplotlib.pyplot as plt
import numpy as np
import random
import math
import csv
import time


MAP_WIDTH = 12
MAP_HEIGHT = 10
CELL_SIZE = 0.05
STEP_SIZE = 0.50
MAX_ITERATIONS = 5000
GOAL_THRESHOLD = 0.25
RADIUS = 0.15
SAFE = 0.05
INFLATION = RADIUS + SAFE

MAX_STEP = 0.50
MIN_STEP = 0.10
GOAL_BIAS = 0.10


def rect(grid, left_m, bottom_m, right_m, top_m, value=1):
    """Fill a rectangle whose coordinates are measured in metres."""
    first_column = int(round(left_m / CELL_SIZE))
    last_column = int(round(right_m / CELL_SIZE))
    first_row = int(round(bottom_m / CELL_SIZE))
    last_row = int(round(top_m / CELL_SIZE))
    grid[first_row:last_row, first_column:last_column] = value


def circle(grid, center_x, center_y, radius, value=1):
    """Fill a circle given in metres."""
    ys, xs = np.mgrid[0:grid.shape[0], 0:grid.shape[1]]
    cell_x = (xs + 0.5) * CELL_SIZE
    cell_y = (ys + 0.5) * CELL_SIZE
    grid[(cell_x - center_x)**2 + (cell_y - center_y)**2 <= radius**2] = value


def build_map():
    """Return the occupancy grid."""
    column_count = int(MAP_WIDTH / CELL_SIZE)
    row_count = int(MAP_HEIGHT / CELL_SIZE)
    grid = np.zeros((row_count, column_count), dtype=np.int8)
    wall_thickness = 0.05

    # Outer walls
    rect(grid, 0, 0, MAP_WIDTH, wall_thickness)
    rect(grid, 0, MAP_HEIGHT-wall_thickness, MAP_WIDTH, MAP_HEIGHT)
    rect(grid, 0, 0, wall_thickness, MAP_HEIGHT)
    rect(grid, MAP_WIDTH-wall_thickness, 0, MAP_WIDTH, MAP_HEIGHT)

    # Horizontal corridor walls
    rect(grid, 0, 4.5, 2.2, 4.5+wall_thickness)
    rect(grid, 3, 4.5, 8, 4.5+wall_thickness)
    rect(grid, 8.8, 4.5, 10, 4.5+wall_thickness)

    rect(grid, 0, 6.5, 2.2, 6.5+wall_thickness)
    rect(grid, 3, 6.5, 6.8, 6.5+wall_thickness)
    rect(grid, 7.6, 6.5, 9.9, 6.5+wall_thickness)
    rect(grid, 10.7, 6.5, MAP_WIDTH, 6.5+wall_thickness)

    # Room dividers
    rect(grid, 5, 0, 5+wall_thickness, 2)
    rect(grid, 5, 2.8, 5+wall_thickness, 4.5)
    rect(grid, 5, 6.5, 5+wall_thickness, 7.5)
    rect(grid, 5, 8.3, 5+wall_thickness, MAP_HEIGHT)

    rect(grid, 10, 0, 10+wall_thickness, 1.5)
    rect(grid, 10, 2.3, 10+wall_thickness, 4.5)

    # Furniture
    rect(grid, 2.6, 0.6, 4.3, 1.2)
    rect(grid, 0.7, 1.4, 1.2, 3.4)
    rect(grid, 0.7, 7.5, 1.2, 9.3)

    circle(grid, 3.7, 9.0, 0.4)
    circle(grid, 6, 3.5, 0.4)

    rect(grid, 7.0, 0.6, 9.0, 1.1)
    rect(grid, 8.4, 2.2, 9.2, 3.2)
    rect(grid, 7.0, 8.2, 7.8, 8.9)
    rect(grid, 10.9, 7.4, 11.3, 8.7)

    return grid


# BASIC RRT

def get_distance(node1, node2):
    x1, y1 = node1
    x2, y2 = node2
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)


def get_nearest_node(tree, random_node):
    min_dist = float("inf")
    nearest_node = None

    for node in tree:
        dist = get_distance(node, random_node)
        if dist < min_dist:
            min_dist = dist
            nearest_node = node

    return nearest_node


def steer(node1, node2, step_size=STEP_SIZE):
    x1, y1 = node1
    x2, y2 = node2
    theta = math.atan2(y2 - y1, x2 - x1)
    distance = get_distance(node1, node2)

    if distance <= step_size:
        return node2

    new_x = x1 + step_size * math.cos(theta)
    new_y = y1 + step_size * math.sin(theta)
    return new_x, new_y


def extract_path(parents, goal_node):
    path = []
    node = goal_node

    while node is not None:
        path.append(node)
        node = parents[node]

    path.reverse()
    return path


def basic_rrt(start_node, goal_node, map_width, map_height,
              is_free, is_edge_free, seed=None):
    rng = random.Random(seed)

    tree = [start_node]
    parents = {start_node: None}
    sample_attempts = 0
    collision_checks = 0

    for _ in range(MAX_ITERATIONS):
        # Every sample attempt counts as an iteration.
        sample_attempts += 1

        random_node = (
            rng.uniform(0, map_width),
            rng.uniform(0, map_height)
        )

        collision_checks += 1
        if not is_free(random_node):
            continue

        nearest_node = get_nearest_node(tree, random_node)
        new_node = steer(nearest_node, random_node)

        collision_checks += 1
        if not is_edge_free(nearest_node, new_node):
            continue

        if new_node in parents:
            continue

        tree.append(new_node)
        parents[new_node] = nearest_node

        if get_distance(new_node, goal_node) <= GOAL_THRESHOLD:
            collision_checks += 1

            if is_edge_free(new_node, goal_node):
                # Avoid making the exact goal its own parent.
                if new_node != goal_node:
                    if goal_node not in parents:
                        tree.append(goal_node)
                    parents[goal_node] = new_node

                path = extract_path(parents, goal_node)

                return {
                    "success": True,
                    "path": path,
                    "tree": tree,
                    "parents": parents,
                    "sample_attempts": sample_attempts,
                    "collision_checks": collision_checks,
                    "tree_nodes": len(tree)
                }

    return {
        "success": False,
        "path": None,
        "tree": tree,
        "parents": parents,
        "sample_attempts": sample_attempts,
        "collision_checks": collision_checks,
        "tree_nodes": len(tree)
    }


# MODIFIED RRT

def get_clearance(node, inflated_map):
    x, y = node

    # Search within 1 m; larger clearance still gives the maximum step.
    search_cells = int(1.0 / CELL_SIZE) + 1
    center_column = int(x / CELL_SIZE)
    center_row = int(y / CELL_SIZE)
    row_count, column_count = inflated_map.shape

    first_column = max(center_column - search_cells, 0)
    last_column = min(center_column + search_cells + 1, column_count)
    first_row = max(center_row - search_cells, 0)
    last_row = min(center_row + search_cells + 1, row_count)

    # Get the row and column of each blocked cell in this nearby square.
    blocked_rows, blocked_columns = np.nonzero(
        inflated_map[first_row:last_row, first_column:last_column] != 0
    )

    if len(blocked_rows) == 0:
        return 1.0

    blocked_columns += first_column
    blocked_rows += first_row

    # Find the distance from the point to the nearest blocked cell square.
    distance_x = np.maximum(
        np.maximum(blocked_columns * CELL_SIZE - x,
                   x - (blocked_columns + 1) * CELL_SIZE),
        0
    )
    distance_y = np.maximum(
        np.maximum(blocked_rows * CELL_SIZE - y,
                   y - (blocked_rows + 1) * CELL_SIZE),
        0
    )

    return float(np.sqrt(distance_x**2 + distance_y**2).min())


def modified_rrt(start_node, goal_node, map_width, map_height,
                 is_free, is_edge_free, inflated_map, seed=None):
    rng = random.Random(seed)

    tree = [start_node]
    parents = {start_node: None}
    sample_attempts = 0
    collision_checks = 0

    for i in range(MAX_ITERATIONS):
        sample_attempts += 1

        # Choose the exact goal with probability 0.10.
        if rng.random() < GOAL_BIAS:
            random_node = goal_node
        else:
            random_node = (
                rng.uniform(0, map_width),
                rng.uniform(0, map_height)
            )

        collision_checks += 1
        if not is_free(random_node):
            continue

        nearest_node = get_nearest_node(tree, random_node)

        clearance = get_clearance(nearest_node, inflated_map)
        step_size = 0.5 * clearance

        if step_size < MIN_STEP:
            step_size = MIN_STEP
        if step_size > MAX_STEP:
            step_size = MAX_STEP

        new_node = steer(nearest_node, random_node, step_size)

        collision_checks += 1
        if not is_edge_free(nearest_node, new_node):
            continue

        if new_node in parents:
            continue

        tree.append(new_node)
        parents[new_node] = nearest_node

        if get_distance(new_node, goal_node) <= GOAL_THRESHOLD:
            collision_checks += 1

            if is_edge_free(new_node, goal_node):
                if new_node != goal_node:
                    if goal_node not in parents:
                        tree.append(goal_node)
                    parents[goal_node] = new_node

                path = extract_path(parents, goal_node)

                return {
                    "success": True,
                    "path": path,
                    "tree": tree,
                    "parents": parents,
                    "sample_attempts": sample_attempts,
                    "collision_checks": collision_checks,
                    "tree_nodes": len(tree)
                }

    return {
        "success": False,
        "path": None,
        "tree": tree,
        "parents": parents,
        "sample_attempts": sample_attempts,
        "collision_checks": collision_checks,
        "tree_nodes": len(tree)
    }


# Five fixed query pairs and ten fixed random seeds.
SEEDS = list(range(10))
QUERIES = [
    ("Q1", "open",    (2.0, 3.0), (4.0, 2.5)),
    ("Q2", "open",    (8.5, 9.0), (11.0, 9.3)),
    ("Q3", "doorway", (2.0, 2.0), (7.0, 2.0)),
    ("Q4", "doorway", (2.0, 3.0), (2.6, 5.5)),
    ("Q5", "doorway", (2.6, 5.5), (2.5, 8.0)),
]


def inflate_map(grid):
    """Grow occupied and unknown cells by 0.20 m."""
    blocked = grid != 0
    cells = round(INFLATION / CELL_SIZE)
    row_count, column_count = blocked.shape
    padded = np.pad(blocked, cells, constant_values=True)
    inflated = blocked.copy()

    for dy in range(-cells, cells + 1):
        for dx in range(-cells, cells + 1):
            if dx * dx + dy * dy <= cells * cells:
                inflated |= padded[
                    cells + dy:cells + dy + row_count,
                    cells + dx:cells + dx + column_count
                ]

    return inflated.astype(np.int8)


def make_checkers(inflated):
    """Make point and edge collision-checking functions."""
    row_count, column_count = inflated.shape

    def blocked(column, row):
        # Space outside the map is blocked.
        return (
            column < 0 or row < 0 or column >= column_count or row >= row_count
            or inflated[row, column] != 0
        )

    def is_free(point):
        x, y = point
        if x < 0 or x >= MAP_WIDTH or y < 0 or y >= MAP_HEIGHT:
            return False
        return not blocked(int(x / CELL_SIZE), int(y / CELL_SIZE))

    def touches(start_point, end_point, column, row):
        """Return True if a line touches this grid cell, including corners."""
        segment_start, segment_end = 0.0, 1.0
        cell_left = column * CELL_SIZE
        cell_bottom = row * CELL_SIZE

        for start_value, end_value, cell_edge in (
            (start_point[0], end_point[0], cell_left),
            (start_point[1], end_point[1], cell_bottom)
        ):
            change = end_value - start_value

            if change == 0:
                if not cell_edge <= start_value <= cell_edge + CELL_SIZE:
                    return False
            else:
                enter, leave = sorted((
                    (cell_edge - start_value) / change,
                    (cell_edge + CELL_SIZE - start_value) / change
                ))
                segment_start = max(segment_start, enter)
                segment_end = min(segment_end, leave)

        return segment_start <= segment_end + 1e-12

    def is_edge_free(start_point, end_point):
        """Check every grid cell touched by the complete edge."""
        min_x = min(start_point[0], end_point[0])
        max_x = max(start_point[0], end_point[0])
        min_y = min(start_point[1], end_point[1])
        max_y = max(start_point[1], end_point[1])

        first_column = int(math.floor(min_x / CELL_SIZE))
        first_row = int(math.floor(min_y / CELL_SIZE))

        # Include the cell before a minimum that lies exactly on a grid line.
        if math.isclose(min_x / CELL_SIZE, round(min_x / CELL_SIZE), abs_tol=1e-9):
            first_column -= 1
        if math.isclose(min_y / CELL_SIZE, round(min_y / CELL_SIZE), abs_tol=1e-9):
            first_row -= 1

        last_row = int(math.floor(max_y / CELL_SIZE))
        last_column = int(math.floor(max_x / CELL_SIZE))

        for row in range(first_row, last_row + 1):
            for column in range(first_column, last_column + 1):
                if blocked(column, row) and touches(
                    start_point, end_point, column, row
                ):
                    return False

        return True

    return is_free, is_edge_free


def path_length(path):
    """Length of the raw path in metres."""
    return sum(
        get_distance(a, b)
        for a, b in zip(path, path[1:])
    )


def run_experiments(inflated, is_free, is_edge_free):
    rows = []
    saved = {}

    for name, kind, start, goal in QUERIES:
        for seed in SEEDS:
            for planner in ("basic", "modified"):
                start_time = time.perf_counter()

                if planner == "basic":
                    result = basic_rrt(
                        start, goal, MAP_WIDTH, MAP_HEIGHT,
                        is_free, is_edge_free, seed
                    )
                else:
                    result = modified_rrt(
                        start, goal, MAP_WIDTH, MAP_HEIGHT,
                        is_free, is_edge_free, inflated, seed
                    )

                elapsed = time.perf_counter() - start_time

                rows.append({
                    "query": name,
                    "type": kind,
                    "seed": seed,
                    "planner": planner,
                    "success": result["success"],
                    "time_s": elapsed,
                    "nodes": result["tree_nodes"],
                    "samples": result["sample_attempts"],
                    "checks": result["collision_checks"],
                    "length_m": (
                        path_length(result["path"])
                        if result["success"] else ""
                    )
                })

                key = (name, planner)

                # Use a successful run for the tree and path plots when possible.
                if (
                    key not in saved
                    or (
                        result["success"]
                        and not saved[key][0]["success"]
                    )
                ):
                    saved[key] = (result, seed)

    return rows, saved


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def stats(rows, planner, kind=None):
    selected = []
    for row in rows:
        if row["planner"] != planner:
            continue
        if kind is not None and row["type"] != kind:
            continue
        selected.append(row)

    successes = [row for row in selected if row["success"]]
    failures = [row for row in selected if not row["success"]]

    return {
        "success %": 100 * len(successes) / len(selected),
        "time ok (s)": mean([row["time_s"] for row in successes]),
        "time fail (s)": mean([row["time_s"] for row in failures]),
        "nodes": mean([row["nodes"] for row in selected]),
        "samples": mean([row["samples"] for row in selected]),
        "checks": mean([row["checks"] for row in selected])
    }


def paired_length(rows, kind=None):
    """Compare path lengths only where both planners succeeded."""
    successes = {}

    for row in rows:
        if not row["success"]:
            continue
        if kind is not None and row["type"] != kind:
            continue

        if row["success"]:
            key = (row["query"], row["seed"])
            successes.setdefault(key, {})[row["planner"]] = row["length_m"]

    both_succeeded = [
        values for values in successes.values()
        if len(values) == 2
    ]

    return (
        len(both_succeeded),
        mean([values["basic"] for values in both_succeeded]),
        mean([values["modified"] for values in both_succeeded])
    )


def print_results(rows):
    for kind in (None, "open", "doorway"):
        pair_count, basic_length, modified_length = paired_length(rows, kind)
        label = kind or "ALL"

        print(f"\n--- {label} queries; path pairs compared: {pair_count} ---")

        for planner, path_mean in (
            ("basic", basic_length),
            ("modified", modified_length)
        ):
            result = stats(rows, planner, kind)
            print(
                f"{planner}: "
                + "  ".join(
                    f"{key}: {value:.3f}"
                    for key, value in result.items()
                )
                + f"  path (m): {path_mean:.3f}"
            )

    print(
        "\nCollision checks count one sampled-point check, "
        "one attempted-edge check, or one goal-connection check."
    )


def draw(ax, inflated, result, start, goal, title):
    """Draw the map, tree, raw path, start, and goal."""
    ax.imshow(
        inflated,
        origin="lower",
        extent=[0, MAP_WIDTH, 0, MAP_HEIGHT],
        cmap="gray_r",
        alpha=0.35
    )

    for node, parent in result["parents"].items():
        if parent is not None:
            ax.plot(
                [parent[0], node[0]],
                [parent[1], node[1]],
                color="tab:blue",
                linewidth=0.4
            )

    if result["path"]:
        ax.plot(*zip(*result["path"]), "r-", linewidth=2)

    ax.plot(*start, "go", markersize=8)
    ax.plot(*goal, "b*", markersize=12)
    ax.set_title(
        f"{title}\n"
        f"{'SUCCESS' if result['success'] else 'FAILED'}, "
        f"nodes={result['tree_nodes']}, "
        f"samples={result['sample_attempts']}"
    )
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def make_plots(grid, inflated, rows, saved):
    # Original and inflated maps
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, current_grid, title in (
        (axes[0], grid, "Original map"),
        (axes[1], inflated, "Inflated map (0.20 m)")
    ):
        ax.imshow(
            current_grid,
            origin="lower",
            extent=[0, MAP_WIDTH, 0, MAP_HEIGHT],
            cmap="gray_r"
        )
        ax.set_title(title)

    fig.savefig("maps.png", dpi=150)

    # One open-room and one doorway tree/path example
    picks = (
        [query for query in QUERIES if query[1] == "open"][:1]
        + [query for query in QUERIES if query[1] == "doorway"][:1]
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    for row_index, (name, kind, start, goal) in enumerate(picks):
        for col_index, planner in enumerate(("basic", "modified")):
            result, example_seed = saved[(name, planner)]

            draw(
                axes[row_index, col_index],
                inflated,
                result,
                start,
                goal,
                f"{planner} RRT - {name} ({kind}, seed {example_seed})"
            )

    fig.tight_layout()
    fig.savefig("trees_and_paths.png", dpi=150)

    # Compare required metrics for all, open-room, and doorway queries.
    groups = [None, "open", "doorway"]
    metric_names = [
        "success %", "time ok (s)", "samples", "nodes", "checks",
        "path (m), both succeeded"
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    for ax, metric_name in zip(axes.ravel(), metric_names):
        basic_values = []
        modified_values = []

        for group in groups:
            if metric_name == "path (m), both succeeded":
                lengths = paired_length(rows, group)
                basic_values.append(lengths[1])
                modified_values.append(lengths[2])
            else:
                basic_values.append(stats(rows, "basic", group)[metric_name])
                modified_values.append(stats(rows, "modified", group)[metric_name])

        ax.bar(
            np.arange(3) - 0.2,
            basic_values,
            0.4,
            label="basic"
        )
        ax.bar(
            np.arange(3) + 0.2,
            modified_values,
            0.4,
            label="modified"
        )
        ax.set_xticks(range(3))
        ax.set_xticklabels(["ALL", "open", "doorway"])
        ax.set_title(metric_name)

    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig("comparison.png", dpi=150)
    plt.show()


def read_point(label, is_free):
    """Ask for a free point as x y in metres."""
    while True:
        try:
            values = input(
                f"{label} x y in metres (origin bottom-left): "
            ).replace(",", " ").split()

            if len(values) != 2:
                raise ValueError

            x, y = float(values[0]), float(values[1])

        except ValueError:
            print("Type two numbers, for example: 2.0 3.0")
            continue

        if 0 <= x < MAP_WIDTH and 0 <= y < MAP_HEIGHT and is_free((x, y)):
            return x, y

        print("Blocked or outside the map. Try again.")


def demo(inflated, is_free, is_edge_free):
    """Ask for one start and goal, then show both planner trees and paths."""
    start = read_point("START", is_free)
    goal = read_point("GOAL", is_free)
    seed = int(input("Random seed (for example, 0): ") or 0)

    basic_result = basic_rrt(
        start, goal, MAP_WIDTH, MAP_HEIGHT, is_free, is_edge_free, seed
    )
    modified_result = modified_rrt(
        start, goal, MAP_WIDTH, MAP_HEIGHT, is_free, is_edge_free, inflated, seed
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    draw(axes[0], inflated, basic_result, start, goal, "Basic RRT")
    draw(axes[1], inflated, modified_result, start, goal, "Modified RRT")
    plt.show()


def main():
    start_time = time.perf_counter()

    grid = build_map()
    inflated = inflate_map(grid)
    is_free, is_edge_free = make_checkers(inflated)

    preprocessing_time = time.perf_counter() - start_time
    print(
        f"Map {MAP_WIDTH} x {MAP_HEIGHT} m, {CELL_SIZE} m/cell. "
        f"Preprocessing: {preprocessing_time:.4f} s"
    )

    # First, run one terminal-input demo.
    demo(inflated, is_free, is_edge_free)

    # After the demo plot is closed, run the full experiment.
    rows, saved = run_experiments(inflated, is_free, is_edge_free)

    with open("raw_results.csv", "w", newline="") as file:
        csv_output = csv.DictWriter(file, fieldnames=list(rows[0]))
        csv_output.writeheader()
        csv_output.writerows(rows)

    print_results(rows)
    make_plots(grid, inflated, rows, saved)


if __name__ == "__main__":
    main()
