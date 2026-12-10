import heapq
import itertools
from collections import deque
import numpy as np
from .graph import Cell
from .utils import trace_path

"""
General graph search instructions:

First, define the correct data type to keep track of your visited cells
and add the start cell to it. If you need to initialize any properties
of the start cell, do that too.

Next, implement the graph search function. When you find a path, use the
trace_path() function to return a path given the goal cell and the graph. You
must have kept track of the parent of each node correctly and have implemented
the graph.get_parent() function for this to work. If you do not find a path,
return an empty list.

To visualize which cells are visited in the navigation webapp, save each
visited cell in the list in the graph class as follows:
     graph.visited_cells.append(Cell(cell_i, cell_j))
where cell_i and cell_j are the cell indices of the visited cell you want to
visualize.
"""


def depth_first_search(graph, start, goal):
    """Depth First Search (DFS) algorithm. This algorithm is optional for P3.
    Args:
        graph: The graph class.
        start: Start cell as a Cell object.
        goal: Goal cell as a Cell object.
    """
    graph.init_graph()  # Make sure all the node values are reset.

    start_node = graph.nodes[start.j][start.i]
    start_node.distance = 0
    stack = [start_node]

    while stack:
        node = stack.pop()
        cell = node.cell
        if node.visited:
            continue
        node.visited = True
        graph.visited_cells.append(Cell(cell.i, cell.j))

        if cell.i == goal.i and cell.j == goal.j:
            return trace_path(cell, graph)

        for nbr in graph.find_neighbors(cell.i, cell.j):
            nbr_node = graph.nodes[nbr.j][nbr.i]
            if nbr_node.visited or graph.check_collision(nbr.i, nbr.j):
                continue
            # Last parent assigned before expansion wins for DFS; that is fine.
            nbr_node.parent = node
            nbr_node.distance = node.distance + 1
            stack.append(nbr_node)

    # If no path was found, return an empty list.
    return []


def breadth_first_search(graph, start, goal):
    """Breadth First Search (BFS) algorithm.
    Args:
        graph: The graph class.
        start: Start cell as a Cell object.
        goal: Goal cell as a Cell object.
    """
    graph.init_graph()  # Make sure all the node values are reset.

    start_node = graph.nodes[start.j][start.i]
    start_node.distance = 0
    start_node.visited = True
    queue = deque([start_node])

    while queue:
        node = queue.popleft()
        cell = node.cell
        graph.visited_cells.append(Cell(cell.i, cell.j))

        if cell.i == goal.i and cell.j == goal.j:
            return trace_path(cell, graph)

        for nbr in graph.find_neighbors(cell.i, cell.j):
            nbr_node = graph.nodes[nbr.j][nbr.i]
            if nbr_node.visited or graph.check_collision(nbr.i, nbr.j):
                continue
            nbr_node.visited = True  # Mark when discovered so cells are queued once.
            nbr_node.parent = node
            nbr_node.distance = node.distance + 1
            queue.append(nbr_node)

    # If no path was found, return an empty list.
    return []


def a_star_search(graph, start, goal):
    """A* Search (BFS) algorithm.
    Args:
        graph: The graph class.
        start: Start cell as a Cell object.
        goal: Goal cell as a Cell object.
    """
    graph.init_graph()  # Make sure all the node values are reset.

    def heuristic(i, j):
        # Manhattan distance: admissible and consistent on a 4-connected grid.
        return abs(i - goal.i) + abs(j - goal.j)

    start_node = graph.nodes[start.j][start.i]
    start_node.distance = 0
    counter = itertools.count()  # Tie-breaker so heap never compares Nodes.
    open_heap = [(heuristic(start.i, start.j), next(counter), start_node)]

    while open_heap:
        _, _, node = heapq.heappop(open_heap)
        cell = node.cell
        if node.visited:
            continue  # Stale heap entry.
        node.visited = True
        graph.visited_cells.append(Cell(cell.i, cell.j))

        if cell.i == goal.i and cell.j == goal.j:
            return trace_path(cell, graph)

        for nbr in graph.find_neighbors(cell.i, cell.j):
            nbr_node = graph.nodes[nbr.j][nbr.i]
            if nbr_node.visited or graph.check_collision(nbr.i, nbr.j):
                continue
            new_dist = node.distance + 1
            if new_dist < nbr_node.distance:
                nbr_node.distance = new_dist
                nbr_node.parent = node
                f = new_dist + heuristic(nbr.i, nbr.j)
                heapq.heappush(open_heap, (f, next(counter), nbr_node))

    # If no path was found, return an empty list.
    return []

