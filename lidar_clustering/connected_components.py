"""
LiDAR Clustering — Connected Components on a 2D Voxel Grid.

Given a 2D voxel grid (0 = empty, 1 = occupied), return the number of
connected components using depth-first search.

Usage:
    python connected_components.py
"""

from typing import List


def dfs(grid: List[List[int]], visited: List[List[bool]], r: int, c: int) -> None:
    rows, cols = len(grid), len(grid[0])
    if r < 0 or r >= rows or c < 0 or c >= cols:
        return
    if visited[r][c] or grid[r][c] == 0:
        return

    visited[r][c] = True

    # 4-connected neighbours (change to 8 by adding diagonals)
    dfs(grid, visited, r + 1, c)
    dfs(grid, visited, r - 1, c)
    dfs(grid, visited, r, c + 1)
    dfs(grid, visited, r, c - 1)


def number_of_connected_components(grid: List[List[int]]) -> int:
    """Return the number of connected components in a 2D voxel grid.

    Args:
        grid: 2D list of 0s and 1s. 1 = occupied voxel, 0 = empty.

    Returns:
        Number of connected components (clusters).
    """
    if not grid or not grid[0]:
        return 0

    rows, cols = len(grid), len(grid[0])
    visited = [[False] * cols for _ in range(rows)]
    count = 0

    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1 and not visited[r][c]:
                dfs(grid, visited, r, c)
                count += 1

    return count


if __name__ == "__main__":
    # Three separate clusters
    grid1 = [
        [1, 1, 0, 0, 0],
        [1, 0, 0, 1, 1],
        [0, 0, 0, 0, 0],
        [0, 1, 0, 0, 1],
    ]
    print(f"Grid 1 — expected 4, got {number_of_connected_components(grid1)}")

    # All connected
    grid2 = [
        [1, 1, 1],
        [0, 1, 0],
        [1, 1, 1],
    ]
    print(f"Grid 2 — expected 1, got {number_of_connected_components(grid2)}")

    # All empty
    grid3 = [
        [0, 0],
        [0, 0],
    ]
    print(f"Grid 3 — expected 0, got {number_of_connected_components(grid3)}")

    # Single occupied cell
    grid4 = [[1]]
    print(f"Grid 4 — expected 1, got {number_of_connected_components(grid4)}")
