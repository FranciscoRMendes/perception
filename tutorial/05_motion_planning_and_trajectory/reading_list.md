# Motion Planning & Trajectory Generation Reading List

Interview prep for May Mobility Perception Engineer.
Focus: how perception outputs interface with the planning stack.

---

## Stage 1 — Perception ↔ Planning Interface (start here)

| Resource | What you'll learn |
|---|---|
| [Crash Course of Planning for Perception Engineers — Medium (2024)](https://medium.com/the-thinking-car/a-crash-course-of-planning-for-perception-engineers-in-autonomous-driving-ede324d78717) | Written specifically for perception engineers; behavior planning vs. motion planning; Frenet coordinates; trajectory scoring; end-to-end planners |
| [Motion Planning for Self-Driving Cars — Coursera (U. of Toronto)](https://www.coursera.org/learn/motion-planning-self-driving-cars) | Full course: mission planning (Dijkstra/A*), behavior planning (FSM), local planning (smooth trajectories); final project in CARLA |

---

## Stage 2 — Planning Algorithms

| Resource | What you'll learn |
|---|---|
| [Survey of Decision-Making & Planning Methods — PMC (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11876185/) | Behaviour decision-making vs. motion planning distinction; ML/RL/POMDP methods; how planner consumes perception output |
| [Real-Time Motion Planner with Trajectory Optimization — CMU](https://www.ri.cmu.edu/pub_files/2012/5/ICRA12_xuwd_Final.pdf) | Classic CMU paper: discretize plan space → search → iterative path + speed optimization |
| [Trajectory Planning & Tracking Control — ScienceDirect (2025)](https://www.sciencedirect.com/science/article/pii/S2215098625000059) | ML algorithms for trajectory planning + tracking control; review from 2005–2024 |

---

## Stage 3 — End-to-End & Advanced

| Resource | What you'll learn |
|---|---|
| [End-to-End Autonomous Driving Papers — OpenDriveLab GitHub](https://github.com/OpenDriveLab/End-to-end-Autonomous-Driving/blob/main/papers.md) | Community-maintained paper list: DriveAdapter, DriveWorld, CVPR 2024 papers; perception-to-control pipelines |
| [Interactive Driving of Autonomous Vehicles — Springer (2024)](https://link.springer.com/article/10.1007/s42154-024-00332-w) | LSTM/Transformer/game theory/RL for interactive planning; trajectory prediction of surrounding vehicles |

---

## Key Concepts to Know Cold

- **Behavior planning vs. motion planning**: behavior planning picks *what* to do (lane change, overtake); motion planning produces a smooth, feasible trajectory (x, y, t) for the controller
- **Frenet coordinates**: (s, l) frame along the road centerline — simplifies path planning by decoupling longitudinal (s) and lateral (l) motion
- **How perception feeds planning**: object detections + tracks → occupancy grid or structured objects → planner uses these as dynamic obstacles with predicted trajectories
- **Trajectory scoring**: combines collision checks, comfort metrics (jerk, acceleration), and progress reward; neural evaluators are increasingly used (see Tesla FSD shift in 2024)
- **May Mobility's MPDM**: Multi-Policy Decision Making — samples multiple candidate policies and evaluates them in simulation; perception quality directly affects which policies are feasible

---

## Suggested Order

1. Medium crash course — perception engineer's entry point into planning vocabulary
2. Coursera course — hands-on with Dijkstra, FSM, and CARLA
3. CMU real-time planner paper — understand trajectory optimization fundamentals
4. PMC survey — broaden to ML/RL planning methods
5. OpenDriveLab GitHub — explore end-to-end approaches for interview discussions
