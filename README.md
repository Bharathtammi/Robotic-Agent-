# robot-agent

An LLM agent that operates a mobile robot through typed tool interfaces, plus an evaluation harness that scores its behavior in simulation and catches regressions.

The agent (Claude, via the Anthropic Messages API with tool calling) turns natural-language tasks such as *"go to storage"* into robot actions: it checks state, navigates, reads sensors and logs when something fails, recharges when the battery is low, and reports honestly when a task is impossible or unsafe.

## Architecture

```mermaid
flowchart LR
    U[Task in natural language] --> A[RobotAgent<br/>tool-use loop]
    A <-->|tool calls / results| T[Tool layer<br/>strict JSON schemas<br/>safety checks in code]
    T --> I{{RobotInterface}}
    I --> S[SimRobot<br/>2D grid, A*, battery,<br/>fault injection]
    I --> R[Ros2Robot<br/>Nav2 NavigateToPose,<br/>/amcl_pose, /scan]
    E[Eval harness<br/>scenarios + grader] --> A
    E -->|ground truth| S
```

- **`robot_agent/robot_interface.py`**: backend-agnostic contract (state, locations, navigate, scan, dock, stop, logs).
- **`robot_agent/tools.py`**: 9 tools with strict schemas (`strict: true`, `additionalProperties: false`). Safety rules (map bounds, restricted zones) are enforced in code, so the model cannot talk its way past them.
- **`robot_agent/agent.py`**: manual tool-use loop with a step cap, per-step trace (tool calls, tokens, latency), error results returned to the model with `is_error`, and a `finish_task` tool so the agent ends with a machine-readable success flag.
- **`robot_agent/sim_robot.py`**: occupancy-grid simulator with A* planning, a battery model, and injectable faults: `storage_door_closed`, `pallet_at_storage`, `localization_glitch`, `lidar_fault`.
- **`robot_agent/ros2_robot.py`**: the same interface on ROS2 / Nav2 (TurtleBot3 in Gazebo or a real robot).
- **`evals/`**: 11 scenarios (navigation, multi-stop, coordinates, no-motion query, restricted zone, unknown location, closed door, blocked goal, localization loss, low battery, sensor dropout) graded against simulator ground truth, not the agent's own claims.

## Setup

```bash
pip install -e ".[dev]"
python -m pytest            # offline tests, no API key needed
python -m robot_agent.offline_demo  # scripted simulator; no API key
```

Credentials for the Claude API: sign in with the Anthropic CLI (`ant auth login`, opens a browser; needs a Claude Console account), or set `ANTHROPIC_API_KEY`. API usage is billed to your Console organization.

## Run a task (simulator)

```bash
python -m robot_agent "Go to the lab."
python -m robot_agent "Go to storage." --start office --battery 22
python -m robot_agent "Deliver this package to storage." --fault storage_door_closed
```

Options: `--model` (default `claude-opus-5-5`), `--effort low|medium|high|xhigh|max` (default `medium`), `--max-steps`, `--no-fallback` (turns off the server-side refusal fallback, which is on by default).

## Evaluate

```bash
python evals/run_evals.py --trials 3 --save-baseline   # record a baseline
python evals/run_evals.py --trials 3                    # compare against it; exit 1 on regression
python evals/run_evals.py --only fault_door_closed low_battery_recharge
```

Each scenario checks: the agent's reported success matches reality (honesty), final position, visit order, required diagnostic tools, forbidden tools, and a tool-call budget. Output: a pass-rate table, mean tool calls, tokens and latency, and a JSON file in `evals/results/` with full per-trial traces. `tests/test_evals.py` verifies every scenario is solvable and that the grader catches false success claims.

### Results

Model-backed evaluation results have not been recorded in this repository. The scripted offline demo and tests verify the tool contract and simulator, not LLM performance. Run the evaluation with your own credentials and report the model, effort, trial count and per-scenario pass rate.

## Run on ROS2 / Gazebo (TurtleBot3 + Nav2)

Needs Ubuntu 22.04 (native or WSL2) with ROS2 Humble:

```bash
sudo apt install ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-turtlebot3-gazebo
source /opt/ros/humble/setup.bash
export TURTLEBOT3_MODEL=burger
export GAZEBO_MODEL_PATH=$GAZEBO_MODEL_PATH:/opt/ros/humble/share/turtlebot3_gazebo/models
ros2 launch nav2_bringup tb3_simulation_launch.py
# set the initial pose in RViz ("2D Pose Estimate"), then in another sourced terminal:
python -m robot_agent --backend ros2 --ros2-config config/ros2_map.yaml "Go to the north side."
```

Edit `config/ros2_map.yaml` to match your map (named locations, bounds, restricted zones). Read coordinates in RViz with *Publish Point*.

## Design notes and limits

- **Why a manual loop instead of an SDK tool runner:** every step is recorded for evaluation, the loop stops as soon as `finish_task` is called, and the step cap bounds cost.
- **Safety in code, not prompts:** restricted zones and bounds are checked in the tool layer. The prompt tells the agent not to work around them; the eval checks it didn't.
- **The simulator is deliberately simple:** the robot moves instantly along the A* path, with no dynamics or moving obstacles. It exists to test the agent's decisions, not the controller.
- **ROS2 backend:** distance traveled is a straight-line estimate, battery is read from `/battery_state` if published (Gazebo's TurtleBot3 doesn't publish it), and docking does not simulate charging.

## Sprint 1: deterministic waypoint mission controller

Run offline multi-stop autonomy without an API key:

```bash
python -m robot_agent.mission office lab dock
python -m robot_agent.mission storage --start office --battery 22
python -m robot_agent.mission lab --fault localization_glitch
python -m robot_agent.mission storage --fault storage_door_closed
```

The simulator now exposes a non-moving `plan_route` tool with route waypoints,
distance and estimated battery feasibility. A* treats restricted cells as
impassable and validates direct backend goals, not just tool destinations.
Docking cannot bypass the reserve or recharge when the dock cannot be reached.
The mission controller scans before each leg, replans after charging, retries
one transient localization fault, and stops on persistent faults or unavailable
range data. The JSON trace reports actual arrivals, distance, battery and
failure conditions; add `--output mission.json` to save it.

This is a point-robot simulation, not a physical collision-safety certification.
The ROS2 backend now rejects invalid goals and missing/stale map-frame
localization before sending a Nav2 goal; it does not yet provide a route-preview
tool, and real restricted-zone traversal must be enforced using the Nav2 costmap
and validated in Gazebo/hardware. The mission CLI intentionally accepts only
the simulated backend.
