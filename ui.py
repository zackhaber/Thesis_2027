"""
ui.py

Graphical User Interface and evaluation controller for Pursuit-Evasion scenarios.
Integrates Visual Rollouts, Batch Benchmarks, and Offline MARL Model Training.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import csv
from collections import deque
from dataclasses import replace
from pathlib import Path
from random import SystemRandom
from threading import Thread
from time import perf_counter
from typing import cast

from env import PursuitEvasionEnv, ScenarioSpec, generate_scenario, global_state_size
from env.env import Action
from env.game_modes import GameMode
from env.knowledge import (
    CTFKnowledgeConfig,
    EvaderBelief,
    KnowledgeMode,
    Perception,
    PursuerBelief,
    explore_action,
    planner_view,
    target_action,
)
from evader_policy import evader_action
from marl.trainer import TorchMixer
from marl.base import (
    AgentNetwork, PURSUIT_ENCODING, PURSUIT_FEATURES_PER_AGENT, belief_action_masks,
    belief_state_tensor, pursuit_state_tensor, state_tensor,
)
from planners import cbs_plan, mstar_plan, voronoi_plan
from search.viper_adapter import ViperSearcher
from strategies.ctf import (
    CTFConfig, FlagState, FrontierSearch, SearchPolicy, assign_defender_targets,
    attacker_belief_action, guard_indices, plan_for_targets,
)

Position = tuple[int, int]
MOVEMENT_ACTIONS: tuple[Action, ...] = ("up", "down", "left", "right")

MODE_LABELS = {
    GameMode.PURE_PURSUIT: "Pure Pursuit",
    GameMode.REACH_AVOID: "Reach and Avoid",
    GameMode.MAZE: "Maze",
    GameMode.CAPTURE_THE_FLAG: "Capture the Flag",
}

CLASSICAL_ALGORITHMS = ("CBS", "M*", "Voronoi")
MARL_ALGORITHMS = ("IQL", "VDN", "QMIX", "QTRAN", "QPLEX")
ACTION_NAMES: tuple[Action, ...] = ("stay", "up", "down", "left", "right")

SIMULATION_INTERVAL_MS = 600
SEED_GENERATOR = SystemRandom()
MAX_SEED = 2**32 - 1

COLOR_BACKGROUND = "#111827"
COLOR_TEXT_MAIN = "#f8fafc"
COLOR_TEXT_MUTED = "#94a3b8"
COLOR_TEXT_LIGHT = "#cbd5e1"
COLOR_ERROR = "#fca5a5"
COLOR_SUCCESS = "#22c55e"
COLOR_FAILURE = "#f87171"
COLOR_ACCENT = "#2563eb"
DEFAULT_PURSUER_COUNT = 4
UNKNOWN_MAX_STEPS_MULTIPLIER = 4
_MARL_POLICY_CACHE: dict[Path, AgentNetwork] = {}
_MARL_PAYLOAD_CACHE: dict[Path, dict] = {}
_MARL_CACHE_STAT: dict[Path, tuple[int, int]] = {}


# Board and Navigation Helpers

def _distance(first: Position, second: Position) -> int:
    """Calculates Manhattan distance between two grid coordinates."""
    return abs(first[0] - second[0]) + abs(first[1] - second[1])


def _nearest_target(position: Position, targets: tuple[Position, ...]) -> Position:
    """Returns the target closest to position by Manhattan distance."""
    return min(targets, key=lambda target: _distance(position, target))


def _position_after_action(
    environment: PursuitEvasionEnv,
    position: Position,
    action: Action,
    speed: int = 1,
) -> Position:
    """Queries environment physics to get the resulting grid cell."""
    return environment._move(position, action, speed)


def _legal_actions(
    environment: PursuitEvasionEnv,
    position: Position,
) -> list[Action]:
    """Returns all movement actions resulting in a position change."""
    legal = []
    for action in MOVEMENT_ACTIONS:
        if _position_after_action(environment, position, action) != position:
            legal.append(action)
    return legal


def _first_step_to_target(
    environment: PursuitEvasionEnv,
    start: Position,
    target: Position,
    blocked_positions: set[Position] | None = None,
) -> Action | None:
    """Finds the shortest BFS route to a target cell and returns its first step action."""
    blocked = blocked_positions or set()
    queue: deque[tuple[Position, Action | None]] = deque([(start, None)])
    visited = {start}

    while queue:
        position, first_action = queue.popleft()
        if position == target:
            return first_action

        for action in MOVEMENT_ACTIONS:
            candidate = _position_after_action(environment, position, action, 1)
            if candidate == position or candidate in visited or candidate in blocked:
                continue

            visited.add(candidate)
            route_first_action = action if first_action is None else first_action
            queue.append((candidate, route_first_action))

    return None


def _fallback_movement_action(
    environment: PursuitEvasionEnv,
    position: Position,
    targets: tuple[Position, ...] = (),
) -> Action:
    """Selects a greedy fallback move when path search finds no route."""
    legal = _legal_actions(environment, position)
    if not legal:
        return MOVEMENT_ACTIONS[0]
    if not targets:
        return legal[0]

    return min(
        legal,
        key=lambda act: min(_distance(_position_after_action(environment, position, act), t) for t in targets),
    )


# Agent Action Selection

def _pursuer_action(environment: PursuitEvasionEnv, pursuer: Position) -> Action:
    """Computes pursuer step toward nearest evader via BFS or fallback."""
    evaders = tuple(environment.state.evaders)
    target = _nearest_target(pursuer, evaders)
    path_action = _first_step_to_target(environment, pursuer, target)
    return path_action if path_action is not None else _fallback_movement_action(environment, pursuer, (target,))


def _evader_action(
    environment: PursuitEvasionEnv,
    evader: Position,
    pursuer_positions: set[Position],
    attacker_index: int | None = None,
) -> Action:
    """Computes evasive movement through the shared policy implementation."""
    if environment.mode == GameMode.CAPTURE_THE_FLAG:
        return evader_action(environment, evader, pursuer_positions, attacker_index=attacker_index)
    return evader_action(environment, evader, pursuer_positions)


def _planner_scenario(environment: PursuitEvasionEnv):
    """Creates scenario copy anchored to current agent positions."""
    return replace(
        environment.scenario,
        pursuers=tuple(environment.state.pursuers),
        evaders=tuple(environment.state.evaders),
    )


def _resolve_checkpoint_path(
    algorithm: str,
    training_seed: int,
    grid_size: int,
    pursuer_count: int,
    checkpoint_dir: Path = Path("checkpoints"),
    knowledge: KnowledgeMode = KnowledgeMode.KNOWN,
    game_mode: GameMode = GameMode.PURE_PURSUIT,
) -> Path | None:
    """Resolves the best available checkpoint for one MARL configuration."""
    stem = f"{algorithm.lower()}_{game_mode.value}_{knowledge.value}_{training_seed}"
    algorithm_dir = checkpoint_dir / "MARL" / algorithm.upper()
    candidates = [
        directory / f"{stem}{suffix}.pt"
        for directory in (algorithm_dir, checkpoint_dir)
        for suffix in ("_best", "")
    ]
    knowledge_suffix = f"_{knowledge.value}" if knowledge == KnowledgeMode.UNKNOWN else ""
    if game_mode != GameMode.CAPTURE_THE_FLAG:
        legacy = f"{algorithm.lower()}{knowledge_suffix}_{training_seed}"
        candidates.extend((checkpoint_dir / f"{legacy}_best.pt", checkpoint_dir / f"{legacy}.pt"))
    for path in candidates:
        if not path.exists():
            continue
        try:
            payload = _load_marl_payload(path)
            mismatch = _checkpoint_mismatch(payload, algorithm, grid_size, grid_size, pursuer_count, game_mode, knowledge)
            if mismatch is None:
                _load_marl_policy(path)
        except (OSError, EOFError, KeyError, RuntimeError, TypeError, ValueError):
            continue
        if mismatch is None:
            return path
    return None


def _checkpoint_mismatch(
    payload: dict, algorithm: str, rows: int, cols: int, agent_count: int,
    game_mode: GameMode, knowledge: KnowledgeMode,
) -> str | None:
    if not isinstance(payload, dict):
        return "payload is not a metadata dictionary"
    expected_size = global_state_size(rows, cols, game_mode) + (
        rows * cols if knowledge == KnowledgeMode.UNKNOWN else 0
    )
    encoding = payload.get("state_encoding")
    if encoding == PURSUIT_ENCODING:
        if game_mode != GameMode.PURE_PURSUIT or knowledge != KnowledgeMode.KNOWN:
            return "geometry policies require Known Pure Pursuit"
        expected_size = agent_count * PURSUIT_FEATURES_PER_AGENT
    elif encoding is not None:
        return f"unsupported state encoding {encoding}"
    saved_mode = payload.get("game_mode", payload.get("training_mode"))
    metadata = (
        ("algorithm", payload.get("algorithm"), algorithm),
        ("game_mode", saved_mode, game_mode.value),
        ("knowledge_mode", payload.get("knowledge_mode", KnowledgeMode.KNOWN.value), knowledge.value),
        ("state_size", payload.get("state_size"), expected_size),
        ("agent_count", payload.get("agent_count"), agent_count),
    )
    if encoding is None:
        metadata += (("grid_size", payload.get("grid_size"), rows),)
    for name, actual, expected in metadata:
        if name == "game_mode" and actual is None and game_mode != GameMode.CAPTURE_THE_FLAG:
            continue
        if actual != expected:
            return f"{name} is {actual}, expected {expected}"
    if game_mode == GameMode.CAPTURE_THE_FLAG and payload.get("evader_policy") != "scripted_ctf":
        return "attacker policy is not scripted_ctf"
    if "game_mode" in payload and "training_mode" in payload and payload["training_mode"] != saved_mode:
        return "game_mode and training_mode disagree"
    return None


def _checkpoint_configuration_warning(
    checkpoint_path: Path,
    evaluation_mode: GameMode,
    wall_density: float,
    barrel_density: float,
    knowledge: KnowledgeMode = KnowledgeMode.KNOWN,
) -> str | None:
    """Describes evaluation settings that differ from checkpoint metadata."""
    payload = _load_marl_payload(checkpoint_path)
    differences: list[str] = []
    checkpoint_knowledge = payload.get("knowledge_mode", KnowledgeMode.KNOWN.value)
    if checkpoint_knowledge != knowledge.value:
        differences.append(f"knowledge {checkpoint_knowledge} vs {knowledge.value}")
    training_mode = payload.get("training_mode")
    if training_mode is None:
        differences.append("training mode is unavailable")
    elif training_mode != evaluation_mode.value:
        differences.append(f"mode {training_mode} vs {evaluation_mode.value}")
    evader_policy = payload.get("evader_policy")
    if evader_policy is None:
        differences.append("evader behaviour is unavailable")
    elif evader_policy != ("scripted_ctf" if evaluation_mode == GameMode.CAPTURE_THE_FLAG else "scripted_flee"):
        expected_policy = "scripted_ctf" if evaluation_mode == GameMode.CAPTURE_THE_FLAG else "scripted_flee"
        differences.append(f"evader {evader_policy} vs {expected_policy}")
    trained_walls = payload.get("training_wall_density")
    trained_barrels = payload.get("training_barrel_density")
    if trained_walls is None or trained_barrels is None:
        differences.append("density settings are unavailable")
    elif payload.get("state_encoding") == PURSUIT_ENCODING:
        if wall_density > float(trained_walls) or barrel_density > float(trained_barrels) or wall_density + barrel_density > 0.65:
            differences.append("obstacle density exceeds the training limits")
    else:
        if float(trained_walls) != wall_density:
            differences.append(f"walls {trained_walls} vs {wall_density}")
        if float(trained_barrels) != barrel_density:
            differences.append(f"barrels {trained_barrels} vs {barrel_density}")
    return (
        "Checkpoint training configuration differs: " + "; ".join(differences)
        if differences
        else None
    )


def _load_marl_payload(checkpoint_path: Path) -> dict:
    """Loads and caches checkpoint metadata."""
    stat = checkpoint_path.stat()
    signature = (stat.st_mtime_ns, stat.st_size)
    if _MARL_CACHE_STAT.get(checkpoint_path) != signature:
        import torch

        _MARL_PAYLOAD_CACHE[checkpoint_path] = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        _MARL_POLICY_CACHE.pop(checkpoint_path, None)
        _MARL_CACHE_STAT[checkpoint_path] = signature
    return _MARL_PAYLOAD_CACHE[checkpoint_path]


def _load_marl_policy(checkpoint_path: Path) -> tuple[AgentNetwork, dict]:
    """Loads and caches a MARL policy and its checkpoint metadata."""
    payload = _load_marl_payload(checkpoint_path)
    if checkpoint_path not in _MARL_POLICY_CACHE:
        policy = AgentNetwork(int(payload["state_size"]), int(payload["agent_count"]))
        policy.load_state_dict(payload["agents"])
        policy.eval()
        _MARL_POLICY_CACHE[checkpoint_path] = policy
    return _MARL_POLICY_CACHE[checkpoint_path], _MARL_PAYLOAD_CACHE[checkpoint_path]


def _marl_pursuer_actions(
    environment: PursuitEvasionEnv,
    algorithm: str,
    checkpoint_path: Path | None = None,
    knowledge_mode: KnowledgeMode = KnowledgeMode.KNOWN,
    perception: Perception | None = None,
) -> tuple[list[Action], bool, str | None]:
    """Returns MARL pursuer actions, status, and an optional checkpoint diagnostic."""
    if knowledge_mode == KnowledgeMode.UNKNOWN:
        if perception is None:
            return ["stay"] * len(environment.state.pursuers), False, "Unknown MARL evaluation requires a perception belief."
        fallback = [
            explore_action(perception.pursuer_belief, position)
            for position in perception.pursuer_belief.pursuer_positions
        ]
    else:
        fallback = [_pursuer_action(environment, p) for p in environment.state.pursuers]
    if checkpoint_path is None:
        return fallback, False, "No checkpoint was resolved for this configuration."

    import torch
    observation = environment.observe()
    try:
        payload = _load_marl_payload(checkpoint_path)
    except (OSError, EOFError, KeyError, RuntimeError, TypeError, ValueError) as error:
        return fallback, False, f"Checkpoint could not be loaded: {error}"
    if not isinstance(payload, dict):
        return fallback, False, "Checkpoint mismatch: payload is not a metadata dictionary."

    expected_agent_count = len(observation["pursuers"])
    mismatch = _checkpoint_mismatch(
        payload, algorithm, environment.scenario.rows, environment.scenario.cols,
        expected_agent_count, environment.mode, knowledge_mode,
    )
    if mismatch:
        return fallback, False, f"Checkpoint mismatch: {mismatch}."
    try:
        policy, _ = _load_marl_policy(checkpoint_path)
    except (OSError, EOFError, KeyError, RuntimeError, TypeError, ValueError) as error:
        return fallback, False, f"Checkpoint could not be loaded: {error}"

    if knowledge_mode == KnowledgeMode.UNKNOWN:
        state = belief_state_tensor(perception.pursuer_belief, environment)
        masks = torch.tensor(
            belief_action_masks(perception.pursuer_belief, environment),
            dtype=torch.bool,
        )
    else:
        state = (
            pursuit_state_tensor(observation, environment)[0]
            if payload.get("state_encoding") == PURSUIT_ENCODING
            else state_tensor(observation)
        )
        masks = torch.tensor(observation["action_masks"]["pursuers"], dtype=torch.bool)
    with torch.no_grad():
        values = policy(
            state.repeat(expected_agent_count, 1),
            torch.arange(expected_agent_count),
        )

    actions: list[Action] = []
    for index, mask in enumerate(masks):
        masked = values[index].clone()
        masked[~mask] = -torch.inf
        actions.append(ACTION_NAMES[int(masked.argmax())])
    return actions, True, None


def _planner_action(value: object, fallback: Action) -> Action:
    if isinstance(value, str) and value in ACTION_NAMES:
        return cast(Action, value)
    return fallback


def _autonomous_actions(
    environment: PursuitEvasionEnv,
    algorithm: str = "CBS",
    checkpoint_path: Path | None = None,
    knowledge_mode: KnowledgeMode = KnowledgeMode.KNOWN,
    perception: Perception | None = None,
    viper_searcher: ViperSearcher | None = None,
    switch_on_detection: bool = True,
    ctf_config: CTFConfig = CTFConfig(),
    ctf_search_policy: SearchPolicy | None = None,
) -> tuple[list[Action], list[Action], bool, str | None]:
    """Computes coordinated timestep moves for all agents."""
    if knowledge_mode == KnowledgeMode.UNKNOWN:
        if perception is None:
            perception = Perception()
        if viper_searcher is not None and environment.mode != GameMode.CAPTURE_THE_FLAG:
            sensor = replace(perception.sensor, radius=viper_searcher.sensor_radius_cells)
            perception.sensor = sensor
            perception.pursuer_belief.sensor = sensor
            perception.evader_belief.sensor = sensor
        perception.update(
            environment,
            require_explored_evaders=(
                environment.mode != GameMode.CAPTURE_THE_FLAG
                and algorithm in CLASSICAL_ALGORITHMS
            ),
        )
        if environment.mode == GameMode.CAPTURE_THE_FLAG:
            if algorithm in MARL_ALGORITHMS:
                actions, trained, message = _marl_pursuer_actions(
                    environment, algorithm, checkpoint_path, knowledge_mode, perception
                )
                attackers = [attacker_belief_action(belief) for belief in perception.ctf_attacker_beliefs]
                return actions, attackers, trained, message
            return _unknown_ctf_actions(perception, algorithm, ctf_config, ctf_search_policy)
        return _unknown_actions(
            environment,
            algorithm,
            perception,
            checkpoint_path,
            viper_searcher,
            switch_on_detection,
        )

    is_trained = True
    checkpoint_message: str | None = None
    pursuer_actions: list[Action]
    if algorithm in {"CBS", "M*", "Voronoi"}:
        planner = {"CBS": cbs_plan, "M*": mstar_plan, "Voronoi": voronoi_plan}[algorithm]
        if environment.mode == GameMode.CAPTURE_THE_FLAG:
            view = _planner_scenario(environment)
            carrier = environment.state.flag_carrier
            estimate = (
                environment.state.evaders[carrier]
                if carrier is not None
                else min(environment.state.evaders, key=lambda position: _distance(position, view.goals[0]), default=None)
            )
            assignments = assign_defender_targets(view, view.pursuers, estimate, FlagState(carrier), ctf_config)
            pursuer_actions = plan_for_targets(planner, view, assignments)
        else:
            result = planner(_planner_scenario(environment))
            pursuer_actions = []
            for index, pursuer in enumerate(environment.state.pursuers):
                paths = result["paths"]
                path = paths[index] if index < len(paths) else []
                pursuer_actions.append(
                    _planner_action(path[0] if path else None, _pursuer_action(environment, pursuer))
                )
    else:
        pursuer_actions, is_trained, checkpoint_message = _marl_pursuer_actions(
            environment, algorithm, checkpoint_path
        )

    predicted_positions: set[Position] = set()
    for pursuer, action in zip(environment.state.pursuers, pursuer_actions):
        next_pos = _position_after_action(environment, pursuer, action, environment.scenario.pursuer_speed)
        predicted_positions.add(pursuer)
        predicted_positions.add(next_pos)

    if environment.mode == GameMode.CAPTURE_THE_FLAG:
        evader_actions: list[Action] = [
            _evader_action(environment, evader, predicted_positions, index)
            for index, evader in enumerate(environment.state.evaders)
        ]
    else:
        evader_actions = [
            _evader_action(environment, evader, predicted_positions)
            for evader in environment.state.evaders
        ]

    return pursuer_actions, evader_actions, is_trained, checkpoint_message


def _ctf_attacker_estimate(belief: PursuerBelief, config: CTFKnowledgeConfig) -> Position | None:
    if belief.visible_flag_carrier is not None:
        return belief.visible_flag_carrier
    if belief.visible_evaders:
        return min(belief.visible_evaders)
    if belief.last_seen_evader is not None:
        position, seen_step = belief.last_seen_evader
        if 0 <= belief.current_step - seen_step < config.last_seen_steps and position not in belief.pursuer_positions:
            return position
    return None if belief.flag_alert_checked else belief.flag_alert_position


def _unknown_ctf_actions(
    perception: Perception,
    algorithm: str,
    config: CTFConfig,
    search_policy: SearchPolicy | None = None,
) -> tuple[list[Action], list[Action], bool, str | None]:
    """Plan CTF actions using only the perception-owned team beliefs."""
    if algorithm not in CLASSICAL_ALGORITHMS:
        raise ValueError("Unknown CTF requires a classical planner.")
    belief = perception.pursuer_belief
    estimate = _ctf_attacker_estimate(belief, perception.ctf_config)
    view = replace(planner_view(belief), evaders=(estimate,) if estimate is not None else ())
    planner = {"CBS": cbs_plan, "M*": mstar_plan, "Voronoi": voronoi_plan}[algorithm]
    positions = belief.pursuer_positions
    targets = assign_defender_targets(view, positions, estimate, FlagState(0 if belief.flag_taken else None), config)
    if estimate is None:
        guards = [] if belief.flag_taken else guard_indices(view, positions, config)
        guard_view = replace(view, pursuers=tuple(positions[index] for index in guards))
        guard_actions = plan_for_targets(planner, guard_view, [targets[index] for index in guards])
        search_indices = [index for index in range(len(positions)) if index not in guards]
        searcher = search_policy if search_policy is not None else FrontierSearch()
        search_actions = searcher.act(belief, tuple(positions[index] for index in search_indices)) if search_indices else []
        if len(search_actions) != len(search_indices) or any(action not in ACTION_NAMES for action in search_actions):
            raise ValueError("Search policy must return one valid action per searching defender.")
        pursuer_actions: list[Action] = ["stay"] * len(positions)
        for index, action in zip(guards, guard_actions):
            pursuer_actions[index] = action
        for index, action in zip(search_indices, search_actions):
            pursuer_actions[index] = action
    else:
        pursuer_actions = plan_for_targets(planner, view, targets)

    evader_actions = [attacker_belief_action(attacker) for attacker in perception.ctf_attacker_beliefs]
    return pursuer_actions, evader_actions, False, None


def _unknown_actions(
    environment: PursuitEvasionEnv,
    algorithm: str,
    perception: Perception,
    checkpoint_path: Path | None = None,
    viper_searcher: ViperSearcher | None = None,
    switch_on_detection: bool = True,
) -> tuple[list[Action], list[Action], bool, str | None]:
    """Selects actions from partial beliefs without changing Known behavior."""
    pursuer_belief = perception.pursuer_belief
    evader_belief = perception.evader_belief
    if algorithm in MARL_ALGORITHMS:
        pursuer_actions, is_trained, checkpoint_message = _marl_pursuer_actions(
            environment,
            algorithm,
            checkpoint_path,
            KnowledgeMode.UNKNOWN,
            perception,
        )
    elif (
        viper_searcher is not None
        and (pursuer_belief.visible_evaders or pursuer_belief.last_seen_evader)
    ):
        viper_searcher.selected_algorithm = algorithm
        viper_searcher.switch_on_detection = switch_on_detection
        viper_searcher.set_environment(environment)
        pursuer_actions = viper_searcher.act(
            pursuer_belief,
            pursuer_belief.pursuer_positions,
        )
    elif switch_on_detection and pursuer_belief.visible_evaders:
        view = planner_view(pursuer_belief, environment)
        planner = {"CBS": cbs_plan, "M*": mstar_plan, "Voronoi": voronoi_plan}[algorithm]
        result = planner(view)
        pursuer_actions = []
        for index, position in enumerate(pursuer_belief.pursuer_positions):
            paths = result["paths"]
            path = paths[index] if index < len(paths) else []
            pursuer_actions.append(
                _planner_action(path[0], explore_action(pursuer_belief, position))
                if path
                else explore_action(pursuer_belief, position)
            )
    else:
        pursuer_actions = [
            explore_action(pursuer_belief, position)
            for position in pursuer_belief.pursuer_positions
        ]

    evader_actions = []
    for position in environment.state.evaders:
        if evader_belief.known_goals:
            goal = min(
                evader_belief.known_goals,
                key=lambda candidate: abs(position[0] - candidate[0]) + abs(position[1] - candidate[1]),
            )
            evader_actions.append(
                target_action(evader_belief, position, goal, evader_belief.visible_pursuers)
            )
        else:
            evader_actions.append(
                explore_action(
                    evader_belief,
                    position,
                    evader_belief.visible_pursuers,
                )
            )
    if algorithm in MARL_ALGORITHMS:
        return pursuer_actions, evader_actions, is_trained, checkpoint_message
    return pursuer_actions, evader_actions, False, None


def _ctf_batch_metrics(episodes: list[dict], planning_seconds: list[float], episode_seconds: list[float]) -> dict[str, float | None]:
    """Aggregate episode percentages over all runs and event times over observed events."""
    if not episodes:
        raise ValueError("At least one CTF episode is required.")
    count = len(episodes)
    pickups = [info["pickup_step"] for info in episodes if info["pickup_step"] is not None]
    finishes = [info["time"] for info in episodes if info["captured"] or info["flag_captured"]]
    return {
        "defender_win_rate": 100 * sum(not info["flag_captured"] for info in episodes) / count,
        "flag_capture_rate": 100 * sum(info["flag_captured"] for info in episodes) / count,
        "flag_pickup_rate": 100 * len(pickups) / count,
        "mean_time_to_pickup": sum(pickups) / len(pickups) if pickups else None,
        "mean_time_to_capture_or_tag": sum(finishes) / len(finishes) if finishes else None,
        "tag_before_pickup_rate": 100 * sum(info["captured"] and info["pickup_step"] is None for info in episodes) / count,
        "tag_while_carrying_rate": 100 * sum(info["captured"] and info["pickup_step"] is not None for info in episodes) / count,
        "planning_time_ms": 1000 * sum(planning_seconds) / len(planning_seconds) if planning_seconds else None,
        "episode_time_ms": 1000 * sum(episode_seconds) / len(episode_seconds) if episode_seconds else None,
    }


def _ctf_unknown_metrics(episodes: list[dict]) -> dict[str, float | None]:
    """Detection-before-pickup counts only episodes with both events."""
    if not episodes:
        raise ValueError("At least one CTF episode is required.")
    detected = [episode["detection_step"] for episode in episodes if episode["detection_step"] is not None]
    return {
        "mean_time_to_first_detection": sum(detected) / len(detected) if detected else None,
        "detection_before_pickup_rate": 100 * sum(
            episode["detection_step"] is not None and episode["pickup_step"] is not None
            and episode["detection_step"] < episode["pickup_step"]
            for episode in episodes
        ) / len(episodes),
        "explored_percentage": sum(episode["explored_percentage"] for episode in episodes) / len(episodes),
    }


# Application Interface
class PursuitEvasionApp:
    """Main application supporting visual rollouts, batch benchmarks, and MARL training."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.mode = GameMode.PURE_PURSUIT
        self.algorithm = "CBS"
        self.custom_grid_size = 20
        self.custom_wall_density = 0.5
        self.custom_barrel_density = 0.1
        self.ctf_defender_radius = 3
        self.ctf_config = CTFConfig()
        self.ctf_knowledge_config = CTFKnowledgeConfig()
        self.ctf_search_policy: SearchPolicy = FrontierSearch()
        self.last_step_info: dict | None = None
        self.knowledge = KnowledgeMode.KNOWN
        self.switch_on_detection = True
        self.viper_searcher = ViperSearcher(selected_algorithm=self.algorithm)
        self.show_ground_truth = False

        self.environment: PursuitEvasionEnv | None = None
        self.perception: Perception | None = None
        self.detection_step: int | None = None
        self.checkpoint_path: Path | None = None
        self.checkpoint_message: str | None = None
        self.running = False
        self.paused = False
        self.is_checkpoint_active = False
        self._simulation_generation = 0

        self.started_at = 0.0
        self.elapsed = 0.0

        self.root = tk.Tk()
        self._configure_styles()
        self.root.title("Multi-Agent Pursuit-Evasion Platform")
        self.root.configure(bg=COLOR_BACKGROUND)
        self.root.minsize(950, 700)

        self.show_main_menu()

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(
            "Action.TButton",
            anchor="center",
            justify="center",
            font=("Segoe UI", 11, "bold"),
            padding=(18, 11),
            foreground=COLOR_TEXT_MAIN,
            background=COLOR_ACCENT,
            borderwidth=0,
        )
        style.map(
            "Action.TButton",
            background=[("active", "#3b82f6"), ("pressed", "#1d4ed8")],
            foreground=[("disabled", COLOR_TEXT_MUTED)],
        )

    def _clear(self) -> None:
        for child in self.root.winfo_children():
            child.destroy()

    def _frame(self) -> tk.Frame:
        frame = tk.Frame(self.root, bg=COLOR_BACKGROUND)
        frame.pack(fill=tk.BOTH, expand=True, padx=40, pady=30)
        return frame

    def _title(self, parent: tk.Misc, text: str, subtitle: str) -> None:
        tk.Label(parent, text=text, fg=COLOR_TEXT_MAIN, bg=COLOR_BACKGROUND, font=("Segoe UI", 24, "bold")).pack(pady=(15, 6))
        tk.Label(parent, text=subtitle, fg=COLOR_TEXT_MUTED, bg=COLOR_BACKGROUND, font=("Segoe UI", 11)).pack(pady=(0, 20))

    def _button(self, parent: tk.Misc, text: str, command, width: int = 28) -> None:
        ttk.Button(parent, text=text, command=command, width=width, style="Action.TButton").pack(pady=6)

    def _set_random_seed(self, entry: ttk.Entry, on_change=None) -> None:
        """Replace a seed entry with a valid random seed and refresh dependent UI."""
        entry.delete(0, tk.END)
        entry.insert(0, str(SEED_GENERATOR.randint(0, MAX_SEED)))
        if on_change is not None:
            on_change()

    def _browse_checkpoint(self) -> None:
        """Open file dialog to select a checkpoint file for resuming training."""
        filepath = filedialog.askopenfilename(
            title="Select checkpoint file to resume training",
            initialdir="checkpoints/MARL",
            filetypes=[("PyTorch Checkpoints", "*.pt"), ("All Files", "*.*")],
        )
        if filepath:
            self.train_checkpoint_path.delete(0, tk.END)
            self.train_checkpoint_path.insert(0, filepath)

    def _browse_batch_checkpoint(self) -> None:
        """Open file dialog to select a batch evaluation checkpoint file for resuming."""
        filepath = filedialog.askopenfilename(
            title="Select batch checkpoint file to resume evaluation",
            initialdir="checkpoints/Planners",
            filetypes=[("JSON Checkpoints", "*.json"), ("All Files", "*.*")],
        )
        if filepath:
            self.batch_checkpoint_path.delete(0, tk.END)
            self.batch_checkpoint_path.insert(0, filepath)

    # Main Menu Navigation
    def show_main_menu(self) -> None:
        """Renders main navigation hub."""
        self.running = False
        self._simulation_generation += 1
        self._clear()
        frame = self._frame()
        self._title(frame, "Multi-Agent Strategies for\n Pursuit-Evasion Games", "By Zack Haber")
        self._button(frame, "Interactive Simulation", self.show_scenario_config)
        self._button(frame, "Algorithm Evaluation", self.show_simulation_config) # Evaluates classical planners and MARL models across multiple seeds
        self._button(frame, "MARL Training Panel", self.show_marl_training_config)
        self._button(frame, "Quit Application", self.root.destroy)

    def _configuration_form(self, frame: tk.Frame, simulation: bool = False) -> tk.Frame:
        """Constructs configuration input form with live checkpoint detection."""
        form = tk.Frame(frame, bg=COLOR_BACKGROUND)
        form.pack(pady=8)

        def add_label(row: int, text: str) -> None:
            tk.Label(form, text=text, fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, font=("Segoe UI", 11)).grid(row=row, column=0, padx=10, pady=5, sticky="e")

        add_label(0, "Game Mode")
        self.config_mode = ttk.Combobox(form, values=("Maze", "Reach and Avoid", "Pure Pursuit", "Capture the Flag"), state="readonly", width=25)
        self.config_mode.set("Reach and Avoid")
        self.config_mode.grid(row=0, column=1, padx=10, pady=5)

        add_label(1, "Algorithm Family")
        self.config_family = ttk.Combobox(form, values=("Planner", "MARL"), state="readonly", width=25)
        self.config_family.set("Planner")
        self.config_family.grid(row=1, column=1, padx=10, pady=5)
        self.config_family.bind("<<ComboboxSelected>>", lambda *_: self._update_config_algorithms())

        add_label(7, "Environment Knowledge")
        self.config_knowledge = ttk.Combobox(
            form, values=("Known", "Unknown (Search)"), state="readonly", width=25
        )
        self.config_knowledge.set("Known")
        self.config_knowledge.grid(row=7, column=1, padx=10, pady=5)
        self.config_knowledge.bind("<<ComboboxSelected>>", lambda *_: self._update_config_algorithms())

        add_label(2, "Algorithm")
        self.config_algorithm = ttk.Combobox(form, values=CLASSICAL_ALGORITHMS, state="readonly", width=25)
        self.config_algorithm.set(CLASSICAL_ALGORITHMS[0])
        self.config_algorithm.grid(row=2, column=1, padx=10, pady=5)
        self.config_algorithm.bind("<<ComboboxSelected>>", lambda *_: self._check_checkpoint_status())

        add_label(3, "Scenario Seed")
        seed_controls = tk.Frame(form, bg=COLOR_BACKGROUND)
        seed_controls.grid(row=3, column=1, padx=10, pady=5)
        self.config_seed_entry = ttk.Entry(seed_controls, width=19, justify="center")
        self.config_seed_entry.insert(0, str(self.seed))
        self.config_seed_entry.pack(side=tk.LEFT)
        ttk.Button(
            seed_controls,
            text="Random",
            command=lambda: self._set_random_seed(
                self.config_seed_entry, self._refresh_checkpoint_availability
            ),
            width=8,
        ).pack(side=tk.LEFT, padx=(6, 0))
        self.config_seed_entry.bind("<KeyRelease>", lambda *_: self._refresh_checkpoint_availability())

        add_label(4, "Grid Size (X = Y)")
        self.config_size = ttk.Entry(form, width=28, justify="center")
        self.config_size.insert(0, "20")
        self.config_size.grid(row=4, column=1, padx=10, pady=5)
        self.config_size.bind("<KeyRelease>", lambda *_: self._refresh_checkpoint_availability())

        add_label(5, "Walls Density (0.0 - 1.0)")
        self.config_walls = ttk.Spinbox(form, from_=0.0, to=1.0, increment=0.1, width=25)
        self.config_walls.set("0.5")
        self.config_walls.grid(row=5, column=1, padx=10, pady=5)

        add_label(6, "Barrels Density (0.0 - 1.0)")
        self.config_barrels = ttk.Spinbox(form, from_=0.0, to=1.0, increment=0.1, width=25)
        self.config_barrels.set("0.1")
        self.config_barrels.grid(row=6, column=1, padx=10, pady=5)

        self.ctf_options = []
        for row, label, default in (
            (8, "Defender Spawn Radius", "3"),
            (9, "Number of Guards", "1"),
            (10, "Guard Radius", "5"),
        ):
            option_label = tk.Label(form, text=label, fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, font=("Segoe UI", 11))
            option_label.grid(row=row, column=0, padx=10, pady=5, sticky="e")
            entry = ttk.Entry(form, width=28, justify="center")
            entry.insert(0, default)
            entry.grid(row=row, column=1, padx=10, pady=5)
            self.ctf_options.append((option_label, entry))
            option_label.grid_remove()
            entry.grid_remove()
        self.config_defender_radius = self.ctf_options[0][1]
        self.config_guards = self.ctf_options[1][1]
        self.config_guard_radius = self.ctf_options[2][1]

        if simulation:
            add_label(11, "Number of Simulations")
            self.batch_runs = ttk.Entry(form, width=28, justify="center")
            self.batch_runs.insert(0, "10")
            self.batch_runs.grid(row=11, column=1, padx=10, pady=5)

        self.switch_detection_label = tk.Label(
            form, text="Switch to selected algorithm on detection",
            fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, font=("Segoe UI", 11),
        )
        self.switch_detection_label.grid(row=12, column=0, padx=10, pady=5, sticky="e")
        self.config_switch_detection = tk.BooleanVar(value=True)
        self.switch_detection_check = ttk.Checkbutton(
            form,
            variable=self.config_switch_detection,
        )
        self.switch_detection_check.grid(row=12, column=1, padx=10, pady=5, sticky="w")

        self.checkpoint_status_label = tk.Label(frame, text="", fg=COLOR_TEXT_MUTED, bg=COLOR_BACKGROUND, font=("Segoe UI", 10))
        self.checkpoint_status_label.pack(pady=4)

        self.config_error = tk.Label(frame, text="", fg=COLOR_ERROR, bg=COLOR_BACKGROUND, font=("Segoe UI", 10))
        self.config_error.pack(pady=4)
        self.config_mode.bind("<<ComboboxSelected>>", lambda *_: self._update_config_mode())
        return form

    def _update_config_mode(self) -> None:
        ctf = self.config_mode.get() == "Capture the Flag"
        for label, entry in self.ctf_options:
            for widget in (label, entry):
                widget.grid() if ctf else widget.grid_remove()
        for widget in (self.switch_detection_label, self.switch_detection_check):
            widget.grid_remove() if ctf else widget.grid()
        self.config_knowledge.configure(values=("Known", "Unknown (Search)"))
        self._update_config_algorithms()

    def _update_config_algorithms(self) -> None:
        unknown = self.config_knowledge.get() == "Unknown (Search)"
        seed = int(self.config_seed_entry.get().strip()) if self.config_seed_entry.get().strip().lstrip("-").isdigit() else self.seed
        grid_size = int(self.config_size.get().strip()) if self.config_size.get().strip().isdigit() else self.custom_grid_size
        knowledge = KnowledgeMode.UNKNOWN if unknown else KnowledgeMode.KNOWN
        ctf = self.config_mode.get() == "Capture the Flag"
        available_ctf = tuple(
            algorithm for algorithm in MARL_ALGORITHMS
            if _resolve_checkpoint_path(
                algorithm, seed, grid_size, DEFAULT_PURSUER_COUNT,
                knowledge=knowledge, game_mode=GameMode.CAPTURE_THE_FLAG,
            ) is not None
        ) if ctf else ()
        unknown_marl_available = any(
            _resolve_checkpoint_path(
                algorithm, seed, grid_size, DEFAULT_PURSUER_COUNT, knowledge=knowledge,
                game_mode={
                    "Maze": GameMode.MAZE,
                    "Reach and Avoid": GameMode.REACH_AVOID,
                    "Pure Pursuit": GameMode.PURE_PURSUIT,
                }[self.config_mode.get()],
            )
            for algorithm in MARL_ALGORITHMS
        ) if not ctf else False
        family_values = ("Planner", "MARL") if (bool(available_ctf) if ctf else not unknown or unknown_marl_available) else ("Planner",)
        self.config_family.configure(values=family_values)
        if self.config_family.get() not in family_values:
            self.config_family.set("Planner")
        values = (
            CLASSICAL_ALGORITHMS
            if self.config_family.get() == "Planner"
            else available_ctf if ctf else MARL_ALGORITHMS
        )
        self.config_algorithm.configure(values=values)
        if not ctf or self.config_algorithm.get() not in values:
            self.config_algorithm.set(values[0])
        self._check_checkpoint_status()

    def _refresh_checkpoint_availability(self) -> None:
        if self.config_mode.get() == "Capture the Flag":
            self._update_config_algorithms()
        else:
            self._check_checkpoint_status()

    def _check_checkpoint_status(self) -> None:
        if self.config_family.get() == "Planner":
            self.checkpoint_status_label.config(text="")
            return

        try:
            seed_val = int(self.config_seed_entry.get().strip())
        except ValueError:
            seed_val = self.seed
        try:
            grid_size = int(self.config_size.get().strip())
        except ValueError:
            grid_size = self.custom_grid_size

        ckpt_path = _resolve_checkpoint_path(
            self.config_algorithm.get(),
            seed_val,
            grid_size,
            DEFAULT_PURSUER_COUNT,
            knowledge=(
                KnowledgeMode.UNKNOWN
                if self.config_knowledge.get() == "Unknown (Search)"
                else KnowledgeMode.KNOWN
            ),
            game_mode={
                "Maze": GameMode.MAZE,
                "Reach and Avoid": GameMode.REACH_AVOID,
                "Pure Pursuit": GameMode.PURE_PURSUIT,
                "Capture the Flag": GameMode.CAPTURE_THE_FLAG,
            }[self.config_mode.get()],
        )
        if ckpt_path is not None:
            try:
                evaluation_mode = {
                    "Maze": GameMode.MAZE,
                    "Reach and Avoid": GameMode.REACH_AVOID,
                    "Pure Pursuit": GameMode.PURE_PURSUIT,
                    "Capture the Flag": GameMode.CAPTURE_THE_FLAG,
                }.get(self.config_mode.get(), GameMode.PURE_PURSUIT)
                warning = _checkpoint_configuration_warning(
                    ckpt_path,
                    evaluation_mode,
                    float(self.config_walls.get()),
                    float(self.config_barrels.get()),
                    KnowledgeMode.UNKNOWN
                    if self.config_knowledge.get() == "Unknown (Search)"
                    else KnowledgeMode.KNOWN,
                )
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                warning = f"Checkpoint metadata could not be read: {error}"
            if warning:
                self.checkpoint_status_label.config(
                    text=f"Checkpoint Found: {ckpt_path}\nWarning: {warning}",
                    fg=COLOR_FAILURE,
                )
            else:
                self.checkpoint_status_label.config(
                    text=f"Checkpoint Found: {ckpt_path}", fg=COLOR_SUCCESS
                )
        else:
            knowledge_suffix = (
                "_unknown"
                if self.config_knowledge.get() == "Unknown (Search)"
                else ""
            )
            expected = Path("checkpoints") / f"{self.config_algorithm.get().lower()}{knowledge_suffix}_{seed_val}[_best].pt"
            self.checkpoint_status_label.config(text=f"Warning: No Checkpoint Found ({expected}). Will use fallback policy.", fg=COLOR_FAILURE)

    def _read_configuration(self) -> bool:
        try:
            size = int(self.config_size.get().strip())
            walls = float(self.config_walls.get())
            barrels = float(self.config_barrels.get())
            seed_val = int(self.config_seed_entry.get().strip())
            if self.config_mode.get() == "Capture the Flag":
                defender_radius = int(self.config_defender_radius.get().strip())
                guards = int(self.config_guards.get().strip())
                guard_radius = int(self.config_guard_radius.get().strip())
        except ValueError:
            self.config_error.config(text="Enter valid numeric configuration values")
            return False

        if size < 5 or not 0 <= walls <= 1 or not 0 <= barrels <= 1:
            self.config_error.config(text="Size must be >= 5 and densities between 0.0 and 1.0")
            return False

        if self.config_mode.get() == "Capture the Flag":
            if defender_radius < 0 or not 0 <= guards <= DEFAULT_PURSUER_COUNT or guard_radius < 0:
                self.config_error.config(text=f"Radii must be non-negative and guards between 0 and {DEFAULT_PURSUER_COUNT}")
                return False
            if self.config_algorithm.get() in MARL_ALGORITHMS:
                knowledge = KnowledgeMode.UNKNOWN if self.config_knowledge.get() == "Unknown (Search)" else KnowledgeMode.KNOWN
                if _resolve_checkpoint_path(
                    self.config_algorithm.get(), seed_val, size, DEFAULT_PURSUER_COUNT,
                    knowledge=knowledge, game_mode=GameMode.CAPTURE_THE_FLAG,
                ) is None:
                    self.config_error.config(text="No matching CTF MARL checkpoint for this mode, knowledge, seed, grid size, and defender count.")
                    return False
            self.ctf_defender_radius = defender_radius
            self.ctf_config = CTFConfig(guards=guards, guard_radius=guard_radius)
        self.mode = {"Maze": GameMode.MAZE, "Reach and Avoid": GameMode.REACH_AVOID, "Pure Pursuit": GameMode.PURE_PURSUIT, "Capture the Flag": GameMode.CAPTURE_THE_FLAG}[self.config_mode.get()]
        self.knowledge = (
            KnowledgeMode.UNKNOWN
            if self.config_knowledge.get() == "Unknown (Search)"
            else KnowledgeMode.KNOWN
        )
        self.algorithm = self.config_algorithm.get()
        self.switch_on_detection = bool(self.config_switch_detection.get())
        self.viper_searcher.selected_algorithm = self.algorithm
        self.viper_searcher.switch_on_detection = self.switch_on_detection
        self.seed = seed_val
        self.custom_grid_size = size
        self.custom_wall_density = walls
        self.custom_barrel_density = barrels
        self.checkpoint_path = (
            _resolve_checkpoint_path(
                self.algorithm,
                self.seed,
                self.custom_grid_size,
                DEFAULT_PURSUER_COUNT,
                knowledge=self.knowledge,
                game_mode=self.mode,
            )
            if self.algorithm in MARL_ALGORITHMS
            else None
        )
        self.evaluation_warning = None
        if self.checkpoint_path is not None:
            self.evaluation_warning = _checkpoint_configuration_warning(
                self.checkpoint_path,
                self.mode,
                self.custom_wall_density,
                self.custom_barrel_density,
                self.knowledge,
            )
        self.checkpoint_message = None
        self.perception = None
        self.detection_step = None
        self.viper_searcher.reset_episode()
        return True

    # Interactive Simulations

    def show_scenario_config(self) -> None:
        self._clear()
        frame = self._frame()
        self._title(frame, "Interactive Simulation Configuration", "Configure live 2D step-by-step playback parameters.")
        self._configuration_form(frame, simulation=False)
        self._check_checkpoint_status()
        self._button(frame, "Launch Simulation", self._start_configured_scenario)
        self._button(frame, "Main Menu", self.show_main_menu)

    def _start_configured_scenario(self) -> None:
        if self._read_configuration():
            self.start_simulation(self.seed)

    # Algorithm Evaluations

    def show_simulation_config(self) -> None:
        self._clear()
        frame = self._frame()
        self._title(frame, "Algorithm Evaluation Configuration", "Run headless evaluations across seeds to calculate performance metrics.")
        form = self._configuration_form(frame, simulation=True)
        self._check_checkpoint_status()
        
        # Add Resume from Batch Checkpoint Section
        add_label = lambda row, text: tk.Label(form, text=text, fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, font=("Segoe UI", 11)).grid(row=row, column=0, padx=10, pady=5, sticky="e")
        add_label(13, "Resume from Batch Checkpoint")
        checkpoint_controls = tk.Frame(form, bg=COLOR_BACKGROUND)
        checkpoint_controls.grid(row=13, column=1, padx=10, pady=5, sticky="ew")
        self.batch_checkpoint_path = ttk.Entry(checkpoint_controls, width=22, justify="left")
        self.batch_checkpoint_path.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(
            checkpoint_controls,
            text="Browse",
            command=self._browse_batch_checkpoint,
            width=8,
        ).pack(side=tk.LEFT, padx=(6, 0))
        tk.Label(checkpoint_controls, text="(Leave empty for new run)", fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(6, 0))
        
        self._button(frame, "Run  Evaluation", self._start_batch_simulation)
        self._button(frame, "Main Menu", self.show_main_menu)

    def _start_batch_simulation(self) -> None:
        try:
            runs = int(self.batch_runs.get().strip())
        except ValueError:
            self.config_error.config(text="Enter a valid whole number of simulation runs")
            return

        if not 1 <= runs <= 10000:
            self.config_error.config(text="Enter between 1 and 10,000 simulations")
            return

        if not self._read_configuration():
            return

        if self.algorithm in MARL_ALGORITHMS and self.checkpoint_path is None:
            proceed = messagebox.askyesno(
                "No MARL checkpoint",
                "No checkpoint matches this MARL configuration. Run the batch with the BFS fallback policy?",
            )
            if not proceed:
                return

        # Get batch checkpoint path BEFORE clearing UI
        batch_checkpoint_path = self.batch_checkpoint_path.get().strip() if hasattr(self, 'batch_checkpoint_path') and self.batch_checkpoint_path.get() else None

        self._clear()
        frame = self._frame()
        self._title(frame, "Running Batch Benchmark", f"Evaluating {self.algorithm} across {runs} episode seed(s)...")
        self.batch_progress = tk.Label(frame, text="Calculating success rate, latency, and path efficiency...", fg=COLOR_TEXT_MUTED, bg=COLOR_BACKGROUND, font=("Segoe UI", 11))
        self.batch_progress.pack(pady=20)
        Thread(target=self._run_batch_worker, args=(runs, batch_checkpoint_path), daemon=True).start()

    def _run_batch_worker(self, runs: int, resume_checkpoint: str | None = None) -> None:
        try:
            import json
            from pathlib import Path
            
            base_seed = self.seed
            captured = 0
            trained_steps = 0
            total_steps = 0
            explored_percentages: list[float] = []
            detection_steps: list[int] = []
            detected_episodes = 0
            capture_steps: list[int] = []
            planning_seconds: list[float] = []
            episode_seconds: list[float] = []
            ctf_episodes: list[dict] = []
            
            # Load checkpoint if resuming
            start_index = 0
            if resume_checkpoint and Path(resume_checkpoint).exists():
                try:
                    with open(resume_checkpoint, 'r') as f:
                        checkpoint_data = json.load(f)
                    start_index = checkpoint_data.get("completed_runs", 0)
                    captured = checkpoint_data.get("captured", 0)
                    trained_steps = checkpoint_data.get("trained_steps", 0)
                    total_steps = checkpoint_data.get("total_steps", 0)
                    explored_percentages = checkpoint_data.get("explored_percentages", [])
                    detection_steps = checkpoint_data.get("detection_steps", [])
                    detected_episodes = checkpoint_data.get("detected_episodes", 0)
                    capture_steps = checkpoint_data.get("capture_steps", [])
                    planning_seconds = checkpoint_data.get("planning_seconds", [])
                    episode_seconds = checkpoint_data.get("episode_seconds", [])
                    ctf_episodes = checkpoint_data.get("ctf_episodes", [])
                    self.root.after(0, lambda: self.batch_progress.config(text=f"Resuming from run {start_index + 1} of {runs}..."))
                except Exception as e:
                    self.root.after(0, lambda e=e: self.batch_progress.config(text=f"Warning: Could not load checkpoint: {e}. Starting fresh."))
                    start_index = 0

            for index in range(start_index, runs):
                episode_seed = (base_seed + index) % (2**32)
                scenario = generate_scenario(
                    ScenarioSpec(grid_size=self.custom_grid_size, wall_density=self.custom_wall_density, barrel_density=self.custom_barrel_density, seed=episode_seed, defender_radius=self.ctf_defender_radius),
                    self.mode,
                )
                environment = PursuitEvasionEnv(
                    scenario,
                    self.mode,
                    max_steps=self._max_steps_for_mode(scenario.rows, scenario.cols),
                    seed=episode_seed,
                )
                environment.reset()
                if self.knowledge == KnowledgeMode.UNKNOWN and hasattr(self, "viper_searcher"):
                    self.viper_searcher.reset_episode()
                perception = (
                    Perception(ctf_config=self.ctf_knowledge_config)
                    if self.knowledge == KnowledgeMode.UNKNOWN and self.mode == GameMode.CAPTURE_THE_FLAG
                    else Perception() if self.knowledge == KnowledgeMode.UNKNOWN else None
                )
                episode_detection_step: int | None = 0 if self.knowledge == KnowledgeMode.KNOWN else None
                episode_started = perf_counter()
                info: dict = {"captured": False, "time": 0}

                while not environment.done:
                    planning_started = perf_counter()
                    if self.knowledge == KnowledgeMode.UNKNOWN and self.mode == GameMode.CAPTURE_THE_FLAG:
                        pursuer_actions, evader_actions, is_trained, checkpoint_message = _autonomous_actions(
                            environment, self.algorithm, self.checkpoint_path, self.knowledge,
                            perception, ctf_config=self.ctf_config, ctf_search_policy=self.ctf_search_policy,
                        )
                    elif self.knowledge == KnowledgeMode.UNKNOWN:
                        pursuer_actions, evader_actions, is_trained, checkpoint_message = _autonomous_actions(
                            environment,
                            self.algorithm,
                            self.checkpoint_path,
                            self.knowledge,
                            perception,
                            self.viper_searcher,
                            self.switch_on_detection,
                        )
                    elif self.mode == GameMode.CAPTURE_THE_FLAG:
                        pursuer_actions, evader_actions, is_trained, checkpoint_message = _autonomous_actions(
                            environment, self.algorithm, self.checkpoint_path, self.knowledge,
                            perception, ctf_config=self.ctf_config,
                        )
                    else:
                        pursuer_actions, evader_actions, is_trained, checkpoint_message = _autonomous_actions(
                            environment,
                            self.algorithm,
                            self.checkpoint_path,
                            self.knowledge,
                            perception,
                        )
                    self.checkpoint_message = checkpoint_message
                    trained_steps += int(is_trained)
                    total_steps += 1
                    if (
                        self.knowledge == KnowledgeMode.UNKNOWN
                        and perception is not None
                        and perception.pursuer_belief.visible_evaders
                        and episode_detection_step is None
                    ):
                        episode_detection_step = environment.state.step_count
                    planning_seconds.append(perf_counter() - planning_started)
                    _, _, _, _, info = environment.step(pursuer_actions, evader_actions)

                if self.mode == GameMode.CAPTURE_THE_FLAG and perception is not None:
                    perception.update(environment)
                    if perception.pursuer_belief.visible_evaders and episode_detection_step is None:
                        episode_detection_step = environment.state.step_count
                    info = {
                        **info,
                        "detection_step": episode_detection_step,
                        "explored_percentage": perception.pursuer_belief.coverage(),
                    }
                if self.knowledge == KnowledgeMode.UNKNOWN and perception is not None:
                    explored_percentages.append(perception.pursuer_belief.coverage())
                    if episode_detection_step is not None:
                        detection_steps.append(episode_detection_step)
                        detected_episodes += 1
                else:
                    explored_percentages.append(100.0)
                    detection_steps.append(0)
                    detected_episodes += 1
                episode_seconds.append(perf_counter() - episode_started)
                if self.mode == GameMode.CAPTURE_THE_FLAG:
                    ctf_episodes.append(info)
                if bool(info.get("captured")):
                    captured += 1
                    capture_steps.append(int(info.get("time", 0)))
                
                # Save checkpoint after each episode
                if resume_checkpoint:
                    try:
                        checkpoint_dir = Path(resume_checkpoint).parent
                        checkpoint_dir.mkdir(parents=True, exist_ok=True)
                        checkpoint_data = {
                            "completed_runs": index + 1,
                            "total_runs": runs,
                            "captured": captured,
                            "trained_steps": trained_steps,
                            "total_steps": total_steps,
                            "explored_percentages": explored_percentages,
                            "detection_steps": detection_steps,
                            "detected_episodes": detected_episodes,
                            "capture_steps": capture_steps,
                            "planning_seconds": planning_seconds,
                            "episode_seconds": episode_seconds,
                            "ctf_episodes": ctf_episodes,
                        }
                        with open(resume_checkpoint, 'w') as f:
                            json.dump(checkpoint_data, f, indent=2)
                    except Exception:
                        pass  # Silently fail if checkpoint save fails

            if self.mode == GameMode.CAPTURE_THE_FLAG:
                ctf_results = _ctf_batch_metrics(ctf_episodes, planning_seconds, episode_seconds)
                if self.knowledge == KnowledgeMode.UNKNOWN:
                    ctf_results.update(_ctf_unknown_metrics(ctf_episodes))
                self.root.after(0, lambda: self._show_ctf_batch_results(ctf_results, runs))
                return

            results = (
                captured / runs * 100,
                sum(capture_steps) / len(capture_steps) if capture_steps else 0.0,
                sum(planning_seconds) / len(planning_seconds) * 1000,
                sum(episode_seconds) / len(episode_seconds) * 1000,
                trained_steps / total_steps * 100 if total_steps else 0.0,
                sum(explored_percentages) / len(explored_percentages),
                sum(detection_steps) / len(detection_steps) if detection_steps else 0.0,
                detected_episodes / runs * 100,
            )
            self.root.after(0, lambda: self._show_batch_results(results, runs))
        except Exception as error:
            self.root.after(0, lambda error=error: self._show_batch_error(error))

    def _show_ctf_batch_results(self, results: dict[str, float | None], runs: int) -> None:
        self._clear()
        frame = self._frame()
        self._title(frame, "CTF Benchmark Results", f"{self.algorithm} ({runs} Runs) | Mode: Capture the Flag | Knowledge: {self.knowledge.value}")
        labels = (
            ("Defender win rate", "defender_win_rate", "%"),
            ("Flag capture rate", "flag_capture_rate", "%"),
            ("Flag pickup rate", "flag_pickup_rate", "%"),
            ("Mean steps to pickup", "mean_time_to_pickup", ""),
            ("Mean steps to capture or tag", "mean_time_to_capture_or_tag", ""),
            ("Tag before pickup rate", "tag_before_pickup_rate", "%"),
            ("Tag while carrying rate", "tag_while_carrying_rate", "%"),
            ("Decision time per step", "planning_time_ms", " ms"),
            ("Mean episode time", "episode_time_ms", " ms"),
        )
        if self.knowledge == KnowledgeMode.UNKNOWN:
            labels += (
                ("Mean steps to first detection", "mean_time_to_first_detection", ""),
                ("Detection before pickup rate", "detection_before_pickup_rate", "%"),
                ("Mean explored area", "explored_percentage", "%"),
            )
        lines = []
        for label, key, suffix in labels:
            value = results[key]
            lines.append(f"{label}: {value:.2f}{suffix}" if value is not None else f"{label}: N/A")
        tk.Label(frame, text="\n".join(lines), fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, justify=tk.LEFT, font=("Segoe UI", 12)).pack(pady=20)
        self._button(frame, "Export CSV", lambda: self._export_ctf_results(results, runs))
        self._button(frame, "Run New Benchmark", self.show_simulation_config)
        self._button(frame, "Main Menu", self.show_main_menu)

    def _export_ctf_results(self, results: dict[str, float | None], runs: int) -> None:
        path = filedialog.asksaveasfilename(
            title="Export CTF benchmark", defaultextension=".csv",
            filetypes=(("CSV files", "*.csv"),),
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow((
                    "algorithm", "mode", "knowledge", "runs", "seed", "grid_size", "wall_density",
                    "barrel_density", "defender_radius", "guards", "guard_radius", *results,
                ))
                writer.writerow((
                    self.algorithm, self.mode.value, self.knowledge.value, runs, self.seed, self.custom_grid_size,
                    self.custom_wall_density, self.custom_barrel_density, self.ctf_defender_radius,
                    self.ctf_config.guards, self.ctf_config.guard_radius, *results.values(),
                ))
        except OSError as error:
            messagebox.showerror("Export failed", str(error))

    def _show_batch_results(self, results: tuple[float, ...], runs: int) -> None:
        (
            success_rate,
            average_steps,
            latency_ms,
            average_time_ms,
            trained_percentage,
            explored_percentage,
            detection_steps,
            detection_rate,
        ) = results
        self._clear()
        frame = self._frame()
        self._title(
            frame,
            "Benchmark Results Summary",
            f"{self.algorithm} ({runs} Runs) | Mode: {MODE_LABELS[self.mode]} | "
            f"Knowledge: {self.knowledge.value}",
        )
        result_text = (
            f"• Success Rate (%): {success_rate:.1f}%\n\n"
            f"• Path Efficiency (Avg Steps to Capture): {average_steps:.1f}\n\n"
            f"• Latency / Decision Time per Step: {latency_ms:.3f} ms\n\n"
            f"• Total Average Episode Execution Time: {average_time_ms:.3f} ms\n\n"
            f"• Trained policy used in {trained_percentage:.1f}% of steps\n\n"
            f"• Explored Area (Avg): {explored_percentage:.1f}%\n\n"
            f"• Time to First Detection (Avg Steps): {detection_steps:.1f}\n\n"
            f"• Detection Rate: {detection_rate:.1f}%"
        )
        tk.Label(frame, text=result_text, fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, justify=tk.LEFT, font=("Segoe UI", 12)).pack(pady=20)
        if trained_percentage < 100:
            tk.Label(
                frame,
                text="Warning: The trained policy was not used for every step.",
                fg=COLOR_FAILURE,
                bg=COLOR_BACKGROUND,
                font=("Segoe UI", 11),
            ).pack()
        if getattr(self, "evaluation_warning", None):
            tk.Label(
                frame,
                text=f"Warning: {self.evaluation_warning}",
                fg=COLOR_FAILURE,
                bg=COLOR_BACKGROUND,
                font=("Segoe UI", 11),
                wraplength=700,
                justify=tk.LEFT,
            ).pack()
        self._button(frame, "Run New Benchmark", self.show_simulation_config)
        self._button(frame, "Main Menu", self.show_main_menu)

    def _show_batch_error(self, error: Exception) -> None:
        self._clear()
        frame = self._frame()
        self._title(frame, "Benchmark Execution Error", "An error occurred during evaluation.")
        tk.Label(frame, text=str(error), fg=COLOR_ERROR, bg=COLOR_BACKGROUND, wraplength=650, justify=tk.LEFT, font=("Segoe UI", 11)).pack(pady=20)
        self._button(frame, "Try Again", self.show_simulation_config)
        self._button(frame, "Main Menu", self.show_main_menu)

    # MARL Training Panel
    def show_marl_training_config(self) -> None:
        self._clear()
        frame = self._frame()
        self._title(frame, "MARL Offline Training Panel", "Train multi-agent neural network models and export weight checkpoints.")

        form = tk.Frame(frame, bg=COLOR_BACKGROUND)
        form.pack(pady=8)

        def add_label(row: int, text: str) -> None:
            tk.Label(form, text=text, fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, font=("Segoe UI", 11)).grid(row=row, column=0, padx=10, pady=5, sticky="e")

        add_label(0, "MARL Algorithm")
        self.train_alg = ttk.Combobox(form, values=MARL_ALGORITHMS, state="readonly", width=25)
        self.train_alg.set("QMIX")
        self.train_alg.grid(row=0, column=1, padx=10, pady=5)

        add_label(1, "Training Episodes")
        self.train_episodes = ttk.Entry(form, width=28, justify="center")
        self.train_episodes.insert(0, "100")
        self.train_episodes.grid(row=1, column=1, padx=10, pady=5)

        add_label(2, "Scenario Seed")
        seed_controls = tk.Frame(form, bg=COLOR_BACKGROUND)
        seed_controls.grid(row=2, column=1, padx=10, pady=5)
        self.train_seed = ttk.Entry(seed_controls, width=19, justify="center")
        self.train_seed.insert(0, "0")
        self.train_seed.pack(side=tk.LEFT)
        ttk.Button(
            seed_controls,
            text="Random",
            command=lambda: self._set_random_seed(self.train_seed),
            width=8,
        ).pack(side=tk.LEFT, padx=(6, 0))

        add_label(3, "Grid Size")
        self.train_size = ttk.Entry(form, width=28, justify="center")
        self.train_size.insert(0, "20")
        self.train_size.grid(row=3, column=1, padx=10, pady=5)

        add_label(4, "Pursuers Count")
        self.train_pursuers = ttk.Entry(form, width=28, justify="center")
        self.train_pursuers.insert(0, "4")
        self.train_pursuers.grid(row=4, column=1, padx=10, pady=5)

        add_label(5, "Game Mode")
        self.train_mode = ttk.Combobox(
            form,
            values=("Maze", "Reach and Avoid", "Pure Pursuit", "Capture the Flag"),
            state="readonly",
            width=25,
        )
        self.train_mode.set("Pure Pursuit")
        self.train_mode.grid(row=5, column=1, padx=10, pady=5)

        add_label(6, "Evader Behaviour")
        self.train_evader_policy = ttk.Combobox(
            form,
            values=("Scripted Flee",),
            state="readonly",
            width=25,
        )
        self.train_evader_policy.set("Scripted Flee")
        self.train_evader_policy.grid(row=6, column=1, padx=10, pady=5)
        self.train_mode.bind("<<ComboboxSelected>>", lambda *_: self._update_train_mode())

        add_label(7, "Density Caps")
        self.train_cap_densities = tk.BooleanVar(value=True)
        ttk.Checkbutton(form, variable=self.train_cap_densities).grid(
            row=7, column=1, padx=10, pady=5, sticky="w"
        )

        add_label(8, "Wall Density")
        self.train_wall_density = ttk.Entry(form, width=28, justify="center")
        self.train_wall_density.insert(0, "0.2")
        self.train_wall_density.grid(row=8, column=1, padx=10, pady=5)

        add_label(9, "Barrel Density")
        self.train_barrel_density = ttk.Entry(form, width=28, justify="center")
        self.train_barrel_density.insert(0, "0.0")
        self.train_barrel_density.grid(row=9, column=1, padx=10, pady=5)

        add_label(10, "Environment Knowledge")
        self.train_knowledge = ttk.Combobox(
            form,
            values=("Known", "Unknown (Search)"),
            state="readonly",
            width=25,
        )
        self.train_knowledge.set("Known")
        self.train_knowledge.grid(row=10, column=1, padx=10, pady=5)

        # Resume from Checkpoint Section
        add_label(11, "Resume from Checkpoint")
        checkpoint_controls = tk.Frame(form, bg=COLOR_BACKGROUND)
        checkpoint_controls.grid(row=11, column=1, padx=10, pady=5, sticky="ew")
        self.train_checkpoint_path = ttk.Entry(checkpoint_controls, width=22, justify="left")
        self.train_checkpoint_path.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(
            checkpoint_controls,
            text="Browse",
            command=self._browse_checkpoint,
            width=8,
        ).pack(side=tk.LEFT, padx=(6, 0))
        tk.Label(checkpoint_controls, text="(Leave empty for new run)", fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=(6, 0))

        self.train_error = tk.Label(frame, text="", fg=COLOR_ERROR, bg=COLOR_BACKGROUND, font=("Segoe UI", 10))
        self.train_error.pack(pady=4)

        self._button(frame, "Start Model Training", self._start_marl_training)
        self._button(frame, "Main Menu", self.show_main_menu)

    def _update_train_mode(self) -> None:
        if self.train_mode.get() == "Capture the Flag":
            self.train_evader_policy.configure(values=("Scripted CTF",))
            self.train_evader_policy.set("Scripted CTF")
        else:
            self.train_evader_policy.configure(values=("Scripted Flee",))
            if self.train_evader_policy.get() == "Scripted CTF":
                self.train_evader_policy.set("Scripted Flee")

    def _start_marl_training(self) -> None:
        try:
            alg = self.train_alg.get()
            episodes = int(self.train_episodes.get().strip())
            seed = int(self.train_seed.get().strip())
            grid_size = int(self.train_size.get().strip())
            pursuers = int(self.train_pursuers.get().strip())
            wall_density = float(self.train_wall_density.get().strip())
            barrel_density = float(self.train_barrel_density.get().strip())
            mode = {
                "Maze": GameMode.MAZE,
                "Reach and Avoid": GameMode.REACH_AVOID,
                "Pure Pursuit": GameMode.PURE_PURSUIT,
                "Capture the Flag": GameMode.CAPTURE_THE_FLAG,
            }[self.train_mode.get()]
            evader_policy = {
                "Scripted Flee": "scripted_flee",
                "Scripted CTF": "scripted_ctf",
            }[self.train_evader_policy.get()]
            cap_densities = bool(self.train_cap_densities.get())
            knowledge = (
                KnowledgeMode.UNKNOWN
                if self.train_knowledge.get() == "Unknown (Search)"
                else KnowledgeMode.KNOWN
            )
            # Get checkpoint path BEFORE clearing UI
            checkpoint_path = self.train_checkpoint_path.get().strip() if self.train_checkpoint_path.get() else None
        except ValueError:
            self.train_error.config(text="Enter valid numeric parameters for training setup")
            return

        self._clear()
        frame = self._frame()
        self._title(frame, "Training MARL Model...", f"{alg} | Seed {seed} | {episodes} Episodes")

        self.train_progress_label = tk.Label(frame, text="Initializing training pipeline...", fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, font=("Segoe UI", 11))
        self.train_progress_label.pack(pady=10)

        log_frame = tk.Frame(frame, bg=COLOR_BACKGROUND)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        log_frame.grid_rowconfigure(0, weight=1)
        log_frame.grid_columnconfigure(0, weight=1)

        self.train_log_box = tk.Text(
            log_frame,
            height=24,
            width=115,
            wrap=tk.NONE,
            bg="#0f172a",
            fg=COLOR_TEXT_LIGHT,
            insertbackground=COLOR_TEXT_LIGHT,
            font=("Consolas", 10),
        )
        self.train_log_box.grid(row=0, column=0, sticky="nsew")

        vertical_scrollbar = ttk.Scrollbar(
            log_frame, orient=tk.VERTICAL, command=self.train_log_box.yview
        )
        vertical_scrollbar.grid(row=0, column=1, sticky="ns")
        horizontal_scrollbar = ttk.Scrollbar(
            log_frame, orient=tk.HORIZONTAL, command=self.train_log_box.xview
        )
        horizontal_scrollbar.grid(row=1, column=0, sticky="ew")
        self.train_log_box.configure(
            yscrollcommand=vertical_scrollbar.set,
            xscrollcommand=horizontal_scrollbar.set,
        )

        button_frame = tk.Frame(frame, bg=COLOR_BACKGROUND)
        button_frame.pack(pady=10)
        self.train_stop_button = ttk.Button(
            button_frame,
            text="Stop Training & Return to Menu",
            command=self._stop_marl_training,
        )
        self.train_stop_button.pack()

        self.train_active = True
        self.current_trainer = None
        
        Thread(
            target=self._run_training_worker,
            args=(
                alg,
                seed,
                episodes,
                grid_size,
                pursuers,
                mode,
                evader_policy,
                cap_densities,
                knowledge,
                checkpoint_path,
                wall_density,
                barrel_density,
            ),
            daemon=True,
        ).start()

    def _stop_marl_training(self) -> None:
        if self.current_trainer:
            self.current_trainer.stop_training()
        self.train_active = False
        self.root.after(500, self.show_main_menu)

    def _run_training_worker(
        self,
        alg: str,
        seed: int,
        episodes: int,
        grid_size: int,
        pursuers: int,
        training_mode: GameMode = GameMode.PURE_PURSUIT,
        evader_policy: str = "scripted_flee",
        cap_densities: bool = True,
        knowledge: KnowledgeMode = KnowledgeMode.KNOWN,
        resume_checkpoint: str | None = None,
        wall_density: float = 0.2,
        barrel_density: float = 0.0,
    ) -> None:
        try:
            trainer = TorchMixer(
                algorithm=alg,
                seed=seed,
                checkpoint_dir="checkpoints",
                grid_size=grid_size,
                pursuers=pursuers,
                training_mode=training_mode,
                evader_policy=evader_policy,
                cap_densities=cap_densities,
                knowledge=knowledge,
                ctf_knowledge_config=self.ctf_knowledge_config,
                wall_density=wall_density,
                barrel_density=barrel_density,
            )
            self.current_trainer = trainer

            def callback(
                ep: int,
                total_ep: int,
                reward: float,
                loss: float,
                captured: bool,
                steps: int,
                reward_average: float,
                loss_average: float,
            ):
                result = "Yes" if captured else "No"
                msg = (
                    f"Episode {ep}/{total_ep} | Reward: {reward:.2f} | "
                    f"TD Loss: {loss:.4f} | Captured: {result} | Steps: {steps} | "
                    f"25-Ep Avg Reward: {reward_average:.2f} | "
                    f"25-Ep Avg Loss: {loss_average:.4f}\n"
                )
                self.root.after(0, lambda: self._update_train_progress(ep, total_ep, msg))

            # Use the provided checkpoint or leave as None for new training
            result = trainer.train(episodes=episodes, callback=callback, resume_from_checkpoint=resume_checkpoint)
            if self.train_active:
                self.root.after(0, lambda: self._show_training_complete(result))
        except Exception as error:
            if self.train_active:
                self.root.after(0, lambda error=error: self._show_train_error(error))

    def _update_train_progress(self, ep: int, total_ep: int, log_msg: str) -> None:
        self.train_progress_label.config(text=f"Progress: Episode {ep} of {total_ep} completed")
        self.train_log_box.insert(tk.END, log_msg)
        self.train_log_box.see(tk.END)

    def _show_training_complete(self, result) -> None:
        self._clear()
        frame = self._frame()
        self._title(frame, "Training Completed!", f"Successfully exported model checkpoint for {result.algorithm}")
        info_text = (
            f"Checkpoint File: {result.checkpoint}\n"
            f"Final Avg Reward: {sum(result.rewards[-10:]) / max(1, len(result.rewards[-10:])):.2f}\n"
            f"Final Avg Loss: {sum(result.losses[-10:]) / max(1, len(result.losses[-10:])):.4f}\n"
            f"Final Capture Rate: {sum(result.captures[-10:]) / max(1, len(result.captures[-10:])):.1%}\n"
            f"Final Avg Steps: {sum(result.steps[-10:]) / max(1, len(result.steps[-10:])):.1f}\n"
            f"Best Checkpoint: {result.best_checkpoint or 'Not saved'}"
        )
        if result.evaluation_defender_win_rates:
            tag_steps = result.evaluation_mean_tag_steps[-1]
            tag_text = f"{tag_steps:.1f}" if tag_steps is not None else "N/A"
            info_text += (
                f"\nEvaluation Defender Win Rate: {result.evaluation_defender_win_rates[-1]:.1%}"
                f"\nEvaluation Flag Capture Rate: {result.evaluation_flag_capture_rates[-1]:.1%}"
                f"\nEvaluation Mean Steps to Tag: {tag_text}"
            )
        tk.Label(frame, text=info_text, fg=COLOR_SUCCESS, bg=COLOR_BACKGROUND, font=("Segoe UI", 12), justify=tk.LEFT).pack(pady=20)
        self._button(frame, "Run Visual Rollout", self.show_scenario_config)
        self._button(frame, "Main Menu", self.show_main_menu)

    def _show_train_error(self, error: Exception) -> None:
        self._clear()
        frame = self._frame()
        self._title(frame, "Training Failure", "Model training process failed.")
        tk.Label(frame, text=str(error), fg=COLOR_ERROR, bg=COLOR_BACKGROUND, font=("Segoe UI", 11)).pack(pady=20)
        self._button(frame, "Try Again", self.show_marl_training_config)
        self._button(frame, "Main Menu", self.show_main_menu)

    # Live Simulation Rendering

    def _max_steps_for_mode(self, rows: int, cols: int) -> int:
        if self.knowledge == KnowledgeMode.UNKNOWN:
            return UNKNOWN_MAX_STEPS_MULTIPLIER * rows * cols
        return 200

    def _create_environment(
        self,
        seed: int,
        grid_size: int,
        wall_density: float,
        barrel_density: float,
        mode: GameMode,
        knowledge: KnowledgeMode,
        defender_radius: int = 3,
    ) -> PursuitEvasionEnv:
        spec = ScenarioSpec(
            grid_size=grid_size,
            wall_density=wall_density,
            barrel_density=barrel_density,
            seed=seed,
            defender_radius=defender_radius,
        )
        scenario = generate_scenario(spec, mode)
        environment = PursuitEvasionEnv(
            scenario,
            mode,
            max_steps=(
                UNKNOWN_MAX_STEPS_MULTIPLIER * scenario.rows * scenario.cols
                if knowledge == KnowledgeMode.UNKNOWN
                else 200
            ),
        )
        environment.reset()
        return environment

    def _new_environment(self) -> PursuitEvasionEnv:
        environment = self._create_environment(
            self.seed,
            self.custom_grid_size,
            self.custom_wall_density,
            self.custom_barrel_density,
            self.mode,
            self.knowledge,
            self.ctf_defender_radius,
        )
        self.perception = (
            Perception(ctf_config=self.ctf_knowledge_config)
            if self.knowledge == KnowledgeMode.UNKNOWN and self.mode == GameMode.CAPTURE_THE_FLAG
            else Perception() if self.knowledge == KnowledgeMode.UNKNOWN else None
        )
        self.detection_step = 0 if self.knowledge == KnowledgeMode.KNOWN else None
        return environment

    def start_simulation(self, seed: int | None = None) -> None:
        self.seed = seed if seed is not None else SEED_GENERATOR.randrange(0, 2**32)
        self._simulation_generation += 1
        generation = self._simulation_generation
        self.running = False
        self._show_simulation_loading()
        Thread(
            target=self._load_simulation,
            args=(
                generation,
                self.seed,
                self.custom_grid_size,
                self.custom_wall_density,
                self.custom_barrel_density,
                self.mode,
                self.knowledge,
                self.ctf_defender_radius,
            ),
            daemon=True,
        ).start()

    def _show_simulation_loading(self) -> None:
        self._clear()
        frame = self._frame()
        self._title(frame, "Preparing Simulation", f"Generating seed {self.seed}...")
        tk.Label(
            frame,
            text="The simulation will appear when the scenario is ready.",
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BACKGROUND,
            font=("Segoe UI", 11),
        ).pack(pady=20)

    def _load_simulation(
        self,
        generation: int,
        seed: int,
        grid_size: int,
        wall_density: float,
        barrel_density: float,
        mode: GameMode,
        knowledge: KnowledgeMode,
        defender_radius: int,
    ) -> None:
        try:
            environment = self._create_environment(
                seed,
                grid_size,
                wall_density,
                barrel_density,
                mode,
                knowledge,
                defender_radius,
            )
        except (RuntimeError, ValueError) as error:
            self.root.after(
                0,
                lambda error=error: self._finish_simulation_load(generation, None, error),
            )
            return
        self.root.after(
            0,
            lambda: self._finish_simulation_load(generation, environment, None),
        )

    def _finish_simulation_load(
        self,
        generation: int,
        environment: PursuitEvasionEnv | None,
        error: Exception | None,
    ) -> None:
        if generation != self._simulation_generation:
            return
        if error is not None:
            self._show_runtime_error("Could not create the scenario", error)
            return
        if environment is None:
            self._show_runtime_error(
                "Could not create the scenario",
                RuntimeError("Scenario generation returned no environment."),
            )
            return

        self.environment = environment
        self.last_step_info = None
        self.perception = (
            Perception(ctf_config=self.ctf_knowledge_config)
            if self.knowledge == KnowledgeMode.UNKNOWN and self.mode == GameMode.CAPTURE_THE_FLAG
            else Perception() if self.knowledge == KnowledgeMode.UNKNOWN else None
        )
        self.detection_step = 0 if self.knowledge == KnowledgeMode.KNOWN else None
        self.elapsed = 0.0
        self.started_at = perf_counter()
        self.paused = False
        self.running = True
        self._build_simulation_screen()
        self.root.after(SIMULATION_INTERVAL_MS, self.tick)

    def _build_simulation_screen(self) -> None:
        self._clear()
        self.canvas = tk.Canvas(self.root, bg="#0f172a", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(18, 8), pady=18)

        panel = tk.Frame(self.root, bg=COLOR_BACKGROUND, width=250)
        panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 18), pady=18)
        panel.pack_propagate(False)

        tk.Label(panel, text="SIMULATION", fg=COLOR_TEXT_MAIN, bg=COLOR_BACKGROUND, font=("Segoe UI", 16, "bold")).pack(anchor="w", pady=(8, 10))

        self.run_status = tk.Label(panel, text="Starting...", fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, justify=tk.LEFT, anchor="w")
        self.run_status.pack(fill=tk.X, pady=(0, 10))

        self.checkpoint_badge = tk.Label(panel, text="", fg=COLOR_TEXT_MUTED, bg=COLOR_BACKGROUND, justify=tk.LEFT, anchor="w")
        self.checkpoint_badge.pack(fill=tk.X, pady=(0, 10))

        self.result_status = tk.Label(panel, text="", fg=COLOR_TEXT_LIGHT, bg=COLOR_BACKGROUND, justify=tk.LEFT, anchor="w")
        self.result_status.pack(fill=tk.X, pady=(0, 14))

        self.pause_button = ttk.Button(panel, text="Pause", command=self.toggle_pause, style="Action.TButton")
        self.pause_button.pack(fill=tk.X, pady=4)

        self.ground_truth_button = ttk.Button(
            panel,
            text="Show Ground Truth",
            command=self._toggle_ground_truth,
            style="Action.TButton",
        )
        self.ground_truth_button.pack(fill=tk.X, pady=4)

        ttk.Button(panel, text="New Seed", command=self.start_simulation, style="Action.TButton").pack(fill=tk.X, pady=4)
        ttk.Button(panel, text="Restart", command=lambda: self.start_simulation(self.seed), style="Action.TButton").pack(fill=tk.X, pady=4)
        ttk.Button(panel, text="Main Menu", command=self.show_main_menu, style="Action.TButton").pack(fill=tk.X, pady=4)

        legend = tk.Label(
            panel,
            text=(
                "Green: Defenders\nRed: Attackers\nPurple: Flag carrier\n"
                "Gold outline: Flag home\nGold flag: Flag at home\n"
                "Cyan: Attacker base\nBrown: Barrel\nBlue line: Wall"
                if self.mode == GameMode.CAPTURE_THE_FLAG else
                "Green: Pursuers\nRed: Visible evader\nGold: Known goal\n"
                "Brown: Known barrel\nBlue line: Known wall\n"
                "Dark: Unexplored\nGrey: Contaminated"
            ),
            fg=COLOR_TEXT_MUTED,
            bg=COLOR_BACKGROUND,
            justify=tk.LEFT,
            anchor="w",
        )
        legend.pack(side=tk.BOTTOM, fill=tk.X, pady=8)

    def _toggle_ground_truth(self) -> None:
        self.show_ground_truth = not self.show_ground_truth
        if hasattr(self, "ground_truth_button"):
            self.ground_truth_button.config(
                text="Hide Ground Truth" if self.show_ground_truth else "Show Ground Truth"
            )
        self._draw()

    def _cell_box(self, position: Position) -> tuple[float, float, float, float]:
        row, col = position
        left = self._offset_x + col * self._cell_size
        top = self._offset_y + row * self._cell_size
        return left, top, left + self._cell_size, top + self._cell_size

    def _draw_circle(self, position: Position, inset: float, fill: str, outline: str, width: int = 2) -> None:
        left, top, right, bottom = self._cell_box(position)
        margin = self._cell_size * inset
        self.canvas.create_oval(left + margin, top + margin, right - margin, bottom - margin, fill=fill, outline=outline, width=width)

    def _draw_grid(self) -> None:
        if not self.environment:
            return
        if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None:
            belief = self.perception.pursuer_belief
            for r in range(self.environment.scenario.rows):
                for c in range(self.environment.scenario.cols):
                    position = (r, c)
                    if position in belief.contaminated_cells:
                        fill = "#cbd5e1"
                    elif position in belief.explored_cells:
                        fill = "#1e293b"
                    else:
                        fill = "#0b1220"
                    self.canvas.create_rectangle(*self._cell_box(position), fill=fill, outline="#334155")
            return
        for r in range(self.environment.scenario.rows):
            for c in range(self.environment.scenario.cols):
                self.canvas.create_rectangle(*self._cell_box((r, c)), fill="#1e293b", outline="#334155")

    def _draw_goals(self) -> None:
        if self.environment:
            if self.mode == GameMode.CAPTURE_THE_FLAG:
                for base in self.environment.scenario.bases:
                    self.canvas.create_rectangle(*self._cell_box(base), fill="#164e63", outline="#67e8f9", width=2)
                self.canvas.create_rectangle(*self._cell_box(self.environment.scenario.goals[0]), outline="#f8d66d", width=3)
                return
            goals = self.environment.scenario.goals
            if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None:
                goals = tuple(self.perception.pursuer_belief.known_goals)
            for g in goals:
                self.canvas.create_rectangle(*self._cell_box(g), fill="#d4a72c", outline="#f8d66d")

    def _draw_barrels(self) -> None:
        if self.environment:
            barrels = self.environment.scenario.barrels
            if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None:
                barrels = self.perception.pursuer_belief.known_barrels
            for b in barrels:
                self._draw_circle(b, inset=0.16, fill="#8b5e3c", outline="#d9a066")

    def _draw_walls(self) -> None:
        if not self.environment:
            return
        line_width = max(3, int(self._cell_size * 0.08))
        walls = self.environment.scenario.walls
        if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None:
            walls = self.perception.pursuer_belief.known_walls
        for pos, direction in walls:
            left, top, right, bottom = self._cell_box(pos)
            edges = {"up": (left, top, right, top), "down": (left, bottom, right, bottom), "left": (left, top, left, bottom), "right": (right, top, right, bottom)}
            self.canvas.create_line(*edges[direction], fill="#60a5fa", width=line_width)

    def _draw_pursuers(self) -> None:
        if self.environment:
            for p in self.environment.state.pursuers:
                self._draw_circle(p, inset=0.20, fill="#39d98a", outline="#b7f7d0")

    def _draw_evaders(self) -> None:
        if self.environment:
            if self.mode == GameMode.CAPTURE_THE_FLAG:
                if self.knowledge == KnowledgeMode.UNKNOWN and not self.show_ground_truth:
                    if self.perception is not None:
                        belief = self.perception.pursuer_belief
                        for position in belief.visible_evaders:
                            fill = "#c084fc" if position == belief.visible_flag_carrier else "#f25f5c"
                            self._draw_circle(position, inset=0.18, fill=fill, outline="#ffd1d0")
                    return
                for index, position in enumerate(self.environment.state.evaders):
                    fill = "#c084fc" if index == self.environment.state.flag_carrier else "#f25f5c"
                    self._draw_circle(position, inset=0.18, fill=fill, outline="#ffd1d0")
                return
            if self.knowledge != KnowledgeMode.UNKNOWN or self.perception is None:
                for e in self.environment.state.evaders:
                    self._draw_circle(e, inset=0.18, fill="#f25f5c", outline="#ffd1d0")
                return
            if self.show_ground_truth:
                for e in self.environment.state.evaders:
                    self._draw_circle(e, inset=0.18, fill="#f25f5c", outline="#ffd1d0")
                return
            belief = self.perception.pursuer_belief
            for e in belief.visible_evaders:
                self._draw_circle(e, inset=0.18, fill="#f25f5c", outline="#ffd1d0")
            if belief.last_seen_evader is not None:
                last_seen = belief.last_seen_evader[0]
                if last_seen not in belief.visible_evaders:
                    left, top, right, bottom = self._cell_box(last_seen)
                    self.canvas.create_oval(
                        left + self._cell_size * 0.25,
                        top + self._cell_size * 0.25,
                        right - self._cell_size * 0.25,
                        bottom - self._cell_size * 0.25,
                        outline="#f25f5c",
                        width=3,
                        stipple="gray50",
                    )

    def _draw_ctf_flag(self) -> None:
        if not self.environment or self.mode != GameMode.CAPTURE_THE_FLAG:
            return
        if self.knowledge == KnowledgeMode.UNKNOWN and not self.show_ground_truth:
            if self.perception is None or self.perception.pursuer_belief.ctf_template is None:
                return
            belief = self.perception.pursuer_belief
            if belief.flag_taken:
                return
            position = belief.ctf_template.goals[0]
        else:
            if self.environment.state.flag_carrier is not None:
                return
            position = self.environment.scenario.goals[0]
        left, top, right, bottom = self._cell_box(position)
        x = left + (right - left) * 0.62
        y = top + (bottom - top) * 0.12
        size = (right - left) * 0.25
        self.canvas.create_line(x, y, x, y + size * 1.5, fill="#fff7cd", width=2)
        self.canvas.create_polygon(x, y, x + size, y + size * 0.35, x, y + size * 0.7, fill="#facc15", outline="#fff7cd")

    def _draw_ground_truth_overlay(self) -> None:
        if (
            not self.environment
            or self.knowledge != KnowledgeMode.UNKNOWN
            or not self.show_ground_truth
        ):
            return
        scenario = self.environment.scenario
        for barrel in scenario.barrels:
            self._draw_circle(barrel, inset=0.16, fill="#8b5e3c", outline="#f8d66d", width=2)
        for goal in scenario.goals:
            left, top, right, bottom = self._cell_box(goal)
            self.canvas.create_rectangle(
                left, top, right, bottom, outline="#f8d66d", width=2, stipple="gray50"
            )
        line_width = max(2, int(self._cell_size * 0.05))
        for position, direction in scenario.walls:
            left, top, right, bottom = self._cell_box(position)
            edges = {
                "up": (left, top, right, top),
                "down": (left, bottom, right, bottom),
                "left": (left, top, left, bottom),
                "right": (right, top, right, bottom),
            }
            self.canvas.create_line(*edges[direction], fill="#a78bfa", width=line_width, stipple="gray50")
        for evader in self.environment.state.evaders:
            self._draw_circle(evader, inset=0.18, fill="", outline="#f25f5c", width=3)

    def _draw(self) -> None:
        if not self.environment:
            return

        self.canvas.delete("all")
        scenario = self.environment.scenario
        canvas_w, canvas_h = self.canvas.winfo_width(), self.canvas.winfo_height()

        self._cell_size = min((canvas_w - 20) / scenario.cols, (canvas_h - 20) / scenario.rows)
        self._offset_x = (canvas_w - self._cell_size * scenario.cols) / 2
        self._offset_y = (canvas_h - self._cell_size * scenario.rows) / 2

        self._draw_grid()
        self._draw_ground_truth_overlay()
        self._draw_goals()
        self._draw_barrels()
        self._draw_walls()
        self._draw_pursuers()
        self._draw_evaders()
        self._draw_ctf_flag()

    def tick(self) -> None:
        if not self.running or not self.environment:
            return

        if not self.paused and not self.environment.done:
            try:
                if self.knowledge == KnowledgeMode.UNKNOWN and self.mode == GameMode.CAPTURE_THE_FLAG:
                    pursuer_actions, evader_actions, is_trained, checkpoint_message = _autonomous_actions(
                        self.environment, self.algorithm, self.checkpoint_path, self.knowledge,
                        self.perception, ctf_config=self.ctf_config, ctf_search_policy=self.ctf_search_policy,
                    )
                elif self.knowledge == KnowledgeMode.UNKNOWN:
                    pursuer_actions, evader_actions, is_trained, checkpoint_message = _autonomous_actions(
                        self.environment,
                        self.algorithm,
                        self.checkpoint_path,
                        self.knowledge,
                        self.perception,
                        self.viper_searcher,
                        self.switch_on_detection,
                    )
                elif self.mode == GameMode.CAPTURE_THE_FLAG:
                    pursuer_actions, evader_actions, is_trained, checkpoint_message = _autonomous_actions(
                        self.environment, self.algorithm, self.checkpoint_path, self.knowledge,
                        self.perception, ctf_config=self.ctf_config,
                    )
                else:
                    pursuer_actions, evader_actions, is_trained, checkpoint_message = _autonomous_actions(
                        self.environment,
                        self.algorithm,
                        self.checkpoint_path,
                        self.knowledge,
                        self.perception,
                    )
                self.is_checkpoint_active = is_trained
                self.checkpoint_message = checkpoint_message
                if self.knowledge == KnowledgeMode.UNKNOWN and hasattr(self, "viper_searcher"):
                    self.checkpoint_badge.config(text=self.viper_searcher.status_text)
                if (
                    self.knowledge == KnowledgeMode.UNKNOWN
                    and self.perception is not None
                    and self.perception.pursuer_belief.visible_evaders
                    and self.detection_step is None
                ):
                    self.detection_step = self.environment.state.step_count
                _, _, _, _, self.last_step_info = self.environment.step(pursuer_actions, evader_actions)
                if self.knowledge == KnowledgeMode.UNKNOWN and self.mode == GameMode.CAPTURE_THE_FLAG and self.perception is not None:
                    self.perception.update(self.environment)
                    if self.perception.pursuer_belief.visible_evaders and self.detection_step is None:
                        self.detection_step = self.environment.state.step_count
            except (RuntimeError, ValueError, IndexError) as error:
                self.running = False
                self._show_runtime_error("The scenario could not continue", error)
                return

            if self.environment.done:
                self.elapsed += perf_counter() - self.started_at
                self.started_at = 0.0
            else:
                self.elapsed = perf_counter() - self.started_at

        self._draw()
        self._update_status_panel()
        self.root.after(SIMULATION_INTERVAL_MS, self.tick)

    def _show_runtime_error(self, title: str, error: Exception) -> None:
        self.running = False
        self._clear()
        frame = self._frame()
        self._title(frame, title, "The application is still running.")
        tk.Label(frame, text=str(error), fg=COLOR_ERROR, bg=COLOR_BACKGROUND, wraplength=650, justify=tk.LEFT, font=("Segoe UI", 11)).pack(pady=20)
        self._button(frame, "Try Again", self.show_scenario_config)
        self._button(frame, "Main Menu", self.show_main_menu)

    def _update_status_panel(self) -> None:
        if not self.environment:
            return
        scenario = self.environment.scenario
        terminal_info = self._terminal_info()

        result = self._result_text(terminal_info) if terminal_info else ("Paused" if self.paused else "Running autonomously")
        ctf_unknown = (
            self.mode == GameMode.CAPTURE_THE_FLAG
            and self.knowledge == KnowledgeMode.UNKNOWN
            and self.perception is not None
            and not self.show_ground_truth
        )
        if ctf_unknown:
            belief = self.perception.pursuer_belief
            objects = f"Known objects: {len(belief.known_barrels)} barrels, {len(belief.known_walls)} walls"
        else:
            objects = f"Objects: {len(scenario.barrels)} barrels, {len(scenario.walls)} walls"

        status_lines = [
            f"Mode: {MODE_LABELS[self.mode]}",
            f"Knowledge: {self.knowledge.value}",
            f"Algorithm: {self.algorithm}",
            f"Seed: {self.seed}",
            f"Grid {scenario.rows} x {scenario.cols}",
            f"{'Defenders' if self.mode == GameMode.CAPTURE_THE_FLAG else 'Pursuers'}: {len(scenario.pursuers)}",
            objects,
            f"Max Steps: {self.environment.max_steps}",
            (
                f"Explored: {self.perception.pursuer_belief.coverage():.1f}%"
                if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None
                else "Explored: 100.0%"
            ),
            (
                f"Evader Visible: {'Yes' if self.perception.pursuer_belief.visible_evaders else 'No'}"
                if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None
                else "Evader Visible: Yes"
            ),
            (
                f"First Detection: {self.detection_step if self.detection_step is not None else 'Not detected'}"
                if self.knowledge == KnowledgeMode.UNKNOWN
                else "First Detection: 0"
            ),
            f"Time: {self.elapsed:.1f}s",
            f"Step: {self.environment.state.step_count}",
        ]
        if self.mode == GameMode.CAPTURE_THE_FLAG:
            carrier = self.environment.state.flag_carrier
            info = self.last_step_info or {}
            if self.knowledge == KnowledgeMode.UNKNOWN and self.perception is not None and not self.show_ground_truth:
                belief = self.perception.pursuer_belief
                pickup_step = belief.flag_alert_step
                flag_status = (
                    "captured" if info.get("flag_captured")
                    else "carried (visible)" if belief.visible_flag_carrier is not None
                    else "taken; carrier unseen" if belief.flag_taken
                    else "at home"
                )
            else:
                pickup_step = info.get("pickup_step")
                flag_status = (
                    "captured" if info.get("flag_captured")
                    else f"carried by attacker {carrier + 1}" if carrier is not None
                    else "at home"
                )
            if self.knowledge == KnowledgeMode.UNKNOWN:
                status_lines = [line.replace("Evader Visible:", "Attacker Visible:") for line in status_lines]
            else:
                status_lines = [
                    line for line in status_lines
                    if not line.startswith(("Evader Visible:", "First Detection:"))
                ]
            status_lines.extend((
                f"Attackers: {len(self.environment.state.evaders)}",
                f"Flag: {flag_status}",
                f"Pickup step: {pickup_step if pickup_step is not None else 'Not known'}",
            ))
        self.run_status.config(text="\n".join(status_lines))

        if self.knowledge == KnowledgeMode.UNKNOWN and not (
            self.mode == GameMode.CAPTURE_THE_FLAG and self.algorithm in MARL_ALGORITHMS
        ):
            search_status = (
                "Search: Frontier" if self.mode == GameMode.CAPTURE_THE_FLAG and isinstance(self.ctf_search_policy, FrontierSearch)
                else "Search: Custom" if self.mode == GameMode.CAPTURE_THE_FLAG and self.ctf_search_policy.is_active
                else "Search: Custom (inactive)" if self.mode == GameMode.CAPTURE_THE_FLAG
                else self.viper_searcher.status_text
                if hasattr(self, "viper_searcher")
                else "Search: Fallback (0)"
            )
            self.checkpoint_badge.config(text=search_status, fg=COLOR_TEXT_LIGHT)
        elif self.algorithm in MARL_ALGORITHMS:
            if self.is_checkpoint_active:
                self.checkpoint_badge.config(text="Policy: Trained Weights", fg=COLOR_SUCCESS)
            elif self.checkpoint_message:
                self.checkpoint_badge.config(
                    text=f"Policy: Warning: {self.checkpoint_message}",
                    fg=COLOR_FAILURE,
                )
            else:
                self.checkpoint_badge.config(text="Policy: Warning: Fallback Policy", fg=COLOR_FAILURE)
        else:
            self.checkpoint_badge.config(text="Policy: Classical Planner", fg=COLOR_TEXT_LIGHT)

        result_color = COLOR_TEXT_LIGHT
        if terminal_info:
            if self.mode == GameMode.CAPTURE_THE_FLAG:
                result_color = COLOR_FAILURE if terminal_info["flag_captured"] else COLOR_SUCCESS
            else:
                result_color = COLOR_SUCCESS if terminal_info["reached_goal"] else COLOR_FAILURE

        self.result_status.config(text=result, fg=result_color)

    def _terminal_info(self) -> dict | None:
        if not self.environment or not self.environment.done:
            return None

        if self.mode == GameMode.CAPTURE_THE_FLAG:
            if self.last_step_info is None:
                raise RuntimeError("CTF terminal result is unavailable.")
            return self.last_step_info
        state, scenario = self.environment.state, self.environment.scenario
        captured = any(e in state.pursuers for e in state.evaders)
        reached_goal = any(e in scenario.goals for e in state.evaders)
        return {"captured": captured, "reached_goal": reached_goal}

    def _result_text(self, info: dict) -> str:
        if self.mode == GameMode.CAPTURE_THE_FLAG:
            if info["flag_captured"]:
                return "Flag captured (attackers win)"
            if info["captured"]:
                return "Attacker tagged (defenders win)"
            if info["truncated"]:
                return "Time out (defenders win)"
            raise ValueError("CTF result does not contain a terminal outcome.")
        if info["reached_goal"]:
            return "SUCCESS\nEvader reached the goal"
        if info["captured"]:
            return "FAILED\nEvader was captured"
        return "FAILED\nEvader did not reach the goal"

    def toggle_pause(self) -> None:
        if not self.environment or self.environment.done:
            return

        now = perf_counter()
        self.paused = not self.paused

        if self.paused:
            self.elapsed += now - self.started_at
            self.started_at = 0.0
            self.pause_button.config(text="Resume")
        else:
            self.started_at = now
            self.pause_button.config(text="Pause")

    def run(self) -> None:
        self.root.mainloop()


def run_gui(seed: int = 0) -> None:
    app = PursuitEvasionApp(seed)
    app.run()