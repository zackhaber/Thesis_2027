"""Action selection for visual rollouts and batch benchmarks."""

from .constants import (
    ACTION_NAMES,
    CLASSICAL_ALGORITHMS,
    MARL_ALGORITHMS,
    MOVEMENT_ACTIONS,
    Position,
)
from collections import deque
from dataclasses import replace
from env import PursuitEvasionEnv
from env.env import Action
from env.game_modes import GameMode
from env.knowledge import (
    CTFKnowledgeConfig,
    KnowledgeMode,
    Perception,
    PursuerBelief,
    explore_action,
    planner_view,
    target_action,
)
from evader_policy import evader_action
from marl.base import (
    PURSUIT_ENCODING,
    belief_action_masks,
    belief_state_tensor,
    pursuit_state_tensor,
    state_tensor,
)
from marl.checkpoints import _checkpoint_mismatch, _load_marl_payload, _load_marl_policy
from pathlib import Path
from planners import cbs_plan, mstar_plan, voronoi_plan
from search.viper_adapter import ViperSearcher
from strategies.ctf import (
    CTFConfig,
    FlagState,
    FrontierSearch,
    SearchPolicy,
    assign_defender_targets,
    attacker_belief_action,
    guard_indices,
    plan_for_targets,
)
from typing import cast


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
