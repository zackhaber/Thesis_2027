"""Benchmark helpers shared by the command-line interface and notebooks."""

from dataclasses import replace
from typing import cast

from env import ScenarioSpec, generate_scenario, PursuitEvasionEnv
from env.env import Action
from env.game_modes import GameMode
from evaluation import evaluate_policy
from planners import cbs_plan, mstar_plan, voronoi_plan
from evader_policy import evader_action


def run_classical_suite(
    grid_size: int = 20,
    wall_density: float = 0.5,
    barrel_density: float = 0.1,
    seeds: tuple[int, ...] = (0,),
) -> list[dict]:
    """Evaluate each classical planner on the requested deterministic scenarios.
    
    Uses ONLINE REPLANNING: Planners recompute paths at each step to track the moving evader.
    This ensures pursuers actively chase throughout the entire episode (200 steps max).
    """
    rows: list[dict] = []
    for seed in seeds:
        spec = ScenarioSpec(
            grid_size=grid_size,
            wall_density=wall_density,
            barrel_density=barrel_density,
            seed=seed,
        )
        scenario = generate_scenario(spec, GameMode.PURE_PURSUIT)
        
        for planner in (cbs_plan, mstar_plan, voronoi_plan):
            def policy(
                observation: dict,
                environment: PursuitEvasionEnv,
                planner=planner,
                scenario=scenario,
            ) -> tuple[list[Action], list[Action]]:
                # ONLINE REPLANNING: Recompute plan at each step based on current evader position
                # This ensures pursuers actively track the moving evader throughout the episode
                current_scenario = replace(
                    scenario,
                    pursuers=tuple(observation["pursuers"]),
                    evaders=tuple(observation["evaders"]),
                )
                result = planner(current_scenario)
                plan = cast(list[list[Action]], result["paths"])
                
                # Extract first action from each pursuer's path
                pursuer_actions = [
                    path[0] if path else "stay" for path in plan
                ]
                
                # Evaders use intelligent greedy evasion strategy
                evader_actions: list[Action] = [
                    evader_action(environment, evader_pos, set(observation["pursuers"]))
                    for evader_pos in observation["evaders"]
                ]
                return pursuer_actions, evader_actions

            # Note: First call to planner() for planning_time measurement
            initial_result = planner(scenario)
            metrics = evaluate_policy(policy, [spec], mode=GameMode.PURE_PURSUIT)
            rows.append(
                {
                    "seed": seed,
                    "algorithm": initial_result["algorithm"],
                    "planning_time": initial_result["planning_time"],
                    **metrics,
                }
            )
    return rows
