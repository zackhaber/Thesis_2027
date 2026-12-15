"""Visual rollout lifecycle and status controls."""

import tkinter as tk
from .actions import _autonomous_actions
from .constants import (
    COLOR_BACKGROUND,
    COLOR_ERROR,
    COLOR_FAILURE,
    COLOR_SUCCESS,
    COLOR_TEXT_LIGHT,
    COLOR_TEXT_MAIN,
    COLOR_TEXT_MUTED,
    MARL_ALGORITHMS,
    MODE_LABELS,
    SEED_GENERATOR,
    SIMULATION_INTERVAL_MS,
    UNKNOWN_MAX_STEPS_MULTIPLIER,
)
from env import PursuitEvasionEnv, ScenarioSpec, generate_scenario
from env.game_modes import GameMode
from env.knowledge import KnowledgeMode, Perception
from strategies.ctf import FrontierSearch
from threading import Thread
from time import perf_counter
from tkinter import ttk


class VisualSimulation:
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
