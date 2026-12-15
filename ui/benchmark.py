"""Batch benchmark controls, worker, and results."""

import csv
import tkinter as tk
from .actions import _autonomous_actions
from .constants import (
    COLOR_BACKGROUND,
    COLOR_ERROR,
    COLOR_FAILURE,
    COLOR_TEXT_LIGHT,
    COLOR_TEXT_MUTED,
    MARL_ALGORITHMS,
    MODE_LABELS,
)
from env import PursuitEvasionEnv, ScenarioSpec, generate_scenario
from env.game_modes import GameMode
from env.knowledge import KnowledgeMode, Perception
from evaluation import _ctf_batch_metrics, _ctf_unknown_metrics
from threading import Thread
from time import perf_counter
from tkinter import filedialog, messagebox, ttk


class BatchBenchmark:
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
