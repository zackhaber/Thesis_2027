"""MARL training controls and worker callbacks."""

import tkinter as tk
from .constants import (
    COLOR_BACKGROUND,
    COLOR_ERROR,
    COLOR_SUCCESS,
    COLOR_TEXT_LIGHT,
    MARL_ALGORITHMS,
)
from env.game_modes import GameMode
from env.knowledge import KnowledgeMode
from marl.trainer import TorchMixer
from threading import Thread
from tkinter import ttk


class MarlTraining:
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
