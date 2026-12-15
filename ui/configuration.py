"""Shared scenario configuration and checkpoint controls."""

import tkinter as tk
from .constants import (
    CLASSICAL_ALGORITHMS,
    COLOR_BACKGROUND,
    COLOR_ERROR,
    COLOR_FAILURE,
    COLOR_SUCCESS,
    COLOR_TEXT_LIGHT,
    COLOR_TEXT_MUTED,
    DEFAULT_PURSUER_COUNT,
    MARL_ALGORITHMS,
)
from env.game_modes import GameMode
from env.knowledge import KnowledgeMode
from marl.checkpoints import _checkpoint_configuration_warning, _resolve_checkpoint_path
from pathlib import Path
from strategies.ctf import CTFConfig
from tkinter import filedialog, ttk


class ScenarioConfiguration:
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
