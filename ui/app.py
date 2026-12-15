"""Tkinter application shell and entry point."""

import tkinter as tk
from .benchmark import BatchBenchmark
from .board import BoardDrawing
from .configuration import ScenarioConfiguration
from .constants import (
    COLOR_ACCENT,
    COLOR_BACKGROUND,
    COLOR_TEXT_MAIN,
    COLOR_TEXT_MUTED,
    MAX_SEED,
    SEED_GENERATOR,
)
from .simulation import VisualSimulation
from .training import MarlTraining
from env import PursuitEvasionEnv
from env.game_modes import GameMode
from env.knowledge import CTFKnowledgeConfig, KnowledgeMode, Perception
from pathlib import Path
from search.viper_adapter import ViperSearcher
from strategies.ctf import CTFConfig, FrontierSearch, SearchPolicy
from tkinter import ttk


class PursuitEvasionApp(
    ScenarioConfiguration,
    BatchBenchmark,
    MarlTraining,
    BoardDrawing,
    VisualSimulation,
):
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

    def run(self) -> None:
        self.root.mainloop()


def run_gui(seed: int = 0) -> None:
    app = PursuitEvasionApp(seed)
    app.run()
