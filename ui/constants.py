"""Shared UI settings and labels."""

from env.env import Action
from env.game_modes import GameMode
from random import SystemRandom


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
