"""Resolve, validate, and cache MARL checkpoints."""

from env import global_state_size
from env.game_modes import GameMode
from env.knowledge import KnowledgeMode
from marl.base import AgentNetwork, PURSUIT_ENCODING, PURSUIT_FEATURES_PER_AGENT
from pathlib import Path


_MARL_POLICY_CACHE: dict[Path, AgentNetwork] = {}
_MARL_PAYLOAD_CACHE: dict[Path, dict] = {}
_MARL_CACHE_STAT: dict[Path, tuple[int, int]] = {}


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
