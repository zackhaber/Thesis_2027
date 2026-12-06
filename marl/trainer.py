from pathlib import Path
from random import Random
from dataclasses import asdict, dataclass
from typing import Callable

import torch
from torch import Tensor, nn

from env import PursuitEvasionEnv, ScenarioSpec, generate_scenario, global_state_size
from env.env import CTFRewards
from env.game_modes import GameMode
from env.knowledge import CTFKnowledgeConfig, KnowledgeMode, Perception
from evader_policy import evader_action
from strategies.ctf import attacker_belief_action

from .base import (
    AgentNetwork,
    PURSUIT_ENCODING,
    PURSUIT_FEATURES_PER_AGENT,
    pursuit_state_tensor,
    Mixer,
    TrainingResult,
    belief_action_masks,
    belief_state_tensor,
    state_tensor,
)
from .qmix import QMIXMixer
from .qplex import QPLEXMixer
from .qtran import QTRANMixer
from .vdn import VDNMixer

SUPPORTED_ALGORITHMS = {"IQL", "VDN", "QMIX", "QTRAN", "QPLEX"}
ACTION_NAMES = ("stay", "up", "down", "left", "right")
ProgressCallback = Callable[[int, int, float, float, bool, int, float, float], None]
TRAINING_MODE = GameMode.PURE_PURSUIT
EVADER_POLICIES = {"scripted", "scripted_flee", "scripted_ctf"}
UNKNOWN_COVERAGE_REWARD_SCALE = 0.01
UNKNOWN_DETECTION_REWARD = 1.0
DISTANCE_REWARD_SCALE = 0.05
TRAINING_WALL_DENSITY = 0.2
TRAINING_BARREL_DENSITY = 0.0
LEARNING_RATE = 0.00025
REPLAY_CAPACITY = 10000
REPLAY_BATCH_SIZE = 32
TARGET_UPDATE_INTERVAL = 5
EVALUATION_INTERVAL = 25
EVALUATION_EPISODES = 10
CHECKPOINT_INTERVAL = 50
DOMAIN_RANDOMIZATION_DENSITIES = [
    (0.1, 0.05),
    (0.3, 0.05),
    (0.5, 0.1),
]


@dataclass
class Transition:
    state: Tensor
    actions: Tensor
    masks: Tensor
    next_state: Tensor
    next_masks: Tensor
    reward: float
    terminal: bool


def _build_mixer(algorithm: str, agent_count: int, state_size: int, *, normalize_qmix: bool = False) -> Mixer:
    if algorithm == "QMIX" and normalize_qmix:
        return QMIXMixer(agent_count, state_size, normalize=True)
    mixer_types: dict[str, type[Mixer]] = {
        "IQL": VDNMixer,
        "VDN": VDNMixer,
        "QMIX": QMIXMixer,
        "QTRAN": QTRANMixer,
        "QPLEX": QPLEXMixer,
    }
    return mixer_types[algorithm](agent_count, state_size)


def _masked_max(q_values: Tensor, masks: Tensor) -> Tensor:
    masked_values = q_values.masked_fill(~masks, -torch.inf)
    return masked_values.max(dim=1).values


def _nearest_evader_distance(observation: dict) -> int:
    pursuers = observation["pursuers"]
    evaders = observation["evaders"]
    return min(
        abs(pursuer[0] - evader[0]) + abs(pursuer[1] - evader[1])
        for pursuer in pursuers
        for evader in evaders
    )


class TorchMixer:
    """Train and export an identity-conditioned multi-agent value policy."""

    def __init__(
        self,
        algorithm: str,
        seed: int = 0,
        checkpoint_dir: str | None = None,
        grid_size: int = 20,
        pursuers: int = 4,
        wall_density: float = 0.5,
        barrel_density: float = 0.1,
        training_mode: GameMode = TRAINING_MODE,
        evader_policy: str | None = None,
        cap_densities: bool = True,
        knowledge: KnowledgeMode = KnowledgeMode.KNOWN,
        ctf_rewards: CTFRewards | None = None,
        ctf_knowledge_config: CTFKnowledgeConfig | None = None,
    ):
        self.algorithm = algorithm.upper()
        if self.algorithm not in SUPPORTED_ALGORITHMS:
            supported = ", ".join(sorted(SUPPORTED_ALGORITHMS))
            raise ValueError(f"Supported algorithms: {supported}")
        if grid_size < 2 or pursuers < 1:
            raise ValueError("grid_size must be at least 2 and pursuers must be positive")
        if not isinstance(training_mode, GameMode):
            raise ValueError("training_mode must be a GameMode")
        if evader_policy is None:
            evader_policy = "scripted_ctf" if training_mode == GameMode.CAPTURE_THE_FLAG else "scripted_flee"
        if evader_policy not in EVADER_POLICIES:
            raise ValueError(f"evader_policy must be one of {sorted(EVADER_POLICIES)}")
        if (evader_policy == "scripted_ctf") != (training_mode == GameMode.CAPTURE_THE_FLAG):
            raise ValueError("CTF training requires scripted_ctf, which is only available for CTF.")
        if not isinstance(knowledge, KnowledgeMode):
            raise ValueError("knowledge must be a KnowledgeMode")
        self.seed = seed
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.grid_size = grid_size
        self.pursuers = pursuers
        self.wall_density = wall_density
        self.barrel_density = barrel_density
        self.training_mode = training_mode
        self.evader_policy = evader_policy
        self.cap_densities = cap_densities
        self.knowledge = knowledge
        self.ctf_rewards = ctf_rewards if ctf_rewards is not None else CTFRewards()
        self.ctf_knowledge_config = ctf_knowledge_config or CTFKnowledgeConfig()
        self._training_stop_flag = False
        self._pursuit_geometry = (
            training_mode == GameMode.PURE_PURSUIT and knowledge == KnowledgeMode.KNOWN
        )
        self._evaluation_groups: list[tuple[int, dict[tuple[int, int, int], list[bool]]]] = []
        if self._pursuit_geometry and not (
            0 <= wall_density <= 1 and 0 <= barrel_density <= 1
        ):
            raise ValueError("Obstacle densities must be between 0 and 1.")
        if self._pursuit_geometry and pursuers >= grid_size ** 2 - 1:
            raise ValueError("Pure Pursuit requires space for the evader and its starting separation.")

    def _pursuit_sizes(self) -> tuple[int, ...]:
        smaller = max(6, round(self.grid_size * 0.75))
        if smaller ** 2 <= self.pursuers + 1 or smaller >= self.grid_size:
            smaller = self.grid_size
        return tuple(sorted({smaller, self.grid_size, round(self.grid_size * 1.25)}))

    def _pursuit_conditions(self):
        walls, barrels = self._scenario_densities()
        return [
            (size, wall_band, barrel_band)
            for size in self._pursuit_sizes()
            for wall_band in (range(3) if walls else range(1))
            for barrel_band in (range(3) if barrels else range(1))
        ]

    def _pursuit_setup(self, condition, rng):
        size, wall_band, barrel_band = condition
        wall_max, barrel_max = self._scenario_densities()
        walls = wall_max * rng.uniform(wall_band / 3, (wall_band + 1) / 3)
        barrels = barrel_max * rng.uniform(barrel_band / 3, (barrel_band + 1) / 3)
        # Leave space for the evader and additional connected free cells.
        obstacle_budget = max(0, min(0.65, (size ** 2 - self.pursuers - 2) / size ** 2))
        if walls + barrels > obstacle_budget:
            factor = obstacle_budget / (walls + barrels)
            walls *= factor
            barrels *= factor
        return size, walls, barrels

    def _training_setup(self, episode):
        if not self._pursuit_geometry:
            return self.grid_size, *self._scenario_densities(episode - 1)
        conditions = self._pursuit_conditions()
        block, index = divmod(episode - 1, len(conditions))
        Random(self.seed + block).shuffle(conditions)
        return self._pursuit_setup(conditions[index], Random(self.seed + episode + 10_000))

    def _known_state(self, observation, environment, distances=None):
        if self._pursuit_geometry:
            return pursuit_state_tensor(observation, environment, distances)
        return state_tensor(observation), None

    def _scenario_densities(self, episode: int | None = None) -> tuple[float, float]:
        """Get obstacle densities, with domain randomization across episodes."""
        if episode is None:
            # Non-domain-randomized path (for original behavior)
            if self.cap_densities:
                return (
                    min(self.wall_density, TRAINING_WALL_DENSITY),
                    min(self.barrel_density, TRAINING_BARREL_DENSITY),
                )
            return self.wall_density, self.barrel_density
        
        # Domain randomization: cycle through different densities
        density_index = episode % len(DOMAIN_RANDOMIZATION_DENSITIES)
        wall_d, barrel_d = DOMAIN_RANDOMIZATION_DENSITIES[density_index]
        
        if self.cap_densities:
            return (
                min(wall_d, TRAINING_WALL_DENSITY),
                min(barrel_d, TRAINING_BARREL_DENSITY),
            )
        return wall_d, barrel_d

    def _max_steps(self) -> int:
        return (
            4 * self.grid_size * self.grid_size
            if self.knowledge == KnowledgeMode.UNKNOWN
            else max(100, self.grid_size * 2)
        )

    def _evader_actions(
        self,
        environment: PursuitEvasionEnv,
        pursuer_actions: list[str] | None = None,
        perception: Perception | None = None,
    ) -> list[str]:
        if self.evader_policy == "scripted_ctf" and self.knowledge == KnowledgeMode.UNKNOWN:
            if perception is None:
                raise ValueError("Unknown CTF attacker requires perception.")
            return [attacker_belief_action(belief) for belief in perception.ctf_attacker_beliefs]
        pursuers: set[tuple[int, int]] = set()
        for pursuer, action in zip(
            environment.state.pursuers,
            pursuer_actions or ["stay"] * len(environment.state.pursuers),
        ):
            pursuers.add(pursuer)
            pursuers.add(
                environment._move(pursuer, action, environment.scenario.pursuer_speed)
            )
        if environment.mode == GameMode.CAPTURE_THE_FLAG:
            return [
                evader_action(environment, evader, pursuers, attacker_index=index)
                for index, evader in enumerate(environment.state.evaders)
            ]
        return [
            evader_action(environment, evader, pursuers)
            for evader in environment.state.evaders
        ]

    def train(
        self,
        episodes: int = 100,
        callback: ProgressCallback | None = None,
        resume_from_checkpoint: str | None = None,
    ) -> TrainingResult:
        if episodes < 1:
            raise ValueError("episodes must be positive")

        torch.manual_seed(self.seed)
        self._evaluation_groups.clear()
        if self.knowledge == KnowledgeMode.UNKNOWN:
            return self._train_unknown(episodes, callback, resume_from_checkpoint)
        
        start_episode = 1
        agents = None
        target_agents = None
        mixer = None
        target_mixer = None
        optimizer = None
        replay_buffer: list[Transition] = []
        rewards: list[float] = []
        losses: list[float] = []
        captures: list[bool] = []
        steps: list[int] = []
        
        if resume_from_checkpoint and Path(resume_from_checkpoint).exists():
            checkpoint = torch.load(resume_from_checkpoint, weights_only=False)
            if self._pursuit_geometry and checkpoint.get("state_encoding") != PURSUIT_ENCODING:
                raise ValueError("Start a fresh Known Pure Pursuit run for the new state encoding.")
            if checkpoint.get("state_encoding") == PURSUIT_ENCODING and (
                not self._pursuit_geometry or checkpoint.get("training_config") != (
                    self.algorithm, self.seed, self.grid_size, self.pursuers,
                    self.wall_density, self.barrel_density, self.cap_densities, self.evader_policy,
                )
            ):
                raise ValueError("Resume requires the original training configuration.")
            start_episode = checkpoint.get("episode", 1) + 1
            rewards = checkpoint.get("rewards", [])
            losses = checkpoint.get("losses", [])
            captures = checkpoint.get("captures", [])
            steps = checkpoint.get("steps", [])
            replay_buffer = checkpoint.get("replay_buffer", [])
        
        initial_size, wall_density_initial, barrel_density_initial = self._training_setup(1)
        scenario = generate_scenario(
            ScenarioSpec(
                grid_size=initial_size,
                pursuers=self.pursuers,
                seed=self.seed,
                wall_density=wall_density_initial,
                barrel_density=barrel_density_initial,
            ),
            self.training_mode,
        )
        environment = PursuitEvasionEnv(
            scenario,
            self.training_mode,
            max_steps=100,
            seed=self.seed,
            ctf_rewards=self.ctf_rewards,
        )
        initial_observation = environment.reset()
        state_size = global_state_size(scenario.rows, scenario.cols, self.training_mode)
        agent_count = len(initial_observation["pursuers"])
        if self._pursuit_geometry:
            state_size = agent_count * PURSUIT_FEATURES_PER_AGENT
        
        if agents is None:
            agents = AgentNetwork(state_size, agent_count)
            target_agents = AgentNetwork(state_size, agent_count)
            target_agents.load_state_dict(agents.state_dict())
            mixer = _build_mixer(self.algorithm, agent_count, state_size, normalize_qmix=self._pursuit_geometry)
            target_mixer = _build_mixer(self.algorithm, agent_count, state_size, normalize_qmix=self._pursuit_geometry)
            target_mixer.load_state_dict(mixer.state_dict())
            optimizer = torch.optim.Adam(
                list(agents.parameters()) + list(mixer.parameters()), lr=LEARNING_RATE
            )
            if resume_from_checkpoint and Path(resume_from_checkpoint).exists():
                checkpoint = torch.load(resume_from_checkpoint, weights_only=False)
                agents.load_state_dict(checkpoint["agents"])
                target_agents.load_state_dict(checkpoint["target_agents"])
                mixer.load_state_dict(checkpoint["mixer"])
                target_mixer.load_state_dict(checkpoint["target_mixer"])
                optimizer.load_state_dict(checkpoint["optimizer"])

        reward_moving_averages: list[float] = []
        loss_moving_averages: list[float] = []
        evaluation_capture_rates: list[float] = []
        evaluation_average_steps: list[float] = []
        ctf_win_rates: list[float] = []
        ctf_flag_rates: list[float] = []
        ctf_tag_steps: list[float | None] = []
        best_checkpoint: str | None = None
        best_capture_rate = -1.0
        best_steps = float("inf")
        agent_ids = torch.arange(agent_count)
        gamma = 0.99
        
        for episode in range(start_episode, episodes + 1):
            if self._training_stop_flag:
                break
            
            episode_seed = self.seed + episode - 1
            size, wall_density, barrel_density = self._training_setup(episode)
            scenario = generate_scenario(
                ScenarioSpec(
                    grid_size=size,
                    pursuers=self.pursuers,
                    seed=episode_seed,
                    wall_density=wall_density,
                    barrel_density=barrel_density,
                ),
                self.training_mode,
            )
            environment = PursuitEvasionEnv(
                scenario,
                self.training_mode,
                max_steps=max(100, size * 4) if self._pursuit_geometry else 100,
                seed=episode_seed,
                ctf_rewards=self.ctf_rewards,
            )
            observation = environment.reset()
            episode_reward = 0.0
            episode_loss = 0.0
            updates = 0
            captured = False
            epsilon = max(0.05, 1.0 - 0.95 * (episode - 1) / max(episodes - 1, 1))

            state, distances = self._known_state(observation, environment)
            curriculum_rng = Random(episode_seed + 20_000)
            pause_probability = (
                max(0.0, 1.0 - (episode - 1) / max(1, int(episodes * 0.4)))
                if self._pursuit_geometry else 0.0
            )
            while not environment.done:
                if not self._pursuit_geometry and self.training_mode != GameMode.CAPTURE_THE_FLAG:
                    previous_distance = _nearest_evader_distance(observation)
                state_per_agent = state.repeat(agent_count, 1)
                with torch.no_grad():
                    q_values = agents(state_per_agent, agent_ids)
                masks = torch.tensor(observation["action_masks"]["pursuers"], dtype=torch.bool)
                legal_q_values = q_values.masked_fill(~masks, -torch.inf)
                greedy_actions = legal_q_values.argmax(dim=1)
                random_actions = torch.tensor(
                    [
                        int(torch.where(mask)[0][torch.randint(int(mask.sum()), ())])
                        for mask in masks
                    ],
                    dtype=torch.long,
                )
                explore = torch.rand(agent_count) < epsilon if self._pursuit_geometry else torch.rand(()) < epsilon
                actions = torch.where(explore, random_actions, greedy_actions)
                action_names = [ACTION_NAMES[int(action)] for action in actions]
                evader_actions = (
                    ["stay"] * len(observation["evaders"])
                    if pause_probability and curriculum_rng.random() < pause_probability
                    else self._evader_actions(environment, action_names)
                )
                next_observation, reward, terminated, truncated, info = environment.step(
                    action_names, evader_actions,
                )
                cache = distances if observation["evaders"] == next_observation["evaders"] else None
                next_state, next_distances = self._known_state(next_observation, environment, cache)
                training_reward = reward["pursuers"]
                if self._pursuit_geometry:
                    # Score movement toward the previous evader location. The evader's
                    # movement cannot directly earn or remove pursuer progress reward.
                    progress = sum(
                        distances[before] - distances[after]
                        for before, after in zip(observation["pursuers"], next_observation["pursuers"])
                    ) / agent_count
                    training_reward += DISTANCE_REWARD_SCALE * progress
                elif self.training_mode != GameMode.CAPTURE_THE_FLAG:
                    next_distance = _nearest_evader_distance(next_observation)
                    distance_progress = previous_distance - next_distance
                    training_reward += DISTANCE_REWARD_SCALE * distance_progress
                if info["captured"]:
                    captured = True
                    if self.training_mode != GameMode.CAPTURE_THE_FLAG:
                        training_reward = 1.0

                next_masks = torch.tensor(
                    next_observation["action_masks"]["pursuers"], dtype=torch.bool
                )
                replay_buffer.append(
                    Transition(
                        state.squeeze(0).detach(),
                        actions.detach(),
                        masks.detach(),
                        next_state.squeeze(0).detach(),
                        next_masks.detach(),
                        training_reward,
                        terminated or truncated,
                    )
                )
                if len(replay_buffer) > REPLAY_CAPACITY:
                    replay_buffer.pop(0)

                if len(replay_buffer) >= REPLAY_BATCH_SIZE:
                    batch = [
                        replay_buffer[index]
                        for index in torch.randperm(len(replay_buffer))[
                            :REPLAY_BATCH_SIZE
                        ].tolist()
                    ]
                    batch_states = torch.stack([item.state for item in batch])
                    batch_actions = torch.stack([item.actions for item in batch])
                    batch_masks = torch.stack([item.masks for item in batch])
                    batch_next_states = torch.stack([item.next_state for item in batch])
                    batch_next_masks = torch.stack([item.next_masks for item in batch])
                    batch_rewards = torch.tensor(
                        [[item.reward] for item in batch], dtype=torch.float32
                    )
                    batch_terminal = torch.tensor(
                        [[item.terminal] for item in batch], dtype=torch.bool
                    )
                    batch_size = len(batch)
                    batch_agent_states = batch_states.repeat_interleave(agent_count, dim=0)
                    batch_agent_ids = agent_ids.repeat(batch_size)
                    batch_q_values = agents(batch_agent_states, batch_agent_ids).view(
                        batch_size, agent_count, -1
                    )
                    batch_chosen = batch_q_values.gather(
                        2, batch_actions.unsqueeze(-1)
                    ).squeeze(-1)
                    with torch.no_grad():
                        target_agent_values = target_agents(
                            batch_next_states.repeat_interleave(agent_count, dim=0),
                            batch_agent_ids,
                        ).view(batch_size, agent_count, -1)
                        if self._pursuit_geometry:
                            online_next = agents(
                                batch_next_states.repeat_interleave(agent_count, dim=0),
                                batch_agent_ids,
                            ).view_as(target_agent_values)
                            next_actions = online_next.masked_fill(
                                ~batch_next_masks, -torch.inf
                            ).argmax(dim=-1, keepdim=True)
                            target_best = target_agent_values.gather(-1, next_actions).squeeze(-1)
                        else:
                            target_best = _masked_max(
                                target_agent_values.view(-1, target_agent_values.shape[-1]),
                                batch_next_masks.view(-1, batch_next_masks.shape[-1]),
                            ).view(batch_size, agent_count)
                        target_joint = target_mixer(target_best, batch_next_states)
                        batch_target = batch_rewards + (
                            ~batch_terminal
                        ).float() * gamma * target_joint
                    joint_value = mixer(batch_chosen, batch_states)
                    loss = nn.functional.smooth_l1_loss(joint_value, batch_target)
                    objective = loss
                    if self._pursuit_geometry:
                        # Keep a small action-ranking objective after the evader
                        # curriculum ends, when capture rewards are still sparse.
                        imitation_weight = 0.35 + 0.65 * pause_probability
                        progress = batch_states.reshape(
                            batch_size, agent_count, PURSUIT_FEATURES_PER_AGENT
                        )[:, :, 3:]
                        teacher_scores = torch.cat(
                            (torch.full_like(progress[:, :, :1], -0.5), progress), dim=-1
                        )
                        teacher_actions = teacher_scores.masked_fill(
                            ~batch_masks, -torch.inf
                        ).argmax(dim=-1)
                        legal_values = batch_q_values.masked_fill(~batch_masks, -torch.inf)
                        imitation_loss = nn.functional.cross_entropy(
                            legal_values.flatten(0, 1), teacher_actions.flatten()
                        )
                        objective = loss + imitation_weight * imitation_loss
                    optimizer.zero_grad()
                    objective.backward()
                    nn.utils.clip_grad_norm_(
                        list(agents.parameters()) + list(mixer.parameters()), 10.0
                    )
                    optimizer.step()
                    episode_loss += float(loss.item())
                    updates += 1
                episode_reward += training_reward
                observation = next_observation
                state, distances = next_state, next_distances

            rewards.append(episode_reward)
            average_loss = episode_loss / max(updates, 1)
            losses.append(average_loss)
            episode_steps = environment.state.step_count
            captures.append(captured)
            steps.append(episode_steps)
            window_start = max(0, len(rewards) - 25)
            reward_average = sum(rewards[window_start:]) / len(rewards[window_start:])
            loss_average = sum(losses[window_start:]) / len(losses[window_start:])
            reward_moving_averages.append(reward_average)
            loss_moving_averages.append(loss_average)
            if episode % TARGET_UPDATE_INTERVAL == 0:
                target_agents.load_state_dict(agents.state_dict())
                target_mixer.load_state_dict(mixer.state_dict())
            evaluation_capture_rate = evaluation_capture_rates[-1] if evaluation_capture_rates else 0.0
            evaluation_steps = evaluation_average_steps[-1] if evaluation_average_steps else 0.0
            if episode % EVALUATION_INTERVAL == 0 or episode == episodes:
                if self.training_mode == GameMode.CAPTURE_THE_FLAG:
                    evaluation_capture_rate, flag_rate, tag_steps = self._evaluate_ctf(agents, agent_count)
                    ctf_win_rates.append(evaluation_capture_rate)
                    ctf_flag_rates.append(flag_rate)
                    ctf_tag_steps.append(tag_steps)
                    evaluation_steps = tag_steps if tag_steps is not None else 0.0
                else:
                    evaluation_capture_rate, evaluation_steps = self._evaluate(
                        agents, state_size, agent_count, episode
                    )
                evaluation_capture_rates.append(evaluation_capture_rate)
                evaluation_average_steps.append(evaluation_steps)
                if evaluation_capture_rate > best_capture_rate or (
                    self._pursuit_geometry
                    and evaluation_capture_rate == best_capture_rate
                    and evaluation_steps < best_steps
                ):
                    best_steps = evaluation_steps
                    best_capture_rate = evaluation_capture_rate
                    best_checkpoint = self._save_checkpoint(
                        agents, mixer, state_size, agent_count, suffix="_best"
                    )
            if callback:
                callback(
                    episode,
                    episodes,
                    episode_reward,
                    average_loss,
                    captured,
                    episode_steps,
                    reward_average,
                    loss_average,
                )
            
            if episode % CHECKPOINT_INTERVAL == 0:
                self._save_training_checkpoint(
                    agents, target_agents, mixer, target_mixer, optimizer,
                    episode, rewards, losses, captures, steps, replay_buffer
                )

        checkpoint = self._save_checkpoint(agents, mixer, state_size, agent_count)
        result = TrainingResult(
            self.algorithm,
            rewards,
            losses,
            checkpoint,
            captures,
            steps,
            reward_moving_averages,
            loss_moving_averages,
            best_checkpoint,
            evaluation_capture_rates if self.training_mode != GameMode.CAPTURE_THE_FLAG else None,
            evaluation_average_steps if self.training_mode != GameMode.CAPTURE_THE_FLAG else None,
            ctf_win_rates or None,
            ctf_flag_rates or None,
            ctf_tag_steps or None,
        )
        self._write_results(result)
        return result

    def _unknown_environment(self, episode_seed: int) -> PursuitEvasionEnv:
        wall_density, barrel_density = self._scenario_densities()
        scenario = generate_scenario(
            ScenarioSpec(
                grid_size=self.grid_size,
                pursuers=self.pursuers,
                seed=episode_seed,
                wall_density=wall_density,
                barrel_density=barrel_density,
            ),
            self.training_mode,
        )
        return PursuitEvasionEnv(
            scenario,
            self.training_mode,
            max_steps=4 * scenario.rows * scenario.cols,
            seed=episode_seed,
            ctf_rewards=self.ctf_rewards,
        )

    def _unknown_state(
        self, perception: Perception, environment: PursuitEvasionEnv
    ) -> tuple[Tensor, torch.Tensor]:
        belief = perception.pursuer_belief
        return (
            belief_state_tensor(belief, environment),
            torch.tensor(belief_action_masks(belief, environment), dtype=torch.bool),
        )

    def _train_unknown(
        self,
        episodes: int,
        callback: ProgressCallback | None,
        resume_from_checkpoint: str | None = None,
    ) -> TrainingResult:
        environment = self._unknown_environment(self.seed)
        perception = Perception(ctf_config=self.ctf_knowledge_config)
        environment.reset()
        perception.update(environment)
        state, masks = self._unknown_state(perception, environment)
        state_size = state.shape[1]
        agent_count = len(environment.state.pursuers)
        agents = AgentNetwork(state_size, agent_count)
        target_agents = AgentNetwork(state_size, agent_count)
        target_agents.load_state_dict(agents.state_dict())
        mixer = _build_mixer(self.algorithm, agent_count, state_size)
        target_mixer = _build_mixer(self.algorithm, agent_count, state_size)
        target_mixer.load_state_dict(mixer.state_dict())
        optimizer = torch.optim.Adam(
            list(agents.parameters()) + list(mixer.parameters()), lr=LEARNING_RATE
        )
        rewards: list[float] = []
        losses: list[float] = []
        captures: list[bool] = []
        steps: list[int] = []
        reward_averages: list[float] = []
        loss_averages: list[float] = []
        evaluation_capture_rates: list[float] = []
        evaluation_average_steps: list[float] = []
        ctf_win_rates: list[float] = []
        ctf_flag_rates: list[float] = []
        ctf_tag_steps: list[float | None] = []
        replay_buffer: list[Transition] = []
        best_checkpoint: str | None = None
        best_capture_rate = -1.0
        agent_ids = torch.arange(agent_count)
        gamma = 0.99

        for episode in range(1, episodes + 1):
            if self._training_stop_flag:
                break
            
            episode_seed = self.seed + episode - 1
            environment = self._unknown_environment(episode_seed)
            environment.reset()
            perception = Perception(ctf_config=self.ctf_knowledge_config)
            perception.update(environment)
            state, masks = self._unknown_state(perception, environment)
            episode_reward = 0.0
            episode_loss = 0.0
            updates = 0
            captured = False
            detected = bool(perception.pursuer_belief.visible_evaders)
            epsilon = max(0.05, 1.0 - 0.95 * (episode - 1) / max(episodes - 1, 1))

            while not environment.done:
                state_per_agent = state.repeat(agent_count, 1)
                q_values = agents(state_per_agent, agent_ids)
                legal_q_values = q_values.masked_fill(~masks, -torch.inf)
                greedy_actions = legal_q_values.argmax(dim=1)
                random_actions = torch.tensor(
                    [
                        int(torch.where(mask)[0][torch.randint(int(mask.sum()), ())])
                        for mask in masks
                    ],
                    dtype=torch.long,
                )
                actions = random_actions if torch.rand(()) < epsilon else greedy_actions
                action_names = [ACTION_NAMES[int(action)] for action in actions]
                evader_actions = self._evader_actions(environment, action_names, perception)
                _, reward, terminated, truncated, info = environment.step(
                    action_names, evader_actions
                )
                previous_explored = len(perception.pursuer_belief.explored_cells)
                perception.update(environment)
                newly_explored = (
                    len(perception.pursuer_belief.explored_cells) - previous_explored
                )
                newly_detected = (
                    not detected and bool(perception.pursuer_belief.visible_evaders)
                )
                detected = detected or newly_detected
                training_reward = reward["pursuers"]
                if self.training_mode != GameMode.CAPTURE_THE_FLAG:
                    training_reward += (
                        UNKNOWN_COVERAGE_REWARD_SCALE * newly_explored
                        + (UNKNOWN_DETECTION_REWARD if newly_detected else 0.0)
                    )
                if info["captured"]:
                    captured = True
                    if self.training_mode != GameMode.CAPTURE_THE_FLAG:
                        training_reward = 1.0
                next_state, next_masks = self._unknown_state(perception, environment)
                replay_buffer.append(
                    Transition(
                        state.squeeze(0).detach(),
                        actions.detach(),
                        masks.detach(),
                        next_state.squeeze(0).detach(),
                        next_masks.detach(),
                        training_reward,
                        terminated or truncated,
                    )
                )
                if len(replay_buffer) > REPLAY_CAPACITY:
                    replay_buffer.pop(0)
                if len(replay_buffer) >= REPLAY_BATCH_SIZE:
                    batch = [
                        replay_buffer[index]
                        for index in torch.randperm(len(replay_buffer))[
                            :REPLAY_BATCH_SIZE
                        ].tolist()
                    ]
                    batch_states = torch.stack([item.state for item in batch])
                    batch_actions = torch.stack([item.actions for item in batch])
                    batch_masks = torch.stack([item.masks for item in batch])
                    batch_next_states = torch.stack([item.next_state for item in batch])
                    batch_next_masks = torch.stack([item.next_masks for item in batch])
                    batch_rewards = torch.tensor(
                        [[item.reward] for item in batch], dtype=torch.float32
                    )
                    batch_terminal = torch.tensor(
                        [[item.terminal] for item in batch], dtype=torch.bool
                    )
                    batch_size = len(batch)
                    batch_agent_states = batch_states.repeat_interleave(agent_count, dim=0)
                    batch_agent_ids = agent_ids.repeat(batch_size)
                    batch_q_values = agents(
                        batch_agent_states, batch_agent_ids
                    ).view(batch_size, agent_count, -1)
                    batch_chosen = batch_q_values.gather(
                        2, batch_actions.unsqueeze(-1)
                    ).squeeze(-1)
                    with torch.no_grad():
                        target_agent_values = target_agents(
                            batch_next_states.repeat_interleave(agent_count, dim=0),
                            batch_agent_ids,
                        ).view(batch_size, agent_count, -1)
                        target_best = _masked_max(
                            target_agent_values.view(-1, target_agent_values.shape[-1]),
                            batch_next_masks.view(-1, batch_next_masks.shape[-1]),
                        ).view(batch_size, agent_count)
                        target_joint = target_mixer(target_best, batch_next_states)
                        batch_target = batch_rewards + (
                            ~batch_terminal
                        ).float() * gamma * target_joint
                    joint_value = mixer(batch_chosen, batch_states)
                    loss = nn.functional.smooth_l1_loss(joint_value, batch_target)
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        list(agents.parameters()) + list(mixer.parameters()), 10.0
                    )
                    optimizer.step()
                    episode_loss += float(loss.item())
                    updates += 1
                episode_reward += training_reward
                state, masks = next_state, next_masks

            rewards.append(episode_reward)
            average_loss = episode_loss / max(updates, 1)
            losses.append(average_loss)
            episode_steps = environment.state.step_count
            captures.append(captured)
            steps.append(episode_steps)
            window_start = max(0, len(rewards) - 25)
            reward_average = sum(rewards[window_start:]) / len(rewards[window_start:])
            loss_average = sum(losses[window_start:]) / len(losses[window_start:])
            reward_averages.append(reward_average)
            loss_averages.append(loss_average)
            if episode % TARGET_UPDATE_INTERVAL == 0:
                target_agents.load_state_dict(agents.state_dict())
                target_mixer.load_state_dict(mixer.state_dict())
            evaluation_capture_rate = (
                evaluation_capture_rates[-1] if evaluation_capture_rates else 0.0
            )
            evaluation_steps = (
                evaluation_average_steps[-1] if evaluation_average_steps else 0.0
            )
            if episode % EVALUATION_INTERVAL == 0 or episode == episodes:
                if self.training_mode == GameMode.CAPTURE_THE_FLAG:
                    evaluation_capture_rate, flag_rate, tag_steps = self._evaluate_ctf(agents, agent_count)
                    ctf_win_rates.append(evaluation_capture_rate)
                    ctf_flag_rates.append(flag_rate)
                    ctf_tag_steps.append(tag_steps)
                    evaluation_steps = tag_steps if tag_steps is not None else 0.0
                else:
                    evaluation_capture_rate, evaluation_steps = self._evaluate_unknown(
                        agents, state_size, agent_count, episode
                    )
                evaluation_capture_rates.append(evaluation_capture_rate)
                evaluation_average_steps.append(evaluation_steps)
                if evaluation_capture_rate > best_capture_rate:
                    best_capture_rate = evaluation_capture_rate
                    best_checkpoint = self._save_checkpoint(
                        agents, mixer, state_size, agent_count, suffix="_best"
                    )
            if callback:
                callback(
                    episode,
                    episodes,
                    episode_reward,
                    average_loss,
                    captured,
                    episode_steps,
                    reward_average,
                    loss_average,
                )

        checkpoint = self._save_checkpoint(agents, mixer, state_size, agent_count)
        result = TrainingResult(
            self.algorithm,
            rewards,
            losses,
            checkpoint,
            captures,
            steps,
            reward_averages,
            loss_averages,
            best_checkpoint,
            evaluation_capture_rates if self.training_mode != GameMode.CAPTURE_THE_FLAG else None,
            evaluation_average_steps if self.training_mode != GameMode.CAPTURE_THE_FLAG else None,
            ctf_win_rates or None,
            ctf_flag_rates or None,
            ctf_tag_steps or None,
        )
        self._write_results(result)
        return result

    def _evaluate_ctf(
        self, agents: AgentNetwork, agent_count: int
    ) -> tuple[float, float, float | None]:
        """Evaluate on the same held-out seeds at every training checkpoint."""
        defender_wins = 0
        flag_captures = 0
        tag_steps: list[int] = []
        agent_ids = torch.arange(agent_count)
        agents.eval()
        try:
            for index in range(EVALUATION_EPISODES):
                seed = self.seed + 1_000_000 + index
                environment = self._unknown_environment(seed)
                environment.max_steps = self._max_steps()
                observation = environment.reset()
                perception = Perception(ctf_config=self.ctf_knowledge_config)
                if self.knowledge == KnowledgeMode.UNKNOWN:
                    perception.update(environment)
                while not environment.done:
                    if self.knowledge == KnowledgeMode.UNKNOWN:
                        state, masks = self._unknown_state(perception, environment)
                    else:
                        state = state_tensor(observation)
                        masks = torch.tensor(observation["action_masks"]["pursuers"], dtype=torch.bool)
                    with torch.no_grad():
                        values = agents(state.repeat(agent_count, 1), agent_ids)
                        actions = [
                            ACTION_NAMES[int(row.masked_fill(~mask, -torch.inf).argmax())]
                            for row, mask in zip(values, masks)
                        ]
                    observation, _, _, _, info = environment.step(
                        actions, self._evader_actions(environment, actions, perception)
                    )
                    if self.knowledge == KnowledgeMode.UNKNOWN:
                        perception.update(environment)
                flag_captures += int(info["flag_captured"])
                defender_wins += int(not info["flag_captured"])
                if info["captured"]:
                    tag_steps.append(environment.state.step_count)
        finally:
            agents.train()
        return (
            defender_wins / EVALUATION_EPISODES,
            flag_captures / EVALUATION_EPISODES,
            sum(tag_steps) / len(tag_steps) if tag_steps else None,
        )

    def _evaluate_unknown(
        self,
        agents: AgentNetwork,
        state_size: int,
        agent_count: int,
        evaluation_number: int,
    ) -> tuple[float, float]:
        captures = 0
        total_steps = 0
        agent_ids = torch.arange(agent_count)
        agents.eval()
        try:
            for index in range(EVALUATION_EPISODES):
                environment = self._unknown_environment(
                    self.seed + 1_000_000 + evaluation_number * 100 + index
                )
                environment.reset()
                perception = Perception()
                perception.update(environment)
                captured = False
                while not environment.done:
                    state, masks = self._unknown_state(perception, environment)
                    with torch.no_grad():
                        values = agents(state.repeat(agent_count, 1), agent_ids)
                    actions = []
                    for values_for_agent, mask in zip(values, masks):
                        legal_values = values_for_agent.masked_fill(~mask, -torch.inf)
                        actions.append(ACTION_NAMES[int(legal_values.argmax())])
                    observation, _, _, _, info = environment.step(
                        actions, self._evader_actions(environment, actions)
                    )
                    perception.update(environment)
                    captured = captured or bool(info["captured"])
                    del observation
                captures += int(captured)
                total_steps += environment.state.step_count
        finally:
            agents.train()
        return captures / EVALUATION_EPISODES, total_steps / EVALUATION_EPISODES

    def _evaluate(
        self,
        agents: AgentNetwork,
        state_size: int,
        agent_count: int,
        evaluation_number: int,
    ) -> tuple[float, float]:
        """Evaluate greedily using fixed held-out cases for Known Pure Pursuit."""
        captures = 0
        total_steps = 0
        agent_ids = torch.arange(agent_count)
        conditions = self._pursuit_conditions() if self._pursuit_geometry else []
        if conditions:
            cases = [
                self._pursuit_setup(condition, Random(self.seed + 2_000_000 + index))
                for index, condition in enumerate(conditions * 2)
            ]
        else:
            cases = [(self.grid_size, *self._scenario_densities())] * EVALUATION_EPISODES
        groups = {}
        agents.eval()
        try:
            for index, (size, walls, barrels) in enumerate(cases):
                episode_seed = self.seed + (
                    2_000_000 + 101 * index if self._pursuit_geometry
                    else 1_000_000 + evaluation_number * 100 + index
                )
                scenario = generate_scenario(
                    ScenarioSpec(
                        grid_size=size,
                        pursuers=self.pursuers,
                        seed=episode_seed,
                        wall_density=walls,
                        barrel_density=barrels,
                    ),
                    self.training_mode,
                )
                environment = PursuitEvasionEnv(
                    scenario,
                    self.training_mode,
                    max_steps=max(100, size * 4) if self._pursuit_geometry else 100,
                    seed=episode_seed,
                )
                observation = environment.reset()
                captured = False
                while not environment.done:
                    state, _ = self._known_state(observation, environment)
                    with torch.no_grad():
                        values = agents(
                            state.repeat(agent_count, 1),
                            agent_ids,
                        )
                    actions = []
                    for values_for_agent, mask in zip(
                        values, observation["action_masks"]["pursuers"]
                    ):
                        legal_values = values_for_agent.masked_fill(
                            ~torch.tensor(mask, dtype=torch.bool), -torch.inf
                        )
                        actions.append(ACTION_NAMES[int(legal_values.argmax())])
                    observation, _, _, _, info = environment.step(
                        actions,
                        self._evader_actions(environment, actions),
                    )
                    captured = bool(info["captured"])
                captures += int(captured)
                total_steps += environment.state.step_count
                if self._pursuit_geometry:
                    condition = conditions[index % len(conditions)]
                    outcomes = groups.setdefault(condition, [])
                    outcomes.append(captured)
        finally:
            agents.train()
        if groups:
            self._evaluation_groups.append((evaluation_number, groups))
        return captures / len(cases), total_steps / len(cases)

    def _write_results(self, result: TrainingResult) -> None:
        """Overwrite the run report with the complete training history."""
        results_path = (
            self.checkpoint_dir / "results.txt"
            if self.checkpoint_dir is not None
            else Path("results.txt")
        )
        results_path.parent.mkdir(parents=True, exist_ok=True)
        captures = result.captures or []
        steps = result.steps or []
        reward_averages = result.reward_moving_averages or []
        loss_averages = result.loss_moving_averages or []
        lines = [
            "MARL Training Results",
            "=====================",
            f"Algorithm: {result.algorithm}",
            f"Seed: {self.seed}",
            f"Episodes: {len(result.rewards)}",
            f"Grid size: {self.grid_size}",
            f"Pursuers: {self.pursuers}",
            f"Knowledge mode: {self.knowledge.value}",
            f"Training mode: {self.training_mode.value}",
            f"Evader behaviour: {self.evader_policy}",
            f"Density caps enabled: {'Yes' if self.cap_densities else 'No'}",
            f"Maximum steps per episode: {self._max_steps()}",
            (
                f"Unknown shaping: coverage gain {UNKNOWN_COVERAGE_REWARD_SCALE} per cell; "
                f"first detection {UNKNOWN_DETECTION_REWARD}; capture reward unchanged"
                if self.knowledge == KnowledgeMode.UNKNOWN and self.training_mode != GameMode.CAPTURE_THE_FLAG
                else "CTF shaping: none; environment rewards only"
                if self.training_mode == GameMode.CAPTURE_THE_FLAG
                else "Shaping: distance progress reward unchanged"
            ),
            f"Training wall density: {self._scenario_densities()[0]}",
            f"Training barrel density: {self._scenario_densities()[1]}",
            f"Distance reward scale: {0.0 if self.training_mode == GameMode.CAPTURE_THE_FLAG else DISTANCE_REWARD_SCALE}",
            f"Checkpoint: {result.checkpoint or 'Not saved'}",
            f"Best checkpoint: {result.best_checkpoint or 'Not saved'}",
            f"Learning rate: {LEARNING_RATE}",
            f"Replay capacity: {REPLAY_CAPACITY}",
            f"Replay batch size: {REPLAY_BATCH_SIZE}",
            f"Target update interval: {TARGET_UPDATE_INTERVAL} episodes",
            f"Evaluation interval: every {EVALUATION_INTERVAL} episodes",
            "",
            "Episode details",
            "---------------",
            "Episode | Seed | Reward | TD Loss | Captured | Steps | 25-Episode Avg Reward | 25-Episode Avg Loss",
        ]
        if self._pursuit_geometry:
            walls, barrels = self._scenario_densities()
            lines[6] = f"Training grid sizes: {self._pursuit_sizes()}"
            lines[12:16] = [
                "Step limit: max(100, 4 * grid size)",
                "Shaping: obstacle-aware pursuer distance progress",
                f"Sampled wall density: 0 to {walls:g}, subject to the joint obstacle budget",
                f"Sampled barrel density: 0 to {barrels:g}, subject to the joint obstacle budget",
            ]
            lines.insert(-4, "Curriculum: evader pauses fade out in the first 40% of training")
            lines.insert(-4, "Shortest-path imitation weight: decays from 1.0 to 0.35")
            lines[-1] += " | Grid size | Requested wall density | Requested barrel density"
        if self.training_mode == GameMode.CAPTURE_THE_FLAG:
            lines[lines.index("Episode details"):lines.index("Episode details")] = [
                f"Game mode: {self.training_mode.value}",
                f"Attacker policy: {self.evader_policy}",
                f"CTF rewards: {asdict(self.ctf_rewards)}",
                f"CTF knowledge: {asdict(self.ctf_knowledge_config)}",
                "",
            ]
        for index, (reward, loss) in enumerate(
            zip(result.rewards, result.losses), start=1
        ):
            capture = captures[index - 1] if index <= len(captures) else False
            episode_steps = steps[index - 1] if index <= len(steps) else 0
            reward_average = (
                reward_averages[index - 1]
                if index <= len(reward_averages)
                else reward
            )
            loss_average = (
                loss_averages[index - 1]
                if index <= len(loss_averages)
                else loss
            )
            setup_columns = ""
            if self._pursuit_geometry:
                size, walls, barrels = self._training_setup(index)
                setup_columns = f" | {size} | {walls:.4f} | {barrels:.4f}"
            lines.append(
                f"{index} | {self.seed + index - 1} | {reward:.6f} | {loss:.6f} | "
                f"{'Yes' if capture else 'No'} | {episode_steps} | "
                f"{reward_average:.6f} | {loss_average:.6f}{setup_columns}"
            )

        recent_count = min(25, len(result.rewards))
        recent_rewards = result.rewards[-recent_count:]
        recent_losses = result.losses[-recent_count:]
        recent_captures = captures[-recent_count:]
        recent_steps = steps[-recent_count:]
        lines.extend(
            [
                "",
                "Summary",
                "-------",
                f"Final 25-episode average reward: {sum(recent_rewards) / max(1, len(recent_rewards)):.6f}",
                f"Final 25-episode average TD loss: {sum(recent_losses) / max(1, len(recent_losses)):.6f}",
                f"Final 25-episode capture rate: {sum(recent_captures) / max(1, len(recent_captures)):.2%}",
                f"Final 25-episode average steps: {sum(recent_steps) / max(1, len(recent_steps)):.2f}",
                f"Best checkpoint: {result.best_checkpoint or 'Not saved'}",
            ]
        )
        if result.evaluation_defender_win_rates:
            lines.extend((
                "", "CTF greedy evaluation (fixed scenarios)",
                "---------------------------------------",
                "Evaluation | Defender win rate | Flag capture rate | Mean steps to tag",
            ))
            for index, (win_rate, flag_rate, tag_steps) in enumerate(zip(
                result.evaluation_defender_win_rates,
                result.evaluation_flag_capture_rates or [],
                result.evaluation_mean_tag_steps or [],
            ), start=1):
                mean = f"{tag_steps:.2f}" if tag_steps is not None else "N/A"
                lines.append(f"{index} | {win_rate:.2%} | {flag_rate:.2%} | {mean}")
        elif result.evaluation_capture_rates:
            lines.extend(
                [
                    "",
                    "Greedy evaluation checkpoints",
                    "-----------------------------",
                    "Evaluation | Capture rate | Average steps",
                ]
            )
            for index, (capture_rate, average_steps) in enumerate(
                zip(
                    result.evaluation_capture_rates,
                    result.evaluation_average_steps or [],
                ),
                start=1,
            ):
                lines.append(
                    f"{index} | {capture_rate:.2%} | {average_steps:.2f}"
                )
        if self._evaluation_groups:
            lines.extend((
                "", "Fixed greedy evaluation by training stratum",
                "Episode | Grid size | Wall band | Barrel band | Captures | Rollouts",
            ))
            for episode, groups in self._evaluation_groups:
                for (size, wall_band, barrel_band), outcomes in groups.items():
                    lines.append(
                        f"{episode} | {size} | {wall_band + 1} | {barrel_band + 1} | "
                        f"{sum(outcomes)} | {len(outcomes)}"
                    )
        results_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _save_checkpoint(
        self,
        agents: AgentNetwork,
        mixer: Mixer,
        state_size: int,
        agent_count: int,
        suffix: str = "",
    ) -> str | None:
        if self.checkpoint_dir is None:
            return None
        checkpoint_dir = self.checkpoint_dir / "MARL" / self.algorithm.upper()
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = checkpoint_dir / (
            f"{self.algorithm.lower()}_{self.training_mode.value}_{self.knowledge.value}_{self.seed}{suffix}.pt"
        )
        torch.save(
            {
                "algorithm": self.algorithm,
                "knowledge_mode": self.knowledge.value,
                "game_mode": self.training_mode.value,
                "agents": agents.state_dict(),
                "mixer": mixer.state_dict(),
                "state_size": state_size,
                "state_encoding": PURSUIT_ENCODING if self._pursuit_geometry else None,
                "normalized_qmix": self._pursuit_geometry and self.algorithm == "QMIX",
                "training_grid_sizes": self._pursuit_sizes() if self._pursuit_geometry else (self.grid_size,),
                "agent_count": agent_count,
                "grid_size": self.grid_size,
                "pursuers": self.pursuers,
                "training_mode": self.training_mode.value,
                "evader_policy": self.evader_policy,
                "cap_densities": self.cap_densities,
                "wall_density": self.wall_density,
                "barrel_density": self.barrel_density,
                "training_wall_density": self._scenario_densities()[0],
                "training_barrel_density": self._scenario_densities()[1],
                "distance_reward_scale": 0.0 if self.training_mode == GameMode.CAPTURE_THE_FLAG else DISTANCE_REWARD_SCALE,
                "ctf_rewards": asdict(self.ctf_rewards) if self.training_mode == GameMode.CAPTURE_THE_FLAG else None,
                "ctf_knowledge_config": asdict(self.ctf_knowledge_config) if self.training_mode == GameMode.CAPTURE_THE_FLAG else None,
                "learning_rate": LEARNING_RATE,
                "replay_capacity": REPLAY_CAPACITY,
                "replay_batch_size": REPLAY_BATCH_SIZE,
                "target_update_interval": TARGET_UPDATE_INTERVAL,
                "best_checkpoint": suffix == "_best",
            },
            path,
        )
        return str(path)

    def _save_training_checkpoint(
        self,
        agents,
        target_agents,
        mixer,
        target_mixer,
        optimizer,
        episode: int,
        rewards: list[float],
        losses: list[float],
        captures: list[bool],
        steps: list[int],
        replay_buffer: list[Transition],
    ) -> None:
        """Save a resumable training checkpoint every CHECKPOINT_INTERVAL episodes."""
        if not self.checkpoint_dir:
            return
        checkpoint_dir = self.checkpoint_dir / "MARL" / self.algorithm.upper()
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / f"{self.algorithm.lower()}_checkpoint_ep{episode}.pt"
        torch.save(
            {
                "episode": episode,
                "state_encoding": PURSUIT_ENCODING if self._pursuit_geometry else None,
                "training_config": (
                    self.algorithm, self.seed, self.grid_size, self.pursuers,
                    self.wall_density, self.barrel_density, self.cap_densities, self.evader_policy,
                ),
                "agents": agents.state_dict(),
                "target_agents": target_agents.state_dict(),
                "mixer": mixer.state_dict(),
                "target_mixer": target_mixer.state_dict(),
                "optimizer": optimizer.state_dict(),
                "rewards": rewards,
                "losses": losses,
                "captures": captures,
                "steps": steps,
                "replay_buffer": replay_buffer[:min(len(replay_buffer), 1000)],
            },
            checkpoint_path,
        )

    def stop_training(self) -> None:
        """Signal the training loop to stop after the current episode."""
        self._training_stop_flag = True


def build_agent(
    name: str,
    seed: int = 0,
    checkpoint_dir: str | None = None,
    grid_size: int = 20,
    pursuers: int = 4,
    wall_density: float = 0.5,
    barrel_density: float = 0.1,
    training_mode: GameMode = TRAINING_MODE,
    evader_policy: str | None = None,
    cap_densities: bool = True,
    knowledge: KnowledgeMode = KnowledgeMode.KNOWN,
    ctf_rewards: CTFRewards | None = None,
    ctf_knowledge_config: CTFKnowledgeConfig | None = None,
) -> TorchMixer:
    return TorchMixer(
        name,
        seed,
        checkpoint_dir,
        grid_size,
        pursuers,
        wall_density,
        barrel_density,
        training_mode,
        evader_policy,
        cap_densities,
        knowledge,
        ctf_rewards,
        ctf_knowledge_config,
    )
