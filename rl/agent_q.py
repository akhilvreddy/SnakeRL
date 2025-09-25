"""Tabular Q-learning agent implementation for Snake."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Optional, Tuple
import math
import pickle

import numpy as np

from rl.env import SnakeEnv

State = Tuple[int, ...]
Action = int
QTable = DefaultDict[State, np.ndarray]


@dataclass
class QLearningConfig:
    """Hyperparameters controlling tabular Q-learning."""

    gamma: float = 0.95
    alpha: float = 0.1
    eps_start: float = 1.0
    eps_end: float = 0.01
    eps_decay: float = 0.995
    num_episodes: int = 1000
    max_steps_per_episode: Optional[int] = None


@dataclass
class EpisodeStats:
    total_reward: float
    steps: int
    score: int


class QLearningAgent:
    """Tabular Q-learning agent that interacts with ``SnakeEnv``."""

    def __init__(self, env: SnakeEnv, config: QLearningConfig) -> None:
        self.env = env
        self.config = config

        self.num_actions = 3
        self.q_table: QTable = defaultdict(lambda: np.zeros(self.num_actions, dtype=np.float32))

        self.epsilon = self.config.eps_start

    # ------------------------------------------------------------------
    # High-level API
    # ------------------------------------------------------------------
    def train(
        self,
        *,
        log_frequency: int = 0,
        render: bool = False,
        human_readable: bool = False,
        human_fps: int = 10,
        death_pause: float = 1.5,
    ) -> Dict[str, Any]:
        """Train the agent for ``config.num_episodes`` episodes."""
        episode_rewards: List[float] = []
        episode_lengths: List[int] = []
        episode_scores: List[int] = []

        clock = None
        death_pause_ms = 0
        fps = None
        if render and human_readable:
            try:
                import pygame  # type: ignore

                clock = pygame.time.Clock()
                death_pause_ms = max(0, int(death_pause * 1000))
                fps = max(1, human_fps)
            except ImportError:  # pragma: no cover - pygame optional for headless runs
                clock = None
                death_pause_ms = 0
                fps = None
        else:
            clock = None
            fps = None

        for episode in range(1, self.config.num_episodes + 1):
            stats = self._run_training_episode(
                render=render,
                clock=clock,
                human_fps=fps if clock is not None else None,
                death_pause_ms=death_pause_ms,
            )
            episode_rewards.append(stats.total_reward)
            episode_lengths.append(stats.steps)
            episode_scores.append(stats.score)

            self._decay_epsilon()

            if log_frequency and episode % log_frequency == 0:
                mean_reward = np.mean(episode_rewards[-log_frequency:])
                mean_score = np.mean(episode_scores[-log_frequency:])
                print(
                    f"Episode {episode}/{self.config.num_episodes} | "
                    f"avg_reward={mean_reward:.2f} avg_score={mean_score:.2f} "
                    f"epsilon={self.epsilon:.3f}"
                )

        return {
            "rewards": episode_rewards,
            "lengths": episode_lengths,
            "scores": episode_scores,
            "epsilon": self.epsilon,
        }

    def select_action(self, observation: np.ndarray, *, greedy: bool = False) -> Action:
        state = self._encode_state(observation)
        if greedy or np.random.random() > self.epsilon:
            return int(np.argmax(self.q_table[state]))
        return int(np.random.randint(self.num_actions))

    def save(self, path: Path) -> None:
        payload = {
            "config": asdict(self.config),
            "epsilon": self.epsilon,
            "q_table": {state: values.tolist() for state, values in self.q_table.items()},
        }
        with Path(path).open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: Path, *, env: SnakeEnv) -> "QLearningAgent":
        with Path(path).open("rb") as f:
            payload = pickle.load(f)

        config = QLearningConfig(**payload["config"])
        agent = cls(env=env, config=config)
        agent.epsilon = payload.get("epsilon", config.eps_end)

        q_table_data: Dict[State, Iterable[float]] = payload.get("q_table", {})
        for state, values in q_table_data.items():
            arr = np.asarray(values, dtype=np.float32)
            agent.q_table[state] = arr
        return agent

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _run_training_episode(
        self,
        *,
        render: bool = False,
        clock: Optional[Any] = None,
        human_fps: Optional[int] = None,
        death_pause_ms: int = 0,
    ) -> EpisodeStats:
        observation = self.env.reset()
        state = self._encode_state(observation)

        total_reward = 0.0
        steps = 0
        score = 0
        done = False

        while not done:
            action = self.select_action(observation)
            next_observation, reward, done, info = self.env.step(action)
            if render:
                self.env.render()
                if clock is not None and human_fps is not None:
                    clock.tick(human_fps)
            next_state = self._encode_state(next_observation)

            self._update_q_value(state, action, reward, next_state, done)

            observation = next_observation
            state = next_state

            total_reward += reward
            steps += 1
            score = info.get("score", score)

            if self.config.max_steps_per_episode is not None and steps >= self.config.max_steps_per_episode:
                break

        if render and death_pause_ms > 0:
            try:
                import pygame  # type: ignore

                self.env.render()
                pygame.time.delay(death_pause_ms)
            except ImportError:  # pragma: no cover
                pass

        return EpisodeStats(total_reward=total_reward, steps=steps, score=score)

    def _encode_state(self, observation: np.ndarray) -> State:
        return tuple(int(x) for x in observation)

    def _update_q_value(self, state: State, action: Action, reward: float, next_state: State, done: bool) -> None:
        current_value = self.q_table[state][action]
        best_next = 0.0 if done else float(np.max(self.q_table[next_state]))
        td_target = reward + self.config.gamma * best_next
        td_error = td_target - current_value
        self.q_table[state][action] += self.config.alpha * td_error

    def _decay_epsilon(self) -> None:
        self.epsilon = max(self.config.eps_end, self.epsilon * self.config.eps_decay)


__all__ = ["QLearningAgent", "QLearningConfig"]
