from __future__ import annotations

"""Gym-like environment wrapper around the Snake game."""

from typing import Any, Dict, Optional, Tuple
import random

import numpy as np

from snake.game import Direction, SnakeGame
from snake import settings

try:  # Prefer Gymnasium, fall back to Gym, ignore if unavailable.
    from gymnasium import spaces  # type: ignore
except ImportError:  # pragma: no cover - Gymnasium might not be installed.
    try:
        from gym import spaces  # type: ignore
    except ImportError:  # pragma: no cover - Gym might not be installed.
        spaces = None  # type: ignore


class SnakeEnv:
    """Snake environment exposing a minimal Gym-like API."""

    metadata = {"render_modes": ["human"], "render_fps": settings.FPS}

    ACTION_TURN_LEFT = 0
    ACTION_GO_STRAIGHT = 1
    ACTION_TURN_RIGHT = 2

    _ACTION_TO_TURN = {
        ACTION_TURN_LEFT: -1,
        ACTION_GO_STRAIGHT: 0,
        ACTION_TURN_RIGHT: 1,
    }

    _DIRECTIONS_ORDER = (
        Direction.UP,
        Direction.RIGHT,
        Direction.DOWN,
        Direction.LEFT,
    )
    _DIRECTION_TO_INDEX = {direction: idx for idx, direction in enumerate(_DIRECTIONS_ORDER)}

    def __init__(
        self,
        *,
        render_mode: Optional[str] = None,
        step_penalty: float = -0.1,
        food_reward: float = 10.0,
        death_penalty: float = -10.0,
        max_steps_without_food: Optional[int] = None,
    ) -> None:
        self.render_mode = render_mode
        self.step_penalty = step_penalty
        self.food_reward = food_reward
        self.death_penalty = death_penalty
        self.max_steps_without_food = max_steps_without_food

        self.game = SnakeGame()
        self._renderer = None
        self._screen = None

        self._np_random = np.random.default_rng()
        self._last_score = 0
        self._steps = 0
        self._steps_since_food = 0
        self._episode_done = False

        if spaces is not None:
            self.action_space = spaces.Discrete(3)
            high = np.ones(11, dtype=np.float32)
            low = np.zeros(11, dtype=np.float32)
            self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    # ------------------------------------------------------------------
    # Core Gym-like API
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        return_info: bool = False,
    ) -> Any:
        """Reset the environment and return the initial observation."""
        if seed is not None:
            self.seed(seed)

        self.game = SnakeGame()
        self._last_score = 0
        self._steps = 0
        self._steps_since_food = 0
        self._episode_done = False

        observation = self._get_observation()
        info = self._get_info()
        if return_info:
            return observation, info
        return observation

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """Advance the environment by one step using the provided action."""
        if self._episode_done:
            raise RuntimeError("Cannot call step() on a finished episode. Call reset().")

        if action not in self._ACTION_TO_TURN:
            raise ValueError(f"Invalid action {action}. Expected one of {tuple(self._ACTION_TO_TURN)}.")

        turn = self._ACTION_TO_TURN[action]
        new_direction = self._turn_direction(self.game.state.direction, turn)
        self.game.change_direction(new_direction)

        previous_score = self.game.state.score

        self.game.update()
        self._steps += 1

        reward = self.step_penalty
        done = self.game.state.is_game_over
        truncated = False

        if done:
            reward = self.death_penalty
        elif self.game.state.score > previous_score:
            reward = self.food_reward
            self._steps_since_food = 0
        else:
            self._steps_since_food += 1

        if not done and self.max_steps_without_food is not None:
            if self._steps_since_food >= self.max_steps_without_food:
                done = True
                truncated = True
                reward = self.death_penalty

        observation = self._get_observation()
        info = self._get_info()
        info["action_meaning"] = self.action_meaning(action)
        info["is_truncated"] = truncated

        self._episode_done = done
        return observation, reward, done, info

    def render(self, mode: str = "human") -> None:
        """Render the current game state using the Pygame renderer."""
        if mode != "human":
            raise ValueError(f"Unsupported render mode '{mode}'. Only 'human' is available.")

        if self._renderer is None:
            self._init_renderer()

        self._renderer.draw(self.game.state)

    def close(self) -> None:
        if self._renderer is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self._renderer = None
            self._screen = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def seed(self, seed: Optional[int] = None) -> Optional[int]:
        """Seed Python and NumPy RNGs for deterministic runs."""
        if seed is None:
            return None
        random.seed(seed)
        self._np_random = np.random.default_rng(seed)
        return seed

    def action_meaning(self, action: int) -> str:
        meanings = {
            self.ACTION_TURN_LEFT: "turn_left",
            self.ACTION_GO_STRAIGHT: "go_straight",
            self.ACTION_TURN_RIGHT: "turn_right",
        }
        return meanings.get(action, "unknown")

    def _init_renderer(self) -> None:
        import pygame
        from snake.graphics import PygameRenderer

        pygame.init()
        if self._screen is None:
            self._screen = pygame.display.set_mode((settings.WIDTH, settings.HEIGHT))
            pygame.display.set_caption("SnakeRL")
        self._renderer = PygameRenderer(self._screen)

    def _turn_direction(self, direction: Direction, turn: int) -> Direction:
        idx = self._DIRECTION_TO_INDEX[direction]
        new_idx = (idx + turn) % len(self._DIRECTIONS_ORDER)
        return self._DIRECTIONS_ORDER[new_idx]

    def _get_observation(self) -> np.ndarray:
        state = self.game.state
        head_x, head_y = state.snake[0]

        danger_straight = float(self._is_danger(self.game.state.direction))
        danger_right = float(self._is_danger(self._turn_direction(state.direction, 1)))
        danger_left = float(self._is_danger(self._turn_direction(state.direction, -1)))

        direction_up = float(state.direction == Direction.UP)
        direction_right = float(state.direction == Direction.RIGHT)
        direction_down = float(state.direction == Direction.DOWN)
        direction_left = float(state.direction == Direction.LEFT)

        food_x, food_y = state.food
        food_up = float(food_y < head_y)
        food_right = float(food_x > head_x)
        food_down = float(food_y > head_y)
        food_left = float(food_x < head_x)

        observation = np.array(
            [
                danger_straight,
                danger_right,
                danger_left,
                direction_up,
                direction_right,
                direction_down,
                direction_left,
                food_up,
                food_right,
                food_down,
                food_left,
            ],
            dtype=np.float32,
        )
        return observation

    def _is_danger(self, direction: Direction) -> bool:
        head_x, head_y = self.game.state.snake[0]
        dx, dy = direction.vector
        next_position = (head_x + dx, head_y + dy)
        return self.game._detect_collision(next_position)  # pylint: disable=protected-access

    def _get_info(self) -> Dict[str, Any]:
        return {
            "score": self.game.state.score,
            "steps": self._steps,
            "steps_since_food": self._steps_since_food,
        }


__all__ = ["SnakeEnv"]