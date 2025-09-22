"""Core game logic for the Snake game."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Deque, Tuple
from collections import deque
import random

from . import settings


class Direction(Enum):
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)

    @property
    def vector(self) -> Tuple[int, int]:
        return self.value


@dataclass
class GameState:
    snake: Deque[Tuple[int, int]]
    direction: Direction
    food: Tuple[int, int]
    score: int
    is_game_over: bool = False


class SnakeGame:
    """Encapsulates the Snake game state and update loop."""

    def __init__(self) -> None:
        self.grid_width = settings.WIDTH // settings.CELL_SIZE
        self.grid_height = settings.HEIGHT // settings.CELL_SIZE
        self.state = self._initial_state()

    def _initial_state(self) -> GameState:
        center_x = self.grid_width // 2
        center_y = self.grid_height // 2
        snake = deque(
            (center_x - i, center_y)
            for i in range(settings.INITIAL_SNAKE_LENGTH)
        )
        food = self._spawn_food(snake)
        return GameState(snake=snake, direction=Direction.RIGHT, food=food, score=0)

    def _spawn_food(self, snake: Deque[Tuple[int, int]]) -> Tuple[int, int]:
        """Return a random grid position not currently occupied by the snake."""
        empty_cells = [
            (x, y)
            for x in range(self.grid_width)
            for y in range(self.grid_height)
            if (x, y) not in snake
        ]
        return random.choice(empty_cells) if empty_cells else (-1, -1)

    def reset(self) -> None:
        self.state = self._initial_state()

    def change_direction(self, direction: Direction) -> None:
        """Update snake direction, ignoring 180-degree turns."""
        current = self.state.direction.vector
        desired = direction.vector
        if (current[0] + desired[0], current[1] + desired[1]) == (0, 0):
            return
        self.state.direction = direction

    def update(self) -> None:
        if self.state.is_game_over:
            return

        dx, dy = self.state.direction.vector
        head_x, head_y = self.state.snake[0]
        new_head = (head_x + dx, head_y + dy)

        if self._detect_collision(new_head):
            self.state.is_game_over = True
            return

        self.state.snake.appendleft(new_head)

        if new_head == self.state.food:
            self.state.score += 1
            self.state.food = self._spawn_food(self.state.snake)
        else:
            self.state.snake.pop()

    def _detect_collision(self, position: Tuple[int, int]) -> bool:
        x, y = position
        if x < 0 or y < 0 or x >= self.grid_width or y >= self.grid_height:
            return True
        return position in list(self.state.snake)
