"""Pygame-based rendering helpers for the Snake game."""
from __future__ import annotations

from typing import Tuple

import pygame

from . import settings
from .game import GameState


class PygameRenderer:
    """Helper responsible for drawing the Snake game using pygame."""

    def __init__(self, surface: pygame.Surface) -> None:
        self.surface = surface
        self.cell_size = settings.CELL_SIZE

    def draw(self, state: GameState) -> None:
        self.surface.fill(settings.BACKGROUND_COLOR)
        self._draw_grid()
        self._draw_food(state.food)
        self._draw_snake(state)
        pygame.display.flip()

    def _draw_grid(self) -> None:
        for x in range(0, settings.WIDTH, self.cell_size):
            pygame.draw.line(
                self.surface,
                settings.GRID_COLOR,
                (x, 0),
                (x, settings.HEIGHT),
            )
        for y in range(0, settings.HEIGHT, self.cell_size):
            pygame.draw.line(
                self.surface,
                settings.GRID_COLOR,
                (0, y),
                (settings.WIDTH, y),
            )

    def _draw_food(self, food: Tuple[int, int]) -> None:
        rect = pygame.Rect(
            food[0] * self.cell_size,
            food[1] * self.cell_size,
            self.cell_size,
            self.cell_size,
        )
        pygame.draw.rect(self.surface, settings.FOOD_COLOR, rect)

    def _draw_snake(self, state: GameState) -> None:
        for index, segment in enumerate(state.snake):
            rect = pygame.Rect(
                segment[0] * self.cell_size,
                segment[1] * self.cell_size,
                self.cell_size,
                self.cell_size,
            )
            color = settings.SNAKE_HEAD_COLOR if index == 0 else settings.SNAKE_COLOR
            pygame.draw.rect(self.surface, color, rect)

        if state.is_game_over:
            self._draw_game_over_overlay(state.score)

    def _draw_game_over_overlay(self, score: int) -> None:
        font = pygame.font.SysFont("arial", 32)
        text = font.render(f"Game Over - Score: {score}", True, (255, 255, 255))
        text_rect = text.get_rect(center=(settings.WIDTH // 2, settings.HEIGHT // 2))
        self.surface.blit(text, text_rect)
