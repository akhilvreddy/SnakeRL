"""Entry point to play the Snake game."""
from __future__ import annotations

import pygame

from snake.game import SnakeGame, Direction
from snake.graphics import PygameRenderer
from snake import settings


def handle_input(game: SnakeGame) -> None:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            raise SystemExit
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_UP:
                game.change_direction(Direction.UP)
            elif event.key == pygame.K_DOWN:
                game.change_direction(Direction.DOWN)
            elif event.key == pygame.K_LEFT:
                game.change_direction(Direction.LEFT)
            elif event.key == pygame.K_RIGHT:
                game.change_direction(Direction.RIGHT)
            elif event.key == pygame.K_r and game.state.is_game_over:
                game.reset()


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((settings.WIDTH, settings.HEIGHT))
    pygame.display.set_caption("Snake")
    clock = pygame.time.Clock()

    game = SnakeGame()
    renderer = PygameRenderer(screen)

    running = True
    while running:
        handle_input(game)
        game.update()
        renderer.draw(game.state)
        clock.tick(settings.FPS)


if __name__ == "__main__":
    main()
