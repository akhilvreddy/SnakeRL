"""Play Snake using a trained Q-learning agent."""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rl.env import SnakeEnv


def _load_agent_class() -> Any:
    module = importlib.import_module("rl.agent_q")
    agent_cls = getattr(module, "QLearningAgent", None)
    if agent_cls is None:
        raise SystemExit(
            "QLearningAgent is not implemented yet. "
            "Please add it in rl/agent_q.py before running play mode."
        )
    return agent_cls


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a trained Q-learning agent in the Snake environment.")
    parser.add_argument("model", type=Path, help="Path to the trained agent pickle produced by train_agent.py.")
    parser.add_argument("--episodes", type=int, default=5, help="Number of evaluation episodes to run.")
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Render the environment window (disable with --no-render).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional cap on steps per episode during evaluation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for deterministic evaluation.",
    )
    parser.add_argument(
        "--human-readable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Throttle rendering and show a short pause on death.",
    )
    parser.add_argument(
        "--human-fps",
        type=int,
        default=10,
        help="Frame rate to target when --human-readable is enabled.",
    )
    parser.add_argument(
        "--death-pause",
        type=float,
        default=1.5,
        help="Seconds to keep the game-over screen visible when --human-readable is enabled.",
    )
    return parser


def run_episode(
    agent: Any,
    env: SnakeEnv,
    *,
    max_steps: int | None,
    render: bool,
    human_readable: bool,
    human_fps: int,
    death_pause: float,
) -> dict[str, Any]:
    observation = env.reset()
    total_reward = 0.0
    done = False
    steps = 0
    info: dict[str, Any] = {}
    clock = None
    death_pause_ms = 0

    tick_fps = human_fps
    if render and human_readable:
        try:
            import pygame  # type: ignore

            clock = pygame.time.Clock()
            death_pause_ms = max(0, int(death_pause * 1000))
            tick_fps = max(1, human_fps)
        except ImportError:  # pragma: no cover - pygame might be missing for headless tests
            clock = None
            death_pause_ms = 0
            tick_fps = human_fps

    while not done:
        action = agent.select_action(observation, greedy=True)
        observation, reward, done, info = env.step(action)
        total_reward += reward
        steps += 1

        if render:
            env.render()
            if clock is not None:
                clock.tick(tick_fps)

        if max_steps is not None and steps >= max_steps:
            break

    if render and death_pause_ms > 0:
        try:
            import pygame  # type: ignore

            env.render()
            pygame.time.delay(death_pause_ms)
        except ImportError:  # pragma: no cover
            pass

    return {"reward": total_reward, "steps": steps, "score": info.get("score", 0)}


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    agent_cls = _load_agent_class()

    env = SnakeEnv(render_mode="human" if args.render else None)
    if args.seed is not None:
        env.seed(args.seed)

    agent = agent_cls.load(args.model, env=env)

    for episode in range(1, args.episodes + 1):
        stats = run_episode(
            agent,
            env,
            max_steps=args.max_steps,
            render=args.render,
            human_readable=args.human_readable,
            human_fps=args.human_fps,
            death_pause=args.death_pause,
        )
        print(
            f"Episode {episode}: score={stats['score']} total_reward={stats['reward']:.2f} steps={stats['steps']}"
        )

    env.close()


if __name__ == "__main__":
    main()
