"""Train a Q-learning agent to play Snake."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rl.env import SnakeEnv


def _load_agent_components() -> tuple[Any, Any]:
    """Return (QLearningAgent, QLearningConfig) from rl.agent_q if available."""
    module = importlib.import_module("rl.agent_q")
    agent_cls = getattr(module, "QLearningAgent", None)
    config_cls = getattr(module, "QLearningConfig", None)
    if agent_cls is None or config_cls is None:
        raise SystemExit(
            "QLearningAgent and QLearningConfig are not implemented yet. "
            "Please add them in rl/agent_q.py before running training."
        )
    return agent_cls, config_cls


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Q-learning agent for Snake.")
    parser.add_argument("--episodes", type=int, default=1000, help="Number of training episodes.")
    parser.add_argument("--gamma", type=float, default=0.95, help="Discount factor.")
    parser.add_argument("--alpha", type=float, default=0.1, help="Learning rate.")
    parser.add_argument("--eps-start", type=float, default=1.0, help="Initial epsilon for exploration.")
    parser.add_argument("--eps-end", type=float, default=0.01, help="Minimum epsilon.")
    parser.add_argument(
        "--eps-decay",
        type=float,
        default=0.995,
        help="Multiplicative epsilon decay applied each episode.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional cap on steps per episode (None for unlimited).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument(
        "--step-penalty",
        type=float,
        default=-0.1,
        help="Reward applied each step that does not end the game or eat food.",
    )
    parser.add_argument("--food-reward", type=float, default=10.0, help="Reward for eating food.")
    parser.add_argument("--death-penalty", type=float, default=-10.0, help="Reward for dying (negative).")
    parser.add_argument(
        "--max-steps-without-food",
        type=int,
        default=None,
        help="Terminate episode if no food eaten for this many steps (None disables).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/q_agent.pkl"),
        help="Path to save the trained agent (pickle).",
    )
    parser.add_argument(
        "--stats-output",
        type=Path,
        default=None,
        help="Optional path to dump training statistics as JSON.",
    )
    parser.add_argument(
        "--log-frequency",
        type=int,
        default=50,
        help="Print progress every N episodes (0 disables logging).",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render gameplay during training (slows training considerably).",
    )
    parser.add_argument(
        "--human-readable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Throttle rendering and pause on death for easier viewing.",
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


def _ensure_parent_dir(path: Path) -> None:
    if not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    agent_cls, config_cls = _load_agent_components()

    env_kwargs: Dict[str, Any] = {
        "render_mode": "human" if args.render else None,
        "step_penalty": args.step_penalty,
        "food_reward": args.food_reward,
        "death_penalty": args.death_penalty,
        "max_steps_without_food": args.max_steps_without_food,
    }
    env = SnakeEnv(**env_kwargs)

    if args.seed is not None:
        env.seed(args.seed)

    config = config_cls(
        gamma=args.gamma,
        alpha=args.alpha,
        eps_start=args.eps_start,
        eps_end=args.eps_end,
        eps_decay=args.eps_decay,
        num_episodes=args.episodes,
        max_steps_per_episode=args.max_steps,
    )

    agent = agent_cls(env=env, config=config)
    training_stats = agent.train(
        log_frequency=args.log_frequency,
        render=args.render,
        human_readable=args.human_readable,
        human_fps=args.human_fps,
        death_pause=args.death_pause,
    )

    _ensure_parent_dir(args.output)
    agent.save(args.output)
    print(f"Saved trained agent to {args.output}")

    if args.stats_output is not None:
        _ensure_parent_dir(args.stats_output)
        args.stats_output.write_text(json.dumps(training_stats, indent=2))
        print(f"Saved training statistics to {args.stats_output}")

    env.close()


if __name__ == "__main__":
    main()
