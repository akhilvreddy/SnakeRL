# Snake

A clean, human-playable Snake game written in Python using Pygame. The focus is on grid-based controls and a maintainable codebase that can later be extended into an RL training environment.

## Gameplay Preview

![Gameplay preview](docs/snake.gif)

## Features
- Grid-aligned snake movement with arrow-key controls
- Randomized food spawning and score tracking
- Game-over detection for wall and self collisions
- Quick restart option via the `R` key
- Dark theme with configurable colors and fixed FPS rendering

## Getting Started

### Prerequisites
- Python 3.9 or newer
- `pip` for dependency management

### Installation
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\\Scripts\\activate
pip install -r requirements.txt
```

### Run the Game
```bash
python main.py
```
Use the arrow keys to steer the snake. Press `R` after a game over to restart.

## Project Structure
```
Snake/
├── snake/
│   ├── __init__.py         # Package marker and exports
│   ├── game.py             # Core game loop and state transitions
│   ├── graphics.py         # Rendering helpers powered by pygame
│   ├── settings.py         # Configurable constants (dimensions, colors, speeds)
│   └── assets/             # Placeholder for future sprites, sounds, fonts
├── main.py                 # Entry point that wires input, game, and rendering
├── requirements.txt        # Project dependencies
├── README.md               # This file
└── .gitignore              # Standard Python ignores
```

## Configuration
Adjust values in `snake/settings.py` to tweak resolution, cell size, colors, or gameplay pacing.

---

This is the base level repo for `SnakeRL` where I implement the RL agent that plays the game by itself.