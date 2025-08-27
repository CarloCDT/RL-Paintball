# 🎯 RL Paintball Environment

Welcome to **RL Paintball** — a custom **Gymnasium-compatible** reinforcement learning environment where two players battle it out in a paintball arena! 🟢🔫🟣

This environment is designed for multi-agent reinforcement learning research, training, and fun experimentation.

---

## 🕹️ Game Rules

* The arena is a **grid** (default: 6x6).
* Two players spawn on opposite corners: `(0,0)` and `(GRID_SIZE-1, GRID_SIZE-1)`.
* Each turn, **both players act simultaneously**.
* The game ends when:

  * A player is hit **3 times**, or
  * **100 turns** pass.

---

## 🧠 State (Observation)

The state is a fixed-length vector that describes both players and all active paintballs.

```
[p1_x, p1_y, p1_dir,
 p2_x, p2_y, p2_dir,
 pb1_x, pb1_y, pb1_dir,
 pb2_x, pb2_y, pb2_dir,
 ... padded with -1]
```

### Player info

* `p1_x, p1_y` → Player 1 position
* `p1_dir` → Player 1 direction
* `p2_x, p2_y` → Player 2 position
* `p2_dir` → Player 2 direction

### Direction encoding

* `0 = ↑ up`
* `1 = → right`
* `2 = ↓ down`
* `3 = ← left`

### Paintball info

Each paintball is represented as `(x, y, dir)`. Since the number of paintballs varies, unused slots are padded with **-1**.

### Observation size

```
obs_size = 6 + MAX_RANGE * 2 * 3
```

For example, with `MAX_RANGE=3` → `obs_size = 24`.

---

## 🎮 Action Space

Each step requires a tuple `(a1, a2)` → one action for each player.

| Code | Action         | Effect                                                                          |
| ---- | -------------- | ------------------------------------------------------------------------------- |
| 0    | Do nothing     | Player stays still                                                              |
| 1    | Turn right     | Rotate 90° clockwise                                                            |
| 2    | Turn left      | Rotate 90° counterclockwise                                                     |
| 3    | Move forward   | Move 1 tile in facing direction (if not blocked)                                |
| 4    | Fire paintball | Shoot a paintball forward (flies 1 tile per step, disappears after `MAX_RANGE`) |

### Example

```python
actions = (3, 4)   # Player 1 moves forward, Player 2 fires
obs, reward, done, _, _ = env.step(actions)
```

---

## 💥 Game Mechanics

* Players **cannot overlap**. If a move would cause collision, it is canceled.
* **Paintballs collide** with each other — both vanish.
* When a player is hit:

  * They **lose 100 points**, opponent **gains 100 points**.
  * The player **respawns randomly** on the map in an empty cell, facing a random direction.
* Rewards:

  * `+100` for hitting opponent
  * `-100` for getting hit

---

## 👀 Rendering

The `render()` method prints the arena in plain text.

* Players: `1^`, `2>` … (player number + facing direction)
* Paintballs: `*`
* Empty cells: `.`

Example:

```
1> . . . . .
.  . . . * .
.  . . . . .
.  . . . . .
.  . . . . .
.  . . . . 2<
```

---

## 🚀 Example Usage

```python
from rl_paintball_env import RLPaintballEnv

env = RLPaintballEnv(grid_size=6, max_range=3, max_steps=100)
obs, _ = env.reset()
done = False

while not done:
    actions = (env.action_space.spaces[0].sample(), env.action_space.spaces[1].sample())
    obs, reward, done, _, _ = env.step(actions)
    env.render()
    print("Reward:", reward, "\n")
```

---

## 🔥 Why is this cool?

* **Multi-agent** — perfect for adversarial RL research.
* **Stochastic respawns** make it non-trivial.
* **Colliding projectiles** add tactical depth.
* Simple but extensible design — tweak grid size, rewards, or add new mechanics!

---

## 🧪 Next Steps

* Train an RL agent using PPO/DQN.
* Try cooperative/competitive self-play.
* Extend to 3+ players or different weapons.

---

👉 Ready to paint the grid? **Let the battles begin!** 🎨🔫
