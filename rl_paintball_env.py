import gymnasium as gym
from gymnasium import spaces
import numpy as np
import random


class RLPaintballEnv(gym.Env):
    metadata = {"render.modes": ["human"]}

    def __init__(self, grid_size=6, max_range=3, max_steps=100):
        super(RLPaintballEnv, self).__init__()

        self.GRID_SIZE = grid_size
        self.MAX_RANGE = max_range
        self.MAX_STEPS = max_steps

        # Actions: 0=Do nothing, 1=Turn right, 2=Turn left, 3=Move forward, 4=Fire
        self.action_space = spaces.Tuple((spaces.Discrete(5), spaces.Discrete(5)))

        # Observation: player positions + directions + paintballs positions
        obs_size = 6 + self.MAX_RANGE * 2 * 3
        self.observation_space = spaces.Box(low=-1, high=self.GRID_SIZE - 1,
                                            shape=(obs_size,), dtype=np.int32)

        self.directions = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # up, right, down, left

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.p1_pos = [0, 0]
        self.p2_pos = [self.GRID_SIZE - 1, self.GRID_SIZE - 1]
        self.p1_dir = 1  # facing right
        self.p2_dir = 3  # facing left

        self.p1_hits = 0
        self.p2_hits = 0

        self.paintballs = []

        self.steps = 0
        obs = self._get_obs()
        return obs, {}

    def step(self, actions):
        self.steps += 1
        reward = [0, 0]
        done = False

        # --- Handle actions for both players ---
        self._apply_action(1, actions[0])
        self._apply_action(2, actions[1])

        # --- Move paintballs ---
        new_paintballs = []
        old_positions = {i: tuple(pb["pos"]) for i, pb in enumerate(self.paintballs)}
        
        for pb in self.paintballs:
            if pb.get("just_spawned", False):
                dx, dy = self.directions[pb["dir"]]
                pb["pos"][0] += dx
                pb["pos"][1] += dy
                del pb["just_spawned"]
                new_paintballs.append(pb)
            else:
                dx, dy = self.directions[pb["dir"]]
                pb["pos"][0] += dx
                pb["pos"][1] += dy
                pb["range"] -= 1

                if (0 <= pb["pos"][0] < self.GRID_SIZE and 
                    0 <= pb["pos"][1] < self.GRID_SIZE and 
                    pb["range"] > 0):
                    new_paintballs.append(pb)
        
        # --- Check paintball collisions (both same cell and crossing paths) ---
        positions = {}
        to_remove = set()
        
        for i, pb in enumerate(new_paintballs):
            current_pos = tuple(pb["pos"])
            
            # Check for same cell collisions
            if current_pos in positions:
                to_remove.add(i)
                to_remove.add(positions[current_pos])
            else:
                positions[current_pos] = i
                
            # Check for paintballs crossing paths
            for j, other_pb in enumerate(new_paintballs):
                if i != j and i not in to_remove and j not in to_remove:
                    old_pos_i = old_positions[i]
                    old_pos_j = old_positions[j]
                    new_pos_i = tuple(pb["pos"])
                    new_pos_j = tuple(other_pb["pos"])
                    
                    # Check if paths crossed
                    if (old_pos_i == new_pos_j and old_pos_j == new_pos_i):
                        to_remove.add(i)
                        to_remove.add(j)

        self.paintballs = [pb for i, pb in enumerate(new_paintballs) if i not in to_remove]

        # --- Check hits ---
        for pb in list(self.paintballs):
            if pb["pos"] == self.p1_pos and pb["owner"] == 2:
                self.p1_hits += 1
                reward[0] -= 100
                reward[1] += 100
                self._respawn_player(1)
                self.paintballs.remove(pb)
            elif pb["pos"] == self.p2_pos and pb["owner"] == 1:
                self.p2_hits += 1
                reward[1] -= 100
                reward[0] += 100
                self._respawn_player(2)
                self.paintballs.remove(pb)

        if self.p1_hits >= 3 or self.p2_hits >= 3 or self.steps >= self.MAX_STEPS:
            done = True

        obs = self._get_obs()
        return obs, reward, done, False, {}

    def _apply_action(self, player, action):
        pos = self.p1_pos if player == 1 else self.p2_pos
        dir = self.p1_dir if player == 1 else self.p2_dir
        other_pos = self.p2_pos if player == 1 else self.p1_pos

        if action == 1:  # turn right
            dir = (dir + 1) % 4
        elif action == 2:  # turn left
            dir = (dir - 1) % 4
        elif action == 3:  # move forward
            dx, dy = self.directions[dir]
            new_pos = [pos[0] + dx, pos[1] + dy]
            if (0 <= new_pos[0] < self.GRID_SIZE and 0 <= new_pos[1] < self.GRID_SIZE):
                if new_pos != other_pos:
                    pos[:] = new_pos
        elif action == 4:  # fire paintball
            spawn_pos = pos[:]  # Create a copy of current position
            if (0 <= spawn_pos[0] < self.GRID_SIZE and 0 <= spawn_pos[1] < self.GRID_SIZE):
                self.paintballs.append({"pos": spawn_pos, "dir": dir, "owner": player, "range": self.MAX_RANGE, "just_spawned": True})

        if player == 1:
            self.p1_dir = dir
        else:
            self.p2_dir = dir

    def _respawn_player(self, player):
        empty_cells = [(x, y) for x in range(self.GRID_SIZE) for y in range(self.GRID_SIZE)]
        empty_cells.remove(tuple(self.p1_pos))
        empty_cells.remove(tuple(self.p2_pos))
        for pb in self.paintballs:
            if tuple(pb["pos"]) in empty_cells:
                empty_cells.remove(tuple(pb["pos"]))

        if not empty_cells:
            return  # should not happen

        new_pos = random.choice(empty_cells)
        new_dir = random.randint(0, 3)

        if player == 1:
            self.p1_pos = list(new_pos)
            self.p1_dir = new_dir
        else:
            self.p2_pos = list(new_pos)
            self.p2_dir = new_dir

    def _get_obs(self):
        obs = [
            self.p1_pos[0], self.p1_pos[1], self.p1_dir,
            self.p2_pos[0], self.p2_pos[1], self.p2_dir,
        ]
        for pb in self.paintballs:
            obs.extend([pb["pos"][0], pb["pos"][1], pb["dir"]])
        while len(obs) < self.observation_space.shape[0]:
            obs.append(-1)
        return np.array(obs, dtype=np.int32)

    def render(self, mode="human"):
        grid = [["." for _ in range(self.GRID_SIZE)] for _ in range(self.GRID_SIZE)]

        dirs = ["^", ">", "v", "<"]
        grid[self.p1_pos[1]][self.p1_pos[0]] = "1" + dirs[self.p1_dir]
        grid[self.p2_pos[1]][self.p2_pos[0]] = "2" + dirs[self.p2_dir]

        for pb in self.paintballs:
            x, y = pb["pos"]
            if 0 <= x < self.GRID_SIZE and 0 <= y < self.GRID_SIZE:
                grid[y][x] = "*"

        print("\n".join([" ".join(row) for row in grid]))
        print()


if __name__ == "__main__":
    env = RLPaintballEnv(grid_size=6, max_range=3, max_steps=100)
    obs, _ = env.reset()
    done = False

    while not done:
        actions = (env.action_space.spaces[0].sample(), env.action_space.spaces[1].sample())
        obs, reward, done, _, _ = env.step(actions)
        env.render()
        print("Reward:", reward, "\n")
