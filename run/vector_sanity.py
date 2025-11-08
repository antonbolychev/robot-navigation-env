from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np

from src import ENV_ID


def make_env_fn(seed: int) -> Callable[[], gym.Env]:
    def _thunk() -> gym.Env:
        env = gym.make(ENV_ID, render_mode=None)
        env.reset(seed=seed)
        return env

    return _thunk


def main() -> None:
    num_envs = 8
    env_fns = [make_env_fn(1000 + idx) for idx in range(num_envs)]
    envs = gym.vector.SyncVectorEnv(env_fns)
    try:
        observations, infos = envs.reset(seed=42)
        assert observations.shape == (num_envs, envs.single_observation_space.shape[0])
        assert isinstance(infos, dict)

        cumulative_reward = np.zeros(num_envs, dtype=np.float32)
        episodes_completed = 0
        for step_idx in range(240):
            actions = envs.action_space.sample()
            observations, rewards, terminated, truncated, infos = envs.step(actions)
            cumulative_reward += rewards
            done = terminated | truncated
            if np.any(done):
                episodes_completed += int(np.sum(done))
                reset_obs, reset_infos = envs.reset(indices=np.where(done)[0])
                observations[done] = reset_obs
                cumulative_reward[done] = 0.0
        print(
            "Vector run complete",
            {
                "episodes_finished": episodes_completed,
                "mean_reward": float(np.mean(cumulative_reward)),
            },
        )
        print("Sample reward totals:", cumulative_reward[:3])
    finally:
        envs.close()


if __name__ == "__main__":
    main()
