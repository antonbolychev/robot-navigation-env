from __future__ import annotations

import time

import gymnasium as gym

from src import ENV_ID, SimpleGoalController


def run_episode(
    env: gym.Env, controller: SimpleGoalController, *, render: bool = True
) -> None:
    observation, info = env.reset()
    done = False
    step = 0
    while not done:
        action = controller.act(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1
        if not render:
            time.sleep(1.0 / env.unwrapped.metadata.get("render_fps", 30))
    print(
        f"Episode finished in {step} steps. Distance to goal: {info.get('distance_to_goal'):.3f}"
    )


def main() -> None:
    env = gym.make(ENV_ID, render_mode="human")
    controller = SimpleGoalController(
        max_speed=env.unwrapped.config.max_speed,
    )
    try:
        for episode in range(3):
            print(f"Starting episode {episode + 1}")
            run_episode(env, controller, render=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
