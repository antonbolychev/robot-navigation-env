from gymnasium.envs.registration import register
from gymnasium.error import Error as GymError

from .robot_navigation_env import RobotNavigationConfig, RobotNavigationEnv, SimpleGoalController

ENV_ID = "RobotNavigation-v0"

try:
    register(id=ENV_ID, entry_point="src.robot_navigation_env:RobotNavigationEnv")
except GymError:
    pass

__all__ = [
    "RobotNavigationEnv",
    "SimpleGoalController",
    "RobotNavigationConfig",
    "ENV_ID",
]
