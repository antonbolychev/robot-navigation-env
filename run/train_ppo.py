from __future__ import annotations

import random
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import gymnasium as gym
import mlflow
import numpy as np
import torch
import tyro
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CallbackList,
    CheckpointCallback,
    EvalCallback,
    BaseCallback,
)
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecEnv, VecVideoRecorder

from src import ENV_ID


def _default_tracking_uri(script_path: Path) -> str:
    mlruns_dir = script_path.parent / "mlruns"
    return f"file:{mlruns_dir.as_posix()}"


def _log_params(prefix: str, data: Dict[str, Any]) -> None:
    for key, value in data.items():
        mlflow.log_param(
            f"{prefix}.{key}" if prefix else key,
            value if isinstance(value, (int, float, bool, str)) else repr(value),
        )


class MlflowEvalCallback(EvalCallback):
    def __init__(
        self,
        *,
        record_video: bool,
        video_dir: Optional[Path],
        video_max_steps: Optional[int],
        **kwargs: Any,
    ) -> None:
        self._record_video = record_video
        self._video_dir = video_dir
        self._video_max_steps = video_max_steps
        super().__init__(**kwargs)

        if self._record_video and self._video_dir is not None:
            # Always wrap; eval env is only stepped during evaluation
            self.eval_env = VecVideoRecorder(  # type: ignore[assignment]
                self.eval_env,  # type: ignore[arg-type]
                video_folder=str(self._video_dir),
                record_video_trigger=lambda step: True,
                video_length=self._video_max_steps or 10_000_000,
                name_prefix="eval",
            )

    def _on_step(self) -> bool:
        result = super()._on_step()
        if self.last_mean_reward is not None and self.last_mean_reward > -np.inf:
            mlflow.log_metric(
                "eval/mean_reward",
                float(self.last_mean_reward),
                step=self.num_timesteps,
            )
            std_reward = getattr(self, "last_std_reward", None)
            if std_reward is not None:
                mlflow.log_metric(
                    "eval/std_reward", float(std_reward), step=self.num_timesteps
                )
        return result


class MlflowArtifactCallback(BaseCallback):
    """Ensure per-run artifact directory exists under MLflow artifact URI."""

    def __init__(self, run_dir_name: str) -> None:
        super().__init__()
        self.run_dir_name = run_dir_name
        self.base_dir: Optional[Path] = None
        self.models_dir: Optional[Path] = None
        self.checkpoints_dir: Optional[Path] = None
        self.videos_dir: Optional[Path] = None

    def _on_training_start(self) -> None:
        uri = mlflow.get_artifact_uri()
        parsed = urlparse(uri)
        if parsed.scheme != "file":
            # Fallback: create local relative dir next to script
            root = Path(__file__).resolve().parent / "artifacts"
        else:
            root = Path(parsed.path)

        base = root / self.run_dir_name
        models = base / "models"
        ckpts = base / "checkpoints"
        vids = base / "videos"
        for d in (models, ckpts, vids):
            d.mkdir(parents=True, exist_ok=True)

        self.base_dir = base
        self.models_dir = models
        self.checkpoints_dir = ckpts
        self.videos_dir = vids

        mlflow.log_param("artifacts.base_dir", str(base))
        return None


@dataclass
class MLflowConfig:
    tracking_uri: str = _default_tracking_uri(Path(__file__).resolve())
    experiment_name: Optional[str] = None
    run_name: Optional[str] = None


@dataclass
class TrainConfig:
    total_timesteps: int = 1_000_000
    learning_rate: float = 3e-4
    n_steps: int = 2048
    batch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_envs: int = 8
    seed: int = 0
    eval_episodes: int = 5
    eval_frequency: int = 20_000
    progress_bar: bool = False
    checkpoint_frequency: int = 100_000
    record_video: bool = True
    video_num_episodes: int = 2
    video_max_steps: Optional[int] = None
    video_seed_offset: int = 40_000
    mlflow: MLflowConfig = field(default_factory=MLflowConfig)


def make_envs(seed: int, n_envs: int) -> VecEnv:
    return make_vec_env(
        ENV_ID,
        n_envs=n_envs,
        seed=seed,
        env_kwargs={"render_mode": None},
    )


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def record_eval_videos(
    model: PPO,
    video_dir: Path,
    *,
    seed: int,
    episodes: int,
    max_steps: Optional[int],
) -> None:
    if episodes <= 0:
        return

    env = gym.make(ENV_ID, render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=str(video_dir),
        episode_trigger=lambda episode_id: episode_id < episodes,
    )
    obs, _ = env.reset(seed=seed)

    recorded = 0
    steps = 0
    while recorded < episodes:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        steps += 1
        done = terminated or truncated
        if max_steps is not None and steps >= max_steps:
            done = True

        if done:
            recorded += 1
            if recorded >= episodes:
                break
            obs, _ = env.reset()
            steps = 0

    env.close()


def train(config: TrainConfig) -> None:
    set_global_seeds(config.seed)

    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    mlflow.set_experiment(config.mlflow.experiment_name)
    run_name = config.mlflow.run_name or f"ppo-seed-{config.seed}"

    with mlflow.start_run(run_name=run_name):
        training_env = make_envs(config.seed, config.n_envs)
        eval_env = make_vec_env(
            ENV_ID,
            n_envs=1,
            seed=config.seed + 20_000,
            env_kwargs={"render_mode": None},
        )

        # Per-run artifact directory: <script>_<env>_<seed>
        run_dir_name = f"{Path(__file__).stem}_{ENV_ID}_{config.seed}"
        uri = mlflow.get_artifact_uri()
        parsed = urlparse(uri)
        if parsed.scheme == "file":
            artifact_root = Path(parsed.path)
        else:
            artifact_root = Path(__file__).resolve().parent / "artifacts"
        base_dir = artifact_root / run_dir_name
        models_dir = base_dir / "models"
        checkpoints_dir = base_dir / "checkpoints"
        videos_dir = base_dir / "videos"
        for directory in (models_dir, checkpoints_dir, videos_dir):
            directory.mkdir(parents=True, exist_ok=True)

        try:
            env_config = asdict(training_env.envs[0].unwrapped.config)  # type: ignore[attr-defined]
            env_params = {
                k: (v if isinstance(v, (int, float, bool, str)) else repr(v))
                for k, v in env_config.items()
            }

            mlflow.log_param("algorithm", "PPO")
            _log_params("env", env_params)
            _log_params(
                "train", {k: v for k, v in asdict(config).items() if k != "mlflow"}
            )
            _log_params("mlflow", asdict(config.mlflow))

            model = PPO(
                policy="MlpPolicy",
                env=training_env,
                learning_rate=config.learning_rate,
                n_steps=config.n_steps,
                batch_size=config.batch_size,
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
                clip_range=config.clip_range,
                ent_coef=config.ent_coef,
                vf_coef=config.vf_coef,
                max_grad_norm=config.max_grad_norm,
                verbose=1,
                seed=config.seed,
                device="auto",
            )

            eval_callback = MlflowEvalCallback(
                eval_env=eval_env,
                n_eval_episodes=config.eval_episodes,
                eval_freq=config.eval_frequency,
                deterministic=True,
                best_model_save_path=str(models_dir),
                log_path=str(models_dir),
                record_video=config.record_video,
                video_dir=videos_dir,
                video_max_steps=config.video_max_steps,
            )

            artifact_cb = MlflowArtifactCallback(run_dir_name)
            callbacks = [artifact_cb, eval_callback]
            if config.checkpoint_frequency > 0:
                checkpoint_callback = CheckpointCallback(
                    save_freq=config.checkpoint_frequency,
                    save_path=str(checkpoints_dir),
                    name_prefix="ppo",
                )
                callbacks.append(checkpoint_callback)

            callback_list = CallbackList(callbacks)

            start_time = time.perf_counter()
            model.learn(
                total_timesteps=config.total_timesteps,
                progress_bar=config.progress_bar,
                callback=callback_list,
            )
            training_time = time.perf_counter() - start_time
            mlflow.log_metric("training_time_seconds", training_time)

            mean_reward, std_reward = evaluate_policy(
                model,
                eval_env,
                n_eval_episodes=config.eval_episodes,
                deterministic=True,
                render=False,
            )
            mlflow.log_metric("final_eval/mean_reward", float(mean_reward))
            mlflow.log_metric("final_eval/std_reward", float(std_reward))

            model.save(str(models_dir / "ppo_final"))

            if config.record_video:
                record_eval_videos(
                    model,
                    videos_dir,
                    seed=config.seed + config.video_seed_offset,
                    episodes=config.video_num_episodes,
                    max_steps=config.video_max_steps,
                )

            # Artifacts are written directly to MLflow artifact URI structure
        finally:
            training_env.close()
            eval_env.close()


if __name__ == "__main__":
    train(tyro.cli(TrainConfig))
