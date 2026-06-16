import argparse
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch


def policy_forward(obs, checkpoint):
    state = torch.from_numpy(obs).float()
    hidden = torch.relu(state @ checkpoint["w1"])
    logits = hidden @ checkpoint["w2"]
    return torch.softmax(logits, dim=0)


def reset_env(env, seed: int, start_angle_deg: float | None, theta_threshold_deg: float | None):
    obs, info = env.reset(seed=seed)
    unwrapped = env.unwrapped
    if theta_threshold_deg is not None:
        unwrapped.theta_threshold_radians = np.deg2rad(theta_threshold_deg)
        high = unwrapped.observation_space.high.copy()
        high[2] = unwrapped.theta_threshold_radians * 2
        unwrapped.observation_space = gym.spaces.Box(-high, high, dtype=np.float32)
    if start_angle_deg is not None:
        unwrapped.state = (0.0, 0.0, np.deg2rad(start_angle_deg), 0.0)
        obs = np.array(unwrapped.state, dtype=np.float32)
    return obs, info


def main():
    parser = argparse.ArgumentParser(description="Render a trained CartPole policy to GIF.")
    parser.add_argument("--weights", type=Path, default=Path("weights.pt"))
    parser.add_argument("--out", type=Path, default=Path("cartpole.gif"))
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--start-angle-deg", type=float, default=None)
    parser.add_argument("--theta-threshold-deg", type=float, default=None)
    args = parser.parse_args()

    checkpoint = torch.load(args.weights, weights_only=True)
    env = gym.make(checkpoint.get("env_id", "CartPole-v1"), render_mode="rgb_array")
    obs, _ = reset_env(
        env,
        seed=args.seed,
        start_angle_deg=args.start_angle_deg,
        theta_threshold_deg=args.theta_threshold_deg,
    )

    frames = []
    total_reward = 0.0
    with torch.no_grad():
        for _ in range(args.max_steps):
            frames.append(env.render())
            probs = policy_forward(obs, checkpoint)
            action = int(np.argmax(probs.numpy()))
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            if terminated or truncated:
                frames.append(env.render())
                break

    env.close()
    imageio.mimsave(args.out, frames, fps=args.fps)
    print(f"saved {args.out} | reward={total_reward:.1f} | frames={len(frames)}")


if __name__ == "__main__":
    main()
