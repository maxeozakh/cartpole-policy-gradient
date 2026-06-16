import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch


def init_policy(state_dim: int, hidden_dim: int, action_dim: int, scale: float, seed: int):
    torch.manual_seed(seed)
    w1 = (torch.randn(state_dim, hidden_dim) * scale).requires_grad_(True)
    w2 = (torch.randn(hidden_dim, action_dim) * scale).requires_grad_(True)
    return [w1, w2]


def policy_forward(obs, params):
    w1, w2 = params
    state = torch.from_numpy(obs).float()
    hidden = torch.relu(state @ w1)
    logits = hidden @ w2
    return torch.softmax(logits, dim=0)


def save_weights(path: Path, params, hidden_dim: int):
    w1, w2 = params
    torch.save(
        {
            "w1": w1.detach(),
            "w2": w2.detach(),
            "hidden_dim": hidden_dim,
            "env_id": "CartPole-v1",
        },
        path,
    )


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
    parser = argparse.ArgumentParser(description="Train a tiny REINFORCE agent on CartPole.")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-weights", type=Path, default=Path("weights.pt"))
    parser.add_argument("--save-rewards", type=Path, default=Path("rewards.csv"))
    parser.add_argument("--start-angle-deg", type=float, default=None)
    parser.add_argument("--theta-threshold-deg", type=float, default=None)
    args = parser.parse_args()

    np.random.seed(args.seed)
    env = gym.make("CartPole-v1")
    params = init_policy(4, args.hidden_dim, 2, scale=0.1, seed=args.seed)

    recent_rewards = []
    best_avg = -float("inf")

    with args.save_rewards.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "avg_last_50", "loss"])

        for episode in range(args.episodes):
            obs, _ = reset_env(
                env,
                seed=args.seed + episode,
                start_angle_deg=args.start_angle_deg,
                theta_threshold_deg=args.theta_threshold_deg,
            )
            log_probs = []
            rewards = []

            for _ in range(args.max_steps):
                probs = policy_forward(obs, params)
                action = np.random.choice(2, p=probs.detach().numpy())
                log_probs.append(torch.log(probs[action]))

                obs, reward, terminated, truncated, _ = env.step(int(action))
                rewards.append(reward)
                if terminated or truncated:
                    break

            returns = []
            running_return = 0.0
            for reward in reversed(rewards):
                running_return = reward + args.gamma * running_return
                returns.append(running_return)
            returns.reverse()

            returns_t = torch.tensor(returns, dtype=torch.float32)
            returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-3)

            loss = -(returns_t * torch.stack(log_probs)).mean()
            loss.backward()

            with torch.no_grad():
                for p in params:
                    p -= args.lr * p.grad
                    p.grad.zero_()

            episode_reward = float(sum(rewards))
            recent_rewards.append(episode_reward)
            if len(recent_rewards) > 50:
                recent_rewards.pop(0)
            avg = sum(recent_rewards) / len(recent_rewards)
            writer.writerow([episode + 1, episode_reward, avg, float(loss.item())])

            if avg > best_avg:
                best_avg = avg
                save_weights(args.save_weights, params, args.hidden_dim)

            if (episode + 1) % args.log_every == 0:
                print(
                    f"episode {episode + 1:4d} | reward={episode_reward:6.1f} | "
                    f"avg(last 50)={avg:6.1f} | loss={loss.item():+.4f}"
                )

    env.close()
    print(f"saved best weights to {args.save_weights}")
    print(f"saved rewards to {args.save_rewards}")


if __name__ == "__main__":
    main()
