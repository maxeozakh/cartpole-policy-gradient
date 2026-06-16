# CartPole Policy Gradient

ideas from one smol [blog post](https://karpathy.github.io/2016/05/31/rl/)

Tiny REINFORCE agent for `CartPole-v1`.

![CartPole rollout](cartpole.gif)

The point is not to solve a hard benchmark. The point is to make the RL loop concrete:

```text
sample actions -> collect rewards -> compute discounted returns -> update policy
```

## Run

```bash
pip install -r requirements.txt
python train.py --episodes 1000 --lr 0.2 --save-weights weights.pt
python render_gif.py --weights weights.pt --out cartpole.gif
```

## What is inside

- `train.py` — two-layer policy network trained with REINFORCE.
- `render_gif.py` — loads saved weights and records a GIF.
- `rewards.csv` — generated training log.
- `cartpole.gif` — generated rollout. Current sample rollout reached 451/500 reward.

## Notes

This is an early control/RL stepping stone toward the comma.ai controls challenge.
