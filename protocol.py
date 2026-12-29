import os

FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


REWARD_WORKERS = max(
    1,
    int(os.environ.get("REWARD_WORKERS", min(16, os.cpu_count() or 4))),
)


FORCE = {
    "math": "</think>\n<answer>",
    "code": "</think>\n```python\n",
}


REOPEN = {"math": "<answer>", "code": "```python\n"}


STOP = {"math": ["</answer>"], "code": ["```"]}


TASK_CFG = {
    "math": dict(n_samples=5, temp=0.7, ans_tokens=32),
    "code": dict(n_samples=1, temp=0.0, ans_tokens=600),
}


ROLLOUT_TEMPERATURE = 0.7


def auc(values):
    area = sum((FRACS[i + 1] - FRACS[i]) * (values[i] + values[i + 1]) / 2
               for i in range(len(FRACS) - 1))
    return 100.0 * area / (FRACS[-1] - FRACS[0])

