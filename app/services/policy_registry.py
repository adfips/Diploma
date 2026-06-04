from __future__ import annotations

from app.policies.base import BanditPolicy
from app.policies.fixed_ab import FixedABPolicy
from app.policies.linucb import LinUCBPolicy
from app.policies.ucb import UCBPolicy


def get_policy(name: str) -> BanditPolicy:
    policies: dict[str, BanditPolicy] = {
        "fixed_ab": FixedABPolicy(),
        "ucb": UCBPolicy(),
        "linucb": LinUCBPolicy(),
    }
    try:
        return policies[name]
    except KeyError as exc:
        raise ValueError(f"unknown policy: {name}") from exc
