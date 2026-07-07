from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class EngineConfig:
    db_url: str = "sqlite:///worldcup_engine.db"
    default_rating: float = 1500.0
    k_factor: float = 30.0
    home_advantage: float = 60.0
    base_goals: float = 1.25
    elo_goal_scale: float = 0.0028
    recent_match_count: int = 8
    recent_goal_weight: float = 0.25
    attack_defense_weight: float = 0.45
    tempo_weight: float = 0.15
    goal_shrinkage_matches: float = 10.0
    max_goals: int = 5


def get_config() -> EngineConfig:
    return EngineConfig(
        db_url=os.getenv("WORLDCUP_ENGINE_DB_URL", EngineConfig.db_url),
        k_factor=float(os.getenv("WORLDCUP_ENGINE_K_FACTOR", EngineConfig.k_factor)),
        home_advantage=float(
            os.getenv("WORLDCUP_ENGINE_HOME_ADVANTAGE", EngineConfig.home_advantage)
        ),
    )
