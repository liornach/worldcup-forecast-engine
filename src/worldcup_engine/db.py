from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from worldcup_engine.config import EngineConfig, get_config
from worldcup_engine.models import Base


def make_engine(config: EngineConfig | None = None) -> Engine:
    cfg = config or get_config()
    connect_args = {"check_same_thread": False} if cfg.db_url.startswith("sqlite") else {}
    return create_engine(cfg.db_url, connect_args=connect_args)


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(engine)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


engine = make_engine()
SessionLocal = make_session_factory(engine)


def get_session() -> Generator[Session, None, None]:
    init_db(engine)
    with SessionLocal() as session:
        yield session
