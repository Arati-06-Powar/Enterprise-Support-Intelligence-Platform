"""Idempotent seed script creating clearly synthetic test users for each role."""

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database.models import User
from app.database.session import get_engine, get_session_factory
from app.security.dependencies import UserRole
from app.security.passwords import hash_password


@dataclass(frozen=True)
class SeedUserSpec:
    """Definition of a synthetic test user."""

    email: str
    full_name: str
    password: str
    role: UserRole
    department: str


# Clearly synthetic test accounts for local development and automated tests only.
SYNTHETIC_TEST_USERS: tuple[SeedUserSpec, ...] = (
    SeedUserSpec(
        email="employee@example.com",
        full_name="Test Employee",
        password="EmployeeTestPass123!",
        role=UserRole.EMPLOYEE,
        department="engineering",
    ),
    SeedUserSpec(
        email="agent@example.com",
        full_name="Test Support Agent",
        password="AgentTestPass123!",
        role=UserRole.SUPPORT_AGENT,
        department="it",
    ),
    SeedUserSpec(
        email="hr@example.com",
        full_name="Test HR Specialist",
        password="HrTestPass123!",
        role=UserRole.HR,
        department="hr",
    ),
    SeedUserSpec(
        email="admin@example.com",
        full_name="Test Platform Admin",
        password="AdminTestPass123!",
        role=UserRole.ADMIN,
        department="it",
    ),
)


def seed_users(db: Session, *, allow_non_dev: bool = False) -> list[User]:
    """Create missing synthetic test users idempotently in development/test environments."""
    settings = get_settings()
    if not allow_non_dev and settings.app_env.strip().lower() not in {"development", "dev", "test"}:
        raise RuntimeError(
            f"Refusing to seed synthetic test accounts in '{settings.app_env}' environment."
        )

    users: list[User] = []
    for spec in SYNTHETIC_TEST_USERS:
        existing = db.scalar(select(User).where(User.email == spec.email))
        if existing is None:
            existing = User(
                email=spec.email,
                full_name=spec.full_name,
                hashed_password=hash_password(spec.password),
                role=str(spec.role),
                department=spec.department,
                is_active=True,
                metadata_={"synthetic_seed": True},
            )
            db.add(existing)
        users.append(existing)
    db.commit()
    return users


def main() -> None:
    """CLI entrypoint: python -m app.database.seed."""
    settings = get_settings()
    engine = get_engine(settings.database_url)
    session_local = get_session_factory(engine)
    with session_local() as db:
        created_or_existing = seed_users(db)
        print(f"Seeded/verified {len(created_or_existing)} synthetic users.")


if __name__ == "__main__":
    main()
