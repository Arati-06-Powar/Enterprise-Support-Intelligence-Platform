"""Password hashing and verification using Argon2id (via pwdlib)."""

from pwdlib import PasswordHash

_password_hash = PasswordHash.recommended()


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password with Argon2id."""
    return _password_hash.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against its stored Argon2id hash."""
    return _password_hash.verify(plain_password, hashed_password)
