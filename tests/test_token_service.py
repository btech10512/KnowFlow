
from datetime import datetime, timedelta, timezone

import pytest
from jose import jwt

from knowflowai.services.token_service import (
    create_access_token,
    decode_access_token
)
from knowflowai.core.config import settings
from knowflowai.exceptions.user_exceptions import InvalidCredentialsError


def test_create_access_token():
    user_id = "test-user-123"

    token = create_access_token(user_id)

    assert isinstance(token, str)
    assert len(token) > 0


def test_decode_access_token():
    user_id = "test-user-123"

    token = create_access_token(user_id)
    payload = decode_access_token(token)

    assert payload["sub"] == user_id
    assert "exp" in payload


def test_decode_invalid_token():
    with pytest.raises(InvalidCredentialsError):
        decode_access_token("this.is.invalid")


def test_decode_expired_token():
    user_id = "test-user-123"

    expired_payload = {
        "sub": user_id,
        "exp": datetime.now(timezone.utc) - timedelta(minutes=5)
    }

    expired_token = jwt.encode(
        expired_payload,
        settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm
    )

    with pytest.raises(InvalidCredentialsError):
        decode_access_token(expired_token)
