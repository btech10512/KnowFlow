
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from knowflowai.api.deps import get_user_service
from knowflowai.services.user_service import UserService
from knowflowai.services.token_service import create_access_token
from knowflowai.schemas.user import UserCreate, UserResponse, TokenResponse, UserLogin
from knowflowai.exceptions.user_exceptions import (
    UserAlreadyExistsError,
    InvalidCredentialsError
)

router = APIRouter(prefix="/auth", tags=["Authentication"])

UserServiceDep = Annotated[UserService, Depends(get_user_service)]


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED
)
async def register(
    user_data: UserCreate,
    user_service: UserServiceDep
):
    try:
        return await user_service.register_user(user_data)

    except UserAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc)
        ) from exc


@router.post(
    "/login",
    response_model=TokenResponse
)
async def login(
    user_data: UserLogin,
    user_service: UserServiceDep
):
    try:
        user = await user_service.authenticate_user(
            email=user_data.email,
            password=user_data.password
        )

        access_token = create_access_token(str(user.id))

        return TokenResponse(access_token=access_token)

    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"}
        ) from exc
