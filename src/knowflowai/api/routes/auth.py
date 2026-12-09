
from typing import Annotated

from fastapi import APIRouter, Depends, status

from knowflowai.api.deps import get_user_service
from knowflowai.services.user_service import UserService
from knowflowai.services.token_service import create_access_token
from knowflowai.schemas.user import (
    UserCreate,
    UserResponse,
    TokenResponse,
    UserLogin,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])

UserServiceDep = Annotated[UserService, Depends(get_user_service)]


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register(
    user_data: UserCreate,
    user_service: UserServiceDep,
):
    return await user_service.register_user(user_data)


@router.post(
    "/login",
    response_model=TokenResponse,
)
async def login(
    user_data: UserLogin,
    user_service: UserServiceDep,
):
    user = await user_service.authenticate_user(
        email=user_data.email,
        password=user_data.password,
    )

    access_token = create_access_token(str(user.id))

    return TokenResponse(access_token=access_token)
