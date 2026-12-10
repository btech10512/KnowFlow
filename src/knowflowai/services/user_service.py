from knowflowai.repositories.user_repository import UserRepository
from knowflowai.models.user import User
from knowflowai.schemas.user import UserCreate, UserResponse, UserUpdate
from knowflowai.core.security import hash_password, verify_password
from knowflowai.exceptions.user_exceptions import UserAlreadyExistsError, UserNotFoundError, InvalidCredentialsError

import uuid

class UserService:

    def __init__(self, user_repository: UserRepository):
        self.user_repository = user_repository
        self.session = user_repository.session

    async def register_user(self, user_data: UserCreate) -> UserResponse:
        existing_user = await self.user_repository.get_by_email(user_data.email)

        if existing_user:
            raise UserAlreadyExistsError("Email already registered")

        try:
            hashed_password = hash_password(user_data.password)

            user = User(
                full_name=user_data.full_name,
                email=user_data.email,
                hashed_password=hashed_password,
            )

            created_user = await self.user_repository.create(user)
            await self.session.commit()

            return UserResponse.model_validate(created_user)

        except Exception:
            await self.session.rollback()
            raise
    async def get_user_by_id(self, user_id : uuid.UUID) -> UserResponse:
        user = await self.user_repository.get_by_id(user_id)

        if not user:
            raise UserNotFoundError("User not found")
        return UserResponse.model_validate(user)

        

    async def update_user(
    self,
    user_id: uuid.UUID,
    user_data: UserUpdate,
) -> UserResponse:
        user = await self.user_repository.get_by_id(user_id)

        if user is None:
            raise UserNotFoundError("User not found")

        if user_data.email is not None and user_data.email != user.email:
            existing_user = await self.user_repository.get_by_email(user_data.email)

            if existing_user:
                raise UserAlreadyExistsError("Email already registered")

        try:
            update_data = user_data.model_dump(exclude_unset=True)

            for key, value in update_data.items():
                setattr(user, key, value)

            updated_user = await self.user_repository.update(user)

            if updated_user is None:
                raise UserNotFoundError("User not found")

            await self.session.commit()
            return UserResponse.model_validate(updated_user)

        except Exception:
            await self.session.rollback()
            raise

    async def delete_user(self, user_id: uuid.UUID) -> bool:
        user = await self.user_repository.get_by_id(user_id)

        if user is None:
            raise UserNotFoundError("User not found")

        try:
            deleted = await self.user_repository.delete(user_id)

            if not deleted:
                raise UserNotFoundError("User not found")

            await self.session.commit()
            return True

        except Exception:
            await self.session.rollback()
            raise

    async def authenticate_user(self, email: str, password: str) -> UserResponse:
        user = await self.user_repository.get_by_email(email)
        if not user or not verify_password(password, user.hashed_password):
            raise InvalidCredentialsError("InvalidCredentialsError")

        if not user.is_active:
            raise InvalidCredentialsError("User account is inactive")
        return UserResponse.model_validate(user)
        
