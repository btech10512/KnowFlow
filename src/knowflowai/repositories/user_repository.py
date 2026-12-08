from sqlmodel import select
from sqlalchemy.ext.asyncio import AsyncSession
import uuid
from knowflowai.models import User
from datetime import datetime, timezone
class UserRepository:

    def __init__(self, session: AsyncSession):
        self.session = session
    
    async def get_by_email(self, email: str) -> User | None:

        statement = select(User).where(User.email == email)
        result = await self.session.execute(statement)
        return result.scalar_one_or_none()
    
    async def get_by_id(self, user_id : uuid.UUID) -> User | None:

        statement = select(User).where(User.id == user_id)
        result = await self.session.execute(statement)
        return result.scalar_one_or_none()

    async def get_all(self) -> list[User]:
        statement = select(User)
        result = await self.session.execute(statement)
        return list(result.scalars().all())
    async def create(self, user: User) -> User:

        self.session.add(user)
        await self.session.commit()
        await self.session.refresh(user)
        return user

    async def update(self, user: User) -> User | None:

        statement = select(User).where(User.id == user.id)
        result = await self.session.execute(statement)
        current_user = result.scalar_one_or_none()

        if not current_user:
            return None
        
        current_user.full_name = user.full_name
        current_user.email = user.email
        current_user.hashed_password = user.hashed_password
        current_user.is_active = user.is_active
        current_user.updated_at = datetime.now(timezone.utc)
        await self.session.commit()
        await self.session.refresh(current_user)

        return current_user
    async def delete(self, user_id : uuid.UUID) -> bool:
        user = await self.get_by_id(user_id)
        if not user:
            return False
        await self.session.delete(user)
        await self.session.commit()
        return True
    