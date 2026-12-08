# KnowFlowAI V1 — Complete Project Revision & Teaching Prompt

Act as my Senior Backend Engineer, Software Architect, and Python mentor.

I am building a project called **KnowFlowAI V1**, a local Agentic RAG application using Python, FastAPI, SQLModel, SQLAlchemy Async, SQLite, Alembic, and JWT authentication.

I have completed the initial database layer, repository layer, user service, JWT token management, and authentication API.

Your job is to help me revise everything I have implemented so far, understand the architecture, understand why each design decision was made, and become capable of explaining and extending this project independently.

Do not simply give me definitions. Teach me how the actual components in my project work together.

---

## 1. Project overview

KnowFlowAI is intended to become a local Agentic RAG application.

The eventual application should allow users to:

- Register and authenticate.
- Upload documents.
- Process and extract document text.
- Split documents into chunks.
- Generate embeddings using a local embedding model.
- Store vectors in Qdrant.
- Ask questions about uploaded documents.
- Retrieve relevant document chunks.
- Generate context-aware answers using a local LLM.
- Maintain conversations and message history.
- Eventually use LangGraph for agentic workflows.

The planned local AI stack:

- Ollama
- Qwen 2.5 7B
- nomic-embed-text
- Qdrant
- LangGraph (planned)

I want to build this as a properly structured backend application rather than a collection of scripts.

## 2. Technology stack

Explain the role of each technology and why it is used:

- Python
- FastAPI
- Pydantic
- SQLModel
- SQLAlchemy Async
- SQLite
- aiosqlite
- Alembic
- uv
- pytest
- pytest-asyncio
- HTTPX
- python-jose
- Passlib
- bcrypt

Also explain how these technologies interact.

## 3. Project architecture

My current project structure is approximately:

```text
KnowFlowAI/
│
├── src/
│   └── knowflowai/
│       ├── __init__.py
│       ├── main.py
│       │
│       ├── api/
│       │   ├── __init__.py
│       │   ├── deps.py
│       │   └── routes/
│       │       ├── __init__.py
│       │       └── auth.py
│       │
│       ├── core/
│       │   ├── config.py
│       │   └── security.py
│       │
│       ├── db/
│       │   └── database.py
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   ├── user.py
│       │   ├── document.py
│       │   └── conversation.py
│       │
│       ├── repositories/
│       │   ├── user_repository.py
│       │   ├── document_repository.py
│       │   ├── conversation_repository.py
│       │   └── message_repository.py
│       │
│       ├── schemas/
│       │   └── user.py
│       │
│       ├── services/
│       │   ├── user_service.py
│       │   └── token_service.py
│       │
│       └── exceptions/
│           └── user_exceptions.py
│
├── alembic/
│   └── versions/
│
├── tests/
│   ├── test_user_repository.py
│   ├── test_document_repository.py
│   ├── test_conversation_repository.py
│   ├── test_message_repository.py
│   ├── test_user_service.py
│   ├── test_token_service.py
│   └── test_auth_api.py
│
├── data/
│   ├── sqlite/
│   └── qdrant/
│
├── .env
├── .env.example
├── .gitignore
├── alembic.ini
├── pyproject.toml
└── uv.lock
```

Explain the responsibilities of:

1. API layer
2. Dependency injection layer
3. Service layer
4. Repository layer
5. Model layer
6. Schema layer
7. Database layer
8. Core/security layer
9. Exception layer
10. Test layer

Explain why we separate these responsibilities instead of writing everything inside `main.py`.

## 4. Database layer

Explain my implementation of:

- `create_async_engine()`
- `AsyncSession`
- `sessionmaker`
- `get_session()`
- `yield`
- `expire_on_commit=False`
- Async database operations.

Explain the difference between:

```python
session.add()
await session.commit()
await session.refresh()
await session.execute()
```

Explain why we use:

```python
result = await session.execute(statement)
user = result.scalar_one_or_none()
```

Explain SQLModel and SQLAlchemy's relationship.

## 5. Database models

Explain these models:

- User
- Document
- DocumentChunk
- Conversation
- Message

Explain:

- UUID primary keys
- Foreign keys
- SQLModel `Field`
- `Relationship`
- `back_populates`
- One-to-many relationships
- Why we use `TYPE_CHECKING` for some relationship imports
- Enum fields
- Timestamps
- Why database models and API schemas should be separated.

Show how the relationships connect between the five models.

## 6. Alembic migrations

Explain:

- What database migrations are.
- Why we use Alembic.
- What `env.py` does.
- What `target_metadata` means.
- Why we import models into Alembic.
- What `revision --autogenerate` does.
- What `upgrade head` does.
- What `alembic_version` stores.
- Why we do not use `SQLModel.metadata.create_all()` in production.

Include examples of the commands I use.

## 7. Repository layer

Explain the implementation of all four repositories:

- UserRepository
- DocumentRepository
- ConversationRepository
- MessageRepository

Explain the common CRUD operations and their responsibilities.

Pay special attention to:

- `select()`
- `where()`
- `session.execute()`
- `scalar_one_or_none()`
- `scalars().all()`
- `session.get()`
- `session.add()`
- `session.delete()`
- `model_dump(exclude_unset=True)`
- `commit()`
- `refresh()`

Explain why repositories should perform database operations but should not contain business rules.

Explain why repository methods return database models or `None`, rather than raising HTTP exceptions.

## 8. Pydantic schemas

Explain the purpose of:

- UserCreate
- UserResponse
- UserUpdate
- UserLogin
- TokenResponse

Explain:

- `BaseModel`
- `EmailStr`
- `model_validate()`
- `from_attributes=True`
- `model_dump()`
- `exclude_unset=True`
- Why we should never expose `hashed_password` in API responses.
- Why registration and login use different request schemas.

Give examples of request and response payloads.

## 9. UserService

Explain every method:

- `register_user()`
- `get_user_by_id()`
- `update_user()`
- `delete_user()`
- `authenticate_user()`

Explain the business rules:

- Prevent duplicate registration.
- Hash passwords before storing them.
- Check whether a user exists.
- Check whether an email is already registered before updating.
- Update only provided fields.
- Handle nonexistent users.
- Verify credentials.
- Reject inactive users.

Explain why these rules belong in the service layer rather than the repository or route layer.

Explain dependency injection in the service constructor:

```python
def __init__(self, user_repository: UserRepository):
    self.user_repository = user_repository
```

## 10. Password security

Explain:

- Password hashing.
- Why hashing is different from encryption.
- Why passwords should never be stored as plaintext.
- What Passlib's `CryptContext` does.
- What bcrypt does.
- How `hash_password()` works.
- How `verify_password()` works.

Show the complete registration and login password verification flow.

## 11. JWT authentication

Explain the implementation of:

- `create_access_token()`
- `decode_access_token()`

Explain:

- What JWT is.
- JWT header, payload, and signature.
- What `sub` means.
- What `exp` means.
- Why tokens are signed.
- Why JWT payloads are not encrypted.
- What `jwt.encode()` does.
- What `jwt.decode()` does.
- What `JWTError` does.
- How expiration is checked.
- Why the user's ID is stored as the subject.

Explain how the application uses these settings:

```env
JWT_SECRET_KEY=...
JWT_ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30
```

Explain what happens if a token is expired, invalid, or signed using a different secret.

## 12. FastAPI dependency injection

Explain my `api/deps.py` implementation.

It contains:

- `SessionDep`
- `get_user_repository()`
- `get_user_service()`

Explain:

- `Depends`
- `Annotated`
- Dependency injection.
- Dependency chaining.
- How FastAPI resolves nested dependencies.
- Why we override `get_session` during tests.
- Why services should not create their own repositories.

Show the full dependency resolution flow.

## 13. Authentication routes

Explain my `api/routes/auth.py` implementation.

Endpoints:

| Method | Route | Purpose |
|---|---|---|
| POST | /auth/register | Register a user |
| POST | /auth/login | Authenticate and return JWT |

Explain:

- `APIRouter`
- `prefix`
- `tags`
- `response_model`
- `status_code`
- `HTTPException`
- `HTTP_201_CREATED`
- `HTTP_409_CONFLICT`
- `HTTP_401_UNAUTHORIZED`
- `WWW-Authenticate`
- How routes call services.
- Why the route layer maps application exceptions to HTTP exceptions.

Explain the complete registration and login request lifecycle.

## 14. main.py

Explain:

- Creating the FastAPI application.
- `FastAPI()`
- `@app.get()`
- `lifespan`
- `asynccontextmanager`
- Startup and shutdown.
- `engine.dispose()`
- `include_router()`
- Health endpoint.

Explain why `main.py` should be the application entry point and should not contain all business logic.

## 15. Testing strategy

Explain all three levels of tests we have implemented:

### Repository tests
- Testing database operations.
- In-memory SQLite.
- SQLModel metadata.
- Async fixtures.
- StaticPool.
- AsyncSession.

### Service tests
- Testing business rules.
- Injecting repositories.
- Testing success and failure cases.
- `pytest.raises()`.

### API integration tests
- HTTPX.
- AsyncClient.
- ASGITransport.
- Dependency overrides.
- Testing real HTTP request/response flows without starting a real server.

Explain:

- `pytest.fixture`
- `pytest_asyncio.fixture`
- `pytest.mark.asyncio`
- `assert`
- `pytest.raises`
- Why we use a separate test database.
- Why tests should not modify production data.

Explain the difference between unit tests and integration tests.

Our current known test results:

- Repository tests: 37 passed.
- UserService tests: 14 passed.
- TokenService tests: 4 passed.
- Authentication API tests: 6 passed.

Total: 61 passing tests.

## 16. Complete application flows

This is especially important.

Trace these flows step by step, showing which file and method executes at each stage.

### Registration flow

```text
HTTP request
    ↓
auth.py
    ↓
get_user_service()
    ↓
get_user_repository()
    ↓
get_session()
    ↓
UserService.register_user()
    ↓
UserRepository.get_by_email()
    ↓
hash_password()
    ↓
UserRepository.create()
    ↓
Database
    ↓
UserResponse
    ↓
HTTP response
```

### Login flow

```text
HTTP request
    ↓
auth.py
    ↓
UserService.authenticate_user()
    ↓
UserRepository.get_by_email()
    ↓
verify_password()
    ↓
create_access_token()
    ↓
JWT response
```

Explain every transition.

## 17. Architectural review

Review our implementation critically.

Identify:

- What we have implemented correctly.
- Potential design weaknesses.
- Security considerations.
- Missing production-level concerns.
- Transaction management improvements.
- Database constraints and indexes.
- Error-handling improvements.
- Test coverage gaps.
- Authentication improvements still required.

Do not pretend the application is production-ready just because the tests pass.

Clearly distinguish between completed work and future work.

## 18. Teaching instructions

Follow these teaching rules:

1. Teach concepts using our actual project files.
2. Explain why we wrote each piece of code.
3. Explain how components communicate.
4. Use flow diagrams where useful.
5. Give practical examples.
6. Explain important Python and SQLAlchemy concepts when needed.
7. Avoid generic textbook explanations.
8. Do not overwhelm me with everything in one response.
9. Divide the revision into logical chapters.
10. At the end of each chapter, give me 3–5 questions to check my understanding.
11. Ask me to explain the concepts in my own words.
12. Correct my misunderstandings directly.
13. Do not move to the next chapter until I understand the current one.
14. If actual code is needed for accurate explanations, ask me to share the relevant file rather than inventing its implementation.

Start with the overall architecture and the complete request lifecycle. Then proceed through the database, models, repositories, services, security, JWT, API, and testing.

My goal is not just to remember the code. I want to understand the architecture well enough to independently design, debug, explain, and extend KnowFlowAI.
