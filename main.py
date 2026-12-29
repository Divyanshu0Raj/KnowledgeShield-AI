
import json
import time

from pathlib import Path
from threading import Lock

from fastapi import (
    FastAPI,
    Depends,
    HTTPException,
    Request
)

from fastapi.security import (
    OAuth2PasswordBearer,
    OAuth2PasswordRequestForm
)

from pydantic import (
    BaseModel,
    Field,
    ConfigDict
)

from rag import IntelligentRAG

from generation import generate_answer

from security import (
    verify_password,
    create_token,
    verify_token,
    secure_retrieve,
    validate_query,
    sanitize_output,
    hash_password,
    RateLimiter,
    audit
)


# 1. Application configuration

app = FastAPI(
    title="KnowledgeShield AI",
    description=(
        "Secure Hybrid and Intelligent RAG API"
    ),
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent

USER_FILE = BASE_DIR / "users.json"

with USER_FILE.open(
    encoding="utf-8"
) as file:

    USERS = json.load(file)


oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl="login"
)

login_limiter = RateLimiter(
    max_requests=5,
    window_seconds=60
)

# Reduce username enumeration through timing
DUMMY_HASH = hash_password(
    "DummyPasswordNotForLogin123!"
)


# 2. Request validation

class QuestionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=2000
    )


# 3. Reuse role-specific RAG engines

engines = {}

engine_lock = Lock()

# Single-process inference serialization
inference_lock = Lock()


def get_engine(role):

    with engine_lock:

        if role not in engines:

            engines[role] = IntelligentRAG(
                role=role
            )

        return engines[role]


# 4. Verify authenticated identity

def current_user(
    token: str = Depends(oauth2_scheme)
):

    try:

        identity = verify_token(token)

        username = identity["sub"]

        user = USERS.get(username)

        if not user:
            raise PermissionError(
                "Unknown user"
            )

        if user["role"] != identity["role"]:
            raise PermissionError(
                "Role changed"
            )

        return {
            "username": username,
            "role": user["role"],
            "token": token
        }

    except PermissionError:

        raise HTTPException(
            status_code=401,
            detail="Invalid or expired credentials",
            headers={
                "WWW-Authenticate": "Bearer"
            }
        ) from None


# 5. Root endpoint

@app.get("/")
def root():

    return {
        "name": "KnowledgeShield AI",
        "version": "1.0.0",
        "documentation": "/docs"
    }


# 6. Health endpoint

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# 7. Login endpoint

@app.post("/login")
def login(
    request: Request,
    form: OAuth2PasswordRequestForm = Depends()
):

    username = form.username.strip()

    ip = (
        request.client.host
        if request.client
        else "unknown"
    )

    if not login_limiter.allow(ip):

        raise HTTPException(
            status_code=429,
            detail="Too many login attempts"
        )

    user = USERS.get(username)

    stored_hash = (
        user["password_hash"]
        if user
        else DUMMY_HASH
    )

    valid = verify_password(
        form.password,
        stored_hash
    )

    if not user or not valid:

        audit(
            "login_failed",
            status="blocked"
        )

        raise HTTPException(
            status_code=401,
            detail="Invalid username or password"
        )

    token = create_token(
        username,
        user["role"]
    )

    audit("login_success", username)

    return {
        "access_token": token,
        "token_type": "bearer"
    }


# 8. Current user endpoint

@app.get("/me")
def me(
    user: dict = Depends(current_user)
):

    return {
        "username": user["username"],
        "role": user["role"]
    }


# 9. Secure RAG endpoint

@app.post("/ask")
def ask(
    body: QuestionRequest,
    user: dict = Depends(current_user)
):

    start = time.perf_counter()

    try:

        query = validate_query(
            body.question
        )

        # Limit simultaneous CPU-heavy inference
        with inference_lock:

            rag = get_engine(
                user["role"]
            )

            retrieval = secure_retrieve(
                user["token"],
                query,
                rag
            )

            if retrieval["status"] != "ready":

                response = {
                    "status": retrieval["status"],
                    "answer": retrieval["message"],
                    "sources": []
                }

            else:

                response = generate_answer(
                    query,
                    retrieval["evidence"],
                    user["role"]
                )

        response["answer"] = sanitize_output(
            response["answer"]
        )

        response["retrieval"] = {
            "strategy": retrieval["trace"][
                "initial_strategy"
            ],

            "attempts": retrieval["trace"][
                "retrieval_attempts"
            ],

            "fallback_used": retrieval["trace"][
                "fallback_used"
            ],

            "latency_ms": retrieval["latency_ms"]
        }

        response["total_latency_ms"] = round(
            (time.perf_counter() - start) * 1000,
            2
        )

        audit(
            "question_processed",
            user["username"],
            response["status"]
        )

        return response

    except PermissionError as error:

        if str(error) == "Rate limit exceeded":

            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded"
            ) from None

        raise HTTPException(
            status_code=403,
            detail="Request blocked by security policy"
        ) from None

    except ValueError:

        raise HTTPException(
            status_code=400,
            detail="Invalid question"
        ) from None

    except Exception:

        audit(
            "request_failed",
            user["username"],
            "error"
        )

        raise HTTPException(
            status_code=500,
            detail="Internal processing error"
        ) from None
