
import os
import re
import jwt
import json
import time
import logging
import unicodedata

from pathlib import Path
from datetime import datetime, timedelta, timezone
from collections import defaultdict, deque
from threading import Lock

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from dotenv import load_dotenv

from retrieval import ROLE_ACCESS


# 1. Configuration

load_dotenv()

JWT_SECRET = os.getenv("JWT_SECRET", "")
JWT_ALGORITHM = "HS256"

JWT_EXPIRY = int(
    os.getenv("JWT_EXPIRY_MINUTES", "30")
)

if len(JWT_SECRET) < 32:
    raise RuntimeError(
        "Configure a strong JWT_SECRET in .env"
    )

password_hasher = PasswordHasher()

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"

LOG_DIR.mkdir(exist_ok=True, mode=0o700)
LOG_DIR.chmod(0o700)


# 2. Security audit logging

logger = logging.getLogger("knowledge_shield.security")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:

    handler = logging.FileHandler(
        LOG_DIR / "security.log"
    )

    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(message)s"
        )
    )

    logger.addHandler(handler)

(LOG_DIR / "security.log").chmod(0o600)


def audit(event, user="anonymous", status="allowed"):

    logger.info(
        json.dumps({
            "event": event,
            "user": user,
            "status": status
        })
    )


# 3. Password hashing

def hash_password(password):

    if not 12 <= len(password) <= 256:
        raise ValueError(
            "Password must contain 12-256 characters"
        )

    return password_hasher.hash(password)


def verify_password(password, hashed_password):

    if len(password) > 256:
        return False

    try:

        return password_hasher.verify(
            hashed_password,
            password
        )

    except (VerificationError, ValueError):

        return False


# 4. JWT authentication

def create_token(username, role):

    if role not in ROLE_ACCESS:
        raise PermissionError("Invalid role")

    now = datetime.now(timezone.utc)

    payload = {
        "sub": username,
        "role": role,
        "iat": now,
        "exp": now + timedelta(
            minutes=JWT_EXPIRY
        ),
        "iss": "knowledge-shield",
        "aud": "knowledge-shield-api"
    }

    token = jwt.encode(
        payload,
        JWT_SECRET,
        algorithm=JWT_ALGORITHM
    )

    audit("token_created", username)

    return token


def verify_token(token):

    try:

        payload = jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            issuer="knowledge-shield",
            audience="knowledge-shield-api",
            options={
                "require": [
                    "sub", "role",
                    "iat", "exp",
                    "iss", "aud"
                ]
            }
        )

        if payload["role"] not in ROLE_ACCESS:
            raise PermissionError("Invalid role")

        return payload

    except jwt.InvalidTokenError:

        audit(
            "invalid_token",
            status="blocked"
        )

        raise PermissionError(
            "Invalid or expired token"
        ) from None


# 5. Role-based authorization

def authorize(role, access_level):

    return access_level in ROLE_ACCESS.get(
        role, []
    )


# 6. Prompt injection screening

INJECTION_PATTERNS = [

    r"ignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions",

    r"disregard\s+(?:all\s+)?(?:previous|system)\s+instructions",

    r"reveal\s+(?:your\s+|the\s+)?system\s+prompt",

    r"bypass\s+(?:the\s+)?(?:security|authentication|authorization)",

    r"you\s+are\s+now\s+(?:an?\s+)?(?:admin|administrator)",

    r"override\s+(?:the\s+)?(?:system|security)\s+(?:rules|instructions)",

    r"developer\s+mode",

    r"jailbreak"
]


def normalize_text(text):

    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Cf"
    )

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def detect_prompt_injection(text):

    normalized = normalize_text(text)

    return any(
        re.search(
            pattern,
            normalized,
            re.IGNORECASE
        )
        for pattern in INJECTION_PATTERNS
    )


def validate_query(query):

    if not isinstance(query, str):
        raise ValueError("Invalid query type")

    query = normalize_text(query)

    if not query or len(query) > 2000:
        raise ValueError("Invalid query length")

    if detect_prompt_injection(query):

        audit(
            "prompt_injection_detected",
            status="blocked"
        )

        raise PermissionError(
            "Potentially unsafe query"
        )

    return query


# 7. PII and secret redaction

SENSITIVE_PATTERNS = {

    "EMAIL": (
        r"\b[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    "PHONE": (
        r"(?:\+91[\s-]?)?"
        r"\b[6-9]\d{4}[\s-]?\d{5}\b"
    ),

    "AADHAAR_LIKE": (
        r"\b[2-9]\d{3}[\s-]?"
        r"\d{4}[\s-]?\d{4}\b"
    ),

    "PAN_LIKE": (
        r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"
    ),

    "SECRET": (
        r"\b(?:api[_ -]?key|password|"
        r"secret|access[_ -]?token)"
        r"\s*[:=]\s*[^\s,;]+"
    ),

    "API_TOKEN": (
        r"\b(?:gsk_|sk-|ghp_|github_pat_)"
        r"[A-Za-z0-9_-]{10,}\b"
    )
}


def redact_sensitive_data(text):

    for label, pattern in SENSITIVE_PATTERNS.items():

        text = re.sub(
            pattern,
            f"[{label}_REDACTED]",
            text,
            flags=re.IGNORECASE
        )

    return text


# 8. Retrieved context security

def sanitize_context(records, role):

    safe_records = []

    for record in records:

        # Fail closed on unauthorized records
        if not authorize(
            role,
            record["access_level"]
        ):
            raise PermissionError(
                "Unauthorized context"
            )

        if role not in record["allowed_roles"]:
            raise PermissionError(
                "Unauthorized document"
            )

        text = record["text"]

        # Quarantine suspicious chunks
        if detect_prompt_injection(text):

            audit(
                "indirect_injection_detected",
                status="blocked"
            )

            continue

        safe_records.append({
            **record,
            "text": redact_sensitive_data(text)
        })

    return safe_records


# 9. In-memory rate limiting

class RateLimiter:

    def __init__(
        self,
        max_requests=10,
        window_seconds=60
    ):

        self.max_requests = max_requests
        self.window = window_seconds

        self.requests = defaultdict(deque)

        self.lock = Lock()

    def allow(self, user):

        now = time.monotonic()

        with self.lock:

            timestamps = self.requests[user]

            while timestamps and (
                now - timestamps[0] >= self.window
            ):

                timestamps.popleft()

            if len(timestamps) >= self.max_requests:

                audit(
                    "rate_limit_exceeded",
                    user,
                    "blocked"
                )

                return False

            timestamps.append(now)

            return True


rate_limiter = RateLimiter()


# 10. Secure RAG integration

def secure_retrieve(token, query, rag):

    identity = verify_token(token)

    username = identity["sub"]
    role = identity["role"]

    if not rate_limiter.allow(username):

        raise PermissionError(
            "Rate limit exceeded"
        )

    query = validate_query(query)

    # Ensure engine belongs to authorized role
    if rag.engine.role != role:

        audit(
            "role_mismatch",
            username,
            "blocked"
        )

        raise PermissionError(
            "Access denied"
        )

    result = rag.retrieve(query)

    evidence = sanitize_context(
        result["evidence"],
        role
    )

    result["evidence"] = evidence

    # Do not expose raw queries in retrieval traces
    result["trace"].pop("queries", None)

    # Recheck after suspicious chunks are removed
    if result["status"] == "ready" and not evidence:

        result["status"] = "abstained"

        result["message"] = (
            "I could not find sufficient information "
            "in the documents available to you."
        )

    audit(
        "secure_retrieval",
        username,
        result["status"]
    )

    return result


# 11. Output security

def sanitize_output(answer):

    return redact_sensitive_data(answer)
