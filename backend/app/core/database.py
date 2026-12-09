"""MongoDB client management and collection index initialization."""

from typing import Optional

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_client: Optional[MongoClient] = None
_override_db_name: Optional[str] = None


def set_database_override(db_name: Optional[str]) -> None:
    """Override database name (used by isolated integration tests)."""
    global _override_db_name
    _override_db_name = db_name


def get_mongo_client() -> MongoClient:
    """Return singleton MongoClient with bounded server selection timeout."""
    global _client
    if _client is None:
        settings = get_settings()
        _client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=3000)
    return _client


def get_db() -> Database:
    """Return active application Database."""
    settings = get_settings()
    db_name = _override_db_name or settings.mongodb_db_name
    return get_mongo_client()[db_name]


def check_mongo_health() -> bool:
    """Ping MongoDB and return True when reachable."""
    try:
        get_mongo_client().admin.command("ping")
        return True
    except PyMongoError as exc:
        logger.warning("MongoDB ping failed", extra={"extra_data": {"error": str(exc)}})
        return False


def ensure_indexes(db: Optional[Database] = None) -> None:
    """Create idempotent indexes required for users, conversations, tickets, approvals, docs, and audits."""
    target = db if db is not None else get_db()
    target.users.create_index([("email", ASCENDING)], unique=True)
    target.users.create_index([("user_id", ASCENDING)], unique=True)
    target.conversations.create_index([("conversation_id", ASCENDING)], unique=True)
    target.conversations.create_index([("owner_user_id", ASCENDING), ("updated_at", DESCENDING)])
    target.tickets.create_index([("ticket_id", ASCENDING)], unique=True)
    target.tickets.create_index([("requester_id", ASCENDING), ("updated_at", DESCENDING)])
    target.tickets.create_index([("status", ASCENDING), ("priority", ASCENDING)])
    target.approvals.create_index([("approval_id", ASCENDING)], unique=True)
    target.approvals.create_index([("conversation_id", ASCENDING), ("status", ASCENDING)])
    target.documents.create_index([("document_id", ASCENDING)], unique=True)
    target.documents.create_index([("scope", ASCENDING), ("owner_user_id", ASCENDING), ("conversation_id", ASCENDING)])
    target.audit_events.create_index([("timestamp", DESCENDING)])
    target.audit_events.create_index([("actor_user_id", ASCENDING)])
