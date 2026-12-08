import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def mask_secrets(value: Optional[str]) -> Optional[str]:
    if not value:
        return value
    masked = re.sub(r"gsk_[A-Za-z0-9_-]+", "gsk_***REDACTED***", value)
    for env_var in ("GROQ_API_KEY", "LLM_API_KEY"):
        secret = os.getenv(env_var)
        if secret and secret in masked:
            masked = masked.replace(secret, "***REDACTED***")
    return masked


class JsonFormatter(logging.Formatter):
    def __init__(self, service_name: str):
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "service": self.service_name,
            "request_id": getattr(record, "request_id", "none"),
            "message": mask_secrets(record.getMessage()),
            "latency_ms": getattr(record, "latency_ms", None),
            "retrieved_doc_ids": getattr(record, "retrieved_doc_ids", None),
            "error": mask_secrets(getattr(record, "error", None)),
        }
        return json.dumps(payload)


def get_logger(service_name: str) -> logging.Logger:
    logger = logging.getLogger(service_name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter(service_name))
        logger.addHandler(handler)
        logger.propagate = False
    return logger