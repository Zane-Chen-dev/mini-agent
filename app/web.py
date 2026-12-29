"""Single-process loopback server. Run with python -m app.web."""

import argparse
from pathlib import Path

import uvicorn
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .api import create_app
from .context import Budget
from .llm import ChatModel, ModelError, Settings
from .storage import DEFAULT_DB, Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--context-budget", type=int, default=8000)
    args = parser.parse_args()
    config = Settings.from_env()
    try:
        if not config.local():
            parser.error("网页演示只连接本机模型。")
        client = ChatModel(config)
    except ModelError as exc:
        parser.error(str(exc))
    try:
        app = create_app(
            Store(args.db),
            client,
            budget=Budget(limit=args.context_budget),
            model_name=config.model,
        )
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
        uvicorn.run(app, host="127.0.0.1", port=8765, access_log=False, proxy_headers=False)
    finally:
        client.close()


if __name__ == "__main__":
    main()
