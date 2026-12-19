"""服务启动入口。

保持 `test_main:app` 的引用方式不变（Dockerfile 依赖此入口），
应用构建逻辑统一收敛到 :mod:`app.main`。
"""

from __future__ import annotations

from app.main import app

__all__ = ["app"]

if __name__ == "__main__":
    import uvicorn

    from app.core.config import settings

    uvicorn.run(app, host=settings.host, port=settings.port)
