from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from vietdrugai import __version__
from vietdrugai.api.routes import drugs, health, interactions
from vietdrugai.core.config import get_settings
from vietdrugai.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("vietdrugai.startup", version=__version__, env=settings.app_env)
    yield
    logger.info("vietdrugai.shutdown")


app = FastAPI(
    title="VietDrug AI",
    description="Engine kiểm tra tương tác thuốc cá nhân hóa cho thị trường Việt Nam.",
    version=__version__,
    lifespan=lifespan,
)

app.include_router(health.router, tags=["health"])
app.include_router(interactions.router, prefix="/v1", tags=["interactions"])
app.include_router(drugs.router, prefix="/v1", tags=["drugs"])
