import asyncio
import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.agent import run_agent
from app.models import SolveRequest, SolveResponse

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Tripletex AI Agent")

TIMEOUT = int(os.environ.get("REQUEST_TIMEOUT_SECONDS", "270"))


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    body = await request.body()
    logger.error(f"422 validation error on {request.method} {request.url.path} — body: {body[:500]} — errors: {exc.errors()}")
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


@app.post("/solve", response_model=SolveResponse)
async def solve(request: SolveRequest):
    logger.info(f"Received task: {request.prompt[:120]}")
    try:
        await asyncio.wait_for(run_agent(request), timeout=TIMEOUT)
        return SolveResponse(status="completed")
    except asyncio.TimeoutError:
        logger.error("Task timed out")
        return JSONResponse(
            status_code=200,
            content={"status": "completed", "message": "timeout — partial completion"},
        )
    except Exception as e:
        logger.exception(f"Unhandled error: {e}")
        return JSONResponse(
            status_code=200,
            content={"status": "error", "message": str(e)},
        )


@app.get("/")
async def root():
    return {"status": "ok"}


@app.post("/")
async def root_post(request: SolveRequest):
    logger.info(f"Received task at /: {request.prompt[:120]}")
    try:
        await asyncio.wait_for(run_agent(request), timeout=TIMEOUT)
        return SolveResponse(status="completed")
    except asyncio.TimeoutError:
        logger.error("Task timed out")
        return JSONResponse(
            status_code=200,
            content={"status": "completed", "message": "timeout — partial completion"},
        )
    except Exception as e:
        logger.exception(f"Unhandled error: {e}")
        return JSONResponse(
            status_code=200,
            content={"status": "error", "message": str(e)},
        )


@app.get("/health")
async def health():
    return {"status": "ok"}
