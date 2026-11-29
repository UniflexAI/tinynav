"""
TinyNav backend — FastAPI + uvicorn.

Usage:
    cd /tinynav
    TINYNAV_DB_PATH=/tinynav/tinynav_db uv run uvicorn app.backend.main:app --host 0.0.0.0 --port 8000
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .state import runner
from .routers import action, bag, bag_check, device, files, nav, sensor
from .routers import map as map_router
from .routers import poi
from . import ws
from tinynav.llm.api import router as llm_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    runner.start()
    import os
    from pathlib import Path
    from types import SimpleNamespace
    from tinynav.llm.store import Store
    from tinynav.llm.robot import LiveRobot
    from tinynav.llm.engine import Engine
    root = Path(os.environ.get('TINYNAV_LLM_DATA_DIR', str(Path.home()/'.local/share/tinynav/llm')))
    robot = LiveRobot(runner.node)
    runner.node.llm_robot = robot
    app.state.llm = SimpleNamespace(store=Store(root), robot=robot)
    app.state.llm.engine = Engine(app.state.llm.store, robot)
    runner.node.llm_engine = app.state.llm.engine
    try:
        yield
    finally:
        try:
            robot.recovery.stop()
        finally:
            app.state.llm.engine.close()
            runner.stop()


app = FastAPI(title='TinyNav API', version='0.1.0', lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_methods=['*'],
    allow_headers=['*'],
)

app.include_router(device.router, prefix='/device')
app.include_router(bag.router, prefix='/bag')
app.include_router(map_router.router, prefix='/map')
app.include_router(poi.router)
app.include_router(nav.router, prefix='/nav')
app.include_router(sensor.router)
app.include_router(files.router)
app.include_router(bag_check.router)
app.include_router(action.router)
app.include_router(ws.router)

app.include_router(llm_router)
