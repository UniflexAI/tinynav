"""TinyNav App API for an existing ROS graph. No driver or control routes."""
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers import device, sensor, poi, map as maps
from .state import runner
from . import ws


@asynccontextmanager
async def lifespan(app):
    runner.start(monitor=True)
    try:
        yield
    finally:
        runner.stop()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
origin = os.environ['TINYNAV_APP_ORIGIN']
app.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=['GET'])
@app.get('/device/info')
def device_info():
    return {**device.device_info(), 'capabilities': ['monitor'], 'readOnly': True}



app.get('/device/status')(device.device_status)
app.get('/device/sysinfo')(device.device_sysinfo)
app.get('/sensor/mode')(sensor.get_sensor_mode)
app.get('/sensor/image-topics')(sensor.get_image_topics)
app.get('/map/current')(maps.map_current)
app.get('/map/image')(maps.map_image)
app.get('/map/pois')(poi.list_pois)

for path, handler in [('status', ws.ws_status), ('pose', ws.ws_pose),
                      ('planning', ws.ws_planning), ('preview', ws.ws_preview),
                      ('nav-progress', ws.ws_nav_progress)]:
    app.websocket('/ws/' + path)(handler)


async def application(scope, receive, send):
    if scope['type'] == 'websocket':
        source = dict(scope['headers']).get(b'origin')
        if source and source != origin.encode():
            await send({'type': 'websocket.close', 'code': 1008})
            return
    await app(scope, receive, send)
