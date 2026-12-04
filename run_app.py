from pathlib import Path
import os
import signal
import subprocess
from datetime import datetime
import sys

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

os.environ.setdefault('TINYNAV_LOOPER_MAP_WORKER', str(Path.home() / '.local/share/tinynav/jetpack51-mapper/source/scripts/run_jetpack51_looper_map.sh'))

os.environ.setdefault('TINYNAV_NAV_WORKER', str(Path.home() / '.local/share/tinynav/jetpack51-mapper/source/scripts/run_jetpack51_nav_node.sh'))

from app.backend.main import app
from app.backend.node_manager import BackendNode

root = Path(__file__).resolve().parent
adapter_python = Path.home() / '.local/share/tinynav/r1-live-app.C8XmIf/venv/bin/python'

def launch_adapter(self):
    env = os.environ.copy()
    lib = Path.home() / 'cyclonedds_ws/install/cyclonedds/lib'
    env['LD_LIBRARY_PATH'] = str(lib) + ':' + env.get('LD_LIBRARY_PATH', '')
    self._unitree_proc = self._launch_proc(
        'unitree', [str(adapter_python), '-u', str(root / 'tinynav/platforms/unitree_control.py')],
        cwd=str(root), env=env,
    )

def launch_sensor(self, env):
    if self._sensor_mode == 'looper':
        self._looper_bridge_proc = self._launch_proc(
            'looper_bridge', [sys.executable, '-m', 'tool.looper_bridge_node'],
            env=os.environ.copy(), cwd=str(root),
        )

def start_bag(self):
    if self._sensor_mode != 'looper':
        raise HTTPException(503, 'Insight7 is not available')
    target = Path(self.bag_path)
    if target.exists():
        target.rename(target.with_name('unfinished-bag-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f')))
    self._start('realsense_bag_record')

def launch_recorder(self):
    self.processes['bag_record'] = self._launch_proc(
        'bag_record', ['bash', str(root / 'run_rosbag_record.sh'), '--output', self.bag_path],
        cwd=str(root),
    )

def stop_bag(self):
    recorder = self.processes.pop('bag_record', None)
    if recorder is None:
        raise HTTPException(409, 'No recording process')
    try:
        if recorder.poll() is None:
            os.killpg(recorder.pid, signal.SIGINT)
        recorder.wait(timeout=20)
    except subprocess.TimeoutExpired:
        self.processes['bag_record'] = recorder
        raise HTTPException(503, 'Recorder is still finalizing')
    previous = self.active_bag_path
    try:
        self._finalize_bag(self.bag_path)
    finally:
        self.state = 'idle'
        self._pub_state()
    saved = self.active_bag_path
    if saved is None or saved == previous:
        raise HTTPException(500, 'Recording stopped without a verified bag')
    return saved

BackendNode.cmd_bag_start = start_bag
BackendNode._start_realsense_bag_record = launch_recorder
BackendNode.cmd_bag_stop = stop_bag

BackendNode._start_unitree_if_configured = launch_adapter
BackendNode._launch_sensor_procs = launch_sensor

app.mount('/', StaticFiles(directory=str(root / 'web-current'), html=True), name='web')
uvicorn.run(app, host='192.168.123.164', port=8001)
