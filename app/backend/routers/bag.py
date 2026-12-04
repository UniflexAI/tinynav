from threading import Lock

from fastapi import APIRouter, HTTPException
from ..state import runner

router = APIRouter(tags=['bag'])
_recording_lock = Lock()


def _require_node():
    if runner.node is None:
        raise HTTPException(503, 'ROS node not ready')
    return runner.node


@router.post('/start')
def bag_start():
    with _recording_lock:
        node = _require_node()
        if node.state != 'idle':
            raise HTTPException(409, f'Cannot start bag while in state: {node.state}')
        node.cmd_bag_start()
        return {'ok': True}


@router.post('/stop')
def bag_stop():
    with _recording_lock:
        node = _require_node()
        if node.state != 'realsense_bag_record':
            raise HTTPException(409, 'Not recording')
        saved = node.cmd_bag_stop()
        return {'ok': True, 'bagPath': saved}


@router.get('/status')
def bag_status():
    node = _require_node()
    is_recording = node.state == 'realsense_bag_record'
    return {
        'status': 'recording' if is_recording else 'idle',
        'bagFileReady': not is_recording and node.active_bag_path is not None,
        'bagPath': node.bag_path if is_recording else node.active_bag_path,
    }
