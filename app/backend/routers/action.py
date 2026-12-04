from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..state import runner

router = APIRouter(prefix='/action', tags=['action'])

_ALLOWED = {'sit', 'stand'}
_R1_MODES = {'zero_torque', 'stance', 'start'}


class ActionRequest(BaseModel):
    command: str


@router.post('/command')
def send_command(req: ActionRequest):
    node = runner.node
    if node is None:
        raise HTTPException(503, 'Node not ready')
    allowed = _ALLOWED | _R1_MODES if node.robot_type == 'r1' else _ALLOWED
    if req.command not in allowed:
        raise HTTPException(400, f'Unknown command: {req.command}. Allowed: {", ".join(sorted(allowed))}')
    node.cmd_action(req.command)
    return {'ok': True, 'command': req.command}
