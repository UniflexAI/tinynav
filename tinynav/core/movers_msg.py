"""/perception/movers: mover_node's tracks as one JSON document per depth frame (std_msgs/String).

Readers: the planner (mover_tracker.forecast over them) and pilot's planning snapshot. Positions are
world (the planner's frame); `stamp` is the depth frame's (s), `pub_wall` the publish time (s,
time.time()). A mover carries its filter state, not a forecast: each reader carries it to its own time.
`cov` is the full [x, y, vx, vy] covariance, which the forecast's disc growth reads. `discs` are
[offset along yaw (m), radius (m)] pairs covering its footprint; `age` the seconds since it was last
matched. Only `confirmed` movers are forecast.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

MOVERS_TOPIC = '/perception/movers'


@dataclass
class Mover:
    id: int
    cls: str
    group: int
    score: float
    confirmed: bool
    frozen: bool
    x: float
    y: float
    z: float
    vx: float
    vy: float
    cov: list[list[float]]
    size: list[float]
    yaw: float
    discs: list[list[float]]
    age: float


@dataclass
class MoversFrame:
    stamp: float
    pub_wall: float
    movers: list[Mover] = field(default_factory=list)
    timing: dict[str, float] = field(default_factory=dict)


def encode(frame: MoversFrame) -> str:
    return json.dumps(asdict(frame))


def decode(text: str) -> MoversFrame:
    d = json.loads(text)
    return MoversFrame(d['stamp'], d['pub_wall'], [Mover(**m) for m in d['movers']], d.get('timing', {}))
