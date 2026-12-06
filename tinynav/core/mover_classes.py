"""The classes the detector's vocabulary names, and what each is to the planner.

One table for the occupancy grid's grouping (MOVER: walks, never settled into the static
layer; PARKABLE: moved and left, settled once it stays put), for mover_node's lift (a disc of the
class's size, or a footprint box the size the camera saw) and for the forecast's discs.
Detector names are prompts; ALIASES folds the prompts that name one thing onto its class.
"""
from __future__ import annotations

from typing import NamedTuple

from tinynav.core.occupancy_layers import MOVER, PARKABLE


class ClassSpec(NamedTuple):
    group: int
    #: (length, width, height) (m) of a disc's class: its width places the disc behind the visible
    #: surface. A box's class is sized as seen (mover_lift); its entry is what the class is, unused.
    size: tuple[float, float, float]
    #: Fit an upright footprint box (rigid, elongated) rather than take a disc at the median.
    fit_obb: bool
    #: The disc's radius (m) when fit_obb is False.
    radius: float | None = None
    #: The track score (its mean for this class, low second-stage matches included) below which an
    #: instance is not this class's group but static. Only the open-vocabulary prompts that also
    #: score chairs, bags and boxes -- robots, vehicles, wheelchairs -- set one: a person or dog track kept alive
    #: by low scores is still someone there.
    min_score: float = 0.0


_PERSON = ClassSpec(MOVER, (0.5, 0.3, 1.7), False, radius=0.3)
_DOG = ClassSpec(MOVER, (0.7, 0.3, 0.6), False, radius=0.35)

CLASSES: dict[str, ClassSpec] = {
    'person': _PERSON,
    'quadruped': ClassSpec(MOVER, (0.7, 0.3, 0.4), True, min_score=0.5),
    'robot': ClassSpec(MOVER, (0.7, 0.45, 0.5), True, min_score=0.5),
    'dog': _DOG,
    'cat': ClassSpec(MOVER, (0.5, 0.2, 0.3), False, radius=0.25),
    'cyclist': ClassSpec(MOVER, (1.8, 0.6, 1.7), True),
    'wheelchair': ClassSpec(MOVER, (1.1, 0.7, 1.3), True, min_score=0.5),
    'car': ClassSpec(PARKABLE, (4.5, 1.8, 1.5), True, min_score=0.5),
    'bicycle': ClassSpec(PARKABLE, (1.8, 0.6, 1.1), True, min_score=0.5),
    'motorcycle': ClassSpec(PARKABLE, (2.1, 0.8, 1.2), True, min_score=0.5),
    'scooter': ClassSpec(PARKABLE, (1.2, 0.5, 1.2), True, min_score=0.5),
}

ALIASES: dict[str, str] = {
    'robot dog': 'quadruped',
    'wheeled robot': 'robot',
}


def canonical(name: str) -> str:
    """The class a detector name (a prompt) stands for; a name with no alias is its own."""
    return ALIASES.get(name, name)


def spec(name: str) -> ClassSpec:
    """The ClassSpec of `name` or its alias; one the table does not hold is lifted as a person."""
    return CLASSES.get(canonical(name), _PERSON)


def group_of(name: str, score: float) -> int:
    """MOVER, PARKABLE or 0 (static) for an instance of `name` whose track scores `score`."""
    c = CLASSES.get(canonical(name))
    return c.group if c is not None and score >= c.min_score else 0


def _names(group):
    return sorted(n for n in [*CLASSES, *ALIASES] if canonical(n) in CLASSES and spec(n).group == group)


def mover_class_names() -> list[str]:
    """Every name, canonical or alias, whose class is MOVER."""
    return _names(MOVER)


def parkable_class_names() -> list[str]:
    """Every name, canonical or alias, whose class is PARKABLE."""
    return _names(PARKABLE)
