"""Log lines stamped in the robot's local time with its UTC offset, ISO 8601:
`2026-12-10T14:47:00.123+08:00 - map_node.py:880 - ...`. The colon offset is what Python
3.10's `datetime.fromisoformat` reads (it cannot read `%z`'s `+0800`)."""
import logging
from datetime import datetime, timezone

LOG_FORMAT = "%(asctime)s - %(filename)s:%(lineno)s - %(message)s"


class LocalTimeFormatter(logging.Formatter):
    """`%(asctime)s` as local ISO 8601 with milliseconds and a colon offset."""

    def formatTime(self, record, datefmt=None):  # noqa: N802 -- logging's name
        when = datetime.fromtimestamp(record.created, timezone.utc).astimezone()
        return when.isoformat(timespec="milliseconds")


def log_config(level=logging.INFO, fmt=LOG_FORMAT):
    """`logging.basicConfig` with `LocalTimeFormatter`: the root logger to stderr."""
    handler = logging.StreamHandler()
    handler.setFormatter(LocalTimeFormatter(fmt))
    logging.basicConfig(level=level, handlers=[handler])
