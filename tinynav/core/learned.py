"""What a rig learns about itself while it drives, one number a file, carried from one nav
goal's process to the next."""
import json
import logging
import os

logger = logging.getLogger(__name__)


def read_number(path, key):
    """The number saved at `path`, None when there is none or it cannot be read."""
    try:
        with open(path) as f:
            return float(json.load(f)[key])
    except FileNotFoundError:
        return None
    except (OSError, KeyError, TypeError, ValueError) as e:
        logger.warning(f'ignoring {path}, no {key} in it ({e!r})')
        return None


def write_number(path, key, value):
    """Whole or not at all; not written, the next process learns it again."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + '.tmp', 'w') as f:
            json.dump({key: value}, f)
        os.replace(path + '.tmp', path)
    except OSError as e:
        logger.warning(f'{path} not written ({e!r})')
