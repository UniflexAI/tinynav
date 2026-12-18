"""Log lines in the robot's local time with a colon offset (tinynav/core/log_time.py)."""
import io
import logging
import os
import time
import unittest

from tinynav.core.log_time import LOG_FORMAT, LocalTimeFormatter, log_config


class LogTimeTest(unittest.TestCase):
    def setUp(self):
        self.tz = os.environ.get("TZ")

    def tearDown(self):
        if self.tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = self.tz
        time.tzset()

    def zone(self, tz):
        os.environ["TZ"] = tz            # POSIX form: no tzdata needed
        time.tzset()

    def line(self, at):
        record = logging.LogRecord("x", logging.INFO, "/w/map_node.py", 880, "loop closed", None, None)
        record.created = at
        return LocalTimeFormatter(LOG_FORMAT).format(record)

    def test_local_time_with_milliseconds_and_a_colon_offset(self):
        self.zone("CST-8")
        self.assertEqual(self.line(1796807880.425),
                         "2026-12-09T17:18:00.425+08:00 - map_node.py:880 - loop closed")

    def test_west_of_utc_and_in_summer_time(self):
        self.zone("EST+5EDT,M3.2.0,M11.1.0")
        self.assertTrue(self.line(1796807880.0).startswith("2026-12-09T04:18:00.000-05:00 "))
        self.assertTrue(self.line(1784000000.0).startswith("2026-07-13T23:33:20.000-04:00 "))

    def test_log_config_puts_the_formatter_on_the_root_logger(self):
        root = logging.getLogger()
        kept = root.handlers[:]
        root.handlers = []
        try:
            log_config()
            (handler,) = root.handlers
            self.assertIsInstance(handler.formatter, LocalTimeFormatter)
            handler.stream = io.StringIO()
            self.zone("CST-8")
            logging.info("hello")
            self.assertRegex(handler.stream.getvalue(),
                             r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+08:00 - test_log_time\.py:\d+ - hello\n$")
        finally:
            root.handlers = kept


if __name__ == "__main__":
    unittest.main()
