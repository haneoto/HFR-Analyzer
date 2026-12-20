"""Tests for remembering the last export directory in the GUI layer."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _FakeSettings:
    def __init__(self) -> None:
        self.data: dict = {}
        self.syncs = 0

    def value(self, key, default=None):
        return self.data.get(key, default)

    def setValue(self, key, value) -> None:
        self.data[key] = value

    def remove(self, key) -> None:
        self.data.pop(key, None)

    def sync(self) -> None:
        self.syncs += 1


class _ExportPathMixin:
    """Exercises the helpers without constructing a real window."""

    @staticmethod
    def _bind(settings):
        from main import MainWindow

        obj = MainWindow.__new__(MainWindow)
        obj.settings = settings
        return obj


class ExportPathTests(_ExportPathMixin, unittest.TestCase):
    def test_no_history_returns_bare_filename(self):
        obj = self._bind(_FakeSettings())
        self.assertEqual(obj._export_default_path("r.html"), "r.html")

    def test_remembered_dir_is_prepended(self):
        settings = _FakeSettings()
        with tempfile.TemporaryDirectory() as tmp:
            settings.setValue("last_export_dir", tmp)
            obj = self._bind(settings)
            self.assertEqual(obj._export_default_path("r.html"), os.path.join(tmp, "r.html"))

    def test_remember_path_stores_directory_of_file(self):
        settings = _FakeSettings()
        with tempfile.TemporaryDirectory() as tmp:
            obj = self._bind(settings)
            target = os.path.join(tmp, "sub", "r.html")
            os.makedirs(os.path.dirname(target))
            obj._remember_export_path(target)
            self.assertEqual(settings.value("last_export_dir"), os.path.dirname(target))
            self.assertEqual(obj._last_export_dir(), os.path.dirname(target))

    def test_missing_directory_falls_back_to_platform_default(self):
        settings = _FakeSettings()
        settings.setValue("last_export_dir", os.path.join(tempfile.gettempdir(), "hfr-no-such-dir-xyz"))
        obj = self._bind(settings)
        self.assertEqual(obj._last_export_dir(), "")
        self.assertEqual(obj._export_default_path("r.html"), "r.html")

    def test_same_directory_is_not_rewritten(self):
        settings = _FakeSettings()
        with tempfile.TemporaryDirectory() as tmp:
            obj = self._bind(settings)
            obj._remember_export_path(os.path.join(tmp, "a.html"))
            syncs = settings.syncs
            obj._remember_export_path(os.path.join(tmp, "b.html"))
            self.assertEqual(settings.syncs, syncs, "same folder must not hit QSettings again")


if __name__ == "__main__":
    unittest.main()
