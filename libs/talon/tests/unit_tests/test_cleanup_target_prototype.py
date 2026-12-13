"""Synthetic pre-launch checks; no Talon runtime or filesystem operations."""

from pathlib import PurePosixPath
from unittest import TestCase

from unit_tests._cleanup_target_prototype import dispatch_cleanup

_CACHE = PurePosixPath("/synthetic/runtime/cache")
_DEPENDENCY = PurePosixPath("/synthetic/engine/shared/dependency")
_CHECKPOINT = PurePosixPath("/synthetic/state/checkpoint")
_HOME = PurePosixPath("/synthetic/home")
_CUSTOM = PurePosixPath("/synthetic/custom/retained")
_SIBLING = _CACHE.with_name("cache-scratch")
_ROOTS = (_CACHE, _DEPENDENCY, _CHECKPOINT, _HOME, _CUSTOM)


class CleanupTargetTests(TestCase):
    def test_refusal_precedes_any_launch(self) -> None:
        for case, targets in (
            ("cache root", (_CACHE,)),
            ("cache descendant", (_CACHE / "entry",)),
            ("dependency", (_DEPENDENCY,)),
            ("dependency parent", (_DEPENDENCY.parent,)),
            ("checkpoint", (_CHECKPOINT,)),
            ("home", (_HOME,)),
            ("custom root", (_CUSTOM,)),
            ("safe then protected", (_SIBLING, _CACHE)),
            ("ambiguous path", (_SIBLING / ".." / "cache",)),
        ):
            with self.subTest(case=case):
                launches: list[PurePosixPath] = []
                error = None
                try:
                    dispatch_cleanup(targets, _ROOTS, launches.append)
                except ValueError as exc:
                    error = str(exc)
                observed = (error, len(launches))
                assert observed == ("Cleanup batch refused", 0), observed

    def test_unrelated_sibling_launches_once(self) -> None:
        launches: list[PurePosixPath] = []
        dispatch_cleanup((_SIBLING,), _ROOTS, launches.append)
        assert launches == [_SIBLING], launches
