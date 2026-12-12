"""Import isolation for CLI plugin registration."""

import subprocess
import sys
import textwrap


def test_plugin_parser_defers_discovery() -> None:
    """Parsing a plugin command must not load plugin discovery or validation."""
    code = """
        import sys
        from deepagents_code.main import build_parser

        args = build_parser().parse_args(["plugins", "update", "--check"])
        assert args.plugin_command == "update" and args.check
        for name in (
            "deepagents_code.plugins.discovery",
            "deepagents_code.json_types",
            "pydantic",
        ):
            assert name not in sys.modules, name
    """
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], check=True, timeout=30
    )
