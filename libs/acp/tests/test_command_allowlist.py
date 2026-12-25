"""Test command type allowlist functionality for execute tool."""

from deepagents_acp.utils import extract_command_types


class TestExtractCommandTypes:
    """Test the extract_command_types function for multiple commands."""

    def test_simple_non_sensitive_command(self):
        """Test extracting command types from simple non-sensitive commands."""
        assert extract_command_types("ls -la") == ["ls"]
        assert extract_command_types("pwd") == ["pwd"]
        assert extract_command_types("cat file.txt") == ["cat"]

    def test_npm_commands_with_subcommands(self):
        """Test that npm commands include their subcommands."""
        assert extract_command_types("npm install") == ["npm install"]
        assert extract_command_types("npm test") == ["npm test"]
        assert extract_command_types("npm run build") == ["npm run build"]
        assert extract_command_types("npm start") == ["npm start"]

    def test_python_with_module_flag(self):
        """Test that python -m commands include the full module name."""
        assert extract_command_types("python -m pytest tests/") == ["python -m pytest"]
        assert extract_command_types("python3 -m pip install package") == ["python3 -m pip"]
        assert extract_command_types("python -m venv .venv") == ["python -m venv"]

    def test_python_with_code_flag(self):
        """Test that python -c commands include only the flag, not the code."""
        assert extract_command_types("python -c 'print(1)'") == ["python -c"]
        assert extract_command_types('python3 -c "import os"') == ["python3 -c"]
        # Different code should result in the same signature
        assert extract_command_types("python -c 'print(1)'") == extract_command_types(
            "python -c 'malicious code'"
        )

    def test_python_script_execution(self):
        """Test that python script.py is just 'python' without sensitive flags."""
        assert extract_command_types("python script.py") == ["python"]
        assert extract_command_types("python3 my_script.py --arg value") == ["python3"]

    def test_node_commands(self):
        """Test that node commands with -e or -p include only the flag, not the code."""
        assert extract_command_types("node -e 'console.log(1)'") == ["node -e"]
        assert extract_command_types("node -p 'process.version'") == ["node -p"]
        assert extract_command_types("node script.js") == ["node"]
        # Different code should result in the same signature
        assert extract_command_types("node -e 'console.log(1)'") == extract_command_types(
            "node -e 'malicious code'"
        )

    def test_npx_with_package(self):
        """Test that npx commands include the package name."""
        assert extract_command_types("npx jest") == ["npx jest"]
        assert extract_command_types("npx prettier --write .") == ["npx prettier"]

    def test_yarn_commands(self):
        """Test that yarn commands include their subcommands."""
        assert extract_command_types("yarn install") == ["yarn install"]
        assert extract_command_types("yarn test") == ["yarn test"]
        assert extract_command_types("yarn run build") == ["yarn run build"]

    def test_uv_commands(self):
        """Test that uv commands include their subcommands and targets."""
        assert extract_command_types("uv run pytest") == ["uv run pytest"]
        assert extract_command_types("uv run python script.py") == ["uv run python"]
        assert extract_command_types("uv pip install package") == ["uv pip"]
        assert extract_command_types("uv add requests") == ["uv add"]
        assert extract_command_types("uv sync") == ["uv sync"]

    def test_command_with_and_operator(self):
        """Test extracting command types from commands with && operator."""
        assert extract_command_types("cd /path && npm install") == ["cd", "npm install"]
        assert extract_command_types("cd /path && python -m pytest tests/") == [
            "cd",
            "python -m pytest",
        ]
        assert extract_command_types("mkdir dir && cd dir && npm test") == [
            "mkdir",
            "cd",
            "npm test",
        ]

    def test_command_with_pipes_and_and_operator(self):
        """Test extracting command types from commands with both pipes and &&."""
        # All commands in a pipeline are extracted from each && segment
        assert extract_command_types("ls -la | grep foo && cat file.txt") == ["ls", "grep", "cat"]
        assert extract_command_types("cd dir && ls | wc -l") == ["cd", "ls", "wc"]

    def test_empty_command(self):
        """Test extracting command types from empty string."""
        assert extract_command_types("") == []
        assert extract_command_types("   ") == []

    def test_command_with_trailing_and_operator(self):
        """Test extracting command types when && has trailing/leading spaces."""
        assert extract_command_types("cd /path  &&  npm install") == ["cd", "npm install"]
        assert extract_command_types("cd /path&& npm install") == ["cd", "npm install"]

    def test_duplicate_commands_preserved(self):
        """Test that duplicate command types are preserved."""
        assert extract_command_types("npm install && npm test && npm run build") == [
            "npm install",
            "npm test",
            "npm run build",
        ]

    def test_complex_real_world_command(self):
        """Test extracting command types from real-world complex command."""
        cmd = "cd /Users/jacoblee/langchain/deepagents/libs/acp && python -m pytest tests/test_agent.py -v"  # noqa: E501
        assert extract_command_types(cmd) == ["cd", "python -m pytest"]

    def test_security_python_different_modules(self):
        """Test that different python modules are treated as different command types."""
        # These should be different to prevent over-permissioning
        assert extract_command_types("python -m pytest") != extract_command_types("python -m pip")
        assert extract_command_types("python -m pytest") == ["python -m pytest"]
        assert extract_command_types("python -m pip install") == ["python -m pip"]
        assert extract_command_types("python -c 'code'") == ["python -c"]

    def test_security_npm_different_subcommands(self):
        """Test that different npm subcommands are treated as different command types."""
        # These should be different to prevent over-permissioning
        assert extract_command_types("npm install") != extract_command_types("npm test")
        assert extract_command_types("npm install") == ["npm install"]
        assert extract_command_types("npm test") == ["npm test"]
