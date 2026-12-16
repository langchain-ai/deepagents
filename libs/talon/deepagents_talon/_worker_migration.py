"""Upgrade bundled research roles before resolving local Worker tools."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from deepagents_talon._files import atomic_write, locked_path
from deepagents_talon.subagents import _parse_frontmatter

if TYPE_CHECKING:
    from collections.abc import Collection

# Shipped versions under deepagents_talon/defaults, with LF line endings.
_SHIPPED = {
    "AGENTS.md": {
        "ad45d4d530452e7b2d6de52ee2690c26690446915381e5edb440f2ebcada3a16",  # 74d84f571
        "ba44d9f4d38d6691288b5a08b253d926da1c05920ce458d8ffb68732f68246a7",  # 01e70112d
        "c7483e3f32878d4ccebf3c2b598afeaede4067082ef099ead36fc0789160996d",  # 019342e83
        "74d356b912bf7c95eaec83388c4173794218859bf3ea499ab92d7668a90133cc",  # 47be3c68b
        "e279b9ce869c96deb64447ef4ded6f7f7066b314565c709a83ec873152ac34aa",  # 4a8ef7b5c
        "7a6574f3a0523323423528835d3134051070e375d4c44ed851e5c9497c849e30",  # 44d483ff3
        "43bba6fcaf7cee310b880a8a09295d8266eebfb407cdbd5f86fee83af8e54292",  # d315d8e12
        "c44c0cf36324ff98cf86895d986d9c551e54f3b66e388d1a79ed377cc9f666b6",  # ab8db292c
        "b926420255ba36db6ceb691de6f674640bff90a3c3d56d1c7a44f1621a85463f",  # ab57eab7e
        "5f2c47a60c7bc19ac47ea1dcc070019f5ec088c9d2ca225149484a7d39b271c4",  # 15d8f471d
        "7f40d01f7a549bca42186dd586b671014ee8b924f4d2b61a8235306edb9e8f4b",  # 166014724
        "320b498c3dad7e62de7f3ec50cdd0198a3352fd28a96c3c4d898a2e200987b0a",  # 5406820ec
        "e00b707a558229969ebcb5158dca724360439ebcd06c8ab2687efd87f06d4ab3",  # e760662c9
        "fdbfdfe3ecaf6d2f3448de170e6436fcec93724ed74f5127c96a0030ee3ee090",  # 1a835d216
    },
    "skills/configuration-hardening/SKILL.md": {
        "d91dff41d14f471c30ade36415c2f506c1ceb17ad3267dc76f1a93450329fa06",  # e760662c9
    },
    "skills/configuration-hardening/references/hardening-model.md": {
        "28c60fbc372132e214caf1eef7369acc5850079ad94b4ac23335dfd4aae24346",  # 934df91f4
        "ff0d0d9a773a99d71150ec80f72be3dc238663ebffeb17b3ea2694cfbd0c01be",  # b5855f782
        "35e9429c53727216fa04d9148ffd6a35f9b9f768d38f8c6ded48ca5156efd358",  # 8b778a315
        "7d335325341e3e24f8de1cd7444e0ea5c8236a8b0fddaa5bd273a354112e067a",  # f48682313
        "56996d1bff7419bc5c3d79728fab3f1c802770536feb511f6f75cb05dd03423e",  # 47be3c68b
        "d04d636efbbdeba5d7cc3d1a5dbb4176ad30de753ae96bf2470e2d688ec6c10e",  # bfd09fb46
        "8832933a7ce5bcee7247857886326210a4819e9bf5f243c2286f4cd57da5585e",  # 15d8f471d
        "13e6e5cbe517362417fad5ebcf3345ff318f8f038c637153d00383aa166655ad",  # e760662c9
    },
    "agents/internal-research/AGENTS.md": {
        "e668eaad7611a35206d5440c842ff9ca109394ffec95ca90a8d23bba00b6135b",  # 1a835d216
    },
    "agents/external-research/AGENTS.md": {
        "f2909e80983b64fc77b256aa6f9de98ec3181205a67237004aa11c2db4f217b5",  # 05620cc72
        "22ba76267387f5d706a628f1e11066ba4339a7a6d22a9812caf0366dead8414c",  # 1a835d216
    },
}


def migrate_worker_defaults(home: Path, web_tools: Collection[str]) -> None:
    """Upgrade unedited prompts and translate legacy web access into persistent tools.

    Args:
        home: Assistant directory.
        web_tools: Web tool names available at upgrade time.
    """
    home = home.resolve()
    paths = {home / relative for relative in _SHIPPED}
    paths.update((home / "agents").glob("*/AGENTS.md"))
    for path in sorted(paths):
        content = _read(path)
        if content is None:
            continue
        relative = path.relative_to(home).as_posix()
        digest = sha256(content.replace(b"\r\n", b"\n")).hexdigest()
        if digest in _SHIPPED.get(relative, ()):
            default = Path(__file__).with_name("defaults") / relative
            replacement = None if relative.startswith("agents/") else default.read_bytes()
            _update(path, content, replacement)
        elif relative.startswith("agents/"):
            _migrate_web(path, content, web_tools)


def _read(path: Path) -> bytes | None:
    try:
        if path.is_file() and path.resolve() == path:
            return path.read_bytes()
    except FileNotFoundError:
        pass
    return None


def _update(path: Path, original: bytes, replacement: bytes | None) -> None:
    def publish(staged: Path, target: Path) -> None:
        if _read(target) == original:
            staged.replace(target)

    with locked_path(path):
        if replacement is not None:
            atomic_write(path, replacement, prefix=".talon-", publish=publish)
        elif _read(path) == original:
            path.unlink(missing_ok=True)


def _migrate_web(path: Path, content: bytes, web_tools: Collection[str]) -> None:
    try:
        parsed = _parse_frontmatter(content.decode())
    except UnicodeDecodeError:
        return  # The regular loader reports malformed definitions.
    if parsed is None:
        return
    settings, prose = parsed
    if not isinstance(settings.get("web"), bool):
        return
    if settings.pop("web"):
        if not web_tools:
            return  # Migrate on the first start with web access enabled.
        names = settings.setdefault("tools", [])
        if not isinstance(names, list):
            return
        names.extend(name for name in web_tools if name not in names)
    header = yaml.safe_dump(settings, sort_keys=False, allow_unicode=True)
    _update(path, content, f"---\n{header}---{prose}".encode())
