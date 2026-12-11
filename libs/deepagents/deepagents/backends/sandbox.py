"""Base sandbox implementation.

[`BaseSandbox`][deepagents.backends.sandbox.BaseSandbox] implements
[`SandboxBackendProtocol`][deepagents.backends.protocol.SandboxBackendProtocol].

File listing, grep, glob, and read use shell commands via `execute()`. Write
delegates content transfer to `upload_files()`. Edit uses server-side `execute()`
for payloads under `_EDIT_INLINE_MAX_BYTES` and falls back to uploading old/new
strings as temp files with a server-side replace script for larger ones.

Concrete subclasses implement `execute()` and `upload_files()`; all other
operations are derived from those.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import shlex
from abc import ABC, abstractmethod
from pathlib import PurePosixPath
from typing import Any, Final, Literal

from deepagents.backends.protocol import (
    ASYNC_GLOB_TIMEOUT,
    ASYNC_GREP_TIMEOUT,
    DeleteResult,
    EditResult,
    ExecuteOffloadResult,
    ExecuteResponse,
    FileData,
    FileDownloadResponse,
    FileInfo,
    FileUploadResponse,
    GlobResult,
    GlobTruncationReason,
    GrepMatch,
    GrepResult,
    LsResult,
    ReadResult,
    SandboxBackendProtocol,
    WriteResult,
    execute_accepts_timeout,
)
from deepagents.backends.utils import (
    EMPTY_OLD_STRING_ERROR,
    TRUNCATION_MARKER_TEMPLATE,
    _get_backend_read_file_type,
    normalize_read_bounds,
)

logger = logging.getLogger(__name__)

_GLOB_COMMAND_TEMPLATE = """python3 -c "
import fnmatch
import os
import json
import base64
import time

# Decode base64-encoded parameters
path = base64.b64decode('{path_b64}').decode('utf-8')
pattern = base64.b64decode('{pattern_b64}').decode('utf-8')

# Bounds on a model-supplied pattern over an untrusted tree. Exceeding any of
# them sets the truncated flag on the result rather than failing. TIME_BUDGET is
# the sandbox-side analogue of _DEFAULT_GLOB_TIMEOUT in filesystem.py and is
# deliberately the same 5s; the outer round-trip is bounded separately by
# ASYNC_GLOB_TIMEOUT. (No backticks: this comment runs through sh.)
MAX_EXPANSIONS = 1000
MAX_MATCHES = 10000
TIME_BUDGET = 5.0


def _find_group_end(pat, start):
    # Index of the '}}' closing the group opened at 'start', or -1 if unbalanced.
    depth = 0
    for index in range(start, len(pat)):
        if pat[index] == '{{':
            depth += 1
        elif pat[index] == '}}':
            depth -= 1
            if depth == 0:
                return index
    return -1


def _split_alternatives(body):
    # Split on top-level commas only, so nested groups survive intact.
    parts = []
    depth = 0
    current = ''
    for ch in body:
        if ch == '{{':
            depth += 1
            current += ch
        elif ch == '}}':
            depth -= 1
            current += ch
        elif ch == ',' and depth == 0:
            parts.append(current)
            current = ''
        else:
            current += ch
    parts.append(current)
    return parts


def _brace_expand(pat):
    # pattern is model/user supplied, so expansion must be bounded: the full
    # Cartesian product is materialized in memory, and 2**n groups would
    # otherwise hang or OOM the sandbox before the walk starts. Returns None
    # past the budget, mirroring the expansion limit wcmatch enforces in
    # compile_grep_include_glob. Nested groups expand like wcmatch's BRACE.
    start = pat.find('{{')
    if start < 0:
        return [pat]
    end = _find_group_end(pat, start)
    if end < 0:
        return [pat]
    prefix, body, suffix = pat[:start], pat[start + 1 : end], pat[end + 1 :]
    parts = _split_alternatives(body)
    if len(parts) < 2:
        # A single-element group is literal, but the rest may still expand.
        tails = _brace_expand(suffix)
        if tails is None:
            return None
        return [prefix + '{{' + body + '}}' + tail for tail in tails]
    out = []
    for part in parts:
        tails = _brace_expand(part + suffix)
        if tails is None:
            return None
        for tail in tails:
            out.append(prefix + tail)
            if len(out) > MAX_EXPANSIONS:
                return None
    return out


def _normalize_classes(pat):
    # fnmatch reads a leading '^' in a bracket expression as a literal, while
    # wcmatch (and bash/ripgrep) read it as negation. Without this rewrite
    # '[^a]*.py' is inverted on the sandbox: it returns exactly the files the
    # caller meant to exclude.
    out = ''
    index = 0
    while index < len(pat):
        if pat[index] != '[':
            out += pat[index]
            index += 1
            continue
        # Start at index + 2 so a literal ']' first in the set is kept ('[]]').
        close = pat.find(']', index + 2)
        if close < 0:
            out += pat[index:]
            break
        body = pat[index + 1 : close]
        if body.startswith('^'):
            body = '!' + body[1:]
        out += '[' + body + ']'
        index = close + 1
    return out


def _basename_match(name, candidates):
    for candidate in candidates:
        # No DOTMATCH: leading-dot basenames need an explicit leading '.' pattern.
        if name.startswith('.') and not candidate.startswith('.'):
            continue
        # fnmatchcase, not fnmatch: fnmatch applies os.path.normcase, which would
        # make matching case-insensitive on a non-POSIX host. wcmatch is always
        # case-sensitive here.
        if fnmatch.fnmatchcase(name, candidate):
            return True
    return False


def _parts_match(rel_parts, pat_parts):
    # Memoized on (path index, pattern index): '**' otherwise backtracks
    # exponentially, so '**/*/**/*'-shaped patterns hang the sandbox.
    cache = {{}}

    def match_from(ri, pi):
        key = (ri, pi)
        if key in cache:
            return cache[key]
        result = _compute(ri, pi)
        cache[key] = result
        return result

    def _compute(ri, pi):
        while pi < len(pat_parts):
            if pat_parts[pi] == '**':
                while pi < len(pat_parts) and pat_parts[pi] == '**':
                    pi += 1
                if pi == len(pat_parts):
                    # A slash before a trailing ** requires at least one
                    # descendant; a.py/** must not match the file a.py.
                    return ri < len(rel_parts) and all(not part.startswith('.') for part in rel_parts[ri:])
                while ri <= len(rel_parts):
                    if match_from(ri, pi):
                        return True
                    if ri == len(rel_parts):
                        break
                    # ** without DOTMATCH does not traverse leading-dot segments.
                    if rel_parts[ri].startswith('.'):
                        return False
                    ri += 1
                return False
            if ri >= len(rel_parts):
                return False
            name = rel_parts[ri]
            seg = pat_parts[pi]
            if name.startswith('.') and not seg.startswith('.'):
                return False
            if not fnmatch.fnmatchcase(name, seg):
                return False
            ri += 1
            pi += 1
        return ri == len(rel_parts)

    return match_from(0, 0)


def _path_match(rel, candidates):
    rel_parts = [] if rel in ('', '.') else [seg for seg in rel.split('/') if seg]
    for candidate in candidates:
        relative_candidate = candidate.lstrip('/')
        segments = relative_candidate.split('/')
        # Drop empty segments so 'a//b.py' matches 'a/b.py', as wcmatch does.
        pat_parts = [seg for seg in segments if seg]
        # A trailing slash means directory-only, and only regular files are
        # emitted -- except after '**', which absorbs it.
        if len(segments) > 1 and segments[-1] == '' and (not pat_parts or pat_parts[-1] != '**'):
            continue
        if _parts_match(rel_parts, pat_parts):
            return True
    return False


def _include_match(rel, pat, candidates):
    # Shared backend contract (same idea as compile_grep_include_glob):
    # - no '/' -> basename at any depth (including under hidden dirs)
    # - with '/' -> path-relative, ** supported, leading '/' anchors after lstrip
    if '/' not in pat:
        name = rel.rsplit('/', 1)[-1]
        return _basename_match(name, candidates)
    return _path_match(rel, candidates)


walk_errors = []

# Pseudo-filesystems are effectively infinite and never hold user files. A bare
# pattern is basename-at-any-depth, so a search rooted at '/' would otherwise
# burn the entire time budget in /proc and return an arbitrary prefix.
PRUNE_AT_ROOT = ('proc', 'sys', 'dev')


def _on_walk_error(err):
    # Keep the failing path, not just the exception class: 'PermissionError' x40
    # cannot distinguish one chronically unreadable mount from an unreadable tree.
    walk_errors.append(type(err).__name__ + ':' + str(getattr(err, 'filename', '?')))


def _emit(matches, truncated):
    for item in sorted(matches):
        print(json.dumps({{'path': item, 'is_dir': False}}))
    if walk_errors:
        print(json.dumps({{
            'warning': 'walk_errors',
            'count': len(walk_errors),
            'sample': walk_errors[:5],
        }}))
    if truncated:
        print(json.dumps({{'warning': 'truncated'}}))


matches = []
truncated = False
# Prologue: everything that can fail before any match exists. Kept in its own
# try so its handlers only ever fire when there is genuinely nothing to report --
# a failure raised from inside the walk below must not be reported as an
# inaccessible search root while discarding thousands of good matches.
ready = False
try:
    real_root = os.path.realpath(path)
    # os.path.realpath('/') is '/', so a naive real_root + os.sep is '//', which
    # no absolute path starts with. Normalize, or a search rooted at '/' (the
    # default when no path is passed) silently drops every match.
    root_prefix = real_root if real_root.endswith(os.sep) else real_root + os.sep
    os.chdir(path)
    if any(seg == '..' for seg in pattern.replace(chr(92), '/').split('/')):
        print(json.dumps({{'error': 'invalid_pattern'}}))
    else:
        expanded = _brace_expand(pattern)
        if expanded is None:
            print(json.dumps({{'error': 'pattern_too_broad'}}))
        else:
            candidates = [_normalize_classes(item) for item in expanded]
            ready = True
except FileNotFoundError:
    print(json.dumps({{'error': 'path_not_found'}}))
except NotADirectoryError:
    print(json.dumps({{'error': 'not_a_directory'}}))
except PermissionError:
    print(json.dumps({{'error': 'permission_denied'}}))
except Exception as exc:
    # Without this, any other failure reaches stdout as a traceback that the
    # host parser cannot read, and the caller sees a successful empty search.
    # Carry the message, bounded: 'internal_error: KeyError' alone cannot
    # distinguish a pattern-parser bug from a surrogate in a filename.
    print(json.dumps({{'error': 'internal_error: ' + type(exc).__name__ + ': ' + str(exc)[:200]}}))

if ready:
    deadline = time.monotonic() + TIME_BUDGET
    at_root = real_root == os.sep
    try:
        # os.walk includes hidden directories; matching rules still exclude
        # leading-dot basenames unless the pattern is explicit (no DOTMATCH).
        # onerror is required: os.walk otherwise discards unreadable subtrees
        # silently, shrinking the result set with no signal to the caller.
        for dirpath, dirnames, filenames in os.walk('.', onerror=_on_walk_error):
            if truncated:
                break
            if dirpath == '.' and at_root:
                dirnames[:] = [d for d in dirnames if d not in PRUNE_AT_ROOT]
            if time.monotonic() > deadline:
                truncated = True
                break
            for name in filenames:
                if time.monotonic() > deadline or len(matches) >= MAX_MATCHES:
                    truncated = True
                    break
                full = name if dirpath == '.' else os.path.join(dirpath, name)
                rel = full.replace(chr(92), '/')
                if rel.startswith('./'):
                    rel = rel[2:]
                if not _include_match(rel, pattern, candidates):
                    continue
                candidate = os.path.realpath(full)
                if candidate != real_root and not candidate.startswith(root_prefix):
                    continue
                # Regular files only, mirroring FilesystemBackend.glob's
                # is_file() filter; also drops broken symlinks.
                if not os.path.isfile(candidate):
                    continue
                matches.append(rel)
    except Exception as exc:
        # A failure mid-walk (a symlink racing a deletion, an unreadable entry
        # os.walk raises rather than routing to onerror) must not throw away the
        # matches already found. Record it as a walk error and emit the partial
        # set -- valid but incomplete, which is exactly what 'walk_errors' means.
        walk_errors.append(type(exc).__name__ + ':' + str(exc)[:100])
    _emit(matches, truncated)

" 2>&1"""
"""Find files matching a pattern.

Uses base64-encoded parameters to avoid shell escaping issues. Walks the search
tree with `os.walk` (including hidden directories) and applies the shared
basename/path glob contract so bare `*.py` matches nested files under hidden
dirs while still excluding leading-dot basenames unless the pattern is explicit.

Emits one JSON object per matching regular file (directories are omitted, as in
`FilesystemBackend.glob`), then an out-of-band `warning` record when the walk
was cut short by its time/match budget or skipped an unreadable subtree, so a
partial result is never mistaken for an exhaustive one. `walk_errors` and
`truncated` are separate warnings because they need different remedies: the
first cannot be fixed by narrowing the search, the second can.

Every failure *inside the script* emits a structured `error` code rather than a
traceback. Failures before it runs (no `python3`, a shell-level error) and output
the transport clips still arrive as raw text, which `_parse_glob_output` treats
as a hard error.
"""


_GREP_PATH_GLOB_TEMPLATE = """python3 -c "
import glob, os, base64, sys

search_path = base64.b64decode('{path_b64}').decode('utf-8')
glob_pat = base64.b64decode('{glob_b64}').decode('utf-8')
pattern = base64.b64decode('{pattern_b64}').decode('utf-8')
excluded = set(base64.b64decode('{exclude_b64}').decode('utf-8').split(chr(0))) - {{''}}
max_count = {max_count}
ignore_case = {ignore_case}
query = pattern.casefold() if ignore_case else pattern
match_count = 0

# When the search path is a directory, chdir to it so glob patterns
# resolve relative to it. When it is a single file, search it directly
# (glob filtering is irrelevant for a single-file search).
if os.path.isdir(search_path):
    os.chdir(search_path)
    # A leading slash would make glob.glob treat the pattern as an
    # absolute filesystem path, searching outside the search root (e.g.
    # /*.py after chdir('/workspace') would match /top.py on
    # the host, not /workspace/top.py). Strip it so anchored globs
    # stay relative to the search root, matching the FilesystemBackend
    # semantics where slash anchors to the root, not the filesystem.
    rel_glob = glob_pat.lstrip('/')
    if any(seg == '..' for seg in rel_glob.replace(chr(92), '/').split('/')):
        sys.stderr.write('glob contains path traversal\\n')
        sys.exit(2)
    real_root = os.path.realpath(search_path)
    rel_files = sorted(glob.glob(rel_glob, recursive=True))
    # Open the glob-relative path (cwd is the search root) but report the
    # path prefixed with the search root, so GrepResult.path matches the
    # root/match form that grep -r emits on the --include route.
    targets = []
    for rel in rel_files:
        if excluded.intersection(rel.replace(chr(92), '/').split('/')[:-1]):
            continue
        real_open = os.path.realpath(rel)
        if real_open != real_root and not real_open.startswith(real_root + os.sep):
            continue
        display_path = os.path.join(search_path, os.path.relpath(real_open, real_root))
        targets.append((real_open, display_path))
else:
    targets = [(search_path, search_path)]

for open_path, display_path in targets:
    try:
        with open(open_path, 'r', encoding='utf-8', errors='ignore') as fh:
            for i, line in enumerate(fh, 1):
                if query in (line.casefold() if ignore_case else line):
                    # GNU grep -HnFZ always terminates each record with a
                    # newline, even when the matched line has none. Strip
                    # the line's own trailing newline and add an explicit
                    # one so records never concatenate when a file's last
                    # line lacks a final newline.
                    sys.stdout.write(display_path + chr(0) + str(i) + ':' + line.rstrip(chr(10)) + chr(10))
                    match_count += 1
                    # Emit one record past the cap (match_count > max_count, not
                    # >=) so the parser can tell 'exactly at the cap' (complete)
                    # from 'capped early' (truncated). Mirrors the head -n
                    # max_count+1 route in _build_grep_cmd.
                    if max_count is not None and match_count > max_count:
                        sys.exit(0)
    except OSError:
        pass
" 2>/dev/null"""
"""Search file contents for a literal string, filtered by a path-relative glob.

Used when the glob pattern contains a `/` (e.g. `src/**/*.py`), because
GNU `grep --include` only matches basenames and would silently return zero
results for such patterns. All three parameters are base64-encoded to avoid
shell escaping issues.

Emits the same `path\0line_num:text` record structure that `grep -HnFZ`
produces — each match path is prefixed with the search root to mirror
grep's output — so `_parse_grep_output` consumes it unchanged. Unlike the
`grep -r` route, results are sorted, hidden files and directories are
skipped (Python `glob` semantics), and file contents are decoded as UTF-8
with `errors='ignore'` rather than matched byte-for-byte.

`stderr` is discarded, but `|| true` is deliberately omitted: the script
exits 0 on a legitimate no-match, so a non-zero exit signals a genuine
failure (bad base64, an inaccessible search root) that `_parse_grep_output`
surfaces as an error instead of a silent empty result.
"""


_WRITE_CHECK_TEMPLATE = """python3 -c "
import os, base64

path = base64.b64decode('{path_b64}').decode('utf-8')
os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
" 2>&1"""
"""Preflight for write operations: create parent directories for the target path if it doesn't exist.

Only the (small) base64-encoded path is interpolated — file content is
transferred separately via `upload_files()`.
"""

MAX_BINARY_BYTES: Final = 500 * 1024
"""Maximum size of a binary file returned by `read()` as base64.

Files exceeding this size return a `Binary file exceeds maximum preview size`
error rather than being base64-encoded in full. Backends overriding `read()`
should import and reuse this constant to stay in sync with the base
implementation. Kept in lockstep with the `MAX_BINARY_BYTES` literal in
`_READ_COMMAND_TEMPLATE` (asserted by `test_read_constants_match_template`).
"""

MAX_OUTPUT_BYTES: Final = 500 * 1024
"""Maximum size of rendered text content returned by `read()`.

Pages exceeding this cap are truncated and `TRUNCATION_MSG` is appended.
Mirrors the `MAX_OUTPUT_BYTES` literal in `_READ_COMMAND_TEMPLATE`.
"""

TRUNCATION_MSG: Final = (
    "\n\n[Output was truncated due to size limits. "
    "This paginated read result exceeded the sandbox stdout limit. "
    "Continue reading with a larger offset or smaller limit to inspect the rest of the file.]"
)
"""Sentinel appended to `read()` content when `MAX_OUTPUT_BYTES` is hit."""

_EDIT_COMMAND_TEMPLATE = """python3 -c "
import sys, os, stat as _stat, base64, json

payload = json.loads(base64.b64decode(sys.stdin.read().strip()).decode('utf-8'))
path, old, new = payload['path'], payload['old'], payload['new']
replace_all = payload.get('replace_all', False)

try:
    st = os.stat(path)
    if not _stat.S_ISREG(st.st_mode):
        print(json.dumps({{'error': 'not_a_file'}}))
        sys.exit(0)

    with open(path, 'rb') as f:
        raw = f.read()

    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        print(json.dumps({{'error': 'not_a_text_file'}}))
        sys.exit(0)

    # Match-driven CRLF handling (issue #2880): the read template normalizes
    # CRLF to LF for the LLM, so old_string arrives LF-only even when the
    # file on disk is CRLF. Try old as sent, then a CRLF variant, then an LF
    # variant. The first match reveals the file line-ending style in that
    # region; apply the same transform to new so the file style is preserved.
    old_crlf = old.replace('\\r\\n', '\\n').replace('\\n', '\\r\\n')
    old_lf = old.replace('\\r\\n', '\\n')
    new_crlf = new.replace('\\r\\n', '\\n').replace('\\n', '\\r\\n')
    new_lf = new.replace('\\r\\n', '\\n')
    count = 0
    matched_old, matched_new = old, new
    for cand_old, cand_new in ((old, new), (old_crlf, new_crlf), (old_lf, new_lf)):
        c = text.count(cand_old)
        if c >= 1:
            matched_old, matched_new, count = cand_old, cand_new, c
            break

    if count == 0:
        print(json.dumps({{'error': 'string_not_found'}}))
        sys.exit(0)
    if count > 1 and not replace_all:
        print(json.dumps({{'error': 'multiple_occurrences', 'count': count}}))
        sys.exit(0)

    result = text.replace(matched_old, matched_new) if replace_all else text.replace(matched_old, matched_new, 1)
    with open(path, 'wb') as f:
        f.write(result.encode('utf-8'))

    print(json.dumps({{'count': count}}))
except FileNotFoundError:
    print(json.dumps({{'error': 'file_not_found'}}))
except PermissionError:
    print(json.dumps({{'error': 'permission_denied'}}))
" 2>&1 <<'__DEEPAGENTS_EDIT_EOF__'
{payload_b64}
__DEEPAGENTS_EDIT_EOF__
"""
# Make sure to maintain a new line at the end of DEEPAGENTS_EDIT_EOF to denote end of
# feed. This may not matter for some integrations.

"""Server-side file edit via `execute()`.

Reads the file, performs string replacement, and writes back — all on the
sandbox. The payload (path, old/new strings, `replace_all` flag) is passed as
base64-encoded JSON via heredoc stdin to avoid shell escaping issues.

Output: single-line JSON with `{{"count": N}}` on success or `{{"error": ...}}`
on failure.

Used for payloads under `_EDIT_INLINE_MAX_BYTES`; larger payloads fall back
to `_edit_via_upload()` which transfers old/new strings as temp files.

Keeps a trailing newline after `__DEEPAGENTS_EDIT_EOF__` so integrations that
detect end-of-input on a newline-delimited heredoc feed can observe completion.
"""

_EDIT_INLINE_MAX_BYTES: Final = 50_000
"""Maximum combined byte size of `old_string` + `new_string` for inline server-side edit.

Payloads above this use _edit_via_upload (temp file upload + server-side replace)
to avoid size limits on the execute() request body imposed by some sandbox providers.
"""

_EDIT_TMPFILE_TEMPLATE = """python3 -c "
import os, stat as _stat, sys, json, base64

old_path = base64.b64decode('{old_path_b64}').decode('utf-8')
new_path = base64.b64decode('{new_path_b64}').decode('utf-8')
target = base64.b64decode('{target_b64}').decode('utf-8')
replace_all = {replace_all}

try:
    old = open(old_path, 'rb').read().decode('utf-8')
    new = open(new_path, 'rb').read().decode('utf-8')
except Exception as e:
    print(json.dumps({{'error': 'temp_read_failed', 'detail': str(e)}}))
    sys.exit(0)
finally:
    for p in (old_path, new_path):
        try: os.remove(p)
        except OSError: pass

try:
    st = os.stat(target)
    if not _stat.S_ISREG(st.st_mode):
        print(json.dumps({{'error': 'not_a_file'}}))
        sys.exit(0)

    with open(target, 'rb') as f:
        raw = f.read()

    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        print(json.dumps({{'error': 'not_a_text_file'}}))
        sys.exit(0)

    # Match-driven CRLF handling -- see _EDIT_COMMAND_TEMPLATE and issue #2880.
    old_crlf = old.replace('\\r\\n', '\\n').replace('\\n', '\\r\\n')
    old_lf = old.replace('\\r\\n', '\\n')
    new_crlf = new.replace('\\r\\n', '\\n').replace('\\n', '\\r\\n')
    new_lf = new.replace('\\r\\n', '\\n')
    count = 0
    matched_old, matched_new = old, new
    for cand_old, cand_new in ((old, new), (old_crlf, new_crlf), (old_lf, new_lf)):
        c = text.count(cand_old)
        if c >= 1:
            matched_old, matched_new, count = cand_old, cand_new, c
            break

    if count == 0:
        print(json.dumps({{'error': 'string_not_found'}}))
        sys.exit(0)
    if count > 1 and not replace_all:
        print(json.dumps({{'error': 'multiple_occurrences', 'count': count}}))
        sys.exit(0)

    result = text.replace(matched_old, matched_new) if replace_all else text.replace(matched_old, matched_new, 1)
    with open(target, 'wb') as f:
        f.write(result.encode('utf-8'))

    print(json.dumps({{'count': count}}))
except FileNotFoundError:
    print(json.dumps({{'error': 'file_not_found'}}))
except PermissionError:
    print(json.dumps({{'error': 'permission_denied'}}))
" 2>&1"""
"""Server-side file edit via temp-file upload for large payloads.

Old/new strings are uploaded as temporary files via `upload_files()`, then this
script reads them, performs the replacement on the source file (which never
leaves the sandbox), and cleans up the temp files.

Output: single-line JSON with `{{"count": N}}` on success or
`{{"error": ...}}` on failure. Same success contract as
`_EDIT_COMMAND_TEMPLATE`; additionally produces
`{{"error": "temp_read_failed", "detail": ...}}` when the uploaded temp
files cannot be read.
"""

_READ_COMMAND_TEMPLATE = """python3 -c "
import codecs, os, stat as _stat, sys, base64, json

MAX_OUTPUT_BYTES = 500 * 1024
MAX_BINARY_BYTES = 500 * 1024
MAX_LINE_COUNT_BYTES = 1024 * 1024
TRUNCATION_MSG = '\\n\\n' + (
    '[Output was truncated due to size limits. '
    'This paginated read result exceeded the sandbox stdout limit. '
    'Continue reading with a larger offset or smaller limit to inspect the rest of the file.]'
)

path = base64.b64decode('{path_b64}').decode('utf-8')

try:
    st = os.stat(path)
    if not _stat.S_ISREG(st.st_mode):
        print(json.dumps({{'error': 'not_a_file'}}))
        sys.exit(0)

    if st.st_size == 0:
        print(json.dumps({{'encoding': 'utf-8', 'content': 'System reminder: File exists but has empty contents'}}))
        sys.exit(0)

    file_type = '{file_type}'
    if file_type != 'text':
        if st.st_size > MAX_BINARY_BYTES:
            print(json.dumps({{'error': 'Binary file exceeds maximum preview size of ' + str(MAX_BINARY_BYTES) + ' bytes'}}))
            sys.exit(0)
        with open(path, 'rb') as f:
            raw = f.read()
        print(json.dumps({{'encoding': 'base64', 'content': base64.b64encode(raw).decode('ascii')}}))
        sys.exit(0)

    with open(path, 'rb') as f:
        raw_prefix = f.read(8192)

    # The 8192-byte prefix can slice a multi-byte UTF-8 char (CJK is 3 bytes,
    # emoji is 4); the incremental decoder buffers a trailing partial sequence
    # instead of raising, so legitimate text isn't misclassified as binary.
    is_binary = False
    try:
        codecs.getincrementaldecoder('utf-8')().decode(raw_prefix, final=False)
    except UnicodeDecodeError:
        is_binary = True

    if is_binary:
        with open(path, 'rb') as f:
            raw = f.read()
        print(json.dumps({{'encoding': 'base64', 'content': base64.b64encode(raw).decode('ascii')}}))
        sys.exit(0)

    offset = {offset}
    limit = {limit}

    # No lines requested: no line range to report. Reached whenever a caller
    # asks for zero lines, including a negative limit that _build_read_cmd
    # floored to 0; without this the empty window would fall through to the
    # offset-exceeds-length error below. Checked here, after the not-found,
    # directory, empty-file, and binary branches, so real failures and the
    # empty-file reminder are still reported first.
    if limit <= 0:
        print(json.dumps({{'encoding': 'utf-8', 'content': '', 'no_lines_requested': True}}))
        sys.exit(0)

    line_count = 0
    returned_lines = 0
    truncated = False
    parts = []
    current_bytes = 0
    msg_bytes = len(TRUNCATION_MSG.encode('utf-8'))
    effective_limit = MAX_OUTPUT_BYTES - msg_bytes

    at_eof = False
    with open(path, 'r', encoding='utf-8', newline=None) as f:
        while line_count < offset:
            raw_line = f.readline()
            if raw_line == '':
                at_eof = True
                break
            line_count += 1

        while not at_eof and returned_lines < limit and not truncated:
            raw_line = f.readline()
            if raw_line == '':
                at_eof = True
                break
            line_count += 1
            line = raw_line.rstrip('\\n').rstrip('\\r')
            piece = line if returned_lines == 0 else '\\n' + line
            piece_bytes = len(piece.encode('utf-8'))
            if current_bytes + piece_bytes > effective_limit:
                truncated = True
                remaining_bytes = effective_limit - current_bytes
                if remaining_bytes > 0:
                    prefix = piece.encode('utf-8')[:remaining_bytes].decode('utf-8', errors='ignore')
                    if prefix:
                        parts.append(prefix)
                        current_bytes += len(prefix.encode('utf-8'))
                break

            parts.append(piece)
            current_bytes += piece_bytes
            returned_lines += 1

        # The page can fill (returned_lines == limit) exactly at EOF without the
        # loop readline ever returning an empty string. Detect that via position:
        # after reading whole lines from a UTF-8 handle the decoder state is clean
        # at a line boundary, so tell() is the raw byte offset and equals st_size
        # at EOF. Worst case if this ever misjudges is a surfaced offset-exceeds-
        # length error on the next re-read (large files only, where total_lines
        # stays None) -- never a silent skip, since a false at_eof of True cannot
        # arise (a clean or packed tell() past EOF cannot equal st_size).
        if not at_eof:
            at_eof = f.tell() == st.st_size

    if returned_lines == 0 and not truncated:
        print(json.dumps({{'error': 'Line offset ' + str(offset) + ' exceeds file length (' + str(line_count) + ' lines)'}}))
        sys.exit(0)

    # When the page already reached EOF, reuse its scan's count for free.
    # Otherwise re-scan for the total only when the file is small enough that
    # the extra pass stays bounded; surrogateescape keeps an invalid byte after
    # the requested page from invalidating content that was decoded successfully.
    if at_eof:
        total_lines = line_count
    elif st.st_size <= MAX_LINE_COUNT_BYTES:
        with open(path, 'r', encoding='utf-8', errors='surrogateescape', newline=None) as f:
            total_lines = sum(1 for _ in f)
    else:
        total_lines = None

    text = ''.join(parts)
    if truncated:
        text += TRUNCATION_MSG

    # A byte cap can cut the final rendered line mid-way; that partial line is
    # deliberately not counted toward returned_lines (see the truncation
    # branch), so next_offset resumes at its start and the whole boundary line
    # is re-read. If even the first requested line overflows the cap no full
    # line was returned: advance by one so the read still makes progress instead
    # of looping on the same page (that line's tail is unreadable via line
    # offsets).
    if truncated and returned_lines == 0:
        returned_lines = 1

    end_line = offset + returned_lines
    if total_lines is not None:
        next_offset = end_line if end_line < total_lines else None
    else:
        # total_lines is None only via the large-file branch above, which is
        # reached only when the page stopped short of EOF, so lines always
        # remain here.
        next_offset = end_line
    print(json.dumps({{
        'encoding': 'utf-8',
        'content': text,
        'total_lines': total_lines,
        'start_line': offset + 1,
        'end_line': end_line,
        'next_offset': next_offset,
    }}))
except FileNotFoundError:
    print(json.dumps({{'error': 'file_not_found'}}))
except PermissionError:
    print(json.dumps({{'error': 'permission_denied'}}))
" 2>&1"""
"""Read file content with server-side pagination.

Runs on the sandbox via `execute()`. Only the requested page is returned,
avoiding full-file transfer for paginated text reads. The path is
base64-encoded; `file_type`, `offset`, and `limit` are interpolated directly.
`offset` and `limit` are model-supplied tool arguments, so interpolation is
only safe because `_build_read_cmd` coerces both to `int` via
`normalize_read_bounds` first — that coercion is what bounds them to integer
literals, and must not be removed.

Output: single-line JSON. On success (text): `{{"encoding", "content",
"total_lines", "start_line", "end_line", "next_offset"}}`, where `start_line`
and `end_line` are 1-indexed and `next_offset` is the 0-indexed offset of the
next unread line (`null` once the file is fully read). `total_lines` is `null`
when the file is large enough that a full re-scan to count its lines would be
unbounded. On success
(binary): `{{"encoding": "base64", "content": ...}}` without pagination keys.
An empty file short-circuits to `{{"encoding": "utf-8", "content": <empty-file
reminder>}}`, and a non-positive `limit` to `{{"encoding": "utf-8", "content":
"", "no_lines_requested": true}}`, both also without pagination keys. The
empty-file check runs first, so an empty file yields the reminder even when
`limit` is non-positive. On failure:
`{{"error": ...}}`.
"""


def _build_ls_cmd(path: str) -> str:
    path_b64 = base64.b64encode(path.encode("utf-8")).decode("ascii")
    return f"""python3 -c "
import os
import json
import base64

path = base64.b64decode('{path_b64}').decode('utf-8')

try:
    with os.scandir(path) as it:
        for entry in it:
            result = {{
                'path': os.path.join(path, entry.name),
                'is_dir': entry.is_dir(follow_symlinks=False)
            }}
            print(json.dumps(result))
except FileNotFoundError:
    print(json.dumps({{'error': 'path_not_found'}}))
except NotADirectoryError:
    print(json.dumps({{'error': 'not_a_directory'}}))
except PermissionError:
    print(json.dumps({{'error': 'permission_denied'}}))
" 2>/dev/null"""


def _parse_ls_output(output: str, path: str) -> LsResult:
    file_infos: list[FileInfo] = []
    error: str | None = None
    for line in output.strip().split("\n"):
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "error" in data:
            error = data["error"]
            continue
        file_infos.append({"path": data["path"], "is_dir": data["is_dir"]})
    if error is not None:
        return LsResult(entries=None, error=f"Path '{path}': {error}")
    return LsResult(entries=file_infos)


def _build_read_cmd(file_path: str, offset: int, limit: int) -> str:
    file_type = _get_backend_read_file_type(file_path)
    path_b64 = base64.b64encode(file_path.encode("utf-8")).decode("ascii")
    # The `offset` clamp is load-bearing: the script has no negative-offset
    # guard of its own and would report `start_line` 0 or lower, which
    # `ReadResult` rejects. The `limit` clamp only normalizes negatives into the
    # zero-limit case that the script itself short-circuits. The `int()`
    # coercion inside the helper is what makes interpolating these
    # model-supplied values into the script source safe.
    offset, limit = normalize_read_bounds(offset, limit)
    return _READ_COMMAND_TEMPLATE.format(
        path_b64=path_b64,
        file_type=file_type,
        offset=offset,
        limit=limit,
    )


def _parse_read_output(output: str, file_path: str) -> ReadResult:
    output = output.rstrip()
    try:
        data = json.loads(output)
    except (json.JSONDecodeError, ValueError):
        detail = output[:200] if output else "(empty)"
        return ReadResult(error=f"File '{file_path}': unexpected server response: {detail}")
    if not isinstance(data, dict):
        detail = output[:200] if output else "(empty)"
        return ReadResult(error=f"File '{file_path}': unexpected server response: {detail}")
    if "error" in data:
        return ReadResult(error=f"File '{file_path}': {data['error']}")
    # A parseable-but-malformed payload (missing `content`, or a pagination-key
    # combination `ReadResult.__post_init__` rejects) must degrade to the same
    # clean error result as a decode failure, not escape as a raw traceback.
    try:
        return ReadResult(
            file_data=FileData(
                content=data["content"],
                encoding=data.get("encoding", "utf-8"),
            ),
            total_lines=data.get("total_lines"),
            start_line=data.get("start_line"),
            end_line=data.get("end_line"),
            next_offset=data.get("next_offset"),
            no_lines_requested=bool(data.get("no_lines_requested")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        return ReadResult(error=f"File '{file_path}': unexpected server response: {exc}")


def _build_write_preflight_cmd(file_path: str) -> str:
    path_b64 = base64.b64encode(file_path.encode("utf-8")).decode("ascii")
    return _WRITE_CHECK_TEMPLATE.format(path_b64=path_b64)


def _check_preflight_result(result: ExecuteResponse, file_path: str) -> WriteResult | None:
    if result.exit_code != 0 or "Error:" in result.output:
        error_msg = result.output.strip() or f"Failed to write file '{file_path}'"
        return WriteResult(error=error_msg)
    return None


def _grep_excluded_dirs(path: str | None, exclude_dirs: tuple[str, ...]) -> tuple[str, ...]:
    """The directory names to skip, minus the search root's own name.

    GNU `grep --exclude-dir` also skips a matching command-line directory, so an
    explicit search of a `.git` directory would otherwise return nothing.
    """
    root_name = PurePosixPath(path or ".").name
    return tuple(name for name in exclude_dirs if name != root_name)


def _build_grep_cmd(
    pattern: str,
    path: str | None,
    glob: str | None,
    max_count: int | None = None,
    *,
    exclude_dirs: tuple[str, ...] = (),
    ignore_case: bool = False,
) -> str:
    """Prefer rg while preserving GNU grep's wildcard and newline-pattern semantics.

    Ripgrep uses gitignore globs: braces expand alternatives, leading !/# negate
    or comment, and trailing spaces are stripped. Escape literal braces and
    prefixes; conservatively retain GNU grep for classes, escapes, **, and
    trailing whitespace rather than translating those dialects. Exclusions
    containing such syntax also retain GNU semantics. Newline patterns are
    alternatives in GNU grep but rejected by rg; explicit files retain GNU
    include filtering and binary-file handling.
    """
    search_path = shlex.quote(path or ".")
    excluded = _grep_excluded_dirs(path, exclude_dirs)
    # `-Z` separates the filename from line data with NUL, so filenames may
    # contain `:` without making the output ambiguous.
    grep_opts = "-rHnFZi" if ignore_case else "-rHnFZ"
    pattern_escaped = shlex.quote(pattern)

    # GNU `grep --include` only matches basenames, so a slash-containing glob
    # like `src/**/*.py` would silently match zero files. Route those to the
    # in-process Python template that resolves the glob relative to the search
    # root. Basename-only globs (no `/`) work correctly with `--include` and
    # can use ripgrep when available, with GNU grep as the fallback.
    if glob and "/" in glob:
        path_b64 = base64.b64encode((path or ".").encode("utf-8")).decode("ascii")
        glob_b64 = base64.b64encode(glob.encode("utf-8")).decode("ascii")
        pattern_b64 = base64.b64encode(pattern.encode("utf-8")).decode("ascii")
        exclude_b64 = base64.b64encode("\0".join(excluded).encode("utf-8")).decode("ascii")
        return _GREP_PATH_GLOB_TEMPLATE.format(
            path_b64=path_b64,
            glob_b64=glob_b64,
            pattern_b64=pattern_b64,
            exclude_b64=exclude_b64,
            max_count=None if max_count is None else int(max_count),
            ignore_case=bool(ignore_case),
        )

    glob_pattern = f"--include={shlex.quote(glob)}" if glob else ""
    # Known limitation (pre-existing): `2>/dev/null` + `|| true` means a genuine
    # grep failure (exit 2 — unreadable root, bad option) is swallowed and parses
    # as an empty "no matches" result, indistinguishable from a real zero-match.
    # Surfacing exit 2 while still tolerating no-match (exit 1) AND the SIGPIPE
    # (exit 141) that `head` sends grep on the cap path requires `set -o pipefail`
    # (bash/zsh only, not POSIX sh/dash/busybox); buffering to a temp file instead
    # would defeat the `head` early-stop below. A portable fix belongs in its own
    # sandbox-tested change. The in-process `_GREP_PATH_GLOB_TEMPLATE` route does
    # surface its errors (see its docstring); only this GNU-grep route swallows.
    exclude_args = " ".join(f"--exclude-dir={shlex.quote(name)}" for name in excluded)
    grep_cmd = f"grep {grep_opts} {exclude_args} {glob_pattern} -e {pattern_escaped} {search_path}"
    rg_excludes = " ".join(f"--glob {shlex.quote('!' + name + '/')}" for name in excluded)
    rg_glob = glob.replace("{", r"\{").replace("}", r"\}") if glob else ""
    if rg_glob.startswith(("!", "#")):
        rg_glob = "\\" + rg_glob
    rg_opts = "rg --no-config --hidden --no-ignore --encoding none --color never -HnF0"
    if ignore_case:
        rg_opts += " -i"
    rg_args = f"{rg_excludes} -e {pattern_escaped} -- {search_path}"
    rg_cmd = f"{rg_opts} {rg_args}"
    if glob:
        rg_cmd = f"{rg_opts} --glob {shlex.quote(rg_glob)} {rg_args}"
    if (
        "\n" in pattern
        or (glob and (glob != glob.rstrip() or any(token in glob for token in ("[", "\\", "**"))))
        or any(any(token in name for token in ("[", "\\", "**", "{", "}", "/")) for name in excluded)
    ):
        rg_cmd = grep_cmd
    base = f"{{ if [ -d {search_path} ] && command -v rg >/dev/null 2>&1; then {rg_cmd}; else {grep_cmd}; fi; }} 2>/dev/null"
    if max_count is not None:
        # Read one record beyond the cap so the parser can distinguish "exactly
        # at the cap" (complete) from "capped early" (truncated). `head` closing
        # the pipe delivers SIGPIPE to grep, stopping it early rather than
        # letting it keep scanning a huge tree after the cap is met.
        return f"{base} | head -n {int(max_count) + 1} || true"
    return f"{base} || true"


def _parse_grep_output(result: ExecuteResponse, path: str | None, max_count: int | None = None) -> GrepResult:
    output = result.output.rstrip("\n")
    if result.exit_code is not None and result.exit_code != 0:
        detail = output.strip() if output else f"exit code {result.exit_code}"
        return GrepResult(error=f"Path '{path or '.'}': {detail}")
    if not output:
        return GrepResult(matches=[])
    matches: list[GrepMatch] = []
    parse_error: str | None = None
    for line in output.split("\n"):
        # Format is: path\0line_number:text
        try:
            file_path, rest = line.split("\0", 1)
            line_num_str, text = rest.split(":", 1)
            matches.append({"path": file_path, "line": int(line_num_str), "text": text})
        except ValueError:
            parse_error = line
    if parse_error is not None and not matches:
        return GrepResult(error=f"Path '{path or '.'}': {parse_error}")
    if max_count is not None and len(matches) > max_count:
        # More matches existed than the caller asked for; return the cap and
        # flag the result as incomplete.
        return GrepResult(matches=matches[:max_count], truncated=True)
    return GrepResult(matches=matches)


def _build_glob_cmd(pattern: str, search_path: str) -> str:
    # Pass the user pattern through unchanged. The remote script walks with
    # `os.walk` (including hidden directories) and applies the shared basename /
    # path-relative contract (see template docstring).
    pattern_b64 = base64.b64encode(pattern.encode("utf-8")).decode("ascii")
    path_b64 = base64.b64encode(search_path.encode("utf-8")).decode("ascii")
    return _GLOB_COMMAND_TEMPLATE.format(path_b64=path_b64, pattern_b64=pattern_b64)


def _glob_search_root(path: str | None) -> str:
    """Normalize a caller-supplied glob root to an absolute path.

    `_absolutize_glob_path` joins matches onto this root, so a relative root
    yields relative matches -- and `_check_fs_permission` only matches `deny`
    rules against absolute patterns, so those matches would bypass every rule.
    The middleware already forces a leading `/`, but `SandboxBackend.glob` is
    also called directly by SDK users.
    """
    if not path:
        return "/"
    return path if path.startswith("/") else f"/{path}"


def _absolutize_glob_path(search_path: str, rel_path: str) -> str:
    """Join a search-root-relative glob match onto its search root.

    The remote script reports paths relative to the search root, but `glob`'s
    tool contract is absolute paths, and `_check_fs_permission` only matches
    absolute patterns — a relative path silently bypasses every `deny` rule.

    Args:
        search_path: Absolute search root the script was run against.
        rel_path: Path as reported by the script, relative unless already rooted.

    Returns:
        Absolute path for the match.
    """
    if rel_path.startswith("/"):
        return rel_path
    return f"{search_path.rstrip('/')}/{rel_path}"


_GlobLineKind = Literal["match", "error", "warning", "unparsed"]
"""Classification of one line of remote glob output."""


def _classify_glob_line(line: str) -> tuple[_GlobLineKind, Any]:
    """Classify one line of remote glob output.

    Classification is total: every line lands in exactly one kind, with no
    "skip" outcome. That is what keeps a remote crash from being mistaken for a
    successful empty search -- see `_parse_glob_output`.

    Args:
        line: A single non-blank stdout line.

    Returns:
        `(kind, payload)` where `kind` is `"match"` (payload is the record, and
        its `"path"` is guaranteed to be a `str`), `"error"` (payload is the
        error code), `"warning"` (payload is the record) or `"unparsed"`
        (payload is the raw line).
    """
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return ("unparsed", line)
    if not isinstance(data, dict):
        return ("unparsed", line)
    if "error" in data:
        return ("error", data["error"])
    if "warning" in data:
        return ("warning", data)
    # A non-`str` path would reach `_absolutize_glob_path` and raise at the tool
    # boundary; treat it as unparseable so it becomes a structured error instead.
    if not isinstance(data.get("path"), str):
        return ("unparsed", line)
    return ("match", data)


def _glob_output_shortcut(result: ExecuteResponse, output: str, search_path: str) -> GlobResult | None:
    """Resolve the two cases decidable without parsing any lines.

    Returns `None` when the output must still be parsed.

    A non-zero `exit_code` is a hard error: a killed or crashed helper otherwise
    reports "no files found" with full confidence, and the agent concludes the
    files do not exist. Empty output carries `result.truncated` through for the
    same reason -- a transport that clipped the output to nothing must not read
    as a confident empty result.
    """
    if result.exit_code is not None and result.exit_code != 0:
        detail = output[:200] if output else f"exit code {result.exit_code}"
        logger.warning("Sandbox glob helper failed for path %r: %s", search_path, detail)
        return GlobResult(matches=None, error=f"Path '{search_path}': glob helper failed: {detail}")
    if not output:
        return GlobResult(
            matches=[],
            truncated=result.truncated,
            truncation_reason="transport" if result.truncated else None,
        )
    return None


def _glob_warning_reason(
    payload: dict[str, Any],
    current: GlobTruncationReason | None,
    search_path: str,
) -> GlobTruncationReason | None:
    """Map one remote `warning` record to a truncation reason.

    Budget exhaustion and an unreadable subtree both mean "valid but partial",
    but they need opposite advice downstream: narrowing the search recovers
    budget-truncated matches and will never surface files under a directory we
    could not read. `unreadable` therefore outranks any reason already set.
    """
    if payload.get("warning") == "walk_errors":
        logger.warning(
            "Sandbox glob could not read %s path(s) under %r; results are incomplete. Sample: %s",
            payload.get("count", "an unknown number of"),
            search_path,
            payload.get("sample", []),
        )
        return "unreadable"
    if current is None:
        return "budget"
    return current


def _parse_glob_output(result: ExecuteResponse, search_path: str) -> GlobResult:
    """Parse the remote glob script's JSON-lines output into a `GlobResult`.

    Unrecognized lines are a hard error rather than a skip: with `2>&1` merging
    stderr into stdout, silently dropping them turns any remote crash into a
    successful empty search, and the agent concludes the files do not exist.
    The sole exception is an unparseable final line when *the transport* reports
    truncation, because that line may be an incomplete JSON record. The check
    reads `result.truncated` rather than the accumulated `truncated` below: a
    walk that self-reported a budget warning cannot produce a torn line, so
    letting a warning widen the exemption would swallow a real traceback.

    A non-zero `exit_code` is a hard error for the same reason -- a killed or
    crashed helper otherwise reports "no files found" with full confidence.

    Args:
        result: Raw `execute` response; its `truncated` flag means the transport
            clipped the output, so matches are incomplete.
        search_path: Search root, used to absolutize matches and prefix errors.

    Returns:
        `GlobResult` with absolute paths. `truncated` is `True` when the walk or
        the transport cut results short, with `truncation_reason` naming which.
    """
    output = result.output.strip()
    early = _glob_output_shortcut(result, output, search_path)
    if early is not None:
        return early
    file_infos: list[FileInfo] = []
    unparsed: list[str] = []
    error: str | None = None
    truncated = result.truncated
    reason: GlobTruncationReason | None = "transport" if result.truncated else None
    lines = output.split("\n")
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        kind, payload = _classify_glob_line(line)
        if kind == "match":
            file_infos.append(
                {
                    "path": _absolutize_glob_path(search_path, payload["path"]),
                    "is_dir": bool(payload.get("is_dir", False)),
                }
            )
        elif kind == "error":
            error = payload
        elif kind == "warning":
            truncated = True
            reason = _glob_warning_reason(payload, reason, search_path)
        elif not (result.truncated and index == len(lines) - 1):
            unparsed.append(payload)
        else:
            logger.debug(
                "Sandbox glob dropped a clipped final line for path %r: %s",
                search_path,
                payload[:200],
            )
    if error is not None:
        return GlobResult(matches=None, error=f"Path '{search_path}': {error}")
    if unparsed:
        logger.warning(
            "Sandbox glob emitted %d unparseable line(s) for path %r; first: %s",
            len(unparsed),
            search_path,
            unparsed[0][:200],
        )
        return GlobResult(
            matches=None,
            error=f"Path '{search_path}': glob helper emitted unexpected output: {unparsed[0][:200]}",
        )
    return GlobResult(matches=file_infos, truncated=truncated, truncation_reason=reason)


def _build_edit_inline_cmd(file_path: str, old_string: str, new_string: str, *, replace_all: bool) -> str:
    payload = json.dumps({"path": file_path, "old": old_string, "new": new_string, "replace_all": replace_all})
    payload_b64 = base64.b64encode(payload.encode("utf-8")).decode("ascii")
    return _EDIT_COMMAND_TEMPLATE.format(payload_b64=payload_b64)


def _map_edit_error(error: str, file_path: str, old_string: str) -> EditResult:
    """Map server-side error codes to `EditResult` objects."""
    messages: dict[str, str] = {
        "file_not_found": f"Error: File '{file_path}' not found",
        "permission_denied": f"Error: Permission denied editing file '{file_path}'",
        "not_a_file": f"Error: '{file_path}' is not a regular file",
        "not_a_text_file": f"Error: File '{file_path}' is not a text file",
        "string_not_found": f"Error: String not found in file: '{old_string}'",
        "multiple_occurrences": (f"Error: String '{old_string}' appears multiple times. Use replace_all=True to replace all occurrences."),
    }
    return EditResult(error=messages.get(error, f"Error editing file '{file_path}': {error}"))


def _parse_edit_output(output: str, file_path: str, old_string: str) -> EditResult:
    output = output.rstrip()
    try:
        data = json.loads(output)
    except (json.JSONDecodeError, ValueError):
        detail = output[:200] if output else "(empty)"
        return EditResult(error=f"Error editing file '{file_path}': unexpected server response: {detail}")
    if not isinstance(data, dict):
        detail = output[:200] if output else "(empty)"
        return EditResult(error=f"Error editing file '{file_path}': unexpected server response: {detail}")
    if "error" in data:
        return _map_edit_error(data["error"], file_path, old_string)
    return EditResult(path=file_path, occurrences=data.get("count", 1))


def _build_edit_tmpfile_cmd(file_path: str, old_tmp: str, new_tmp: str, *, replace_all: bool) -> str:
    return _EDIT_TMPFILE_TEMPLATE.format(
        old_path_b64=base64.b64encode(old_tmp.encode("utf-8")).decode("ascii"),
        new_path_b64=base64.b64encode(new_tmp.encode("utf-8")).decode("ascii"),
        target_b64=base64.b64encode(file_path.encode("utf-8")).decode("ascii"),
        replace_all=replace_all,
    )


def _format_unexpected_edit_response(raw_output: str, file_path: str) -> EditResult:
    output = raw_output.rstrip()
    detail = output[:200] if output else "(empty)"
    return EditResult(error=f"Error editing file '{file_path}': unexpected server response: {detail}")


def _check_edit_upload_responses(
    resps: list[FileUploadResponse],
    file_path: str,
) -> tuple[EditResult | None, str | None, list[str]]:
    """Inspect `upload_files` results for an edit temp-file upload."""
    if len(resps) < 2:  # noqa: PLR2004  # expecting exactly 2 responses
        return EditResult(error=f"Error editing file '{file_path}': upload returned no response"), None, []
    upload_error = next((r.error for r in resps if r.error), None)
    if upload_error is None:
        return None, None, []
    return None, upload_error, [r.path for r in resps if r.error is None]


def _parse_edit_tmpfile_output(
    raw_output: str,
    file_path: str,
    old_string: str,
) -> tuple[EditResult | None, bool, bool]:
    """Parse JSON output from `_EDIT_TMPFILE_TEMPLATE`.

    Returns:
        A 3-tuple `(result, needs_cleanup, temp_read_failed)`:
        - `result`: `EditResult` on terminal success or error, or `None` when
          `needs_cleanup` or `temp_read_failed` is `True`.
        - `needs_cleanup`: `True` when the output was not valid JSON, indicating
          the script may not have reached its `finally` cleanup block.
        - `temp_read_failed`: `True` when the script reported
          `temp_read_failed`, indicating the uploaded temp files could not be
          read from `execute()`.
    """
    output = raw_output.rstrip()
    try:
        data = json.loads(output)
    except (json.JSONDecodeError, ValueError):
        return None, True, False

    if not isinstance(data, dict):
        return _format_unexpected_edit_response(raw_output, file_path), False, False

    if "error" in data:
        if data["error"] == "temp_read_failed":
            return None, False, True
        return _map_edit_error(data["error"], file_path, old_string), False, False

    return EditResult(path=file_path, occurrences=data.get("count", 1)), False, False


_EXECUTE_CAPTURE_SENTINEL: Final = "__DEEPAGENTS_EXEC_META__"
"""First-line marker identifying capture-wrapper output: `<sentinel> <exit_code> <offloaded> <capped> <omitted_lines>`."""

_EXECUTE_CAPTURE_META_FIELDS: Final = 5
"""Number of space-separated fields on the capture wrapper's meta line."""

_EXECUTE_CAPTURE_CLIP_NOTICE: Final = "... [output clipped here; {captured_bytes} bytes total, full output at the path above] ..."
"""Appended to a byte-excerpt preview when the excerpt is shorter than the captured output."""

_EXECUTE_CAPTURE_CLIP_NOTICE_CAPPED: Final = (
    "... [output clipped here; capture stopped at its {captured_bytes}-byte limit, so the file at the path above is also incomplete] ..."
)
"""Variant of `_EXECUTE_CAPTURE_CLIP_NOTICE` for when capture hit its byte cap.

Output past `max_capture_bytes` is discarded uncounted, so the byte count is
the cap, not the output's real size, and the saved file is also incomplete.

For example, with a 10 MB cap and 25 MB of output, the notice reads `capture
stopped at its 10485760-byte limit` — not `26214400 bytes total`.
"""

_EXECUTE_CAPTURE_EXCERPT_CLIP_NOTICE: Final = (
    "... [the excerpts above and below are byte-capped, so the lines bordering this marker may be cut mid-line] ..."
)
"""Inserted before the marker in a head/tail preview whose excerpts hit their
byte caps.

The wrapper keeps the first/last 2000 bytes of output, then takes up to 5 lines
from each. So this fires when those 5 lines total more than 2000 bytes — i.e.
output with very long lines (JSONL logs, minified JS, base64 blobs). The 2000
bytes can then end mid-line and show fewer than 5 lines:

    {"event":"pageview","properties":{"url":"https://exa   <- head excerpt: cut at byte 2000, mid-line
    ... [the excerpts above and below are byte-capped, so the lines bordering this marker may be cut mid-line] ...
    ... [42 lines truncated] ...
    pv},{"event":"click","properties":{"button":"signup"}}  <- tail excerpt: starts mid-line
    {"event":"purchase","properties":{"total":49.99}}

The truncation marker counts whole lines dropped from the middle, so without
this notice nothing would mention the cut.
"""

_EXECUTE_CAPTURE_HEAD_LINES: Final = 5
_EXECUTE_CAPTURE_TAIL_LINES: Final = 5
_EXECUTE_CAPTURE_HEAD_BYTES: Final = 2000
_EXECUTE_CAPTURE_TAIL_BYTES: Final = 2000

_EXECUTE_CAPTURE_MAX_BYTES: Final = 10 * 1024 * 1024
"""Hard cap on captured stdout/stderr persisted to the sandbox.

Bounds sandbox disk use for runaway output: the captured stream is piped through
`head -c`, so when the cap is hit the writer receives `SIGPIPE` and nothing
further reaches disk even if the command ignores the signal. Set well above the
inline budget so legitimately large output is still preserved in full; output
beyond the cap is truncated and flagged.
"""

# The captured stream is piped into `head -c` (caps the on-disk file) followed by
# `cat > /dev/null` (drains the rest), so the file can never exceed the cap yet the
# command still reaches EOF and exits normally -- closing the pipe early would
# SIGPIPE-kill it and corrupt its exit code. Because the command is in a pipeline,
# its real exit code is recovered from a sidecar file rather than `$?` (which would
# be the pipeline's). The command runs in a subshell so a command `exit` cannot
# abort the wrapper, and `eval` preserves the backend's own shell/env. The command
# is embedded via a quoted heredoc with a random delimiter to avoid shell-quoting
# issues; the (internal, sanitized) path is shell-quoted.
_EXECUTE_CAPTURE_CMD_TEMPLATE = """# ===== deepagents capture-at-source offload (auto-generated wrapper) =====
# Runs the requested command below, capturing its combined output to a file in
# the sandbox: returned inline when small, or as a preview when large (the full
# result stays at the path for read_file). Large output is previewed as a
# head/tail excerpt around a truncation marker when it has more lines than the
# head+tail budget, otherwise as a leading byte excerpt that ends with an
# in-band clip notice. Either shape discloses byte-cap losses in-band. Disable
# this wrapping with
# BaseSandbox.enable_capture_offload = False.
__da_f=__PATH_Q__
__da_ecf="$__da_f.ec"
mkdir -p "$(dirname "$__da_f")" 2>/dev/null
# ----- requested command (verbatim, between the heredoc markers) -----
__da_cmd=$(cat <<'__DELIM__'
__COMMAND__
__DELIM__
)
# ----- end requested command; everything below is offload machinery -----
{ ( eval "$__da_cmd" ); echo "$?" > "$__da_ecf"; } 2>&1 | { head -c __MAXBYTES__ > "$__da_f"; cat > /dev/null; }
__da_ec=$(cat "$__da_ecf" 2>/dev/null)
: "${__da_ec:=1}"
rm -f "$__da_ecf"
__da_bytes=$(wc -c < "$__da_f" 2>/dev/null | tr -d ' ')
: "${__da_bytes:=0}"
__da_capped=0
[ "$__da_bytes" -ge __MAXBYTES__ ] && __da_capped=1
if [ "$__da_bytes" -le __BUDGET__ ]; then
  printf '%s %s %s %s %s\\n' '__SENTINEL__' "$__da_ec" 0 0 0
  cat "$__da_f"
  rm -f "$__da_f"
else
  __da_lines=$(wc -l < "$__da_f" 2>/dev/null | tr -d ' ')
  : "${__da_lines:=0}"
  __da_omitted=$((__da_lines - __HEADLINES__ - __TAILLINES__))
  printf '%s %s %s %s %s\\n' '__SENTINEL__' "$__da_ec" 1 "$__da_capped" "$__da_omitted"
  if [ "$__da_omitted" -gt 0 ]; then
    # The byte caps run before the line caps, so long lines make these excerpts
    # show fewer lines than the budget and cut the outermost ones mid-line. Detect
    # that by asking how big the line-capped excerpts would have been, and say so
    # in-band -- the marker only accounts for whole lines dropped from the middle.
    __da_head_bytes=$(head -n __HEADLINES__ "$__da_f" 2>/dev/null | wc -c | tr -d ' ')
    : "${__da_head_bytes:=0}"
    __da_tail_bytes=$(tail -n __TAILLINES__ "$__da_f" 2>/dev/null | wc -c | tr -d ' ')
    : "${__da_tail_bytes:=0}"
    head -c __HEAD__ "$__da_f" | head -n __HEADLINES__
    if [ "$__da_head_bytes" -gt __HEAD__ ] || [ "$__da_tail_bytes" -gt __TAIL__ ]; then
      # Also guarantees the marker starts its own line: a byte-clipped head
      # excerpt has no trailing newline, which would otherwise glue the two.
      printf '\\n__EXCERPT_CLIP_NOTICE__\\n'
    fi
    printf '__MARKER_FMT__\\n' "$__da_omitted"
    tail -c __TAIL__ "$__da_f" | tail -n __TAILLINES__
  else
    # Fewer lines than the head+tail budget, so there is no middle to drop:
    # emit a leading byte excerpt. That silently loses the end of the output, so
    # close it with an in-band notice whenever anything was actually left out.
    # When capture was capped, __da_bytes is the cap rather than the output's real
    # size and the saved file is incomplete too, so use the capped wording.
    head -c $((__HEAD__ + __TAIL__)) "$__da_f"
    if [ "$__da_bytes" -gt $((__HEAD__ + __TAIL__)) ]; then
      if [ "$__da_capped" -eq 1 ]; then
        printf '\\n__CLIP_NOTICE_CAPPED_FMT__\\n' "$__da_bytes"
      else
        printf '\\n__CLIP_NOTICE_FMT__\\n' "$__da_bytes"
      fi
    fi
  fi
fi
"""
# Pure POSIX sh wrapper for capture-at-source `execute`; see the comment above the template.


def _new_heredoc_delim() -> str:
    """Return a random heredoc delimiter, e.g. `__DEEPAGENTS_CMD_<80 random bits>__`."""
    return "__DEEPAGENTS_CMD_" + base64.b32encode(os.urandom(10)).decode("ascii").rstrip("=") + "__"


def _build_capture_execute_cmd(command: str, capture_path: str, *, inline_budget: int, max_capture_bytes: int | None = None) -> str:
    """Build the capture-at-source wrapper command for `execute`.

    Output at or below `inline_budget` bytes is returned inline. Above it, the
    full output is left at `capture_path` and only a preview is returned: a
    head/tail excerpt around a truncation marker when there are more lines than
    the head+tail budget, otherwise a leading byte excerpt ending in a clip
    notice. Captured output is hard-capped at `max_capture_bytes` (default
    `_EXECUTE_CAPTURE_MAX_BYTES`); beyond that it is truncated and flagged.
    """
    cap = max_capture_bytes if max_capture_bytes is not None else _EXECUTE_CAPTURE_MAX_BYTES
    # The command is embedded in a quoted heredoc; guarantee the delimiter cannot
    # appear in it so the command can never terminate the heredoc early. The
    # delimiter is 80 random bits, so this regenerates only astronomically rarely.
    delim = _new_heredoc_delim()
    while delim in command:
        delim = _new_heredoc_delim()
    # __COMMAND__ is substituted last so command content can never collide with a
    # remaining placeholder token.
    return (
        _EXECUTE_CAPTURE_CMD_TEMPLATE.replace("__PATH_Q__", shlex.quote(capture_path))
        .replace("__DELIM__", delim)
        .replace("__MAXBYTES__", str(cap))
        .replace("__BUDGET__", str(inline_budget))
        .replace("__SENTINEL__", _EXECUTE_CAPTURE_SENTINEL)
        # Both notices become `printf` format strings, so the count/byte total is
        # the single `%s` operand. Deriving the marker from the shared template
        # keeps the wrapper's output and the note describing it in lockstep.
        .replace("__MARKER_FMT__", TRUNCATION_MARKER_TEMPLATE.format(omitted_lines="%s"))
        .replace("__CLIP_NOTICE_CAPPED_FMT__", _EXECUTE_CAPTURE_CLIP_NOTICE_CAPPED.format(captured_bytes="%s"))
        .replace("__CLIP_NOTICE_FMT__", _EXECUTE_CAPTURE_CLIP_NOTICE.format(captured_bytes="%s"))
        # Takes no operand, so it is a literal `printf` format with no `%`.
        .replace("__EXCERPT_CLIP_NOTICE__", _EXECUTE_CAPTURE_EXCERPT_CLIP_NOTICE)
        .replace("__HEADLINES__", str(_EXECUTE_CAPTURE_HEAD_LINES))
        .replace("__TAILLINES__", str(_EXECUTE_CAPTURE_TAIL_LINES))
        .replace("__HEAD__", str(_EXECUTE_CAPTURE_HEAD_BYTES))
        .replace("__TAIL__", str(_EXECUTE_CAPTURE_TAIL_BYTES))
        .replace("__COMMAND__", command)
    )


def _parse_capture_execute_output(response: ExecuteResponse) -> ExecuteOffloadResult:
    r"""Parse capture-wrapper stdout into an `ExecuteOffloadResult`.

    The wrapper emits a meta line followed by the body:

        <sentinel> <exit_code> <offloaded> <capped> <omitted_lines>\n<inline output or preview>

    i.e. five space-separated fields on the first line, then everything after
    the first newline is the body (full output when inline, preview when
    offloaded). For example:

        __DEEPAGENTS_EXEC_META__ 0 1 0 14\n<head lines>... [14 lines truncated] ...<tail lines>

    The surplus is `captured_lines - head_lines - tail_lines`. A value `> 0`
    means lines were dropped from the middle behind a truncation marker; zero or
    negative means the output fit within the head+tail budget and the preview is
    a leading byte excerpt instead (see
    `ExecuteOffloadResult.preview_has_truncation_marker`). `captured_lines` comes
    from `wc -l`, which counts newlines, so a final unterminated line does not
    count toward the budget.

    When the meta line is absent or malformed (e.g. the backend truncated
    transport), the result falls back to `offloaded=False` with the original
    response — logged, since this silently reframes a preview as complete
    output. The caller must not re-run the command in that case.
    `response.truncated` is set when the captured output hit the size cap (the
    saved file is incomplete) or the underlying `execute` response was
    truncated.
    """
    first, _, body = response.output.partition("\n")

    def _unoffloaded() -> ExecuteOffloadResult:
        return ExecuteOffloadResult(offloaded=False, response=response)

    # Reject non-wrapper output before splitting: with the wrapper disabled the
    # first line can be the whole output on one line (minified JS, single-line
    # JSON), and splitting allocates a string per space only to discard them.
    if not first.startswith(_EXECUTE_CAPTURE_SENTINEL):
        logger.warning("Capture wrapper meta line absent or malformed (no sentinel); returning output unoffloaded")
        return _unoffloaded()

    parts = first.split(" ")
    # Expect exactly the meta fields described above; anything else is not our
    # wrapper's output, so fall back to returning it verbatim.
    if len(parts) != _EXECUTE_CAPTURE_META_FIELDS or parts[0] != _EXECUTE_CAPTURE_SENTINEL:
        logger.warning(
            "Capture wrapper meta line absent or malformed (%d fields, expected %d); returning output unoffloaded",
            len(parts),
            _EXECUTE_CAPTURE_META_FIELDS,
        )
        return _unoffloaded()
    try:
        exit_code = int(parts[1])
    except ValueError:
        logger.warning("Capture wrapper emitted a non-integer exit code %r; returning output unoffloaded", parts[1][:50])
        return _unoffloaded()
    # Parsed separately from the exit code: an unreadable surplus only costs us
    # the preview note's wording, and must not discard a good exit code or cap
    # flag by falling back to the raw-output path.
    try:
        surplus_lines = int(parts[4])
    except ValueError:
        logger.warning(
            "Capture wrapper emitted a non-integer preview line surplus %r; assuming no truncation marker",
            parts[4][:50],
        )
        surplus_lines = 0
    offloaded = parts[2] == "1"
    return ExecuteOffloadResult(
        offloaded=offloaded,
        response=ExecuteResponse(output=body, exit_code=exit_code, truncated=parts[3] == "1" or response.truncated),
        # `and offloaded` upholds the field's documented invariant by construction:
        # the two fields are parsed from independent meta columns, so a wrapper bug
        # could otherwise report a marker on output that carries no preview.
        preview_has_truncation_marker=surplus_lines > 0 and offloaded,
    )


class BaseSandbox(SandboxBackendProtocol, ABC):
    """Base sandbox implementation with `execute()` as the core abstract method.

    This class provides default implementations for all protocol methods.
    File listing, grep, and glob use shell commands via `execute()`. Read uses
    a server-side Python script via `execute()` for paginated access. Write
    delegates content transfer to `upload_files()`. Edit uses a server-side
    script for small payloads and uploads old/new strings as temp files with
    a server-side replace for large ones.

    !!! note

        `BaseSandbox` does not reduce or partition the trust boundary of
        `execute()`. Its helper methods are convenience wrappers built on top of
        the subclass-provided command-execution primitive and assume callers who
        can use `BaseSandbox` already have whatever shell-execution capability
        that backend exposes.

    Subclasses must implement `execute()`, `upload_files()`, `download_files()`,
    and the `id` property.
    """

    grep_exclude_dirs: tuple[str, ...] = (".git",)
    """Directory names `grep` skips at any depth while searching.

    `.git` is skipped by default: it holds compressed object packs that cannot
    hold a useful literal match yet make up most of a repository's bytes, so
    searching a checkout reads it in full. Subclasses can extend the tuple (for
    example with `node_modules`) or set it to `()` to search everything. A
    search rooted at one of these directories still searches it.
    """

    enable_capture_offload: bool = False
    """Whether `FilesystemMiddleware` may use capture-at-source offload for `execute`.

    When `True`, large `execute` output is captured to a file in the sandbox and
    only a preview is returned, avoiding a round-trip back through the agent
    process. Defaults to `False` (opt-in) because the capture wrapper's shell and
    coreutils assumptions are not guaranteed on every sandbox image; subclasses
    known to be compatible set it to `True`. When `False`, `execute_with_offload`
    runs the command unwrapped and the middleware falls back to inline execution
    plus generic eviction.
    """

    @abstractmethod
    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
    ) -> ExecuteResponse:
        """Execute a command in the sandbox and return `ExecuteResponse`.

        Args:
            command: Full shell command string to execute.
            timeout: Maximum time in seconds to wait for the command to complete.

                If `None`, uses the backend's default timeout.

        Returns:
            `ExecuteResponse` with combined output, exit code, and truncation flag.
        """

    def execute_with_offload(
        self,
        command: str,
        capture_path: str,
        *,
        max_inline_bytes: int,
        max_capture_bytes: int | None = None,
        timeout: int | None = None,
    ) -> ExecuteOffloadResult:
        """Run `command`, offloading large output to a file in the sandbox.

        Captures the command's combined output: returned inline when it is at or
        below `max_inline_bytes`, otherwise left at `capture_path` (so the caller
        can surface a `read_file` pointer) with only a preview returned.
        Captured output is hard-capped at `max_capture_bytes` (default
        `_EXECUTE_CAPTURE_MAX_BYTES`) without killing the command, so the exit
        code is preserved. When `enable_capture_offload` is `False`, the command
        runs unwrapped and the full output is returned (`offloaded=False`), so
        callers can fall back to their own handling (e.g. generic eviction).

        Returns:
            An `ExecuteOffloadResult`: `offloaded=True` when the result was left
                at `capture_path` and `response.output` holds only the preview,
                with `preview_has_truncation_marker` recording whether the
                preview dropped middle lines behind a marker; `offloaded=False`
                when `response.output` is the complete output.
        """
        use_timeout = timeout is not None and execute_accepts_timeout(type(self))
        if not self.enable_capture_offload:
            result = self.execute(command, timeout=timeout) if use_timeout else self.execute(command)
            return ExecuteOffloadResult(offloaded=False, response=result)
        wrapper = _build_capture_execute_cmd(command, capture_path, inline_budget=max_inline_bytes, max_capture_bytes=max_capture_bytes)
        result = self.execute(wrapper, timeout=timeout) if use_timeout else self.execute(wrapper)
        return _parse_capture_execute_output(result)

    async def aexecute_with_offload(
        self,
        command: str,
        capture_path: str,
        *,
        max_inline_bytes: int,
        max_capture_bytes: int | None = None,
        timeout: int | None = None,  # noqa: ASYNC109  # forwarded to the backend, not an asyncio timeout
    ) -> ExecuteOffloadResult:
        """Async version of `execute_with_offload`, delegating to `aexecute`."""
        use_timeout = timeout is not None and execute_accepts_timeout(type(self))
        if not self.enable_capture_offload:
            result = await self.aexecute(command, timeout=timeout) if use_timeout else await self.aexecute(command)
            return ExecuteOffloadResult(offloaded=False, response=result)
        wrapper = _build_capture_execute_cmd(command, capture_path, inline_budget=max_inline_bytes, max_capture_bytes=max_capture_bytes)
        result = await self.aexecute(wrapper, timeout=timeout) if use_timeout else await self.aexecute(wrapper)
        return _parse_capture_execute_output(result)

    def ls(self, path: str) -> LsResult:
        """Structured listing with file metadata using os.scandir."""
        result = self.execute(_build_ls_cmd(path))
        return _parse_ls_output(result.output, path)

    async def als(self, path: str) -> LsResult:
        """Async version of `ls`, delegating to `aexecute`."""
        result = await self.aexecute(_build_ls_cmd(path))
        return _parse_ls_output(result.output, path)

    def read(
        self,
        file_path: str,
        offset: int = 0,
        limit: int = 2000,
    ) -> ReadResult:
        """Read file content with server-side line-based pagination.

        Runs a Python script on the sandbox via `execute()` that reads the
        file, detects encoding, and applies offset/limit pagination for text
        files. Only the requested page is returned over the wire, and text
        output is capped to about 500 KiB to avoid backend stdout/log transport
        failures. When that cap is exceeded, the returned content is truncated
        with guidance to continue pagination using a different `offset` or
        smaller `limit`.

        Binary files (non-UTF-8) are returned base64-encoded without
        pagination.

        Args:
            file_path: Absolute path to the file to read.
            offset: Starting line number (0-indexed).

                Only applied to text files, and clamped to the start of the file
                when negative.
            limit: Maximum number of lines to return.

                Only applied to text files with content: a non-positive value
                returns empty content with no pagination metadata. Empty files
                return the empty-file reminder regardless of `limit`.

        Returns:
            `ReadResult` with `file_data` on success or `error` on failure.
        """
        result = self.execute(_build_read_cmd(file_path, offset, limit))
        return _parse_read_output(result.output, file_path)

    async def aread(
        self,
        file_path: str,
        offset: int = 0,
        limit: int = 2000,
    ) -> ReadResult:
        """Async version of `read`, delegating to `aexecute`."""
        result = await self.aexecute(_build_read_cmd(file_path, offset, limit))
        return _parse_read_output(result.output, file_path)

    def _write_preflight(self, file_path: str) -> WriteResult | None:
        """Create parent directories for `write()`.

        Subclasses overriding `write()` (e.g., to use a native SDK transport)
        should call this first so they preserve the parent-mkdir semantics of
        `BaseSandbox.write()`. There is a TOCTOU window between this and the
        actual write — an inherent limitation of splitting the operation across
        two backend calls.

        Args:
            file_path: Absolute path for the file about to be written.

        Returns:
            `None` if the preflight passes (parents created); a populated
                `WriteResult` with `error` set if the preflight fails.
        """
        result = self.execute(_build_write_preflight_cmd(file_path))
        return _check_preflight_result(result, file_path)

    async def _awrite_preflight(self, file_path: str) -> WriteResult | None:
        """Async version of `_write_preflight`, delegating to `aexecute`."""
        result = await self.aexecute(_build_write_preflight_cmd(file_path))
        return _check_preflight_result(result, file_path)

    def write(
        self,
        file_path: str,
        content: str,
    ) -> WriteResult:
        """Write content to a file, creating or overwriting it if it already exists.

        Args:
            file_path: Absolute path for the file.
            content: UTF-8 text content to write.

        Returns:
            `WriteResult` with `path` on success or `error` on failure.
        """
        preflight_error = self._write_preflight(file_path)
        if preflight_error is not None:
            return preflight_error

        responses = self.upload_files([(file_path, content.encode("utf-8"))])
        if not responses:
            # An unreachable condition was reached
            msg = f"Responses was expected to return 1 result, but it returned {len(responses)} with type {type(responses)}"
            raise AssertionError(msg)
        response = responses[0]
        if response.error:
            return WriteResult(error=f"Failed to write file '{file_path}': {response.error}")

        return WriteResult(path=file_path)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        """Async version of `write`, delegating to `aexecute` and `aupload_files`."""
        preflight_error = await self._awrite_preflight(file_path)
        if preflight_error is not None:
            return preflight_error
        responses = await self.aupload_files([(file_path, content.encode("utf-8"))])
        if not responses:
            msg = f"Responses was expected to return 1 result, but it returned {len(responses)} with type {type(responses)}"
            raise AssertionError(msg)
        response = responses[0]
        if response.error:
            return WriteResult(error=f"Failed to write file '{file_path}': {response.error}")
        return WriteResult(path=file_path)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Edit a file by replacing exact string occurrences.

        For small payloads (combined old/new under `_EDIT_INLINE_MAX_BYTES`),
        runs a server-side Python script via `execute()` — single round-trip,
        no file transfer.  For larger payloads, uploads old/new strings as
        temp files and runs a server-side replace script — the source file
        never leaves the sandbox.

        `read()` normalizes CRLF to LF for the LLM, so `old_string` is
        typically LF-only. The server-side script tries `old_string` as-is
        first, then CRLF- and LF-normalized variants, and applies the same
        transform to `new_string` so the file's line-ending style is
        preserved on write. On mixed-ending files, `replace_all=True` only
        touches occurrences in the first matching style — subsequent edits
        can replace the rest.

        Args:
            file_path: Absolute path to the file to edit.
            old_string: The exact substring to find.
            new_string: The replacement string.
            replace_all: If `True`, replace every occurrence.

                If `False` (default), error when more than one
                occurrence exists.

        Returns:
            `EditResult` with `path` and `occurrences` on success, or `error`
                on failure.
        """
        if not old_string:
            return EditResult(error=EMPTY_OLD_STRING_ERROR)

        payload_size = len(old_string.encode("utf-8")) + len(new_string.encode("utf-8"))

        if payload_size <= _EDIT_INLINE_MAX_BYTES:
            return self._edit_inline(file_path, old_string, new_string, replace_all)

        return self._edit_via_upload(file_path, old_string, new_string, replace_all)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Async version of `edit`, delegating to `aexecute` and `aupload_files`."""
        if not old_string:
            return EditResult(error=EMPTY_OLD_STRING_ERROR)

        payload_size = len(old_string.encode("utf-8")) + len(new_string.encode("utf-8"))
        if payload_size <= _EDIT_INLINE_MAX_BYTES:
            return await self._aedit_inline(file_path, old_string, new_string, replace_all)
        return await self._aedit_via_upload(file_path, old_string, new_string, replace_all)

    def _edit_inline(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool,  # noqa: FBT001
    ) -> EditResult:
        """Server-side replace via `execute()` (single round-trip)."""
        result = self.execute(_build_edit_inline_cmd(file_path, old_string, new_string, replace_all=replace_all))
        return _parse_edit_output(result.output, file_path, old_string)

    async def _aedit_inline(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool,  # noqa: FBT001
    ) -> EditResult:
        """Async version of `_edit_inline`, delegating to `aexecute`."""
        result = await self.aexecute(_build_edit_inline_cmd(file_path, old_string, new_string, replace_all=replace_all))
        return _parse_edit_output(result.output, file_path, old_string)

    def _edit_temp_dir(self, file_path: str) -> str:  # noqa: ARG002
        """Return the directory used for temporary files during large edits.

        Defaults to `"/tmp"`. Subclasses whose `upload_files()` API is scoped
        to a workspace or whose `/tmp` is not shared with `execute()` may
        override this method (for example returning
        `str(PurePosixPath(file_path).parent)` or a workspace temp directory)
        to avoid fallback retries.

        Args:
            file_path: Target file path being edited.

        Returns:
            Directory path in the sandbox where temporary edit files are placed.
        """
        return "/tmp"  # noqa: S108  # sandbox-internal temp dir for 80-bit random edit temp files

    def _edit_temp_dirs(self, file_path: str) -> list[PurePosixPath]:
        """Return deduplicated candidate temp directories: primary, then target parent."""
        primary = PurePosixPath(self._edit_temp_dir(file_path))
        parent = PurePosixPath(file_path).parent
        return [primary, parent] if parent != primary else [primary]

    def _cleanup_edit_temp_files(self, paths: list[str], file_path: str) -> None:
        """Best-effort removal of uploaded edit temp files."""
        if not paths:
            return
        cleanup = self.execute(f"rm -f {' '.join(shlex.quote(p) for p in paths)}")
        if cleanup.exit_code != 0:
            logger.warning("Failed to clean up temp files for edit %s: %s", file_path, cleanup.output[:200])

    async def _acleanup_edit_temp_files(self, paths: list[str], file_path: str) -> None:
        """Async version of `_cleanup_edit_temp_files`."""
        if not paths:
            return
        cleanup = await self.aexecute(f"rm -f {' '.join(shlex.quote(p) for p in paths)}")
        if cleanup.exit_code != 0:
            logger.warning("Failed to clean up temp files for edit %s: %s", file_path, cleanup.output[:200])

    def _edit_via_upload(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool,  # noqa: FBT001
    ) -> EditResult:
        """Upload old/new as temp files, replace server-side.

        The source file never leaves the sandbox. Only the old/new strings are
        transferred via `upload_files()`, and a server-side script reads them,
        performs the replacement, and cleans up the temp files.

        Tries `_edit_temp_dir(file_path)` (default `"/tmp"`) first. If uploading
        to that directory fails or the server-side script cannot read the
        uploaded temp files (`temp_read_failed`), retries in the target file's
        parent directory.
        """
        old_bytes = old_string.encode("utf-8")
        new_bytes = new_string.encode("utf-8")
        candidate_dirs = self._edit_temp_dirs(file_path)

        for idx, temp_dir in enumerate(candidate_dirs):
            has_fallback = idx + 1 < len(candidate_dirs)
            uid = base64.b32encode(os.urandom(10)).decode("ascii").lower()
            old_tmp = str(temp_dir / f".deepagents_edit_{uid}_old")
            new_tmp = str(temp_dir / f".deepagents_edit_{uid}_new")

            resps = self.upload_files([(old_tmp, old_bytes), (new_tmp, new_bytes)])
            terminal_error, upload_error, uploaded_paths = _check_edit_upload_responses(resps, file_path)
            if terminal_error is not None:
                return terminal_error
            if upload_error is not None:
                self._cleanup_edit_temp_files(uploaded_paths, file_path)
                if has_fallback:
                    continue
                return EditResult(error=f"Error editing file '{file_path}': {upload_error}")

            cmd = _build_edit_tmpfile_cmd(file_path, old_tmp, new_tmp, replace_all=replace_all)
            result = self.execute(cmd)
            parsed, needs_cleanup, temp_read_failed = _parse_edit_tmpfile_output(result.output, file_path, old_string)

            if needs_cleanup:
                # Script may not have started or its finally block may not have
                # run — best-effort cleanup of temp files.
                self._cleanup_edit_temp_files([old_tmp, new_tmp], file_path)
                return _format_unexpected_edit_response(result.output, file_path)

            if temp_read_failed:
                if has_fallback:
                    continue
                return _map_edit_error("temp_read_failed", file_path, old_string)

            if parsed is not None:
                return parsed

        return EditResult(error=f"Error editing file '{file_path}': upload failed")

    async def _aedit_via_upload(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool,  # noqa: FBT001
    ) -> EditResult:
        """Async version of `_edit_via_upload`, delegating to `aexecute` and `aupload_files`."""
        old_bytes = old_string.encode("utf-8")
        new_bytes = new_string.encode("utf-8")
        candidate_dirs = self._edit_temp_dirs(file_path)

        for idx, temp_dir in enumerate(candidate_dirs):
            has_fallback = idx + 1 < len(candidate_dirs)
            uid = base64.b32encode(os.urandom(10)).decode("ascii").lower()
            old_tmp = str(temp_dir / f".deepagents_edit_{uid}_old")
            new_tmp = str(temp_dir / f".deepagents_edit_{uid}_new")

            resps = await self.aupload_files([(old_tmp, old_bytes), (new_tmp, new_bytes)])
            terminal_error, upload_error, uploaded_paths = _check_edit_upload_responses(resps, file_path)
            if terminal_error is not None:
                return terminal_error
            if upload_error is not None:
                await self._acleanup_edit_temp_files(uploaded_paths, file_path)
                if has_fallback:
                    continue
                return EditResult(error=f"Error editing file '{file_path}': {upload_error}")

            cmd = _build_edit_tmpfile_cmd(file_path, old_tmp, new_tmp, replace_all=replace_all)
            result = await self.aexecute(cmd)
            parsed, needs_cleanup, temp_read_failed = _parse_edit_tmpfile_output(result.output, file_path, old_string)

            if needs_cleanup:
                await self._acleanup_edit_temp_files([old_tmp, new_tmp], file_path)
                return _format_unexpected_edit_response(result.output, file_path)

            if temp_read_failed:
                if has_fallback:
                    continue
                return _map_edit_error("temp_read_failed", file_path, old_string)

            if parsed is not None:
                return parsed

        return EditResult(error=f"Error editing file '{file_path}': upload failed")

    def delete(self, file_path: str) -> DeleteResult:
        """Delete a file or directory from the sandbox via a server-side `rm`.

        Runs `test -e || test -L` first: a path that does not exist (and is not
        a broken symlink) returns a not-found error, matching the contract of
        `FilesystemBackend` and `StateBackend`. Because a shell `test` has no
        error channel, a non-zero probe conflates "absent" with "unstattable"
        (e.g. an unsearchable parent directory); an unknown exit code is not
        treated as absent and falls through to the delete.

        Uses `rm -rf`, so directories are removed recursively along with their
        contents. A recursive delete may remove some entries before failing
        partway; a non-zero `rm` exit (e.g. a permission error) is reported as
        a failure.

        Args:
            file_path: Absolute path to the file or directory to delete.

        Returns:
            `DeleteResult` with the deleted path on success, or an error if the
                path does not exist or the deletion command fails.
        """
        # `shlex.quote` only neutralizes shell metacharacters so the path is
        # passed to `rm` as a single literal argument. It is NOT a security
        # boundary: it does not confine the deletion to any sandbox root or
        # block traversal. Whatever the sandbox shell can reach, this can delete.
        quoted = shlex.quote(file_path)
        exists = self.execute(f"test -e {quoted} || test -L {quoted}")
        # `exit_code` may be None when the backend cannot determine a status;
        # only a definite non-zero means the path is absent. Treating None as
        # not-found would fabricate a diagnosis and skip the delete, so fall
        # through to `rm` on an unknown probe result (matches the `rm` check
        # below and `_parse_grep_output`, which both guard `is not None`).
        if exists.exit_code is not None and exists.exit_code != 0:
            return DeleteResult(error=f"Error: '{file_path}' not found")
        result = self.execute(f"rm -rf {quoted}")

        if result.exit_code == 0:
            return DeleteResult(path=file_path)

        return DeleteResult(error=f"Error deleting file '{file_path}': {result.output.strip() or 'unknown error'}")

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        """Search file contents for a literal string using `grep -F`.

        Args:
            pattern: Literal string to search for (not a regex).
            path: Directory or file to search in.

                Defaults to `"."`.
            glob: Optional glob to restrict the search. Patterns without a
                `/` (e.g. `'*.py'`) match basenames at any depth via
                `grep --include`; patterns containing a `/` (e.g.
                `'src/**/*.py'`) match the search-root-relative path via an
                in-process Python glob.
            max_count: Optional total cap on returned matches across all files.
                `None` returns every match; an int stops the search once the cap
                is reached and flags the result with `truncated=True`.
            ignore_case: Match case-insensitively (`-i` for ripgrep and GNU
                grep, `str.casefold` on the path-glob route).

        Returns:
            `GrepResult` with a list of `GrepMatch` dicts, or `error` on failure.
        """
        cmd = _build_grep_cmd(pattern, path, glob, max_count, exclude_dirs=self.grep_exclude_dirs, ignore_case=ignore_case)
        result = self.execute(cmd)
        return _parse_grep_output(result, path, max_count)

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        """Async version of `grep`, delegating to `aexecute` with timeout guard."""
        cmd = _build_grep_cmd(pattern, path, glob, max_count, exclude_dirs=self.grep_exclude_dirs, ignore_case=ignore_case)
        try:
            result = await asyncio.wait_for(
                self.aexecute(cmd),
                timeout=ASYNC_GREP_TIMEOUT,
            )
        except TimeoutError:
            logger.warning(
                "agrep timed out after %ds (pattern=%r, path=%r, glob=%r)",
                ASYNC_GREP_TIMEOUT,
                pattern,
                path,
                glob,
            )
            return GrepResult(
                error=f"Error: grep timed out after {ASYNC_GREP_TIMEOUT}s. Try a more specific pattern or a narrower path.",
            )
        return _parse_grep_output(result, path, max_count)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        """Structured glob matching returning `GlobResult`.

        Returned paths are absolute (see `_absolutize_glob_path`), which
        `_check_fs_permission` relies on to apply `deny` rules.
        """
        search_path = _glob_search_root(path)
        result = self.execute(_build_glob_cmd(pattern, search_path))
        return _parse_glob_output(result, search_path)

    async def aglob(self, pattern: str, path: str | None = None) -> GlobResult:
        """Async version of `glob`, delegating to `aexecute`.

        Bounded by `ASYNC_GLOB_TIMEOUT`: the remote script's own `TIME_BUDGET`
        covers only the walk, so without an outer timeout a wedged sandbox
        hangs the caller with no upper bound.
        """
        search_path = _glob_search_root(path)
        try:
            result = await asyncio.wait_for(
                self.aexecute(_build_glob_cmd(pattern, search_path)),
                timeout=ASYNC_GLOB_TIMEOUT,
            )
        except TimeoutError:
            logger.warning(
                "aglob timed out after %ds (pattern=%r, path=%r)",
                ASYNC_GLOB_TIMEOUT,
                pattern,
                search_path,
            )
            return GlobResult(
                error=f"Error: glob timed out after {ASYNC_GLOB_TIMEOUT}s. Try a more specific pattern or a narrower path.",
            )
        return _parse_glob_output(result, search_path)

    @property
    @abstractmethod
    def id(self) -> str:
        """Unique identifier for the sandbox backend."""

    @abstractmethod
    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Upload multiple files to the sandbox.

        Implementations must support partial success - catch exceptions per-file
        and return errors in `FileUploadResponse` objects rather than raising.

        Upload files is responsible for ensuring that the parent path exists
        (if user permissions allow the user to write to the given directory)
        """

    @abstractmethod
    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Download multiple files from the sandbox.

        Implementations must support partial success - catch exceptions per-file
        and return errors in `FileDownloadResponse` objects rather than raising.
        """
