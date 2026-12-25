"""Shared atomic config merge, executable resolution, and managed-file helpers."""

from __future__ import annotations

import contextlib
import difflib
import json
import os
import re
import shlex
import shutil
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ingatan.errors import ConfigError
from ingatan.integrations._jsonedit import edit_json
from ingatan.scope.configfile import split_comment

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib

__all__ = [
    "ERROR_LOG_MAX_BYTES",
    "ERROR_LOG_NAME",
    "ConfigChange",
    "append_capped_log",
    "check_change",
    "diff_lines",
    "ensure_managed_text_file",
    "is_ephemeral_command",
    "launcher_problem",
    "managed_env",
    "merge_json_file",
    "merge_managed_markdown",
    "merge_toml_sections",
    "resolve_ingatan_command",
    "shell_command",
    "write_change",
]

ERROR_LOG_NAME = "capture-errors.log"
ERROR_LOG_MAX_BYTES = 256 * 1024

BOM = "\ufeff"
_TOML_SECTION_RE = re.compile(r"^\s*\[([^\[\]\r\n]+)\]\s*(?:#.*)?$")
_TOML_ARRAY_TABLE_RE = re.compile(r"^\s*\[\[([^\[\]\r\n]+)\]\]\s*(?:#.*)?$")
_WIN_META_CHARS = frozenset('&|<>^()%"')
_WARNED_EPHEMERAL: set[str] = set()


@dataclass(frozen=True)
class ConfigChange:
    """A file as it is now and as it would be. `before` is empty when the file is missing."""

    path: Path
    before: str
    after: str
    note: str = ""
    # A folder whose existence tells the file's owner that somebody is writing it.
    lock: Path | None = field(default=None, compare=False)
    # For a file its owner rewrites all the time: works the same change out again from the
    # content of the moment, so that what was written since the preview is kept.
    rebuild: Callable[[], ConfigChange | None] | None = field(
        default=None, compare=False, repr=False
    )


def diff_lines(change: ConfigChange) -> list[str]:
    """The change as a unified diff, one line per item, to show before asking."""
    return list(
        difflib.unified_diff(
            change.before.splitlines(),
            change.after.splitlines(),
            fromfile=f"{change.path} (now)",
            tofile=f"{change.path} (after)",
            lineterm="",
        )
    )


def _content(path: Path) -> str | None:
    """The text of `path` as it is now: "" when missing, None when it is not UTF-8."""
    try:
        return path.read_bytes().decode("utf-8") if path.is_file() else ""
    except UnicodeDecodeError:
        return None


def _changed_error(change: ConfigChange) -> ConfigError:
    return ConfigError(
        f"{change.path} changed since the diff was shown, so nothing was written. "
        "Run the command again."
    )


def check_change(change: ConfigChange) -> None:
    """Raise `ConfigError` if `write_change(change)` would refuse or fail (nothing is written)."""
    target = change.path.resolve()
    try:
        now = _content(target)
    except OSError as exc:
        raise ConfigError(f"Cannot read {change.path}: {exc}") from exc
    if now != change.before:
        if change.rebuild is None:
            raise _changed_error(change)
        change.rebuild()  # says itself why it cannot be merged into any more
    folder = target.parent
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    if not os.access(folder, os.W_OK | os.X_OK):
        raise ConfigError(f"Cannot write {change.path}: {folder} is not writable.")
    if target.is_file() and not os.access(target, os.W_OK):
        raise ConfigError(f"Cannot write {change.path}: the file is not writable.")


# The owner takes a lock that has not been touched for this long for a leftover.
_LOCK_STALE_SECONDS = 10.0
_LOCK_WAIT_SECONDS = 15.0


@contextlib.contextmanager
def _owner_lock(lock: Path | None) -> Iterator[None]:
    """Hold the lock folder of the program that owns the file, the way that program does."""
    if lock is None or not lock.parent.is_dir():
        yield
        return
    give_up = time.monotonic() + _LOCK_WAIT_SECONDS
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            with contextlib.suppress(OSError):
                if time.time() - lock.stat().st_mtime > _LOCK_STALE_SECONDS:
                    lock.rmdir()
                    continue
            if time.monotonic() >= give_up:
                raise ConfigError(
                    f"{lock} is held by another program, so nothing was written. "
                    "Run the command again."
                ) from None
            time.sleep(0.05)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            lock.rmdir()


def write_change(change: ConfigChange) -> None:
    """Write `change.after` to `change.path`, replacing the file atomically.

    A symlinked file is written through to its target. Refuses if the file changed
    between diff preview and confirmation, unless the change can be worked out again
    (`ConfigChange.rebuild`). The comparison is repeated right before the file is replaced:
    not every program that writes these files takes a lock.
    """
    try:
        with _owner_lock(change.lock):
            for _ in range(5):
                target = change.path.resolve()
                if _content(target) == change.before and _replace(target, change):
                    return
                if change.rebuild is None:
                    raise _changed_error(change)
                fresh = change.rebuild()
                if fresh is None:  # somebody else made the same change meanwhile
                    return
                change = fresh
            raise _changed_error(change)
    except (OSError, UnicodeEncodeError) as exc:
        raise ConfigError(f"Cannot write {change.path}: {exc}") from exc


def _replace(target: Path, change: ConfigChange) -> bool:
    """Put `change.after` in place; False when `target` changed while it was being written."""
    target.parent.mkdir(parents=True, exist_ok=True)
    old = target.stat() if target.is_file() else None
    fd, temp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(change.after.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        with contextlib.suppress(OSError):
            os.chmod(temp_name, stat.S_IMODE(old.st_mode) if old else 0o600)
        if old is not None and hasattr(os, "chown"):
            # Under sudo the file must not end up owned by root.
            with contextlib.suppress(OSError):
                os.chown(temp_name, old.st_uid, old.st_gid)
        if _content(target) != change.before:
            os.unlink(temp_name)
            return False
        os.replace(temp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temp_name)
        raise
    return True


_EPHEMERAL_MARKERS = ("/.cache/uv/", "/uv/archive-", "/uv/builds-", "/pip/", "/_npx/")


def is_ephemeral_command(path: str) -> bool:
    """True when `path` lives in a package-manager cache that may be cleaned or replaced."""
    normalized = path.replace("\\", "/")
    return any(marker in normalized for marker in _EPHEMERAL_MARKERS)


def _absolute(path: str) -> str:
    """Absolute form of `path` without following symlinks (keeps upgrade-stable shims)."""
    return os.path.abspath(path)


def resolve_ingatan_command() -> str:
    """Best launcher path for GUI/IDE clients that do not inherit interactive shell `PATH`.

    Symlinks are kept (not resolved) so a Homebrew or pipx shim keeps working after an upgrade.
    """
    argv0 = (sys.argv[0] if sys.argv else "").strip()
    found_path = ""
    if argv0:
        candidate = Path(argv0)
        if candidate.stem.casefold() == "ingatan" and candidate.is_file():
            found_path = _absolute(argv0)
    if not found_path:
        found = shutil.which("ingatan")
        found_path = _absolute(found) if found else ""
    if not found_path:
        return "ingatan"
    if is_ephemeral_command(found_path) and found_path not in _WARNED_EPHEMERAL:
        _WARNED_EPHEMERAL.add(found_path)
        print(
            f"ingatan: warning: {found_path} is inside a package-manager cache and may stop "
            "working after a cache clean. Install ingatan permanently (for example "
            "`uv tool install ingatan`) and run setup again.",
            file=sys.stderr,
        )
    return found_path


def _quote_windows_arg(arg: str) -> str:
    """Quote one Windows command-line token when empty or carrying spaces/cmd.exe metachars."""
    needs_quote = not arg or any(ch.isspace() or ch in _WIN_META_CHARS for ch in arg)
    if not needs_quote:
        return arg
    # Escape backslashes preceding a double quote, embedded quotes, and trailing backslashes
    # (Windows CreateProcess/CommandLineToArgvW rules).
    out: list[str] = ['"']
    backslashes = 0
    for ch in arg:
        if ch == "\\":
            backslashes += 1
        elif ch == '"':
            out.append("\\" * (backslashes * 2 + 1))
            out.append('"')
            backslashes = 0
        else:
            if backslashes:
                out.append("\\" * backslashes)
                backslashes = 0
            out.append(ch)
    if backslashes:
        out.append("\\" * (backslashes * 2))
    out.append('"')
    return "".join(out)


def shell_command(cmd: str, *args: str, is_windows: bool | None = None) -> str:
    """Format a hook command string safely for the host shell (POSIX shlex or Windows quoting)."""
    use_windows = (os.name == "nt") if is_windows is None else is_windows
    if use_windows:
        return " ".join([_quote_windows_arg(cmd), *(_quote_windows_arg(a) for a in args)])
    return " ".join([shlex.quote(cmd), *(shlex.quote(a) for a in args)])


def launcher_problem(command: str, *, is_line: bool = False) -> str | None:
    """What is wrong with the program a config file starts, or None. Nothing is started.

    `command` is the program itself, or with `is_line` a shell command line. Only a full path
    can be judged: it is what an uninstalled or moved Ingatan leaves behind in the files of
    other programs. A bare name is looked up in the other program's PATH, not in this one.
    """
    program = command.strip()
    if is_line:
        with contextlib.suppress(ValueError):
            words = shlex.split(program, posix=os.name != "nt")
            program = words[0].strip('"') if words else ""
    path = Path(program).expanduser() if program else None
    if path is None or not path.is_absolute() or path.is_file():
        return None
    return f"starts {program}, which does not exist"


def append_capped_log(path: Path, line: str, *, max_bytes: int = ERROR_LOG_MAX_BYTES) -> None:
    """Append `line` to `path`, dropping the oldest complete lines past `max_bytes`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        path.parent.chmod(0o700)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
    with contextlib.suppress(OSError):
        path.chmod(0o600)
        if path.stat().st_size > max_bytes:
            data = path.read_bytes()
            tail = data[-max_bytes:]
            nl = tail.find(b"\n")
            if nl != -1 and len(data) > max_bytes:
                tail = tail[nl + 1 :]
            fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=".errlog-", suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as out:
                    out.write(tail)
                with contextlib.suppress(OSError):
                    os.chmod(temp_name, 0o600)
                os.replace(temp_name, path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(temp_name)


def managed_env(agent: str, *, env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment block for a global entry: pins `INGATAN_AGENT` and `INGATAN_HOME`."""
    source = os.environ if env is None else env
    out = {"INGATAN_AGENT": agent}
    home = (source.get("INGATAN_HOME") or "").strip()
    if home:
        out["INGATAN_HOME"] = home
    return out


def merge_json_file(
    path: Path,
    mutator: Callable[[dict[str, Any]], bool],
    *,
    by_hand_hint: str,
    note: str = "",
    lock: Path | None = None,
    owner_rewrites: bool = False,
) -> ConfigChange | None:
    """Read a JSON object file, apply `mutator(data)`, and return `ConfigChange` if changed.

    Only what `mutator` changes is written: the other bytes of the file stay (`edit_json`).
    `lock` and `owner_rewrites` are for a file whose owner may write it at the same moment,
    see `ConfigChange`.
    """
    try:
        before = path.read_bytes().decode("utf-8") if path.is_file() else ""
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}. {by_hand_hint}") from exc
    mark = BOM if before.startswith(BOM) else ""
    text = before[len(mark) :]
    data: dict[str, Any] = {}
    if text.strip():
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise ConfigError(f"{path} is not valid JSON ({exc}). {by_hand_hint}") from exc
        if not isinstance(parsed, dict):
            raise ConfigError(f"{path} does not hold a JSON object. {by_hand_hint}")
        data = parsed  # pyright: ignore[reportUnknownVariableType]
    if not mutator(data):
        return None
    if text.strip():
        after = mark + edit_json(text, data)
    else:
        after = mark + json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        if "\r\n" in text:
            after = after.replace("\n", "\r\n")

    def rebuild() -> ConfigChange | None:
        return merge_json_file(
            path,
            mutator,
            by_hand_hint=by_hand_hint,
            note=note,
            lock=lock,
            owner_rewrites=True,
        )

    return ConfigChange(
        path=path,
        before=before,
        after=after,
        note=note,
        lock=lock,
        rebuild=rebuild if owner_rewrites else None,
    )


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        items = ", ".join(_format_toml_value(item) for item in value)  # pyright: ignore[reportUnknownVariableType]
        return f"[{items}]"
    if isinstance(value, Mapping):
        pairs = ", ".join(
            f"{_format_toml_key(str(k))} = {_format_toml_value(v)}"  # pyright: ignore[reportUnknownArgumentType]
            for k, v in value.items()  # pyright: ignore[reportUnknownVariableType]
        )
        return f"{{ {pairs} }}" if pairs else "{}"
    raise TypeError(f"Unsupported TOML value: {type(value).__name__}")


def _format_toml_key(key: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", key):
        return key
    return json.dumps(key, ensure_ascii=False)


def _toml_header_key(line: str) -> tuple[str | None, bool]:
    arr = _TOML_ARRAY_TABLE_RE.match(line)
    if arr:
        return arr.group(1).strip(), True
    sec = _TOML_SECTION_RE.match(line)
    if sec:
        return sec.group(1).strip(), False
    return None, False


def _render_toml_section(section: str, values: Mapping[str, Any]) -> list[str]:
    lines = [f"[{section}]"]
    for key, val in values.items():
        lines.append(f"{_format_toml_key(key)} = {_format_toml_value(val)}")
    return lines


def _scan_value_line(line: str, triple: str, depth: int, start: int = 0) -> tuple[str, int, int]:
    """Scan one line of a TOML value. Returns `(open triple quote, bracket depth, end column)`.

    The end column is just past the last character that belongs to the value, so a trailing
    comment and the spaces before it are left out. A `#` inside a string is not a comment.
    """
    i = start
    end = start
    while i < len(line):
        if triple:
            if triple == '"""' and line[i] == "\\":
                i += 2
            elif line.startswith(triple, i):
                i += 3
                triple = ""
            else:
                i += 1
            end = min(i, len(line))
            continue
        ch = line[i]
        if line.startswith('"""', i) or line.startswith("'''", i):
            triple = line[i : i + 3]
            i += 3
        elif ch in "\"'":
            i += 1
            while i < len(line) and line[i] != ch:
                i += 2 if ch == '"' and line[i] == "\\" else 1
            i += 1
        elif ch == "#":
            break
        else:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            i += 1
            if not ch.isspace():
                end = i
            continue
        end = min(i, len(line))
    return triple, depth, end


def _value_extent(lines: list[str], idx: int, col: int) -> tuple[int, str]:
    """Where the value that starts at `lines[idx][col:]` ends.

    Returns `(index of its last line, what follows the value on that line)`. The second
    part is the spaces and trailing comment, kept when the value is rewritten. A multi-line
    array, inline table or triple-quoted string spans several lines.
    """
    triple, depth, end = _scan_value_line(lines[idx], "", 0, col)
    if not triple and depth <= 0:
        # The common one-line value: the comment split `.ingatan.toml` editing already uses.
        return idx, split_comment(lines[idx][col:])[1]
    last = idx
    while (triple or depth > 0) and last + 1 < len(lines):
        last += 1
        triple, depth, end = _scan_value_line(lines[last], triple, depth)
    return last, lines[last][end:]


def _upsert_toml_keys_in_block(block_lines: list[str], values: Mapping[str, Any]) -> list[str]:
    """Update or append keys in an existing `[section]` line block, preserving comments.

    A replaced value keeps the spaces and trailing `# comment` that followed the old one.
    An old value that spans several lines is replaced as a whole.
    """
    result: list[str] = [block_lines[0]] if block_lines else []
    seen: set[str] = set()
    key_pattern = re.compile(r"^(\s*)([A-Za-z0-9_.-]+|\"[^\"]+\")\s*=")
    idx = 1
    while idx < len(block_lines):
        line = block_lines[idx]
        match = key_pattern.match(line)
        if not match:
            result.append(line)
            idx += 1
            continue
        last, tail = _value_extent(block_lines, idx, match.end())
        raw_key = match.group(2).strip().strip('"')
        if raw_key in values:
            seen.add(raw_key)
            result.append(
                f"{match.group(1)}{_format_toml_key(raw_key)} = "
                f"{_format_toml_value(values[raw_key])}{tail}"
            )
        else:
            result.extend(block_lines[idx : last + 1])
        idx = last + 1
    # Insert missing keys before trailing blank lines so formatting stays tidy.
    insert_at = len(result)
    while insert_at > 1 and not result[insert_at - 1].strip():
        insert_at -= 1
    additions = [
        f"{_format_toml_key(k)} = {_format_toml_value(v)}"
        for k, v in values.items()
        if k not in seen
    ]
    return result[:insert_at] + additions + result[insert_at:]


def merge_toml_sections(
    path: Path,
    sections: Mapping[str, Mapping[str, Any]],
    *,
    replace_sections: frozenset[str] = frozenset(),
    by_hand_hint: str,
    note: str = "",
) -> ConfigChange | None:
    """Safely upsert TOML `[section]` tables, keeping top-level keys above all `[tables]`.

    Validates both existing and resulting TOML with `tomllib.loads` so an invalid source
    file or merge never damages user configuration.
    """
    try:
        before = path.read_bytes().decode("utf-8") if path.is_file() else ""
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}. {by_hand_hint}") from exc
    if before.strip():
        try:
            tomllib.loads(before)
        except Exception as exc:
            raise ConfigError(f"{path} is not valid TOML ({exc}). {by_hand_hint}") from exc

    newline = "\r\n" if "\r\n" in before else "\n"
    raw_lines = before.replace("\r\n", "\n").splitlines() if before else []

    preamble: list[str] = []
    blocks: list[tuple[str, bool, list[str]]] = []
    current_name: str | None = None
    current_is_array = False
    current_lines: list[str] = []

    for line in raw_lines:
        header, is_array = _toml_header_key(line)
        if header is not None:
            if current_name is None:
                preamble = current_lines
            else:
                blocks.append((current_name, current_is_array, current_lines))
            current_name = header
            current_is_array = is_array
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_name is None:
        preamble = current_lines
    else:
        blocks.append((current_name, current_is_array, current_lines))

    updated_sections: set[str] = set()
    new_blocks: list[tuple[str, bool, list[str]]] = []
    for name, is_array, lines in blocks:
        # Remove dotted sub-tables when replacing a table we own (e.g. [mcp_servers.ingatan.env]).
        if not is_array and any(name.startswith(f"{owned}.") for owned in replace_sections):
            continue
        if not is_array and name in sections:
            updated_sections.add(name)
            if name in replace_sections:
                lines = _render_toml_section(name, sections[name])
            else:
                lines = _upsert_toml_keys_in_block(lines, sections[name])
        new_blocks.append((name, is_array, lines))

    for name, values in sections.items():
        if name not in updated_sections:
            new_blocks.append((name, False, _render_toml_section(name, values)))

    out_lines: list[str] = list(preamble)
    for _, _, block in new_blocks:
        if out_lines and out_lines[-1].strip():
            out_lines.append("")
        out_lines.extend(block)
    after_lf = "\n".join(out_lines).rstrip("\n") + "\n"
    try:
        tomllib.loads(after_lf)
    except Exception as exc:
        raise ConfigError(f"Generated invalid TOML for {path}: {exc}. {by_hand_hint}") from exc
    after = after_lf.replace("\n", newline)
    if after == before:
        return None
    return ConfigChange(path=path, before=before, after=after, note=note)


def merge_managed_markdown(
    path: Path,
    body: str,
    *,
    marker: str = "ingatan",
    note: str = "",
) -> ConfigChange | None:
    """Upsert a `<!-- <marker>:start --> ... <!-- <marker>:end -->` block in Markdown."""
    try:
        before = path.read_bytes().decode("utf-8") if path.is_file() else ""
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc

    newline = "\r\n" if "\r\n" in before else "\n"
    start_tag = f"<!-- {marker}:start -->"
    end_tag = f"<!-- {marker}:end -->"
    block = f"{start_tag}\n{body.strip()}\n{end_tag}"
    normalized = before.replace("\r\n", "\n")

    pattern = re.compile(
        rf"{re.escape(start_tag)}.*?{re.escape(end_tag)}",
        re.DOTALL,
    )
    if pattern.search(normalized):
        after_lf = pattern.sub(lambda _: block, normalized, count=1)
        if not after_lf.endswith("\n"):
            after_lf += "\n"
    elif normalized.strip():
        after_lf = normalized.rstrip("\n") + "\n\n" + block + "\n"
    else:
        after_lf = block + "\n"

    after = after_lf.replace("\n", newline)
    if after == before:
        return None
    return ConfigChange(path=path, before=before, after=after, note=note)


def ensure_managed_text_file(
    path: Path,
    content: str,
    *,
    note: str = "",
) -> ConfigChange | None:
    """Create or update a standalone managed file (`SKILL.md`, `plugin.json`, `*.ts`)."""
    try:
        before = path.read_bytes().decode("utf-8") if path.is_file() else ""
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot read {path}: {exc}") from exc
    normalized_content = content.rstrip("\n") + "\n"
    after = normalized_content.replace("\n", "\r\n") if "\r\n" in before else normalized_content
    if after == before:
        return None
    return ConfigChange(path=path, before=before, after=after, note=note)
