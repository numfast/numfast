# Copyright (c) 2026 NumFast
# SPDX-License-Identifier: AGPL-3.0-only
"""Loader: AST import-guard + exec() with isolated sys.path + alias registration.

Reuse between Extensions is ONLY via depends + kernel.alias at runtime;
absolute Python imports of another Extension's privates are rejected loud.
Own _lib / relative-inside-own-folder / stdlib / third-party are allowed.

The guard verdict is a pure function of the source text plus the extension
names, so successful verdicts are cached on disk by content hash: the AST
walk over every Extension source is the dominant cold-start cost and a
process that starts again pays it once, not every run. A cache miss, an
unreadable cache or a changed file just means the check runs again. The
cache is a development-speed aid, not a security boundary: like any file
the process can write, it is trusted only as far as the local account is.
"""

import ast
import hashlib
import importlib.util
import os
import re
import sys
from pathlib import Path

from ._kernel import Kernel
from ._manifest import load_extension_manifest

#: Bumped whenever the guard's verdict logic changes: old entries miss.
_GUARD_CACHE_VERSION = "guard-v1"

#: Top-level modules imported as `from <top>._lib ...`: the guard asks
#: whether they are installed, so their resolution state is part of the key.
_LIB_TOP = re.compile(r"(?:^|\n)[ \t]*from[ \t]+([A-Za-z_]\w*)\._lib")


def _guard_cache_dir() -> Path | None:
    """Per-user cache dir, or None when the environment names no place."""
    env = os.environ.get("NUMFAST_CACHE_DIR")
    if env:
        return Path(env) / "import-guard"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("TEMP")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "numfast" / "import-guard" if base else None


def _guard_key(source, ext_name, own_names, known_extensions, label) -> str:
    h = hashlib.sha256()
    h.update(_GUARD_CACHE_VERSION.encode())
    for part in (source, ext_name, label,
                 ",".join(sorted(own_names)),
                 ",".join(sorted(known_extensions or ()))):
        h.update(b"\0")
        h.update(part.encode("utf-8"))
    tops = _LIB_TOP.findall(source) if "._lib" in source else ()
    for top in sorted(set(tops)):
        h.update(b"\0installed:")
        h.update(top.encode("utf-8"))
        h.update(b"=1" if _is_installed(top) else b"=0")
    return h.hexdigest()


def _check_source_cached(source, *, ext_name, own_names, known_extensions,
                         label):
    """`_check_source` with a content-addressed success cache."""
    cache_dir = _guard_cache_dir()
    path = None
    if cache_dir is not None:
        path = cache_dir / f"{_guard_key(source, ext_name, own_names, known_extensions, label)}.ok"
        try:
            if path.exists():
                return
        except OSError:
            path = None
    _check_source(source, ext_name=ext_name, own_names=own_names,
                  known_extensions=known_extensions, label=label)
    if path is not None:
        try:
            parent = path.parent
            key = str(parent)
            if key not in _CACHE_DIRS_READY:
                parent.mkdir(parents=True, exist_ok=True)
                _CACHE_DIRS_READY.add(key)
            # Advisory success cache (not a security boundary); one small
            # direct write avoids 177 temp+rename pairs per cold start.
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write("ok\n")
        except OSError:
            pass


def _cross_msg(ext_name, target, stmt):
    return (
        f"ImportError: entry in extension '{ext_name}' has forbidden '{stmt}'. "
        f"Private import from another extension '{target}'. "
        "Cross-Extension Python imports are FORBIDDEN. "
        f"Correct reuse via Builder: depends = [\"{target}\"] in {ext_name}.toml "
        "plus call at runtime via kernel alias (kernel.alias[\"<alias>\"]), "
        f"never 'from {target}... import'. "
        "Allowed: own _lib (from _lib... / from . ...), stdlib, third-party (numpy)."
    )


def _is_installed(top):
    try:
        return importlib.util.find_spec(top) is not None
    except (ImportError, AttributeError, ValueError):
        return False


def _check_top(label, ext_name, own_names, others, *, top, dotted, stmt):
    if not top or top in own_names or top == "_lib":
        return
    parts = dotted.split(".")
    if top in others or (len(parts) > 1 and parts[1] == "_lib"
                         and not _is_installed(top)):
        raise RuntimeError(_cross_msg(ext_name, top, stmt))


_WS = r"[ \t\f\v]"
_IMPORT_STMT = re.compile(
    rf"(?:^|[;\n\r:]){_WS}*(from|import){_WS}+([^\n;]*)")
_FROM_IMPORT = re.compile(r"\bimport\b")
_IDENT = re.compile(r"[A-Za-z_]\w*")
_PARENT_REL = re.compile(
    rf"\bfrom{_WS}*\.(?:{_WS}*\.)+")


def _forbidden_module(mod, own_names, others):
    # Strip an inline comment and the optional `as` alias before splitting.
    core = mod.split("#", 1)[0]
    core = re.split(r"\s+as\s+", core.strip(), maxsplit=1)[0]
    compact = re.sub(r"\s+", "", core)
    parts = compact.split(".")
    top = parts[0] if parts else ""
    if not top or top in own_names or top == "_lib":
        return False
    if top in others:
        return True
    return (len(parts) > 1 and parts[1] == "_lib"
            and not _is_installed(top))


def _scan_needs_ast(source, own_names, others):
    """True when the text may hold a forbidden or relative import.

    The lexical scan looks only at import statements; it is a fast reject
    for the AST walk. Ambiguous forms (parent-relative imports and any
    dotted `_lib` whose owner is not installed) return True and take the
    full AST path. Form-feed/vertical-tab whitespace and inline comments
    are handled so syntactically valid obfuscated imports cannot hide.
    """
    if "\\" in source:
        # Join implicit line continuations so an import split across lines
        # is scanned as one statement.
        source = source.replace("\\\r\n", " ").replace("\\\n", " ")
    if _PARENT_REL.search(source):
        return True
    for m in _IMPORT_STMT.finditer(source):
        kind, body = m.group(1), m.group(2)
        if kind == "from":
            parts = _FROM_IMPORT.split(body, 1)
            mod = parts[0].strip() if parts else ""
            if not mod or mod.startswith("."):
                continue
            if _forbidden_module(mod, own_names, others):
                return True
        else:
            clean = body.split("#", 1)[0]
            for part in clean.split(","):
                if _forbidden_module(part, own_names, others):
                    return True
    return False


_CACHE_DIRS_READY = set()


def _check_source(source, *, ext_name, own_names, known_extensions, label):
    others = set(known_extensions or ()) - set(own_names)
    # Fast lexical reject: when no import statement can name another
    # extension, a private `_lib` owner, or escape via '..', there is no
    # forbidden import for the AST walk to find. Anything ambiguous runs
    # the full AST check unchanged (security is not relaxed).
    if not _scan_needs_ast(source, own_names, others):
        return
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        raise RuntimeError(f"SyntaxError: {label}: {e}") from None
    # Direct stack walk of _fields avoids ast.walk's deque/iter_fields
    # generator overhead while visiting the same AST nodes.
    stack = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import):
            for a in node.names:
                _check_top(label, ext_name, own_names, others,
                           top=(a.name or "").split(".")[0],
                           dotted=a.name or "", stmt=f"import {a.name}")
            continue
        if isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                if node.level > 1:
                    raise RuntimeError(
                        f"ImportError: {label} in extension '{ext_name}' escapes "
                        f"its folder ('from ..', level {node.level}). "
                        "Relative imports must stay inside own Extension. "
                        "Cross-Extension reuse — only via depends + kernel alias."
                    )
                continue
            mod = node.module or ""
            _check_top(label, ext_name, own_names, others,
                       top=mod.split(".")[0], dotted=mod,
                       stmt=f"from {mod} import ...")
            continue
        for field in node._fields:
            val = getattr(node, field, None)
            if isinstance(val, ast.AST):
                stack.append(val)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, ast.AST):
                        stack.append(item)


def load_extension(kernel, ext_dir, override_metadata=None,
                   known_extensions=None, extension_manifest=None):
    ext_dir = Path(ext_dir)
    if not ext_dir.is_absolute():
        ext_dir = ext_dir.resolve()
    ext_name = ext_dir.name
    if extension_manifest is not None:
        em = extension_manifest
    else:
        manifest_path = ext_dir / f"{ext_name}.toml"
        em = load_extension_manifest(str(manifest_path))
    meta_section = em["name"]
    if meta_section not in kernel.metadata:
        kernel.metadata[meta_section] = {}
    kernel.metadata[meta_section].update(em["metadata"])
    if override_metadata:
        kernel.metadata[meta_section].update(override_metadata)
    if "_versions" not in kernel.metadata:
        kernel.metadata["_versions"] = {}
    kernel.metadata["_versions"][em["name"]] = em["version"]
    if not em["mods"]:
        return
    py_path = ext_dir / f"{ext_name}.py"
    if not py_path.exists():
        raise FileNotFoundError(f"Extension module not found: {py_path}")
    source = py_path.read_text(encoding="utf-8")
    own = {ext_name, em["name"]}
    known = set(known_extensions or ()) | own
    _check_source_cached(source, ext_name=em["name"], own_names=own,
                         known_extensions=known, label=py_path.name)
    lib_dir = ext_dir / "_lib"
    if lib_dir.is_dir():
        for f in sorted(lib_dir.rglob("*.py")):
            if "__pycache__" in f.parts:
                continue
            _check_source_cached(
                f.read_text(encoding="utf-8"), ext_name=em["name"],
                own_names=own, known_extensions=known,
                label=f"{ext_name}/_lib/{f.relative_to(lib_dir).as_posix()}")
    # Pre-purge _lib*: a stale `import _lib.x` from another context (dev-tree
    # test shims import Join's regular-package _lib directly) would otherwise
    # shadow this Extension's own _lib by name. Post-purge keeps it clean.
    for mod in [m for m in sys.modules if m == "_lib" or m.startswith("_lib.")]:
        del sys.modules[mod]
    added = str(ext_dir)
    # Hide competing regular `_lib` owners left on sys.path by foreign
    # contexts (a permanent ext-dir entry would win over this Extension's
    # own _lib by path order). Restored in finally. Namespace-only _lib
    # dirs merge harmlessly and are left alone.
    hidden = [p for p in sys.path
              if p != added and (Path(p) / "_lib" / "__init__.py").exists()]
    for p in hidden:
        sys.path.remove(p)
    sys.path.insert(0, added)
    try:
        ns: dict = {}
        exec(compile(source, str(py_path), "exec"), ns)  # noqa: S102 - builder assembly by design
    finally:
        try:
            sys.path.remove(added)
        except ValueError:
            pass
        for p in hidden:
            if p not in sys.path:
                sys.path.append(p)
        for mod in [m for m in sys.modules if m == "_lib" or m.startswith("_lib.")]:
            del sys.modules[mod]
    ext_public = ns.get("PUBLIC", {})
    if not ext_public:
        raise RuntimeError(f"{py_path.name} has no PUBLIC dict")
    for alias_name, mod_name in zip(em["alias"], em["mods"]):
        func = ext_public.get(mod_name)
        if func is None:
            continue
        kernel.register(alias_name, func, owner=em["name"])
        if alias_name in em["variables"]:
            kernel.variables.add(alias_name)
    setup_fn = ns.get("setup")
    if callable(setup_fn):
        setup_fn(kernel)


__all__ = ["Kernel", "load_extension"]
