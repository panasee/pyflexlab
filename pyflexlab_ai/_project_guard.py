"""One-use safeguards in the independent Agent Kernel, not an OS sandbox."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from threading import local
from uuid import uuid4

from ._database import output_database


def _path(value):
    return Path(os.path.abspath(os.fsdecode(value)))


def _version(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return (path.resolve(), info.st_dev, info.st_ino, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


class FileChanges:
    """The Agent must obtain chat consent before consuming a preview."""

    def __init__(self, project, shell, database=None):
        self.root = Path(project).resolve(strict=True)
        self.roots = {self.root}
        database = output_database() if database is None else Path(database).resolve(strict=True)
        if database is not None:
            if not database.is_dir():
                raise NotADirectoryError(database)
            self.roots.add(database)
        self._shell = shell
        self._pending = {}
        self._local = local()

    def _protected(self, path, *, ancestors=False):
        # Include links pointing into the project and entries within it.
        for p in (path, path.resolve()):
            if any(p.is_relative_to(root) or (ancestors and root.is_relative_to(p))
                   for root in self.roots):
                return True
        return False

    def preview(self, action, path, destination=None):
        """Describe one change before asking the operator. No file is changed."""
        if action not in ("modify", "delete", "move") or (action == "move") != (destination is not None):
            raise ValueError("Use modify/delete with a path or move with both paths")
        paths = (_path(path),) if destination is None else (_path(path), _path(destination))
        if not any(self._protected(p) for p in paths):
            raise ValueError("Expected a project or database file")
        for p in paths:
            if (any(root.is_relative_to(p) for root in self.roots) or p.resolve() != p
                    or (p.is_dir() and (action != "delete" or any(p.iterdir())))):
                raise ValueError("Select individual files or an empty subdirectory, without links")
        versions = tuple(map(_version, paths))
        if versions[0] is None:
            raise FileNotFoundError(paths[0])
        key = uuid4().hex
        self._pending[key] = self._shell.execution_count, (action, paths, versions)
        return dict(id=key, action=action, path=str(paths[0]),
                    destination=str(paths[1]) if destination is not None else None,
                    replaces_existing=destination is not None and versions[1] is not None)

    @contextmanager
    def confirmed(self, request_id, *, user_approved):
        """Consume one preview after the Agent has obtained explicit user consent."""
        if request_id not in self._pending:
            raise PermissionError("Explicit approval and an unused preview are required")
        if getattr(self._local, "permit", None):
            raise PermissionError("Use one approval at a time")
        cell, permit = self._pending.pop(request_id)
        if user_approved is not True or self._shell.execution_count == cell:
            raise PermissionError("Ask in chat and confirm the change in a separate cell")
        self._local.permit = permit
        try:
            yield
        finally:
            self._local.permit = None

    def _require(self, action, *paths, consume=True):
        permit = getattr(self._local, "permit", None)
        if not permit or permit[:2] != (action, paths):
            raise PermissionError(f"Ask the user before {action}: {paths[0]}. Use file_changes.preview().")
        if consume:
            self._local.permit = None
        if tuple(map(_version, paths)) != permit[2]:
            raise PermissionError("File changed since preview. Review it and ask again.")

    def audit(self, event, args):
        if event == "pyflexlab.del_proj":
            raise PermissionError("Project removal and index changes require the operator")
        if event == "open":
            name, _, flags = args
            if isinstance(name, int) or not flags & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_APPEND):
                return
            if flags & os.O_EXCL and flags & os.O_CREAT:
                return  # Exclusive creation cannot overwrite an existing file.
            path = _path(name)
            if os.path.lexists(path) and self._protected(path):
                self._require("modify", path)
        elif event in ("os.truncate", "os.utime", "os.chmod"):
            if isinstance(args[0], int):
                raise PermissionError("Use a named path for file changes")
            path = _path(args[0])
            if os.path.lexists(path) and self._protected(path):
                self._require("modify", path)
        elif event in ("os.remove", "os.rmdir", "shutil.rmtree", "os.rename", "shutil.move"):
            moving = event in ("os.rename", "shutil.move")
            descriptors = args[2:] if moving else args[1:]
            if any(fd not in (-1, None) for fd in descriptors):
                raise PermissionError("Cannot verify descriptor-relative removal in Agent Kernel")
            path = _path(args[0])
            if moving:
                dest = _path(args[1])
                if self._protected(path, ancestors=True) or (
                        os.path.lexists(dest) and self._protected(dest, ancestors=True)):
                    # shutil.move audits before the underlying os.rename.
                    self._require("move", path, dest, consume=event == "os.rename")
            elif self._protected(path, ancestors=True):
                if event == "shutil.rmtree":
                    raise PermissionError("Review and confirm each project file before deletion")
                self._require("delete", path)


def protect_project(project, database=None):
    from IPython import get_ipython

    changes = FileChanges(project, get_ipython(), database)
    sys.addaudithook(changes.audit)
    return changes
