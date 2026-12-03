import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile


def digest(data):
    if isinstance(data, Path):
        data = data.read_bytes()
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    """Publish only complete files, including a selection made after confirmation."""
    if not isinstance(data, bytes):
        data = data.encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def save(path, value):
    write(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read(path):
    return json.loads(path.read_text())


def module_at(path, origin=None):
    path = Path(path).resolve()
    source_dir = Path(origin or path).absolute().parent
    package_root = source_dir
    package = []
    while (package_root / "__init__.py").is_file():
        package.insert(0, package_root.name)
        package_root = package_root.parent
    name = ".".join([*package, "_ttir_input_" + digest(str(path))[:16]])
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    search = [str(source_dir), str(package_root)]
    sys.path[:0] = search
    try:
        spec.loader.exec_module(module)
    finally:
        for item in search:
            sys.path.remove(item)
    return module
