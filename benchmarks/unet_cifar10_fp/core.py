"""Dependency-free identities, persistence, locking, and Euler sampling."""
import contextlib
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')
    os.replace(temp, path)


def implementation_hash():
    root = Path(__file__).parent
    return digest({name: file_hash(root / name) for name in ('core.py', 'baseline.py', 'evaluation.py')})


def require_same(path, value):
    path = Path(path)
    if path.exists() and read(path) != value:
        raise ValueError(f'Identity changed: {path}. Keep the original setup or use a new workdir.')
    write(path, value)


@contextlib.contextmanager
def run_lock(root):
    import fcntl
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.run.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another stage is writing this workdir. Wait for it to finish.') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def euler(velocity, x, steps):
    if steps <= 0:
        raise ValueError('steps must be positive')
    dt = 1.0 / steps
    for k in range(steps):
        x = x + dt * velocity(x, k * dt)
    return x


def batches(count, batch):
    return [(start, min(count, start + batch)) for start in range(0, count, batch)]


def validate_record(root, record, identity, start, end):
    if record.get('identity') != identity or record.get('start') != start or record.get('end') != end:
        raise ValueError(f'Incompatible batch record at {start}')
    expected = {f'images/{i:06d}.png' for i in range(start, end)} | {f'endpoints/{start:06d}.pt'}
    if set(record.get('files', {})) != expected:
        raise ValueError(f'Incomplete batch manifest at {start}')
    for name, checksum in record['files'].items():
        path = Path(root) / name
        if not path.is_file() or file_hash(path) != checksum:
            raise ValueError(f'Missing/corrupt committed output: {path}')
