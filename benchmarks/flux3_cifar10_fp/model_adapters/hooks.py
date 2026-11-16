"""Explicit experiment extension points, fingerprinted into immutable plans."""
import hashlib
import importlib
import importlib.util
from pathlib import Path


def extension_spec(module=None, options=None):
    if options is not None and not isinstance(options, dict):
        raise ValueError('Extension options must be a JSON object')
    if not module:
        if options:
            raise ValueError('Extension options require --extension')
        return None
    found = importlib.util.find_spec(module)
    if found is None or not found.origin or not found.origin.endswith('.py'):
        raise ValueError('Extension must resolve to a local Python source module')
    path = Path(found.origin)
    return {'module': module, 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'options': options or {}}


class Hooks:
    def __init__(self, config, workdir, lock):
        spec = config['experiment']['extension']
        self.module = None
        self.context = {'model_spec': config['model'], 'plan': config,
                        'model_lock': lock, 'workdir': str(workdir), 'options': {}}
        if spec:
            current = extension_spec(spec['module'], spec['options'])
            if current != spec:
                raise ValueError('Extension source changed; use a new workdir')
            self.module = importlib.import_module(spec['module'])
            self.context['options'] = spec['options']

    def call(self, name, *args):
        function = getattr(self.module, name, None) if self.module else None
        return function(self.context, *args) if function else None
