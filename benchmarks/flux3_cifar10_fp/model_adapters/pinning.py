"""Pin and download model dependencies without constructing GPU models."""
import json
from pathlib import Path


def resolve_lock(spec):
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    repo = spec['repo_id']
    sha = api.model_info(repo).sha
    components = {}
    if spec['adapter'] == 'flux3_modular':
        from diffusers import ModularPipeline
        template = ModularPipeline.from_pretrained(repo, revision=sha)
        for name in template.pretrained_component_names:
            field = template.get_component_spec(name)
            source = field.pretrained_model_name_or_path or repo
            revision = sha if source == repo else api.model_info(source, revision=field.revision).sha
            components[name] = {'repo': source, 'revision': revision, 'subfolder': field.subfolder}
    else:
        index = json.loads(Path(hf_hub_download(repo, 'model_index.json', revision=sha)).read_text())
        for name, value in index.items():
            if not name.startswith('_') and isinstance(value, list) and len(value) == 2 and value[0]:
                components[name] = {'repo': repo, 'revision': sha, 'subfolder': name}
        if spec['backbone'] not in components:
            raise ValueError('Model index lacks the configured backbone; supply an appropriate adapter/profile')
    return {'model_id': repo, 'model_revision': sha, 'components': components}


def download_lock(lock):
    from huggingface_hub import snapshot_download
    sources = {}
    for c in lock['components'].values():
        sources.setdefault((c['repo'], c['revision']), set()).add(c['subfolder'])
    for (repo, sha), prefixes in sources.items():
        patterns = {'*.json'}
        if None in prefixes or '' in prefixes:
            patterns.add('*')
        else:
            patterns.update(f'{p}/*' for p in prefixes)
        snapshot_download(repo, revision=sha, allow_patterns=sorted(patterns),
                          ignore_patterns=['variants/*', 'assets/*', '*.jpg', '*.png', '*.md'])
