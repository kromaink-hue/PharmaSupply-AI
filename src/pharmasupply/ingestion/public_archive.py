"""Cache HTTP conditionnel et objets immuables pour les collectes publiques."""
import hashlib
import json
import os
import uuid
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def utcnow():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Archive:
    def __init__(self, folder, session=None):
        self.folder = Path(folder); (self.folder/'objects').mkdir(parents=True, exist_ok=True)
        (self.folder/'refs').mkdir(exist_ok=True)
        self.session = session or requests.Session()
        if session is None:
            retry = Retry(total=2, backoff_factor=1, status_forcelist=[429,500,502,503,504])
            self.session.mount('https://', HTTPAdapter(max_retries=retry))

    def fetch(self, url, params=None, limit=150_000_000):
        identity = json.dumps([url, params or {}], sort_keys=True)
        ref = self.folder/'refs'/(hashlib.sha256(identity.encode()).hexdigest()+'.json')
        previous = json.loads(ref.read_text(encoding='utf-8')) if ref.exists() else None
        headers = {}
        if previous and Path(previous['file']).exists():
            if previous.get('etag'): headers['If-None-Match'] = previous['etag']
            if previous.get('last_modified_http'): headers['If-Modified-Since'] = previous['last_modified_http']
        with self.session.get(url, params=params, headers=headers, timeout=(15,90), stream=True) as response:
            if response.status_code == 304 and previous and Path(previous['file']).exists():
                previous['checked_at'] = utcnow(); previous['changed'] = False
                atomic_json(ref, previous)
                return Path(previous['file']), previous
            response.raise_for_status()
            if not response.url.startswith('https://'):
                raise ValueError('Source publique sans HTTPS')
            temp = self.folder/'objects'/(uuid.uuid4().hex+'.tmp')
            h, count = hashlib.sha256(), 0
            try:
                with temp.open('wb') as stream:
                    for chunk in response.iter_content(262144):
                        count += len(chunk)
                        if count > limit: raise ValueError('Réponse publique trop volumineuse')
                        h.update(chunk); stream.write(chunk)
                sha = h.hexdigest(); target = self.folder/'objects'/sha
                changed = previous is None or previous['sha256'] != sha
                if target.exists(): temp.unlink()
                else: os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
            meta = {'url': response.url, 'sha256': sha, 'file': str(target.resolve()),
                'bytes': count, 'first_seen': previous['first_seen'] if not changed else utcnow(),
                'checked_at': utcnow(), 'etag': response.headers.get('ETag'),
                'last_modified_http': response.headers.get('Last-Modified'), 'changed': changed}
        atomic_json(ref, meta)
        return target, meta

    def json(self, url, params=None):
        path, proof = self.fetch(url, params, limit=20_000_000)
        return json.loads(path.read_text(encoding='utf-8-sig')), proof
