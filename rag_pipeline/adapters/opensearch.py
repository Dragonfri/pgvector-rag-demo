"""OpenSearch HTTP adapter: filtered BM25 + kNN, application-side RRF."""
import base64
from contextlib import nullcontext
import json
import math
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class SearchUnavailable(RuntimeError):
    pass


class OpenSearchHTTP:
    def __init__(self, url, *, username='', password='', timeout=15):
        parsed = urlsplit(url)
        if parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username:
            raise ValueError('RAG_OPENSEARCH_URL must be an HTTP(S) endpoint without embedded credentials')
        self.url = url.rstrip('/')
        self.timeout = timeout
        self.authorization = ('Basic ' + base64.b64encode(f'{username}:{password}'.encode()).decode()) if username else None

    def request(self, method, path, *, body=None, missing_ok=False):
        raw = body.encode() if isinstance(body, str) else (json.dumps(body, allow_nan=False).encode() if body is not None else None)
        headers = {'Content-Type': 'application/x-ndjson' if isinstance(body, str) else 'application/json'}
        if self.authorization:
            headers['Authorization'] = self.authorization
        try:
            with urlopen(Request(self.url + path, data=raw, headers=headers, method=method), timeout=self.timeout) as response:
                content = response.read()
                return json.loads(content) if content else {}
        except HTTPError as exc:
            if missing_ok and exc.code == 404:
                return None
            raise SearchUnavailable(f'OpenSearch request failed (HTTP {exc.code})') from None
        except (URLError, TimeoutError, OSError) as exc:
            raise SearchUnavailable('OpenSearch is unavailable') from None


class OpenSearchIndex:
    def __init__(self, client, *, index_name='rag-chunks-v1', dimensions=1536):
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]*', index_name):
            raise ValueError('Invalid OpenSearch index name')
        self.client, self.index_name, self.dimensions = client, index_name, dimensions

    def ensure_index(self):
        mapping = self.client.request('GET', f'/{self.index_name}/_mapping', missing_ok=True)
        if mapping is not None:
            try:
                actual = mapping[self.index_name]['mappings']['properties']['embedding']['dimension']
            except (KeyError, TypeError):
                raise ValueError('Existing OpenSearch index has no compatible embedding mapping') from None
            if actual != self.dimensions:
                raise ValueError('Existing OpenSearch index embedding dimension mismatch')
            return
        properties = {key: {'type': 'keyword'} for key in
                      ('chunk_id', 'document_id', 'scope_id', 'source_type', 'source_id', 'chunk_type', 'asset_filename')}
        properties.update({key: {'type': 'text'} for key in ('content', 'embedding_text', 'document_title')})
        properties.update({key: {'type': 'integer'} for key in ('chunk_index', 'page', 'image_index', 'version')})
        properties.update({key: {'type': 'object', 'enabled': False} for key in ('document_metadata', 'chunk_metadata')})
        properties['embedding'] = {'type': 'knn_vector', 'dimension': self.dimensions,
                                   'method': {'name': 'hnsw', 'engine': 'lucene', 'space_type': 'cosinesimil'}}
        try:
            self.client.request('PUT', f'/{self.index_name}', body={
                'settings': {'index': {'knn': True, 'number_of_shards': 1, 'number_of_replicas': 0}},
                'mappings': {'dynamic': 'strict', 'properties': properties}})
        except SearchUnavailable:
            # A second worker may have created the index concurrently. Validate it.
            mapping = self.client.request('GET', f'/{self.index_name}/_mapping')
            actual = mapping[self.index_name]['mappings']['properties']['embedding']['dimension']
            if actual != self.dimensions:
                raise ValueError('Existing OpenSearch index embedding dimension mismatch')

    def _validate_vector(self, vector):
        if len(vector) != self.dimensions or not all(math.isfinite(float(v)) for v in vector):
            raise ValueError('Embedding does not match OpenSearch dimensions or contains nonfinite values')

    def index_chunks(self, chunks):
        lines = []
        for chunk in chunks:
            source = dict(chunk)
            self._validate_vector(source['embedding'])
            chunk_id = f"{source['document_id']}:{source['chunk_index']}"
            source['chunk_id'] = chunk_id
            lines.extend((json.dumps({'index': {'_index': self.index_name, '_id': chunk_id}}),
                          json.dumps(source, ensure_ascii=False, allow_nan=False)))
        if not lines:
            return
        result = self.client.request('POST', '/_bulk?refresh=wait_for', body='\n'.join(lines) + '\n')
        if result.get('errors'):
            raise SearchUnavailable('OpenSearch rejected one or more chunks')

    def retrieve(self, scope_id, query_embedding, candidate_limit, *, query=''):
        self._validate_vector(query_embedding)
        filters = {'term': {'scope_id': scope_id}}
        common = {'size': candidate_limit, '_source': {'excludes': ['embedding', 'scope_id']}}
        keyword = self.client.request('POST', f'/{self.index_name}/_search', body={**common, 'query': {
            'bool': {'filter': [filters], 'must': [{'multi_match': {
                'query': query, 'fields': ['content', 'embedding_text', 'document_title']}}]}}})
        vector = self.client.request('POST', f'/{self.index_name}/_search', body={**common, 'query': {
            'knn': {'embedding': {'vector': list(query_embedding), 'k': candidate_limit, 'filter': filters}}}})
        scores, sources = {}, {}
        for response in (keyword, vector):
            if response.get('timed_out') or response.get('_shards', {}).get('failed', 0):
                raise SearchUnavailable('OpenSearch returned incomplete search results')
            for rank, hit in enumerate(response.get('hits', {}).get('hits', []), 1):
                key = hit['_id']
                scores[key] = scores.get(key, 0) + 1 / (60 + rank)
                sources[key] = dict(hit['_source'])
        ordered = sorted(scores, key=lambda key: (-scores[key], key))[:candidate_limit]
        return tuple({**sources[key], 'similarity': scores[key]} for key in ordered)

    def index_document(self, document_id, scope_id, *, guard=None):
        from db.rag import get_index_chunks
        chunks = get_index_chunks(document_id, scope_id)
        # Bound the bulk payload instead of sending an entire large document at once.
        for offset in range(0, len(chunks), 100):
            with guard() if guard else nullcontext():
                self.index_chunks(chunks[offset:offset + 100])


def build_opensearch_index():
    return OpenSearchIndex(OpenSearchHTTP(os.getenv('RAG_OPENSEARCH_URL', 'http://127.0.0.1:19200'),
        username=os.getenv('RAG_OPENSEARCH_USERNAME', ''), password=os.getenv('RAG_OPENSEARCH_PASSWORD', '')),
        index_name=os.getenv('RAG_OPENSEARCH_INDEX', 'rag-chunks-v1'))
