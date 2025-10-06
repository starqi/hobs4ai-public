import json
import sys
import math
import hashlib
from typing import Any
import lancedb
from lancedb.db import DBConnection
from lancedb.table import Table
import pyarrow as pa
from sentence_transformers import SentenceTransformer

from ..util.constants import VECTORIZATION_MODEL

# Not much point in configuration
DB_PATH = './lancedb'
CLUSTERED_TABLE_NAME = 'clustered' # Should not have underscores
EXTRA_JSON_PATH = './data/extra.json'
CLUSTERS_JSON_PATH = './data/hfukt-clusters.json'
UNIFIED_TABLE_NAME = 'unified_corpus'
VECTOR_DIM = 768  # all-mpnet-base-v2 embedding dimension
GROUP_SIZE = 4  # Number of strings to group into a single document for clusters JSON

UNIFIED_SCHEMA = pa.schema([
    pa.field('content_hash', pa.string()),
    pa.field('text', pa.string()),
    pa.field('vector', pa.list_(pa.float32(), VECTOR_DIM)),
    pa.field('vector_computed', pa.bool_()),
    # Metadata
    pa.field('source', pa.string()),
    pa.field('cluster_id', pa.int32(), nullable=True),
    pa.field('group_id', pa.int32(), nullable=True)
])

def _load_json_file(file_path: str) -> Any:
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        return data
    except FileNotFoundError:
        print(f'Error: {file_path} not found.')
        sys.exit(1)
    except json.JSONDecodeError:
        print(f'Error: {file_path} is not valid JSON.')
        sys.exit(1)

def _load_extra_json() -> dict[str, list[str]]:
    print(f'Loading data from {EXTRA_JSON_PATH}')
    return _load_json_file(EXTRA_JSON_PATH)
        
def _load_clusters_json() -> list[list[str]]:
    print(f'Loading data from {CLUSTERS_JSON_PATH}')
    return _load_json_file(CLUSTERS_JSON_PATH)

def _generate_content_hash(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]

def _reindex(table: Table):
    table.create_fts_index('text', with_position=False, use_tantivy=False, replace=True)

def _ensure_table_exists(db: DBConnection, table_name: str, schema: pa.Schema) -> Table:
    if table_name not in db.table_names():
        print(f'Creating table \'{table_name}\'.')
        table = db.create_table(table_name, schema=schema)
        return table
    else:
        print(f'Re-using table \'{table_name}\', note not supporting schema changes right now.')
        table = db.open_table(table_name)
        return table

# 2 steps: First make data up to date, no updates required. Then only new data needs expensive vector computation.

# [Equal hashes] Ignoring equal hash problem at the moment because it's difficult for clusters or extras to have any equal content
# IIRC undefined behaviour from Lance docs

def _import_data_no_updates(table: Table, data: list[dict[str, Any]]):
    res = table.merge_insert('content_hash') \
        .when_not_matched_insert_all() \
        .when_not_matched_by_source_delete() \
        .execute(data) 
    print(f'import_data_no_updates into \'{table.name}\'.', res)

def _import_data_updates_only(table: Table, data: list[dict[str, Any]]):
    res = table.merge_insert('content_hash') \
        .when_matched_update_all() \
        .execute(data)
    print(f'import_data_updates_only into \'{table.name}\'.', res)

def _import_combined(vectorization_model: SentenceTransformer, table: Table):
    clusters = _load_clusters_json()

    print(f'Parsing {len(clusters)} clusters, grouping every {GROUP_SIZE} strings')

    docs: list[tuple[str, int, int]] = []
    for cluster_id, cluster in enumerate(clusters):
        len_cluster = len(cluster)

        for group_id, i in enumerate(range(0, len_cluster, GROUP_SIZE)):
            group = cluster[i:i + GROUP_SIZE]
            d = '\n'.join(group)
            if not d.strip():
                continue

            if group_id >= 1 and len(group) < GROUP_SIZE:
                popped_1, popped_2, popped_3 = docs.pop()
                combined = popped_1 + '\n' + d
                docs.append((combined, popped_2, popped_3))
            else:
                docs.append((d, cluster_id, group_id))

    docs_as_records = []
    for (d, cluster_id, group_id) in docs:
        content_hash = _generate_content_hash(d + ',' + str(cluster_id) + ',' + str(group_id))
        record = {
            'content_hash': content_hash,
            'text': d,
            'vector': [0.0] * VECTOR_DIM,
            'vector_computed': False,
            'source': CLUSTERED_TABLE_NAME,
            'cluster_id': cluster_id,
            'group_id': group_id
        }
        docs_as_records.append(record)

    extras = _load_extra_json()
    extras_as_records = []
    for key, items in extras.items():
        source = '_' + key
        print(f'Parsing \'{source}\' with {len(items)} items')

        for item in items:
            if not item.strip():
                continue
            content_hash = _generate_content_hash(item)
            record = {
                'content_hash': content_hash,
                'text': item,
                'vector': [0.0] * VECTOR_DIM,
                'vector_computed': False,
                'source': source,
                'cluster_id': None,
                'group_id': None
            }
            extras_as_records.append(record)

    combined_records = docs_as_records + extras_as_records
    _import_data_no_updates(table, combined_records)

    print('Computing vectors for new data')
    new_results = table.search() \
                       .select(['text', 'source', 'content_hash', 'cluster_id', 'group_id']) \
                       .where('vector_computed = false').to_pandas()
    new_results_with_vectors = []
    for _, row in new_results.iterrows():
        text = row['text']
        vector = vectorization_model.encode(text)
        # Crazy Lance spill error if we don't cast NaN to None, and yes NaN shows up for some reason...
        cluster_id = None if math.isnan(row['cluster_id']) else row['cluster_id']
        group_id = None if math.isnan(row['group_id']) else row['group_id']
        record = {
            'content_hash': row['content_hash'],
            'text': text,
            'vector': vector.tolist(),
            'vector_computed': True,
            'source': row['source'],
            'cluster_id': cluster_id,
            'group_id': group_id
        }
        new_results_with_vectors.append(record)
    print('Putting vectors into DB', len(new_results_with_vectors))
    _import_data_updates_only(table, new_results_with_vectors)

def _main():
    print(f'Loading sentence transformer model: {VECTORIZATION_MODEL}')
    vectorization_model = SentenceTransformer(VECTORIZATION_MODEL)
    print(f'Connecting to LanceDB at {DB_PATH}')
    db = lancedb.connect(DB_PATH)
    table = _ensure_table_exists(db, UNIFIED_TABLE_NAME, UNIFIED_SCHEMA)
    _import_combined(vectorization_model, table)
    _reindex(table)
    print('Done!')

if __name__ == '__main__':
    _main()
