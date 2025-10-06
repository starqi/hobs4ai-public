import argparse
from dataclasses import dataclass
import os
import sys
import numpy
import datetime
import math
from typing import Any, Final, cast
from sentence_transformers import SentenceTransformer
from lancedb.table import Table
import lancedb
import pyarrow as pa
from lancedb.db import DBConnection
from lancedb.rerankers import RRFReranker, CrossEncoderReranker
import pandas as pd
from ..util.reddit_types import RedditEntry, RedditFeed
from ..util.constants import CROSS_ENCODER_MODEL, VECTORIZATION_MODEL
from ..util.nltk import remove_stopwords
from ..util.utils import get_device_name

device_name = get_device_name()
print(f'Using device: {device_name}')

TIMESTAMP_TABLE_NAME = 'timestamps'
MAIN_TABLE_NAME = 'unified_corpus'
REDDIT_FEEDS_TABLE_NAME = 'reddit_feeds'

LAST_REDDIT_FETCH_KEY = 'last_reddit_fetch'
LAST_SENT_KEY_PREFIX = 'last_sent.'
LAST_RAN_KEY_PREFIX = 'last_ran.'

SAMPLE_LIMIT = 3
RRF_K = 60

# https://pandas.pydata.org/docs/user_guide/options.html
# Don't care about ugly line wrapped terminal formatting, *just display everything*, will have long str or vector truncation,
# but we will undo that as well for search mode
pd.set_option('display.width', 10000)
pd.set_option('display.max_columns', 10000)
pd.set_option('display.max_colwidth', 50)

@dataclass
class MyDBConn:
    main_table: Table
    timestamps_table: Table
    reddit_feeds_table: Table
    conn: DBConnection

##################################################
# For this project, if tables are updated, just fix them here

def _do_manual_migrations(conn: DBConnection):  # pyright: ignore[reportUnusedParameter]
    #conn.drop_table(REDDIT_FEEDS_TABLE_NAME)
    ...

def _do_manual_migrations2(db: MyDBConn):  # pyright: ignore[reportUnusedParameter]
    #db.reddit_feeds_table.update(None, {'sent_channels': 'Anustart.ai'})
    # Uncomment to re-respond to messages again
    #now = standard_now()
    #_delete_timestamp(db, 'last_checked')
    #set_last_ran_timestamp(db, 'GingerIsJustATypoFor.infantry2-v2', now - datetime.timedelta(hours=1))
    #set_last_ran_timestamp(db, 'GingerIsJustATypoFor.ai', now)
    #set_last_ran_timestamp(db, 'GingerIsJustATypoFor.general', now)
    #set_last_ran_timestamp(db, 'Hobstradamus Battleground.ai', now)
    #set_last_ran_timestamp(db, 'Hobstradamus Battleground.general', now)
    ...

##################################################

def connect(db_path: str) -> MyDBConn:
    """
    Returns connection and the main data table 
    """
    if not os.path.exists(db_path):
        raise Exception(f'Error: Database not found at {db_path}')
    conn = lancedb.connect(db_path)
    _do_manual_migrations(conn)
    tables = conn.table_names()
    if not tables:
        raise Exception(f'No tables found in database at {db_path}, must populate first')
    print(f'Database: {db_path}')
    print(f'Tables: {", ".join(tables)}')
    print()
    if MAIN_TABLE_NAME not in tables:
        raise Exception(f'Error: Table {MAIN_TABLE_NAME} not found.')
    main_table = conn.open_table(MAIN_TABLE_NAME)
    ts_table = _ensure_timestamps_table(conn)
    reddit_feeds_table = _ensure_reddit_feeds_table(conn)
    result = MyDBConn(main_table, ts_table, reddit_feeds_table, conn)
    _do_manual_migrations2(result)
    return result

def search_lancedb_rrf(
    vectorization_model: SentenceTransformer,
    table: Table,
    search_query_: str,
    search_limit: int) -> pd.DataFrame | None:

    search_query: str | None = remove_stopwords(search_query_)
    print('[Lance query after stop words]', search_query)
    if search_query is None:
        return None

    query_vector = vectorization_model.encode(search_query)
    
    max_rrf = 2.0 / (RRF_K + 1)
    min_rrf = 1.0 / (RRF_K + search_limit) # Shows up due to only 1/2 rankings, at last place
    diff_rrf = max_rrf - min_rrf
    display_columns = ['text', 'source']
    results = table.search(query_type='hybrid') \
        .vector(query_vector) # pyright: ignore[reportArgumentType]
    results = results.text(search_query) \
        .select(display_columns) \
        .metric('cosine') \
        .rerank(reranker=RRFReranker(RRF_K, 'all')) \
        .limit(search_limit) \
        .to_pandas()
    
    if len(results) > 0:
        if '_relevance_score' not in results.columns:
            print('Error: _relevance_score column not found')
            sys.exit(1)
        relevance_score = results['_relevance_score']
        results['relevance_pct'] = ((relevance_score - min_rrf) / diff_rrf).round(2)
        
    return results

# TODO (Optional) Broken -- not supported to search by vector, and also re-rank 
def search_lancedb_semantic_BROKEN(
    vectorization_model: SentenceTransformer,
    table: Table,
    search_query: str,
    search_limit: int) -> pd.DataFrame:

    query_vector = vectorization_model.encode(search_query)
    
    display_columns = ['text', 'source']
    results = table.search(query_type='vector') \
        .vector(query_vector) # pyright: ignore[reportArgumentType]
    results = results.text(search_query) \
        .select(display_columns) \
        .metric('cosine') \
        .rerank(CrossEncoderReranker(CROSS_ENCODER_MODEL, device=device_name, return_score='all', trust_remote_code=False)) \
        .limit(search_limit) \
        .to_pandas()
    
    return results

class CustomHybridReranker(CrossEncoderReranker):

    # Emulates the similarity.py bi * cross idea, see similarity.py
    @staticmethod
    def get_hybrid_score(
        _vector_search_reverse_percentile: float | None,
        cross_encoder_score: float,
        _fts_search_percentile: float | None) -> float:
        # None type arguments can be None or NaN if it was exclusively the other score that made this entry show up in the search.

        #print('DEBUG get_hybrid_score', _vector_search_reverse_percentile, cross_encoder_score, _fts_search_percentile)

        vector_search_reverse_percentile = 1.0 if _vector_search_reverse_percentile is None or math.isnan(_vector_search_reverse_percentile) \
            else _vector_search_reverse_percentile
        #fts_search_percentile = 0.0 if _fts_search_percentile is None or math.isnan(_fts_search_percentile) \
        #    else _fts_search_percentile
        vector_search_percentile = 1.0 - vector_search_reverse_percentile
        #average_percentile = (vector_search_percentile + fts_search_percentile) * 0.5
        return cross_encoder_score * vector_search_percentile

    def __init__(self):
        # Note using default col name 'text'
        super().__init__(device=device_name, trust_remote_code=False, return_score='all', model_name=CROSS_ENCODER_MODEL)

    def rerank_hybrid(  # pyright: ignore[reportImplicitOverride]
        self,
        query: str,
        vector_results: pa.Table,
        fts_results: pa.Table,
    ) -> Any:
        # Should be called once per query, tested this

        #print('\nDEBUG vector_results', vector_results)
        #print('\nDEBUG fts_results', fts_results)

        vector_results_dict = {row["_rowid"]: row['_distance'] for row in vector_results.to_pylist()}
        fts_results_dict = {row["_rowid"]: row['_score'] for row in fts_results.to_pylist()}

        ##################################################
        # 1) There are shenanigans in this impl which will put _score of 1 of vector/FTS onto another, completely confusing ,
        # remember the original _distance, _score before calling. 
        # 2) Debugging will reveal _distance/_score to be percentiles.
        ##################################################
        results: pa.Table = super().rerank_hybrid(query, vector_results, fts_results)
        #print('\nDEBUG rerank_hybrid', results)

        # Lance built-in for cross-encoder score, never NaN because calculated after results are gathered
        relevance_scores_pylist = results['_relevance_score'].to_pylist()
        rowid_pylist = results['_rowid'].to_pylist()

        hybrid_scores = [CustomHybridReranker.get_hybrid_score(
            vector_results_dict.get(rowid), # Fetch might return None if existence is not due to vector match but FTS match
            cast(float, relevance_scores_pylist[i]),
            fts_results_dict.get(rowid)) for i, rowid in enumerate(rowid_pylist)]
        results = results.append_column('_my_hybrid_score', pa.array(hybrid_scores, type=pa.float32()))
        results = results.drop_columns(['_score', '_distance']) # Drop confusing columns, use DEBUG statements to check
        results = results.sort_by(
            [('_my_hybrid_score', 'descending')]
        )
        return results

def search_lancedb_hybrid(
    vectorization_model: SentenceTransformer,
    table: Table,
    search_query_: str,
    search_limit: int
    ) -> pd.DataFrame | None:

    """The real search method we want to use."""

    query_vector = vectorization_model.encode(search_query_) # NO STOP WORDS REMOVED FOR VECTOR
    fts_query: str | None = remove_stopwords(search_query_)

    print('[Lance query after stop words]', fts_query)
    if fts_query is None:
        return None
    
    display_columns = ['text', 'source']
    results = table.search(query_type='hybrid') \
        .vector(query_vector) # pyright: ignore[reportArgumentType]
    results = results.text(fts_query) \
        .select(display_columns) \
        .metric('cosine') \
        .rerank(reranker=CustomHybridReranker()) \
        .limit(search_limit) \
        .to_pandas()
    
    if len(results) > 0:
        # Note by observation, _relevance_score is the col name convention, and 0-1 is the normalized score (sigmoid'd)
        if '_relevance_score' not in results.columns:
            print('Unexpected: _relevance_score column not found')
            sys.exit(1)
        
    return results

def view_and_print(
    db: MyDBConn,
    search_query: str | None = None,
    search_limit: int = 10,
    show_all: bool | None = False):

    vectorization_model = SentenceTransformer(VECTORIZATION_MODEL)
    if search_query:
        results = search_lancedb_hybrid(vectorization_model, db.main_table, search_query, search_limit)
        print(f'\nSEARCH RESULTS for \'{search_query}\' (top {search_limit}):')
        if results is not None and len(results) > 0:
            if show_all:
                with pd.option_context('display.max_colwidth', None):
                    print(results)
            else:
                print(results)
        else:
            print('No results')
    else:
        print_table(db.reddit_feeds_table, True)
        print_table(db.timestamps_table, True)

        print(f'\nMain table schema:')
        print_table(db.main_table, False)
        
        total_rows = db.main_table.count_rows()
        print(f'\nTotal main table row count: {total_rows}')
        
        print('\nSource distribution:')
        source_counts: pd.DataFrame = db.main_table.search().select(['source']).to_pandas()
        source_distribution = source_counts['source'].value_counts() # Group by, then count
        print(source_distribution)
        
        print(f'\nMain table data sample (first {SAMPLE_LIMIT} rows):')
        df = db.main_table.to_pandas().head(SAMPLE_LIMIT)
        print(df)

def print_table(table: Table, include_rows: bool):
    print(f'{table.name}:')
    for field in table.schema:
        print(f"  - {field.name}: {field.type}, {'null' if field.nullable else 'non-null'}")
    print()
    if include_rows:
        print(table.to_pandas())
        print()

def get_last_reddit_fetch_timestamp(db: MyDBConn) -> datetime.datetime | None:
    return _get_timestamp(db, LAST_REDDIT_FETCH_KEY)

def set_last_reddit_fetch_timestamp(db: MyDBConn, timestamp: datetime.datetime):
    _set_timestamp(db, LAST_REDDIT_FETCH_KEY, timestamp)

def delete_last_reddit_fetch_timestamp(db: MyDBConn):
    _delete_timestamp(db, LAST_REDDIT_FETCH_KEY)

def get_last_sent_timestamp(db: MyDBConn, channel_key: str) -> datetime.datetime | None:
    key = LAST_SENT_KEY_PREFIX + channel_key
    return _get_timestamp(db, key)

def set_last_sent_timestamp(db: MyDBConn, channel_key: str, timestamp: datetime.datetime):
    key = LAST_SENT_KEY_PREFIX + channel_key
    _set_timestamp(db, key, timestamp)

def get_last_ran_timestamp(db: MyDBConn, channel_key: str) -> datetime.datetime | None:
    key = LAST_RAN_KEY_PREFIX + channel_key
    return _get_timestamp(db, key)

def set_last_ran_timestamp(db: MyDBConn, channel_key: str, timestamp: datetime.datetime):
    key = LAST_RAN_KEY_PREFIX + channel_key
    _set_timestamp(db, key, timestamp)

def get_subreddit_rows(db: MyDBConn, subreddit: str) -> RedditFeed | None:
    table = db.reddit_feeds_table
    df: pd.DataFrame = table.search().where(f"subreddit = '{subreddit}'").to_pandas()
    if len(df) == 0:
        return None
    return RedditFeed([RedditEntry(row['title'], row['url'], row['response']) for _, row in df.iterrows()])

def reset_subreddit_rows(db: MyDBConn, subreddit: str, feed: RedditFeed | None):
    table = db.reddit_feeds_table
    table.delete(f"subreddit = '{subreddit}'")

    if feed is None or len(feed.entries) <= 0:
        return

    titles = [entry.title for entry in feed.entries]
    urls = [entry.url for entry in feed.entries]
    responses = [None] * len(feed.entries)
    subreddits = [subreddit] * len(feed.entries)
    sent_channels = [[]] * len(feed.entries)

    batch = pa.table({'subreddit': subreddits, 'title': titles, 'url': urls, 'response': responses, 'sent_channels': sent_channels})
    table.add(batch)

def mark_url_with_response(db: MyDBConn, subreddit: str, url: str, response: str | None):
    table = db.reddit_feeds_table
    result = table.update(f"subreddit = '{subreddit}' and url = '{url}'", {'response': response})
    if result.rows_updated <= 0:
        print('Unexpected: No rows updated in mark_url_with_response', subreddit, url)

def get_sent_channels(db: MyDBConn, subreddit: str, url: str) -> list[str] | None:
    table = db.reddit_feeds_table
    df: pd.DataFrame = table.search().where(f"subreddit = '{subreddit}' and url = '{url}'").to_pandas()
    if len(df) == 0:
        return None
    sent_channels: numpy.ndarray = df.iloc[0]['sent_channels']  # pyright: ignore[reportMissingTypeArgument]
    if len(sent_channels.shape) != 1: 
        print('Unexpected: sent_channels shape is not a 1D ndarray', sent_channels)
        return None
    return sent_channels.tolist()

def add_sent_channel(db: MyDBConn, subreddit: str, url: str, channel_key: str):
    current_channels = get_sent_channels(db, subreddit, url)
    if current_channels is None:
        print(f'Warning: {subreddit}, {url} does not exist, cannot add {channel_key} to sent channels')
        return
    if channel_key not in current_channels:
        new_channels = current_channels + [channel_key]
        table = db.reddit_feeds_table
        result = table.update(f"subreddit = '{subreddit}' and url = '{url}'", {'sent_channels': new_channels})
        if result.rows_updated <= 0:
            print('Unexpected: No rows updated in add_sent_channel', subreddit, url)

def _ensure_timestamps_table(db: DBConnection):
    if TIMESTAMP_TABLE_NAME not in db.table_names():
        print(f'Creating {TIMESTAMP_TABLE_NAME} table for the first time')
        schema = pa.schema([
            pa.field('key', pa.string(), nullable=False),
            pa.field('timestamp', pa.timestamp('us'), nullable=False)
        ])
        return db.create_table(TIMESTAMP_TABLE_NAME, schema=schema)
    else:
        return db.open_table(TIMESTAMP_TABLE_NAME)

def _get_timestamp(db: MyDBConn, key: str) -> datetime.datetime | None:
    table = db.timestamps_table
    df: pd.DataFrame = table.search().where(f"key = '{key}'").to_pandas()
    if len(df) == 0:
        return None
    ts = df.iloc[0]['timestamp']
    if pd.isnull(ts):
        return None
    if isinstance(ts, pd.Timestamp):
        return ts.to_pydatetime()
    else:
        print(f'Unexpected: Could not convert read {key} timestamp, returning None.', ts)
        return None

def _set_timestamp(db: MyDBConn, key: str, timestamp: datetime.datetime):
    # Only work with local datetimes implicit zone UTC, everywhere
    table = db.timestamps_table
    table.delete(f"key = '{key}'")
    batch = pa.table({'key': [key], 'timestamp': [timestamp]})
    table.add(batch)

def _delete_timestamp(db: MyDBConn, key: str):
    table = db.timestamps_table
    table.delete(f"key = '{key}'")

def _ensure_reddit_feeds_table(db: DBConnection):
    if REDDIT_FEEDS_TABLE_NAME not in db.table_names():
        print(f'Creating {REDDIT_FEEDS_TABLE_NAME} table for the first time')
        # Key = subreddit, URL
        schema = pa.schema([
            pa.field('subreddit', pa.string(), nullable=False),
            pa.field('title', pa.string(), nullable=False),
            pa.field('url', pa.string(), nullable=False),
            pa.field('response', pa.string(), nullable=True),
            pa.field('sent_channels', pa.list_(pa.string()), nullable=False)
        ])
        return db.create_table(REDDIT_FEEDS_TABLE_NAME, schema=schema)
    else:
        return db.open_table(REDDIT_FEEDS_TABLE_NAME)

def main():
    parser = argparse.ArgumentParser(description='View LanceDB database contents')
    parser.add_argument('--db', type=str, default='./lancedb', help='Path to LanceDB database')
    parser.add_argument('--search', type=str, help='String for search')
    parser.add_argument('--search-limit', type=int, default=10, help='Number of search results to display')
    parser.add_argument('--show-all', action='store_true', help='If provided, stops truncating for search queries')
    args = parser.parse_args()

    db = connect(args.db)
    view_and_print(db, args.search, args.search_limit, args.show_all)

if __name__ == '__main__':
    main()
