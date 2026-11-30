"""Rebuild the derived OpenSearch index from PostgreSQL without AI calls."""
import argparse


def main():
    from dotenv import load_dotenv
    from db.rag import index_document_ids
    from rag_pipeline.adapters.opensearch import build_opensearch_index
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', help='Only reindex this user/collection')
    args = parser.parse_args()
    index = build_opensearch_index()
    index.ensure_index()
    count = 0
    for document_id, scope_id in index_document_ids(args.scope):
        index.index_document(document_id, scope_id)
        count += 1
    print(f'Reindexed {count} documents')


if __name__ == '__main__':
    main()
