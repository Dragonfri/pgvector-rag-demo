import unittest
from unittest.mock import MagicMock


class OpenSearchTest(unittest.TestCase):
    def index(self):
        from rag_pipeline.adapters.opensearch import OpenSearchIndex
        client = MagicMock()
        return OpenSearchIndex(client, index_name='chunks', dimensions=3), client

    def test_hybrid_search_filters_both_branches_and_fuses_shared_hit(self):
        index, client = self.index()
        a={'_id':'a', '_source':{'chunk_id':'a','content':'keyword'}}
        b={'_id':'b', '_source':{'chunk_id':'b','content':'both'}}
        c={'_id':'c', '_source':{'chunk_id':'c','content':'vector'}}
        client.request.side_effect=[{'hits':{'hits':[a,b]}},{'hits':{'hits':[b,c]}}]
        hits=index.retrieve('scope-1',[1,0,0],10,query='question')
        self.assertEqual(hits[0]['chunk_id'],'b')
        self.assertEqual(len(hits),3)
        bodies=[call.kwargs['body'] for call in client.request.call_args_list]
        self.assertIn('scope-1',str(bodies[0]))
        self.assertIn('scope-1',str(bodies[1]))
        self.assertIn('question',str(bodies[0]))

    def test_dimension_mismatch_never_calls_search(self):
        index, client=self.index()
        with self.assertRaises(ValueError):
            index.retrieve('scope',[1],5,query='q')
        client.request.assert_not_called()

    def test_bulk_errors_are_not_reported_as_success(self):
        index, client=self.index()
        client.request.return_value={'errors':True}
        with self.assertRaises(RuntimeError):
            index.index_chunks([{'document_id':'d','chunk_index':0,'embedding':[1,0,0]}])

    def test_document_chunk_ids_are_stable_across_retries(self):
        index, client=self.index()
        client.request.return_value={'errors':False}
        chunks=[{'document_id':'d','chunk_index':0,'embedding':[1,0,0]}]
        index.index_chunks(chunks)
        first=client.request.call_args.kwargs['body']
        index.index_chunks(chunks)
        self.assertEqual(first,client.request.call_args.kwargs['body'])
        self.assertIn('d:0',first)

    def test_each_bulk_batch_has_a_separate_fencing_scope(self):
        from contextlib import contextmanager
        from unittest.mock import patch
        index, client = self.index()
        client.request.return_value={'errors':False}
        events=[]
        @contextmanager
        def guard():
            events.append('enter')
            yield
            events.append('exit')
        chunks=[{'document_id':'d','chunk_index':i,'embedding':[1,0,0]} for i in range(201)]
        with patch('db.rag.get_index_chunks',return_value=chunks):
            index.index_document('d','scope',guard=guard)
        self.assertEqual(events,['enter','exit']*3)
