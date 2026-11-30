import asyncio
from io import BytesIO
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi import HTTPException, UploadFile
from starlette.datastructures import Headers
from routers import rags


async def inline(function, *args, **kwargs):
    return function(*args, **kwargs)


class AsyncUploadTest(unittest.TestCase):
    def upload(self, filename='manual.pdf', content=b'%PDF-1.7 body', mime='application/pdf'):
        return UploadFile(file=BytesIO(content),filename=filename,headers=Headers({'content-type': mime}))

    def test_document_upload_returns_202_without_running_ingestion(self):
        request=MagicMock()
        with patch('routers.rags._enqueue_document',return_value={'job_id':'j','status':'waiting'}) as enqueue, patch('routers.rags.run_in_threadpool',side_effect=inline):
            result=asyncio.run(rags.create_document(request,'user','Title',self.upload()))
        self.assertEqual(result.status_code,202)
        self.assertEqual(json.loads(result.body)['job']['job_id'],'j')
        enqueue.assert_called_once()
        request.app.state.ingestion_pipeline.ingest.assert_not_called()

    def test_oversized_upload_is_rejected_before_enqueue(self):
        with patch.dict('os.environ',{'RAG_MAX_FILE_MIB':'1'}), patch('routers.rags._enqueue_document') as enqueue:
            with self.assertRaises(HTTPException) as error:
                asyncio.run(rags.create_document(MagicMock(),'user','Title',self.upload(content=b'x'*(1024*1024+1))))
        self.assertEqual(error.exception.status_code,413)
        enqueue.assert_not_called()

    def test_job_status_cannot_be_read_from_another_scope(self):
        with patch('routers.rags.JobStore') as store, patch('routers.rags.run_in_threadpool',side_effect=inline):
            store.return_value.get.return_value=None
            with self.assertRaises(HTTPException) as error:
                asyncio.run(rags.job_status('1323aec9-b224-44ed-bcd3-ffbf9e75f412','other-user'))
            store.return_value.get.assert_called_once_with('1323aec9-b224-44ed-bcd3-ffbf9e75f412','other-user')
        self.assertEqual(error.exception.status_code,404)
