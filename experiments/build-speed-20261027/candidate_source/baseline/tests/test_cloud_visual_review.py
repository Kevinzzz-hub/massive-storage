import asyncio,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from local_services.cloud_generation import CloudGeneration
from tests.test_cloud_calibration import FakeOpener
from scripts import bailian_api as api

class CloudVisualReviewTests(unittest.TestCase):
 def config(self):return {'base_url':api.LEGACY_BASE_URL,'model':api.MODEL,'api_key':'mock-key'}
 def image_messages(self):return [{'role':'user','content':[{'type':'text','text':'Question and original evidence'},{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,test'}}]}]
 def test_review_reuses_original_images_and_charges_both_calls(self):
  with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'QUERY_CLOUD_VERIFY_VISUAL':'true'}):
   opener=FakeOpener();client=CloudGeneration(tmp,self.config,opener);client.records_dir=client.state_dir/"records";asyncio.run(client('', messages=self.image_messages()))
   self.assertEqual(len(opener.calls),2)
   self.assertEqual(opener.calls[0]['messages'][1]['content'],opener.calls[1]['messages'][1]['content'])
   self.assertEqual(opener.calls[1]['messages'][-2]['role'],'assistant')
   ledger=json.loads((Path(tmp)/'shared_budget.json').read_text())
   self.assertEqual(len(ledger['events']),2);self.assertTrue(all(e['state']=='completed' for e in ledger['events']))
 def test_disabled_or_text_only_does_not_double_api_calls(self):
  for flag,messages in [('false',self.image_messages()),('true',[{'role':'user','content':'Raw text only'}])]:
   with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'QUERY_CLOUD_VERIFY_VISUAL':flag}):
    opener=FakeOpener();client=CloudGeneration(tmp,self.config,opener);client.records_dir=client.state_dir/"records";asyncio.run(client('', messages=messages));self.assertEqual(len(opener.calls),1)
if __name__=='__main__':unittest.main()