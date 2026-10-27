import os,tempfile,unittest
from unittest.mock import patch
from local_services.cloud_generation import CloudGeneration
from tests.test_cloud_calibration import FakeOpener
from scripts import bailian_api as api

class FinalCloudLimitTests(unittest.TestCase):
 def config(self):return {'base_url':api.LEGACY_BASE_URL,'model':api.MODEL,'api_key':'mock-key'}
 def test_final_output_cap_is_sent_and_explicit_judge_cap_remains_independent(self):
  with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'QUERY_CLOUD_OUTPUT_TOKENS':'4096'}):
   opener=FakeOpener();client=CloudGeneration(tmp,self.config,opener);client.records_dir=client.state_dir/"records"
   client.complete([{'role':'user','content':'Question'}])
   self.assertEqual(opener.calls[0]['max_completion_tokens'],4096)
  with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'QUERY_CLOUD_OUTPUT_TOKENS':'512'}):
   explicit=CloudGeneration(tmp,self.config,FakeOpener(),output_cap=4096)
   self.assertEqual(explicit.output_cap,4096)
 def test_legacy_configuration_keeps_6144_default(self):
  with patch.dict(os.environ,{},clear=True):
   self.assertEqual(CloudGeneration(credentials_loader=self.config,opener=FakeOpener()).output_cap,6144)
 def test_invalid_caps_fail_without_loading_credentials_or_sending_requests(self):
  for value in ('not-a-number','0','6145','-1'):
   loaded=[];opener=FakeOpener()
   with self.subTest(value=value),patch.dict(os.environ,{'QUERY_CLOUD_OUTPUT_TOKENS':value}):
    with self.assertRaises(ValueError):CloudGeneration(credentials_loader=lambda:loaded.append(True),opener=opener)
   self.assertEqual(loaded,[]);self.assertEqual(opener.calls,[])
if __name__=='__main__':unittest.main()