import asyncio,importlib.util,logging,os,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from PIL import Image
from raganything.query import QueryMixin

class QueryScopeIntegrationTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.primary=self.root/'primary.jpg';self.other=self.root/'unrelated.jpg'
  Image.new('RGB',(150,100),'navy').save(self.primary);Image.new('RGB',(150,100),'orange').save(self.other)
  self.q=QueryMixin();self.q.logger=logging.getLogger(__name__)
  self.q.config=SimpleNamespace(parser_output_dir=str(self.root/'parsed'),working_dir=str(self.root/'index'))
 def process(self,prompt,limit=4):
  return asyncio.run(self.q._process_image_paths_for_vlm(prompt,max_images=limit))
 def test_selected_images_receive_payloads_and_other_paths_are_explicitly_not_supplied(self):
  self.q._current_selected_image_paths={str(self.primary.resolve())}
  with patch.dict(os.environ,{'QUERY_SCOPE_VISUAL_EVIDENCE':'true'}):
   text,count=self.process(f'Image Path: {self.primary}\nImage Path: {self.other}')
  self.assertEqual(count,1);self.assertEqual(len(self.q._current_images_base64),1)
  self.assertIn(f'Image Path: {self.primary}\n[VLM_IMAGE_1]',text)
  self.assertIn(f'Image Path: {self.other}\n[Retrieved path only: this image is not supplied.]',text)
 def test_selected_valid_crop_precedes_page_with_no_spurious_extra_image(self):
  self.q._current_selected_image_paths={str(self.primary.resolve()),str(self.other.resolve())}
  with patch.dict(os.environ,{'QUERY_SCOPE_VISUAL_EVIDENCE':'true'}):
   text,count=self.process(f'Image Path: {self.primary}\nImage Path: {self.other}',limit=1)
  self.assertEqual(count,1);self.assertIn('image limit reached; this image is not supplied',text)
  self.assertIn(f'Image Path: {self.primary}\n[VLM_IMAGE_1]',text)
 def test_duplicate_selected_path_does_not_consume_source_image_slots(self):
  self.q._current_selected_image_paths={str(self.primary.resolve()),str(self.other.resolve())}
  text,count=self.process(f'Image Path: {self.primary}\nImage Path: {self.primary}\nImage Path: {self.other}',limit=2)
  self.assertEqual(count,2);self.assertEqual(text.count('[VLM_IMAGE_1]'),1);self.assertIn('[VLM_IMAGE_2]',text)
 def test_disabled_scope_keeps_legacy_image_limit_output(self):
  self.q._current_selected_image_paths=None
  with patch.dict(os.environ,{'QUERY_SCOPE_VISUAL_EVIDENCE':'false'}):
   text,count=self.process(f'Image Path: {self.primary}\nImage Path: {self.other}',limit=1)
  self.assertEqual(count,1);self.assertNotIn('not supplied',text)
 def test_system_distinguishes_evidence_gaps_only_in_opt_in_profile(self):
  self.q._current_images_base64=['encoded-image']
  with patch.dict(os.environ,{'QUERY_SCOPE_VISUAL_EVIDENCE':'true'}):
   messages=self.q._build_vlm_messages_with_images('Caption\n[VLM_IMAGE_1]','What symbols?','')
  self.assertIn('does not prove that a fact is absent from the entire document',messages[0]['content'])
  with patch.dict(os.environ,{'QUERY_SCOPE_VISUAL_EVIDENCE':'false'}):
   old=self.q._build_vlm_messages_with_images('Caption\n[VLM_IMAGE_1]','What symbols?','')
  self.assertNotIn('does not prove that a fact is absent from the entire document',old[0]['content'])
 @unittest.skipUnless(importlib.util.find_spec('fitz'),'optional renderer unavailable')
 def test_real_missing_cover_is_appended_and_survives_model_message_build(self):
  import fitz
  auto=Path(self.q.config.parser_output_dir)/'manual'/'auto';auto.mkdir(parents=True)
  pdf=auto/'manual_origin.pdf';doc=fitz.open()
  doc.new_page().insert_text((60,70),'Symbols in market illustration: dollar euro pound')
  doc.new_page().insert_text((60,70),'Market actors illustration')
  doc.save(pdf);doc.close()
  crop={'file_ref':'manual.pdf','page_idx':1,'score':40.0,'content_type':'image','caption':'Market actors illustration','nearby_text':'Market financial actors symbols','image_path':str(self.primary),'resolved_image_path':str(self.primary),'table_body':'','table_text':''}
  raw={'file_ref':'manual.pdf','page_idx':1,'raw_text':'Market financial actors symbols shown in illustration.','score':30.0}
  index={'candidates':[crop],'text_candidates':[raw]}
  self.q._rank_structured_evidence=lambda *_:[crop];self.q._rank_raw_text_evidence=lambda *_:[raw];self.q._load_structured_evidence_index=lambda:index
  with patch.dict(os.environ,{'QUERY_SCOPE_VISUAL_EVIDENCE':'true','QUERY_PDF_PAGE_FALLBACK':'true','QUERY_RAW_TEXT_INCLUDE_VISUAL_PAGES':'false','QUERY_RAW_TEXT_INCLUDE_NEXT_PAGE':'false','QUERY_PDF_PAGE_CACHE_DIR':str(self.root/'page-cache'),'QUERY_RELEVANT_TEXT_WINDOWS':'true'}):
   prompt,single=self.q._augment_prompt_with_structured_evidence('Question','Which symbols represent financial market actors in the illustration?',top_k=4,max_chars=9000)
   text,count=self.process(prompt,limit=6)
   messages=self.q._build_vlm_messages_with_images(text,'Which symbols?','')
  self.assertEqual(self.q._current_evidence_selection['anchor_file'],'manual.pdf')
  self.assertEqual([p['page_idx'] for p in self.q._current_source_page_evidence],[1,0])
  self.assertLess(prompt.index(str(self.primary)),prompt.index('Original PDF page supplement'))
  self.assertEqual(count,3)
  self.assertEqual(sum(p['type']=='image_url' for p in messages[1]['content']),3)
  self.assertFalse(single,'Page supplements must never be lost to the single-image route')
 def test_each_augmentation_clears_previous_image_selection(self):
  self.q._current_selected_image_paths={str(self.primary.resolve())};self.q._current_source_page_evidence=[{'page_idx':8}]
  self.q._rank_structured_evidence=lambda *_:[];self.q._rank_raw_text_evidence=lambda *_:[]
  with patch.dict(os.environ,{'QUERY_SCOPE_VISUAL_EVIDENCE':'false','QUERY_RAW_TEXT_INCLUDE_NEXT_PAGE':'false','QUERY_RAW_TEXT_INCLUDE_VISUAL_PAGES':'false'}):
   prompt,single=self.q._augment_prompt_with_structured_evidence('Original prompt','generic question')
  self.assertEqual(prompt,'Original prompt');self.assertIsNone(self.q._current_selected_image_paths);self.assertEqual(self.q._current_source_page_evidence,[])

if __name__=='__main__':unittest.main()