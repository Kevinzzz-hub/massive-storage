import asyncio,logging,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from raganything.query import QueryMixin

class MultiDiagramEnhancementTests(unittest.TestCase):
 def test_selected_diagram_details_are_preserved_with_other_source_images(self):
  with tempfile.TemporaryDirectory() as tmp:
   a=Path(tmp)/'diagram.jpg';b=Path(tmp)/'other.jpg';Image.new('RGB',(100,100),'white').save(a);Image.new('RGB',(100,100),'blue').save(b)
   q=QueryMixin();q.logger=logging.getLogger(__name__);q._current_dense_image_paths={str(a)}
   with patch('raganything.query._prepare_dense_image_payloads',return_value=['full','detail']) as enhanced:
    text,count=asyncio.run(q._process_image_paths_for_vlm(f'Image Path: {a}\nImage Path: {b}',max_images=2))
   self.assertEqual(count,3);enhanced.assert_called_once_with(str(a));self.assertIn('[VLM_IMAGE_3]',text)
   messages=q._build_vlm_messages_with_images(text,'Which categories?','')
   self.assertEqual(sum(p['type']=='image_url' for p in messages[1]['content']),3)
 def test_disabled_enhancement_does_not_change_legacy_source_payloads(self):
  with tempfile.TemporaryDirectory() as tmp:
   a=Path(tmp)/'diagram.jpg';Image.new('RGB',(100,100),'white').save(a)
   q=QueryMixin();q.logger=logging.getLogger(__name__);q._current_dense_image_paths=set()
   with patch('raganything.query._prepare_dense_image_payloads',return_value=['full','detail']) as enhanced:
    _,count=asyncio.run(q._process_image_paths_for_vlm(f'Image Path: {a}',max_images=1))
   self.assertEqual(count,1);enhanced.assert_not_called()
if __name__=='__main__':unittest.main()