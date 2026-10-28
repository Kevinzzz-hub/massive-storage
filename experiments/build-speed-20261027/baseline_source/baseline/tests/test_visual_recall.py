import copy, unittest
from raganything.visual_recall import expand_visual_candidates

def row(file, page, name, score=0, kind='image'):
 return {'file_ref':file,'page_idx':page,'image_path':'/tmp/'+file+'/'+name+'.jpg','resolved_image_path':'/tmp/'+file+'/'+name+'.jpg','caption':'Photographer credit','nearby_text':'','content_type':kind,'score':score}

class VisualRecallTests(unittest.TestCase):
 def test_graph_picture_precedes_unrelated_lexical_source_without_dropping_it(self):
  true=row('gallery.pdf',4,'picture'); wrong=row('management.pdf',0,'student-model',40)
  got=expand_visual_candidates('Which tasks are pupils engaged in?',f"Image Path: {true['image_path']}\n",[wrong],[wrong,true])
  self.assertEqual([r['file_ref'] for r in got],['gallery.pdf','management.pdf'])
  self.assertEqual(got[0]['selection_reason'],'graph_retrieved_image')
 def test_photographer_only_adjacent_photo_is_recovered_in_source_order(self):
  music=row('gallery.pdf',6,'a'); clay=row('gallery.pdf',7,'b'); unrelated=row('other.pdf',7,'c')
  got=expand_visual_candidates('Which activities are children engaged in?',f"Image Path: {music['image_path']}\n",[],[music,clay,unrelated])
  self.assertEqual([r['page_idx'] for r in got],[6,7]); self.assertEqual(got[1]['selection_reason'],'source_gallery_image')
 def test_numbered_figure_query_does_not_add_adjacent_gallery(self):
  a=row('manual.pdf',2,'a'); b=row('manual.pdf',3,'b')
  got=expand_visual_candidates('What tasks are in Figure 2?',f"Image Path: {a['image_path']}\n",[],[a,b])
  self.assertEqual(len(got),1)
 def test_gallery_is_bounded_and_never_crosses_documents(self):
  a=row('gallery.pdf',6,'a'); b=row('gallery.pdf',7,'b'); c=row('gallery.pdf',5,'c'); far=row('gallery.pdf',9,'d'); other=row('other.pdf',6,'e')
  got=expand_visual_candidates('Which activities are shown?',f"Image Path: {a['image_path']}\n",[],[a,b,c,far,other],adjacent_limit=1)
  self.assertEqual([r['image_path'] for r in got],[a['image_path'],b['image_path']])
 def test_duplicate_graph_and_ranked_paths_use_one_candidate(self):
  a=row('gallery.pdf',6,'a'); got=expand_visual_candidates('Pressure variations',f"Image Path: {a['image_path']}\nImage Path: {a['image_path']}\n",[a],[a])
  self.assertEqual(len(got),1)
 def test_inputs_are_unmodified_and_missing_graph_index_hit_preserves_rank(self):
  a=row('gallery.pdf',6,'a',30); before=copy.deepcopy(a)
  got=expand_visual_candidates('Which tasks?', 'Image Path: /tmp/missing.jpg\n',[a],[a]); self.assertEqual(got,[a]); self.assertEqual(a,before)
 def test_table_neighbor_is_not_mislabeled_as_activity_photo(self):
  a=row('gallery.pdf',6,'a'); b=row('gallery.pdf',7,'b',kind='table')
  got=expand_visual_candidates('Which activities?',f"Image Path: {a['image_path']}\n",[],[a,b]); self.assertEqual(len(got),1)

 def test_actual_parser_relative_graph_path_matches_absolute_cached_image(self):
  a=row('gallery.pdf',6,'a'); a['image_path']='mineru-parsed/gallery/auto/images/a.jpg'
  b=row('gallery.pdf',7,'b'); wrong=row('management.pdf',0,'wrong',40)
  got=expand_visual_candidates('Which tasks are children engaged in?',f"Image Path: {a['image_path']}\n",[wrong],[a,b,wrong])
  self.assertEqual(got[0]['resolved_image_path'],a['resolved_image_path'])
  self.assertEqual(got[1]['resolved_image_path'],b['resolved_image_path'])
  self.assertEqual(got[-1]['file_ref'],'management.pdf')
 def test_relative_and_absolute_aliases_of_one_graph_image_do_not_use_two_slots(self):
  a=row('gallery.pdf',6,'a'); a['image_path']='mineru-parsed/gallery/auto/images/a.jpg'
  prompt=f"Image Path: {a['image_path']}\nImage Path: {a['resolved_image_path']}\n"
  self.assertEqual(len(expand_visual_candidates('Pressure graph',prompt,[],[a])),1)

 def test_small_source_gallery_recovers_photo_on_distant_page_without_word_overlap(self):
  cover=row('gallery.pdf',0,'cover'); photos=[row('gallery.pdf',page,str(page)) for page in [2,3,6,7,8]]
  got=expand_visual_candidates('Which activities are students engaged in?',f"Image Path: {cover['image_path']}\n",[],[cover,*photos],adjacent_limit=6)
  self.assertEqual([r['page_idx'] for r in got],[0,2,3,6,7,8])

if __name__=='__main__':unittest.main()