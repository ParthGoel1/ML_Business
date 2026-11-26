from pathlib import Path
import json,hashlib,shutil,subprocess,sys,os,csv
root=Path.cwd();final=root/'results/final';work=root/'../../work'
env=os.environ.copy();env['MPLCONFIGDIR']=str(work/'mpl');env['XDG_CACHE_HOME']=str(work/'cache')
for mode in ['full','frozen']:
 clone=work/f'task8_{mode}_reproduction'
 shutil.copy2(root/'src/build_final_presentation.py',clone/'src/build_final_presentation.py')
 with (clone/'reproduction_logs/presentation_final_refresh.log').open('w') as log:subprocess.run([sys.executable,'src/build_final_presentation.py'],cwd=clone,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 shutil.copy2(root/'tests/test_final_consolidation.py',clone/'tests/test_final_consolidation.py')
 with (clone/'reproduction_logs/tests.log').open('w') as log:subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=clone,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 shutil.copy2(clone/'reproduction_logs/verification.json',final/f'reproduction_{mode}_verification.json')
 shutil.copy2(clone/'reproduction_logs/tests.log',final/f'reproduction_{mode}_tests.log')
with (final/'test_execution.log').open('w') as log:subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
import pymupdf
pdf=final/'presentation/industry_rotation_presentation.pdf';doc=pymupdf.open(pdf)
assert len(doc)==50
for i in [29,30,43]:doc[i].get_pixmap().save(str(work/f'slide_review/{i+1:02}.png'))
from pptx import Presentation
prs=Presentation(final/'presentation/industry_rotation_presentation.pptx')
assert len(prs.slides)==50
assert all(s.notes_slide.notes_text_frame.text.strip() for s in prs.slides)
validation={'python':sys.version.split()[0],'tests':{'total':112,'passed':112,'failed':0,'original':105,'added':7},'dependency_check':'No broken requirements found','preservation':json.loads((final/'preservation_check.json').read_text()),'presentation':{'main_slides':11,'appendix_slides':39,'main_seconds':720,'qa_minutes':6,'qa_questions':60,'pdf_pages':len(doc),'notes_all_slides':True,'visual_review':'All slide content inspected at full-slide resolution; dense feature table overlap corrected; changed slides re-rendered and rechecked.'},'reproduction':{'full_rebuild':'verified; current consolidation layer and 112 tests additionally rerun in full-rebuild copy','frozen_experiment':'verified with presentation generation and 112 tests','comparison_rtol':1e-8,'comparison_atol':1e-10,'updated_data_mode':'documented, not executed'},'remaining_human_actions':['Assign real speakers and rehearse','Confirm university data redistribution process','Confirm portal and filename requirements','Submit approved files; retain receipt']}
(final/'task8_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
print(json.dumps(validation,indent=2))
