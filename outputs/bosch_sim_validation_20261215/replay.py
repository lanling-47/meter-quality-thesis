from pathlib import Path
import tempfile,shutil,subprocess,json,sys,hashlib,zipfile,numpy as np
d=Path(__file__).resolve().parent
out=d.parent
A=out/'bosch_research_20261215'
B=out/'bosch_followup_sim_20261215'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
checked={}
with tempfile.TemporaryDirectory(dir=out) as tmp:
 t=Path(tmp)
 for script in [A/'audit_raw.py',B/'generate.py',B/'verify.py',B/'field.py']:
  shutil.copy(script,t)
 shutil.copy(B/'settings.json',t)
 for name in ('audit_raw','generate','verify','field'):
  subprocess.run([sys.executable,str(t/(name+'.py'))],check=True,stdout=subprocess.DEVNULL)
  checked[name]=True
 checked['raw_json']=json.loads((A/'raw_audit.json').read_text(encoding='utf8'))==json.loads((t/'raw_audit.json').read_text(encoding='utf8'))
 for fn in ['repeat_event_values_anonymous.csv','repair_links_anonymous.csv']:
  checked[fn]=digest(A/fn)==digest(t/fn)
 f='source_ranges_anonymous.npz'
 a,b=np.load(t/f),np.load(A/f)
 checked['npz']=all(np.array_equal(a[k],b[k],equal_nan=a[k].dtype.kind=='f') for k in a.files)
 a.close()
 b.close()
 with zipfile.ZipFile(B.with_suffix('.zip')) as z:
  for p in sorted(t.rglob('*.csv')):
   if p.parent==t: continue
   file=p.relative_to(t)
   checked[str(file)]=digest(p)==digest(B/file) and p.read_bytes()==z.read((B.name/file).as_posix())
   if not checked[str(file)]:
    import pandas as pd
    old=pd.read_csv(B/file,dtype=str,keep_default_na=False)
    new=pd.read_csv(p,dtype=str,keep_default_na=False)
    checked['different_file']={'added_columns':list(set(new)-set(old)),'old_content_identical':old.equals(new[old.columns])}
  checked['zip_matches']=all(z.read(file)==(out/file).read_bytes() for file in z.namelist())
 (d/'replay.json').write_text(json.dumps(checked,ensure_ascii=False,indent=2),encoding='utf8')
 print(checked)
