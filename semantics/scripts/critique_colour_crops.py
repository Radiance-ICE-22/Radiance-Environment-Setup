"""Goal crops for every annotated phrase with one colour word (CPU, one process per scene).
  python critique_colour_crops.py <scene> <dir>   writes <dir>/crops_<scene>.json; needs <dir>/colour_phrases.json (critique_colour_ask.py select <dir>)"""
# CPU: default query (OWLv2 check, no judge) for each colour phrase of one scene → crops of the chosen goal (with and without the red outline)
import sys,json,io,base64; from pathlib import Path
R='/home/yutharsan/Radiance'; sys.path.insert(0,R+'/Radiance-Environment-Setup/semantics')
import radiance_semantics.judge as J
from radiance_semantics import evaluate as E
from radiance_semantics.annotations import load,path_for,instances,instance_boxes
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import *; from radiance_semantics.store import read_table
from radiance_semantics.verify import QueryVerifier
S=Path(sys.argv[2]); s=sys.argv[1]; run=find_scene_run(Path(R+'/figs'),s); D={q['text']:q for q in load(path_for(run))['queries'] if not q.get('negative')}
t=read_table(run.backend_dir('lift','')); sc=E.load_scene(run.scene_dir); enc=TextEncoder('cpu'); st=Settings(); st.judge=False; V=QueryVerifier(); out=[]; keep=J.crop
for q in json.load(open(S/'colour_phrases.json')):
    if q['scene']!=s: continue
    r=run_query(t,sc,q['text'],enc,st); V.apply(r,run.scene_dir,q['text'],st)
    if not r['candidates']: continue
    h=E.score_instances(r,instances(D[q['text']]),instance_boxes(D[q['text']]))
    vf=[x for x in (list(vars(V).values())+[y for d in vars(V).values() if isinstance(d,dict) for y in d.values()]) if hasattr(x,'views_for')][0]
    b64=lambda L:[base64.b64encode(c).decode() for c in L]
    a=b64(J.goal_crops(vf,r['candidates'][0])); J.crop=lambda im,b,pad=1.0,outline=False:keep(im,b,1.0,False); n=b64(J.goal_crops(vf,r['candidates'][0])); J.crop=keep
    out.append(dict(q,hit=bool(h['hit_box']),owl=r['verify']['accept_score'],crops=a,tight=n))
json.dump(out,open(S/f'crops_{s}.json','w')); print(s,len(out),'hit',sum(o['hit'] for o in out),flush=True)
