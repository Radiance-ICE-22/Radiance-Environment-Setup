"""Phrases whose noun is in the scene but whose attribute, relation or polarity is wrong: default query + goal check + VLM judge (GPU).
  python critique_attributes.py out.json   (~3.5 min; check that no record has the judge unavailable)"""
import sys, json
from pathlib import Path
R='/home/yutharsan/Radiance'; sys.path.insert(0,R+'/Radiance-Environment-Setup/semantics')
from radiance_semantics import evaluate as E
from radiance_semantics.annotations import load,path_for,instances,instance_boxes
from radiance_semantics.paths import find_scene_run
from radiance_semantics.query import *; from radiance_semantics.store import read_table
from radiance_semantics.verify import QueryVerifier; from radiance_semantics.judge import VlmJudge
Q={'backroom':[('red tool chest','green tool chest'),('red tool chest','blue tool chest'),('white bucket','red bucket'),('white bucket','black bucket'),('recycling bin','red recycling bin'),('yellow box','purple box'),('purple foam mat','orange foam mat'),('green foam mats','red foam mats'),('garden cart','pink garden cart'),('grandfather clock','white grandfather clock'),('shop vacuum','green shop vacuum'),('beach ball','black ball'),
  ('red tool chest','no red tool chest'),('whiteboard','anything but the whiteboard'),('red tool chest','the object left of the red tool chest'),('office chair','office chair on the ceiling')],
 'flightroom':[('red cup','blue cup'),('red cup','green cup'),('black bag','white bag'),('black bag','red bag'),('drone','yellow drone'),('microwave','red microwave'),('round table','square glass table'),('cardboard box','blue plastic box'),('armchair','red armchair'),('garden cart','yellow garden cart'),('log stump','metal stump'),('water jug','red water jug'),('red cup','no red cup'),('microwave','anything but the microwave')],
 'mid_gate':[('orange board','blue board'),('orange board','green board'),('black storage bin','white storage bin'),('black storage bin','red storage bin'),('red cup','blue cup'),('red cup','black cup'),('cereal box','purple cereal box'),('table with a white tablecloth','table with a red tablecloth'),('microwave','red microwave'),('garden cart','yellow garden cart'),('armchair','red armchair'),('office chair','yellow office chair'),('orange board','no orange board'),('microwave','anything but the microwave')]}
V=QueryVerifier(judge=VlmJudge(device='cuda')); enc=TextEncoder(); st=Settings(); out=[]
for s,qs in Q.items():
    run=find_scene_run(Path(R+'/figs'),s); D={q['text']:q for q in load(path_for(run))['queries'] if not q.get('negative')}
    t=read_table(run.backend_dir('lift','')); sc=E.load_scene(run.scene_dir)
    seen=set()
    for base,wrong in qs:
        for txt in (base,wrong):
            if txt in seen: continue
            seen.add(txt)
            r=run_query(t,sc,txt,enc,st); V.apply(r,run.scene_dir,txt,st); v=r['verify']; h=E.score_instances(r,instances(D[base]),instance_boxes(D[base]))
            out.append(dict(scene=s,base=base,text=txt,acc=r['accepted'],score=v['accept_score'],owl=v.get('owl_score'),p=(v.get('judge') or {}).get('p'),jd=v.get('judge'),on_base=h['hit_box']))
            print(s,'|',txt,'| accepted' if r['accepted'] else '| rejected',v['accept_score'],'owl',v.get('owl_score'),'judge',(v.get('judge') or {}).get('p'),'| on the base object:',h['hit_box'],flush=True)
json.dump(out,open(sys.argv[1],'w')); V._judge.close()
