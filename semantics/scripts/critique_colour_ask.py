"""How to ask the VLM judge about a colour: right colour against swapped ones (vlm_venv python, GPU, ~1 min per part).
  critique_colour_ask.py select|dev|check <dir> [noun_tight,noun_box]   dev chose the wording and COLOUR_MIN; check is pools 2-4 with colours swapped"""
import sys,json,base64,io,re; from pathlib import Path
def select(S):
    import json,re
    from pathlib import Path
    C='red orange yellow green blue purple pink white black grey brown'.split()
    W=Path('/home/yutharsan/Radiance/figs/SousVide/gsplats/workspace'); out=[]
    for s in ('backroom','flightroom','mid_gate','src_open_fixed'):
        for x in json.load(open(W/s/'semantics/queries.json'))['queries']:
            if x.get('negative'): continue
            t=x['text']; m=re.findall(r'\b('+'|'.join(C)+r')\b',t.lower().replace('gray','grey'))
            if len(m)!=1: continue
            out.append(dict(scene=s,text=t,colour=m[0],set=x['set'],split=x.get('split'),dev=x['set'] in('phase1_gate','phase5','pool')))
    print(len(out),sum(o['dev'] for o in out)); json.dump(out,open(S/'colour_phrases.json','w'))
R='/home/yutharsan/Radiance'; S=Path(sys.argv[2]); part=sys.argv[1]; full=part=='dev'
if part=='select': select(S); sys.exit()
sys.path.insert(0,R+'/Radiance-Environment-Setup/semantics/baselines')
import vlm_server as VS, torch
from PIL import Image
J=VS.Judge(R+'/third_party/hf_cache/hub','cuda'); tok=J.proc.tokenizer
COL='red orange yellow green blue purple pink white black grey brown'.split()
def ids(w):
    f={'grey':['grey','gray']}.get(w,[w]); L=set()
    for x in f:
        for v in (x,x.capitalize(),' '+x,' '+x.capitalize()): L.add(tok.encode(v,add_special_tokens=False)[0])
    return sorted(L)
ID={c:ids(c) for c in COL}
def probs(jpeg,prompt):
    im=Image.open(io.BytesIO(base64.b64decode(jpeg))).convert('RGB'); m=[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':prompt}]}]
    x=J.proc.apply_chat_template(m,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda')
    with torch.no_grad(): return J.m(**x,logits_to_keep=1).logits[0,-1].float().softmax(-1)
def yn(p): y,n=p[J.yes].sum().item(),p[J.no].sum().item(); return y/(y+n)
def dist(p): d={c:p[ID[c]].sum().item() for c in COL}; t=sum(d.values()); return {**{c:v/t for c,v in d.items()},'_mass':t}
QS={'open_box':('crops','What is the main color of the object inside the red box? Answer with one word.'),
    'open_tight':('tight','What is the main color of the main object in this image? Answer with one word.'),
    'noun_box':('crops','What color is the {n} inside the red box? Answer with one word.'),
    'noun_tight':('tight','What color is the {n} in this image? Answer with one word.')}
P=[]
for s in ('backroom','flightroom','mid_gate','src_open_fixed'): P+=json.load(open(S/f'crops_{s}.json'))
P=[p for p in P if p['hit'] and p['dev']==(part=='dev')]; out=[]
use=sys.argv[3].split(',') if len(sys.argv)>3 else list(QS)
for p in P:
    noun=re.sub(rf"\b{p['colour']}\b",'',p['text'],flags=re.I); noun=' '.join(noun.split()); r={k:p[k] for k in('scene','text','colour','set','owl')}
    for k in use: im,q=QS[k]; r[k]=[dist(probs(c,q.format(n=noun))) for c in p[im][:2]]
    sw=COL if full else [p['colour']]+[c for c in ('red','blue','green','yellow','white','black') if c!=p['colour']][:3]
    r['phrase']={c:[yn(probs(v,VS.PROMPT.format(re.sub(rf"\b{p['colour']}\b",c,p['text'],flags=re.I)))) for v in p['crops'][:2]] for c in sw}
    out.append(r)
json.dump(out,open(S/f'col_{part}.json','w'))
import numpy as np
for k in use+['phrase']:
    t=[];f=[]
    for r in out:
        for c in (r['phrase'] if k=='phrase' else COL):
            v=np.mean(r[k][c]) if k=='phrase' else np.mean([d[c] for d in r[k]]); (t if c==r['colour'] else f).append((round(float(v),3),r['text'],c))
    T=np.array([x[0] for x in t]);F=np.array([x[0] for x in f]); auc=(T[:,None]>F[None]).mean()+.5*(T[:,None]==F[None]).mean()
    print(k,'AUC %.3f'%auc,'right min/median %.3f %.3f'%(T.min(),np.median(T)),'| wrong ≥.05 .1 .2 .5:',[int((F>=x).sum()) for x in(.05,.1,.2,.5)],'of',len(F),'| right <.05 .1 .2 .5:',[int((T<x).sum()) for x in(.05,.1,.2,.5)],'of',len(T)); print('   lowest right',sorted(t)[:3],'highest wrong',sorted(f)[-3:])
