from pathlib import Path
import hashlib, shutil, math, itertools, json
from collections import Counter
import numpy as np
import pandas as pd
from PIL import Image
import yaml
NAMES = ['Hardhat','Mask','NO-Hardhat','NO-Mask','NO-Safety Vest','Person','Safety Cone','Safety Vest','machinery','vehicle']
SPLITS = ['test','valid','train']
EXT = {'.jpg','.jpeg','.png','.bmp','.webp'}

def audit(raw):
    rows, issues = [], []
    for split in SPLITS:
        folder = raw/split
        paths = sorted(p for p in (folder/'images').iterdir() if p.suffix.lower() in EXT)
        stems = Counter(p.stem for p in paths)
        for label in (folder/'labels').glob('*.txt'):
            if label.stem not in stems: issues.append((split,label.name,'orphan_label'))
        for p in paths:
            r = dict(split=split,image=p.name,path=p,boxes=[],raw_objects=0,status='ok',hash=None,dh=None)
            rows.append(r)
            try:
                with Image.open(p) as im:
                    im.load(); a=np.asarray(im.convert('L').resize((9,8)))
                r['dh']=int(''.join('1' if x else '0' for x in (a[:,1:]>a[:,:-1]).ravel()),2)
                r['hash']=hashlib.sha256(p.read_bytes()).hexdigest()
                if stems[p.stem]>1: raise ValueError('ambiguous_stem')
                lines=(folder/'labels'/f'{p.stem}.txt').read_text(encoding='utf-8-sig').splitlines()
                seen=set()
                for line in lines:
                    if not line.strip(): continue
                    r['raw_objects']+=1
                    t=line.split()
                    if len(t)!=5: raise ValueError('invalid_columns')
                    k=int(t[0]); x,y,w,h=map(float,t[1:]); v=(k,x,y,w,h)
                    if not (0<=k<len(NAMES) and all(math.isfinite(z) for z in v) and 0<w<=1 and 0<h<=1 and 0<=x<=1 and 0<=y<=1 and x-w/2>=-1e-6 and y-h/2>=-1e-6 and x+w/2<=1+1e-6 and y+h/2<=1+1e-6): raise ValueError('invalid_box')
                    if v in seen: issues.append((split,p.name,'duplicate_annotation')); continue
                    seen.add(v); r['boxes'].append(v)
            except Exception as e:
                r['status']='excluded_invalid'; issues.append((split,p.name,str(e)))
    seen=set()
    for r in rows:
        if r['status']!='ok': continue
        if r['hash'] in seen: r['status']='excluded_exact_duplicate'
        else: seen.add(r['hash'])
    pairs=[]
    good=[r for r in rows if r['status']=='ok']
    for a,b in itertools.combinations(good,2):
        if a['split']==b['split']: continue
        d=(a['dh']^b['dh']).bit_count()
        if d<=5: pairs.append(dict(split_a=a['split'],image_a=a['image'],split_b=b['split'],image_b=b['image'],distance=d))
    return rows,issues,pairs

def export(raw,out,report,rows,issues,pairs,decisions):
    if out.exists() and any(out.iterdir()): raise FileExistsError('Choose an empty output directory; existing data preserved.')
    report.mkdir(parents=True,exist_ok=True)
    for i,p in enumerate(pairs):
        decision=decisions.get(i)
        if decision not in ('distinct','same'): raise ValueError(f'Pair {i}: manual decision required')
        if decision=='same':
            for r in rows:
                if (r['split'],r['image'])==(p['split_b'],p['image_b']): r['status']='excluded_near_duplicate'
    for s in SPLITS:
        for sub in ('images','labels'): (out/s/sub).mkdir(parents=True,exist_ok=True)
    counts=[]; classes=[]
    for r in rows:
        if r['status']=='ok':
            shutil.copy2(r['path'],out/r['split']/'images'/r['image'])
            (out/r['split']/'labels'/f"{r['path'].stem}.txt").write_text(''.join(' '.join(map(str,v))+'\n' for v in r['boxes']),encoding='utf-8')
            classes.extend((r['split'],NAMES[v[0]]) for v in r['boxes'])
        counts.append(dict(split=r['split'],image=r['image'],status=r['status'],objects_before=r['raw_objects'],objects_after=len(r['boxes']) if r['status']=='ok' else 0,negative=r['status']=='ok' and not r['boxes']))
    df=pd.DataFrame(counts); df.to_csv(report/'manifest.csv',index=False)
    pd.DataFrame(issues,columns=['split','file','reason']).to_csv(report/'issues.csv',index=False)
    pd.DataFrame([dict(p,decision=decisions[i]) for i,p in enumerate(pairs)],columns=['split_a','image_a','split_b','image_b','distance','decision']).to_csv(report/'near_duplicates.csv',index=False)
    summary=df.assign(kept=df.status.eq('ok')).groupby('split').agg(images_before=('image','size'),images_after=('kept','sum'),objects_before=('objects_before','sum'),objects_after=('objects_after','sum'),negative=('negative','sum'))
    summary.to_csv(report/'summary.csv')
    pd.crosstab(*[pd.Series([x[i] for x in classes]) for i in (1,0)]).reindex(NAMES,fill_value=0).to_csv(report/'class_counts.csv')
    cfg=dict(path=str(out.resolve()),train='train/images',val='valid/images',test='test/images',nc=len(NAMES),names=NAMES)
    (out/'data.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    return summary
