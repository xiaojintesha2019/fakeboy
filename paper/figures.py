"""Recreate the data illustrations in the paper from the public trial records."""
from pathlib import Path
from math import cos, sin, pi
from statistics import mean
import json

here = Path(__file__).resolve().parent
root = here.parent/'physical_model'
dmc = root/'dmc/results'
green, rust, ink, gray = '#09635e','#a64125','#1d3736','#637973'

def read(p):
    return json.loads(p.read_text(encoding='utf8'))

def write(name, height, title, body):
    (here/(name+'.svg')).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" viewBox="0 0 1200 {height}"><title>{title}</title><rect width="1200" height="{height}" fill="#fffdf8"/><g fill="{ink}" font-family="Arial, sans-serif">{body}</g></svg>',encoding='utf8')

def line(x,y,X,Y,c=gray,w=2):
    return f'<path d="M{x:g} {y:g}L{X:g} {Y:g}" stroke="{c}" stroke-width="{w}" fill="none"/>'

def txt(x,y,s,size=23,c=ink,a='start',weight=400):
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{c}" text-anchor="{a}" font-weight="{weight}">{s}</text>'

def dot(x,y,r,c):
    return f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{c}"/>'

def coupled():
    runs = read(root/'results/springs.json')
    assert len(runs)==3 and all(r['actual']==r['recovered']==r['correct']==70 for r in runs)
    data = runs[0]
    pos = [(244+157*cos(2*pi*i/12),217+157*sin(2*pi*i/12)) for i in range(12)]
    edges = {(a,b) for a,b,*_ in data['ledger']}
    assert len(edges)==70 and all((b,a) in edges for a,b in edges)
    s = ''.join(line(*pos[i],*pos[j],green if i==0 or j==0 else '#a4bdb4',4 if i==0 or j==0 else 2) for i,j in sorted(edges) if i<j)
    for i,(x,y) in enumerate(pos):
        s += dot(x,y,20,green if i else rust)+txt(x,y+7,i,20,'white','middle',700)
    s += txt(501,59,'Next-velocity error  /  RMSE',26,ink,'start',700)
    values=read(root/'results/summary.json')['springs']
    for i,(k,label) in enumerate([('isolated','Local only'),('geometric','Spatial neighbors'),('permuted','Random neighbors'),('learned','Learned links'),('cut','Links severed')]):
        assert abs(mean(r['rmse'][k] for r in runs)-values[k]) < 1e-7
        y = 118+57*i
        c = green if k=='learned' else rust if k=='cut' else gray
        s += txt(501,y+7,label,23,c)+line(744,y,744+values[k]*3050,y,c,18)+txt(1174,y+7,f'{values[k]:.5f}',23,c,'end',700)
    write('coupling',433,'Recovered coupling graph and communication interventions',s)

def handoff():
    rows=read(dmc/'chains/bridge-trials-241.json')[2:4]
    assert [r['mode'] for r in rows]==['bridge_only','full']
    assert all(r['case']==241800 and r['first']==21 and len(r['x'])==100 for r in rows)
    assert rows[1]['calls']==5
    s=txt(20,34,'A    Motion before handoff',25,ink,'start',700)
    for i,t in enumerate([0,5,9,12,15,18,21]):
        x=90+i*169
        q=rows[0]['x'][t]
        X=x+69*q[2]
        Y=131-69*q[1]
        s+=line(x-61,150,x+61,150,gray)+line(x,131,X,Y,green,7)+dot(X,Y,10,rust)
        s+=f'<rect x="{x-23}" y="124" width="46" height="17" rx="4" fill="{ink}"/>'
        s+=dot(x-14,145,5,ink)+dot(x+14,145,5,ink)+txt(x,235,str(t*10),20,gray,'middle')
    s+=txt(20,292,'B    Pole orientation over one episode',25,ink,'start',700)
    for y,l in [(346,'Up'),(456,'Level'),(566,'Down')]:
        s+=line(105,y,1165,y,'#d7d8cf')+txt(81,y+7,l,21,gray,'end')
    for r,c in zip(rows,[green,rust]):
        pts=' '.join(f'{105+1060*i/99:.2f},{456-110*z[1]:.2f}' for i,z in enumerate(r['x']))
        s+=f'<polyline fill="none" stroke="{c}" stroke-width="4.5" points="{pts}"/>'
    x=105+1060*21/99
    s+=line(x,325,x,572,gray,1.6)+txt(x+9,326,'First entry',19,gray)
    for i in [0,200,400,600,800,990]:
        s+=txt(105+1060*i/990,602,str(i),20,gray,'middle')
    s+=txt(105,646,f"Keep recovery control   {rows[0]['reward']:.1f}",23,green,'start',700)
    s+=txt(635,646,f"Permit handoff   {rows[1]['reward']:.1f}",23,rust,'start',700)
    write('handoff',675,'Case 241800. Same approach, diverging feedback policies',s)

def transfer():
    s=txt(22,42,'Mean survival as a fraction of the episode limit',26,ink,'start',700)
    for i,(k,label) in enumerate([('standard','Standard'),('short','Half length'),('long','Double length'),('heavy','Five times the mass'),('reverse','Reversed action'),('shuffle','Reordered inputs'),('combined','Combined changes'),('mujoco','MuJoCo'),('mujoco_hidden','MuJoCo with both changes')]):
        data=read(dmc/f'transfer/{k}.json')
        assert len(data)==5
        for r in data:
            assert 37<=r['probe']<=48 and r['steps']['mapped']==[r['cap']]*6
            assert r['skill']['order']==r['truth'] and r['skill']['direction']==r['sign']
        y=103+51*i
        s+=txt(22,y+7,label,22)+line(367,y,977,y,'#d9dbd3',2)
        for j,(mode,c) in enumerate([('frozen',rust),('mapped',green)]):
            v=sum(sum(d['steps'][mode]) for d in data)/30
            x=367+610*v/data[0]['cap']
            if not j:
                s+=line(x,y,977,y,'#8fb5a9',4)
            s+=dot(x,y,11 if j==0 else 7,c)+txt(1074+105*j,y+7,f'{v:.1f}',22,c,'end',700)
    s+=txt(1074,54,'Raw',22,rust,'end',700)+txt(1179,54,'Aligned',22,green,'end',700)
    for i in range(5):
        s+=txt(367+610*i/4,557,str(i*25)+'%',20,gray,'middle')
    write('transfer',575,'Raw and remapped survival on nine target interfaces',s)

def exceptions():
    folder = dmc/'experience'
    audit = read(folder/'audit.json')
    trials = [t for p in sorted(folder.glob('test-*.json')) for t in read(p)]
    assert len(trials)==320
    paired = {m:{(t['strength'],t['case']):t for t in trials if t['mode']==m}
              for m in ('memory','common')}
    assert len(paired['memory'])==64 and paired['memory'].keys()==paired['common'].keys()
    for key,t in paired['memory'].items():
        assert t['selected']==('damped' if key[0]==1.85 else 'common')
        assert t['end'] and paired['common'][key]['end']
    s=txt(22,37,'Return at 1.85× drive',26,ink,'start',700)
    s+=txt(690,37,'Mean return by drive strength',26,ink,'start',700)
    s+=txt(690,101,'Drive',23,gray)+txt(1018,101,'Fixed',23,rust,'end',700)
    s+=txt(1180,101,'Memory',23,green,'end',700)
    for i,g in enumerate(audit['shifts']+[None]):
        y=161+i*54
        s+=line(690,y-38,1180,y-38,'#c4d2c9')
        s+=txt(690,y,f'{g:.2f}×' if g else 'All',24,ink,'start',700 if i>=3 else 400)
        for m,c,x in [('common',rust,1018),('memory',green,1180)]:
            v=mean(r['reward'] for (a,_),r in paired[m].items() if g is None or a==g)
            values=audit['stats'][m]
            assert abs(v-(values['mean'] if g is None else values['by_gain'][i]))<1e-8
            s+=txt(x,y,f'{v:.2f}',24,c,'end',700 if i>=3 else 400)
    def y(v):
        return 368-1.8*(v-690)
    for v in (700,750,800,850):
        s+=line(90,y(v),593,y(v),'#d9dbd3')+txt(70,y(v)+6,str(v),21,gray,'end')
    for i,key in enumerate(sorted(k for k in paired['memory'] if k[0]==1.85)):
        x=107+30*i+5*(i//2)
        low,high=(y(paired[m][key]['reward']) for m in ('common','memory'))
        s+=line(x,low,x,high,'#85b3a4',3)+dot(x,low,8,rust)+dot(x,high,8,green)
    s+=txt(343,413,'16 starts grouped by source model',22,gray,'middle')
    write('exceptions',435,'Paired returns for fixed feedback and a frozen exception rule',s)

if __name__=='__main__':
    coupled()
    handoff()
    transfer()
    exceptions()
