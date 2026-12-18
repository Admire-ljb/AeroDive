"""Offline audit for the V3.11 paper. Run from repository with --write to regenerate.
The archives are local and are deliberately excluded from the paper source ZIP.
"""
from pathlib import Path
from zipfile import ZipFile
from statistics import mean, median
from math import dist, hypot, isclose
import csv
import io
import json
import sys

HERE = Path(__file__).resolve().parent
P = HERE.parents[1] / 'runs' / 'analysis'
MAPS = ['v34-maps','v35-maps','v36-maps','v38-maps','v39-maps','v310-maps','v311-maps']

def flights(v):
    if v == 'prefix':
        with ZipFile(P/'v311-unseen-paused-19.zip') as z:
            for i in range(1,20):
                d = json.loads(z.read(f'{i:02d}/episode.json'))
                yield d['id'],d['target'],d['states'],d['events'],d['result']
    else:
        with ZipFile(P/(v+'-flight-samples-5.zip')) as z:
            for i,m in enumerate(json.loads(z.read("manifest.json")),1):
                uid = m["id"]
                key = f"{i:02d}-{uid[:6]}/"
                def get(name):
                    return json.loads(z.read(key+name+".json"))
                events = [json.loads(l) for l in z.read(key+'events.jsonl').splitlines()]
                yield uid,get('frames')['target_post_eval'],get('trajectory'),events,get('result')

def audit(uid, goal, states, events, result):
    p = [s['position'] for s in states]
    path = [0.]
    for a,b in zip(p, p[1:]):
        path.append(path[-1]+dist(a,b))
    D = [dist(q,goal) for q in p]
    xy = [dist(q[:2],goal[:2]) for q in p]
    z = [goal[2]-q[2] for q in p]
    ref = max(0, result['reference_m']-20)
    def stopped(j):
        ok = j is not None and D[j] <= 20
        return (int(ok), ref/max(ref,path[j],1e-12) if ok else 0.)
    requests, hovers, before = [], [], []
    k = agree = inside = 0
    for n,e in enumerate(events):
        before.append(k)
        a = k
        if not e['predict_done']:
            k += e.get('state_samples',5)
        c = e.get('controller')
        if not c:
            continue
        requests.append(a)
        if (c['outcome']=='hover' and c['settled'] and 3 <= c['final_m'] <= 5
                and c['drift_m'] <= 1.5 and c['final_speed_mps'] < .3):
            hovers.append((a,k))
            h = c['initial_m']
            drop = h-4 if h>4.9 else 0.
            agree += ((hypot(xy[a],z[a]-drop) <= 20) == (D[k] <= 20))
            inside += D[k] <= 20
    assert k == len(p)-1
    assert isclose(D[-1],result['distance_to_object_m'],abs_tol=.01)
    assert isclose(path[-1],result['path_m'],abs_tol=.01)
    stop = result['termination']=='stop'
    s, spl = stopped(k if stop else None)
    assert s == result['success'] and isclose(spl,result['spl'],abs_tol=.0001)
    rs, rl = stopped(requests[0] if requests else None)
    hs, hl = stopped(hovers[0][1] if hovers else None)
    E = int(any(xy[j]<=21.5 for j in before))
    A = int(any(xy[j]<=21.5 for j in requests))
    H = int(any(xy[j]<=21.5 for j,b in hovers))
    assert E >= A >= H >= s
    sampled = int(s or min(D)<20)
    assert sampled == result.get('sampled_oracle',sampled)
    if 'sampled_oracle' in result:
        planned = int(s or any(dist(q,goal)<20 for e in events for q in e.get('world_waypoints',[])))
        assert planned == result['oracle']
    start = next((n for n,e in enumerate(events) if e.get('controller')),None)
    above = next((n for n,j in enumerate(before) if xy[j]<=5 and z[j]>0
                  and (start is None or n<=start)), None)
    wait = ('absent' if above is None else 'no_dive' if start is None else start-above)
    nearest = min(range(len(before)), key=lambda i: xy[before[i]])
    j = before[nearest]
    later = events[nearest+1:]
    return dict(id=uid,decisions=len(events),poses=len(p),delay_steps=wait,end=result['termination'],
                E=E,A=A,H=H,S=s,planned=int(result['oracle']),sampled=sampled,
                NE_m=result['ne_m'],SPL=spl,closest_m=min(D),final_m=D[-1],
                requests=len(requests),near_requests=sum(xy[t]<=21.5 for t in requests),
                verified=len(hovers),in_range=inside,ideal_agree=agree,
                first_request_SR=rs,first_request_SPL=rl,first_request_out=int(bool(requests))-rs,
                first_hover_SR=hs,first_hover_SPL=hl,first_hover_out=int(bool(hovers))-hs,
                logged_out=int(stop)-s,nearest_step=nearest+1,xy_m=xy[j],height_m=z[j],
                later=len(later),repeats=sum(e.get('waypoint')==events[nearest].get('waypoint') for e in later))

def save(name,content):
    data = content.encode('utf8') if isinstance(content,str) else content
    f = HERE / name
    if '--write' in sys.argv:
        f.write_bytes(data)
    elif f.suffix in {'.tex','.csv'}:
        assert f.read_text(encoding='utf8')==content, name
    else:
        assert f.read_bytes()==data, name

def total(rows, col):
    return sum(r[col] for r in rows)

def report(name, rows):
    n = len(rows)
    fields = [name, n, total(rows,'decisions')]
    fields += [f"{total(rows,c)*100/n:.2f}" for c in ['S','planned','sampled']]
    fields += [f"{total(rows,'NE_m')/n:.2f}", f"{total(rows,'SPL')*100/n:.2f}"]
    fields += [total(rows,c) for c in ('E','A','H','S','requests','verified','logged_out')]
    print(*fields)
    return ' & '.join(map(str,fields)) + r' \\'+'\n'

def check_csv():
    """Check published aggregates from the distributed CSV without flight logs."""
    groups = {}
    with (HERE/'v311-results.csv').open(encoding='utf8') as stream:
        for row in csv.DictReader(stream):
            key = row.pop('group')
            for col in row.keys()-{'end','id','delay_steps','scene','split'}:
                row[col] = float(row[col]) if '.' in row[col] or 'e' in row[col] else int(row[col])
            assert row['E']>=row['A']>=row['H']>=row['S']
            groups.setdefault(key,[]).append(row)
    u,m = groups['prefix'],groups[MAPS[-1]]
    assert len(u)==19 and len(m)==5
    lines = [report('V3.'+v[2:].split('-')[0],groups[v]) for v in MAPS]
    lines.append(r'\midrule'+'\n'+report(r'V3.11 (U)',u))
    assert ''.join(lines)==(HERE/'benchrows.tex').read_text(encoding='utf8')
    for group,expected in [(m, [(0,4,0.),(3,1,49.37),(3,1,49.37)]),
                           (u, [(1,12,5.23),(11,2,50.21),(11,0,50.21)])]:
        scores = [(total(group, s),total(group, out),round(100*total(group, spl)/len(group),2))
                  for s,out,spl in [('first_request_SR','first_request_out','first_request_SPL'),
                      ('first_hover_SR','first_hover_out','first_hover_SPL'),('S','logged_out','SPL')]]
        assert scores==expected
        print('Stops: (successes, out-of-range stops, SPL %)',scores)
    assert total(u[2:],'S')==9 and total(u[14:],'S')==2
    assert round(100*total(u[14:],'SPL')/5,2)==24.95
    assert [r['order'] for r in u if r['sampled'] and not r['S']]==[13,19]
    assert all(r['verified']==r['ideal_agree'] for r in u+m)
    print('CSV checks passed.')

def main():
    if '--csv' in sys.argv:
        check_csv()
        return
    manifest = json.loads((P.parent/'full'/'manifest.json').read_text(encoding='utf8'))
    index = {entry['id']:entry for entry in manifest}
    unseen = [entry['id'] for entry in manifest if entry['split']=='unseen']
    assert len(index)==3005 and len(unseen)==1587
    groups, lines, cases = {}, [], []
    for v in MAPS+['prefix','v34']:
        rows = [audit(*f) for f in flights(v)]
        groups[v] = rows
        assert len({r['id'] for r in rows}) == len(rows)
        if v in MAPS:
            assert [r['id'] for r in rows] == [r['id'] for r in groups[MAPS[0]]]
            lines.append(report('V3.'+v[2:].split('-')[0],rows))
        cases.extend(dict(group=v,order=i,scene=index[r['id']]['scene'],split=index[r['id']]['split'],**r) for i,r in enumerate(rows,1))
    u,m = groups['prefix'],groups[MAPS[-1]]
    assert [r['id'] for r in u]==unseen[:19]
    assert not {r['id'] for r in u}.intersection(r['id'] for r in m)
    with (P/'episodes-29.csv').open(encoding='utf-8-sig') as f:
        seen = {r[1] for r in list(csv.reader(f))[1:]}
    pilot = {r['id'] for r in groups['v34']}
    assert [i for i,r in enumerate(u) if r['id'] in seen] == list(range(14))
    assert [i for i,r in enumerate(u) if r['id'] in pilot] == [0,1]
    assert len({tuple(f[1]) for f in flights('prefix')})==16
    lines.append(r'\midrule'+'\n'+report(r'V3.11 (U)',u))
    report("No V3.4 overlap",u[2:])
    report("No mono overlap",u[14:])
    for group in [m,u]:
        assert total(group,'ideal_agree') == total(group,'verified')
        for col in ['first_request','first_hover']:
            print(col,total(group,col+'_SR'),total(group,col+'_out'),
                  round(100*total(group,col+'_SPL')/len(group),2))
    assert [total(u,c) for c in ('poses','decisions','S','near_requests','verified','in_range')] == [8290,1585,11,14,13,11]
    missed = [r for r in u if r['xy_m']<=5 and r['height_m']>0 and not r['requests']]
    assert [r['id'] for r in missed]==[u[i-1]['id'] for i in [10,11,13,18]]
    assert (total(missed,'later'),total(missed,'repeats'))==(263,253)
    print('Median NE (m)',median(r['NE_m'] for r in u))
    segments = [(i,n,s+1,b['tracking']) for i,f in enumerate(flights('prefix'),1)
                for n,e in enumerate(f[3],1) if e.get('controller')
                for s,b in enumerate(e['controller']['segments'])]
    print('Segments, polls',len(segments),sum(b['polls'] for i,n,s,b in segments))
    print('Legacy flags',[(i,n,s,b['legacy_stall_windows'],round(b['max_no_progress_s'],3))
                          for i,n,s,b in segments if b['legacy_stall_windows']])
    delays = [(r['delay_steps'],r['S']) for r in u]
    assert sorted((d,s) for d,s in delays if isinstance(d,int)) == [(0,1)]*4+[(1,1)]*5+[(7,0),(32,1)]
    assert delays.count(('no_dive',0))==4 and delays.count(('absent',1))==1
    assert len(segments)==100 and sum(t['polls'] for _,_,_,t in segments)==8557
    assert [(i,n,s,t['legacy_stall_windows'], round(t['max_no_progress_s'],3), t['duplicate_ticks'])
            for i,n,s,t in segments if t['legacy_stall_windows']] == [(19,42,5,17,1.821,0),(19,52,1,14,2.016,0)]
    for i,f in enumerate(flights('prefix'),1):
        uid,t,states,events,r=f
        if r['termination']=='attitude_unstable':
            assert events[-1]['recovery']['drift_m']>5
        if r['termination']=='collision':
            assert not any(s['collision']['has_collided'] for s in states)
        if i==19:
            k=0
            expected=[]
            for n,e in enumerate(events,1):
                if not e['predict_done']:
                    k+=e.get('state_samples',5)
                if n>=41:
                    expected.append(f"({n-41},{dist(states[k]['position'],t):.2f})")
            assert ''.join(expected) in (HERE/'failures.tex').read_text(encoding='utf8')
    scenes=json.loads((P/'channels-v310/summary.json').read_text(encoding='utf8'))['scenes']
    cameras = [c for s in scenes.values() for c in s['cameras'].values()]
    assert len(cameras)==25 and all(c['corrected_max']==0 for c in cameras)
    names = {
        'attitude_unstable':r'\bi{Drift}{漂移}',
        'waypoint_limit':r'\bi{Budget}{预算}',
        'collision':r'\bi{Collision}{碰撞标签}',
        'clearance_unavailable':r'\bi{Depth}{净空无效}',
        'descent_stalled':r'\bi{Stall}{卡滞}',
    }
    failures = []
    for n,r in enumerate(u,1):
        if not r['S']:
            col = [f'U{n}', *[f"{r[x]:.2f}" for x in ('xy_m','closest_m','final_m')],
                    f"{r['requests']}/{r['verified']}", names[r['end']]]
            failures.append(' & '.join(col) + r' \\'+'\n')
    save('failrows.tex',''.join(failures))
    stream = io.StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(cases[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(cases)
    save('v311-results.csv',stream.getvalue())
    save('benchrows.tex',''.join(lines))
    with ZipFile(P/'v311-unseen-paused-19.zip') as z:
        save('u13-near.png',z.read('13/near-downcamera.png'))
        save('u19-last.png',z.read('19/last-downcamera.png'))
    with ZipFile(P/'v311-maps-flight-samples-5.zip') as z:
        save('m02-last.jpg',z.read('02-0102b9/frames/000136.jpg'))

    check_csv()

if __name__=='__main__':
    main()
