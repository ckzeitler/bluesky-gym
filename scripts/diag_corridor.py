import sys, math, time, json
sys.path.insert(0,'.')
import numpy as np
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from core.scenario import ScenarioGenerator

CLAT,CLON=52.0,4.0
def to_nm(lat,lon): return ((lat-CLAT)*60.0,(lon-CLON)*60.0*math.cos(math.radians(CLAT)))

def bottleneck(sector, blocked, start, goal, hi=8.0, iters=14):
    free = sector.difference(blocked) if blocked else sector
    def comp_of(pt, geom):
        comps = list(geom.geoms) if geom.geom_type=='MultiPolygon' else ([geom] if not geom.is_empty else [])
        for i,c in enumerate(comps):
            if c.contains(pt): return i
        return None
    s0,g0 = comp_of(start,free), comp_of(goal,free)
    if s0 is None or g0 is None or s0!=g0: return 0.0
    lo,h=0.0,hi
    for _ in range(iters):
        mid=(lo+h)/2
        er=free.buffer(-mid, resolution=4)
        cs,cg = comp_of(start,er), comp_of(goal,er)
        ok = cs is not None and cs==cg
        if ok: lo=mid
        else: h=mid
    return 2*lo

def analyze(sc):
    sector=Polygon([to_nm(*v) for v in sc.sector])
    obs=[Polygon([to_nm(*v) for v in o.vertices]) for o in sc.obstacles]
    start=Point(to_nm(*sc.agents[0].start)); goal=Point(to_nm(*sc.agents[0].goal))
    out={}
    # deployed: hulls of 1.215-buffered clusters
    buf=[o.buffer(1.215,resolution=6) for o in obs]
    n=len(buf); parent=list(range(n))
    def find(i):
        while parent[i]!=i: i=parent[i]
        return i
    for i in range(n):
        for j in range(i+1,n):
            if buf[i].intersects(buf[j]): parent[find(j)]=find(i)
    groups={}
    for i in range(n): groups.setdefault(find(i),[]).append(i)
    hulls=unary_union([unary_union([buf[i] for i in g]).convex_hull for g in groups.values()])
    out['hull']=bottleneck(sector,hulls,start,goal)
    out['margin']=bottleneck(sector,unary_union(buf),start,goal)
    out['eps']=bottleneck(sector,unary_union([o.buffer(0.2,resolution=6) for o in obs]),start,goal)
    out['raw']=bottleneck(sector,unary_union(obs),start,goal)
    return out

if __name__=='__main__':
    N=int(sys.argv[1]); OFF=int(sys.argv[2]) if len(sys.argv)>2 else 0
    gen=ScenarioGenerator(n_obstacles=5,n_intruders=10,agent_speed=150.0,center=(52.0,4.0))
    rng=np.random.default_rng(2024)
    rows=[]; t0=time.time()
    for i in range(OFF+N):
        sc=gen.generate(rng)
        if i<OFF: continue
        r=analyze(sc); r['ep']=i; rows.append(r)
    print(f'{len(rows)} scenarios in {time.time()-t0:.1f}s', file=sys.stderr)
    json.dump(rows, open(f'/tmp/corridors_{OFF}_{N}.json','w'))
