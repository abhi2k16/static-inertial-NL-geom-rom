"""Exploratory mesh sensitivity after fresh3. Run from panel/ with one BLAS thread.
Compare equal-energy nonlinear equilibria and linear unit-force responses.
Linear histories are truncated spectral sums, not nonlinear FE references.
"""
import json
import numpy as np
from scipy.sparse.linalg import eigsh
from qualify_mesh import setup, mask_of, ct, factor
from startstate_check import load_of

OUT = ct.OUT / 'explore_fresh3' / 'strip_mesh'
SRC = ct.OUT / 'fresh3'
meta = json.loads((SRC / 'startstates.json').read_text())
cases = ('R33','R37')
t = np.arange(1281)*ct.OUTPUT_STEP

def equilibrium(asm, g, target, p, initial):
    # Newton solve of internal force = p*g with strain energy fixed.
    u = initial.copy()
    f = asm.free
    for _ in range(20):
        force = asm.force(u)[f]
        r = force-p*g[f]
        du = target-asm.strain_energy(u)
        if np.linalg.norm(r) < 1e-8*max(1,abs(p)) and abs(du)<1e-10*target:
            return u,p
        lu = factor(asm.tangent(u))
        a,b = lu.solve(-r),lu.solve(g[f])
        dp = (du-force@a)/(force@b)
        u[f] += a+b*dp
        p += dp
        del lu
    raise RuntimeError('energy constraint failed')

def run(n):
    s,asm,_ = setup(n)
    f = asm.free
    mask = mask_of(s,ct.STR)
    assert mask.sum()==(n//6)**2
    strain = lambda u: asm.surface_strain(u, mask, ct.H)[1]
    K = asm.tangent(np.zeros(asm.n))
    P, fields, rows = [],{},{}
    for name in cases:
        c = meta['cases'][name]
        boxes = [tuple(b) for b in c['boxes']]
        assert mask_of(s,boxes[0]).sum()==32*(n//48)**2
        g = load_of(s,boxes)
        P.append(g[f])
        u = np.zeros(asm.n)
        u[f] = factor(K).solve(g[f])
        lin = (strain(u)-strain(-u))/2
        target = meta['E0_J']*c['energy_E0']
        p0 = c['resultant_N']
        start,p = equilibrium(asm,g,target,p0,u*p0)
        assert p>0 and g@start>0
        if n==48:
            sealed = np.load(SRC/'startstates.npz')[name]
            assert np.linalg.norm(start-sealed)/np.linalg.norm(sealed)<1e-6
            assert abs(strain(start)-strain(sealed))<1e-10
        rows[name]=dict(static_microstrain=float(strain(start)*1e6),resultant_N=float(p),
                        energy_J=float(asm.strain_energy(start)),linear_microstrain_per_N=float(lin*1e6),
                        compliance_m_per_N=float(g@u),displacement_h=float(g@start/ct.H))
        print(n,name,rows[name],flush=True)
    (OUT/f'statics_{n}.json').write_text(json.dumps(rows,indent=2))
    # Differentiate the quadratic patch output exactly along each mode.
    freq,phi=eigsh(K,k=400,M=asm.M,sigma=0.,which='LM',ncv=480,
                   v0=np.random.default_rng(31).normal(size=len(f)),tol=1e-10)
    order=np.argsort(freq)
    freq,phi=freq[order],phi[:,order]
    assert freq.min()>0
    grad=[]
    for i in range(0,len(freq),8):
        z=np.zeros((8,asm.n))
        z[:,f]=phi[:,i:i+8].T
        grad.extend((asm.surface_strain(z,mask,ct.H)[:,1]-asm.surface_strain(-z,mask,ct.H)[:,1])/2)
    A=np.array(grad)[:,None]*(phi.T@np.column_stack(P))/freq[:,None]
    wave=np.cos(np.outer(t,np.sqrt(freq)))
    for j,name in enumerate(cases):
        for r in (40,96,200,300,400):
            fields[f'{name}_{r}']=wave[:,:r]@A[:r,j]*1e6
    np.savez(OUT/f'linear_{n}.npz',t=t,hz=np.sqrt(freq)/(2*np.pi),A=A,**fields)
    print(n,'Hz',np.sqrt(freq[[0,39,199,399]])/(2*np.pi),flush=True)

def compare():
    stats=[json.loads((OUT/f'statics_{n}.json').read_text()) for n in (48,96)]
    x,y=[np.load(OUT/f'linear_{n}.npz') for n in (48,96)]
    error=lambda a,b:float(100*np.sqrt(np.mean((a-b)**2))/np.max(np.abs(b)))
    results={}
    for c in cases:
        a,b=[d[c] for d in stats]
        diff={k:100*abs(a[k]-b[k])/abs(b[k]) for k in a}
        windows={}
        for r in (40,96,200,300,400):
            key=f'{c}_{r}'
            windows[r]=dict(rms_pct=error(x[key],y[key]),coarse_t0=x[key][0],fine_t0=y[key][0])
        results[c]=dict(relative_static_pct=diff,linear=windows,
                        last100_change_pct=[error(d[c+'_300'],d[c+'_400']) for d in (x,y)])
    print(results)
    (OUT/'comparison.json').write_text(json.dumps(dict(exploratory=True,description=__doc__,results=results),indent=2,allow_nan=False))

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for n in (48,96):
        if not (OUT/f'linear_{n}.npz').exists():
            run(n)
    compare()
