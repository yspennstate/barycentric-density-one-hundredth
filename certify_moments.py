"""Barycentric subdivision. Integer checker for positive moment bounds.

Running this builds trial values with moment_tables.py, then
checks them here. The argument uses only the integer inequalities, regardless
of how the candidates were obtained. Python 3.10 or later, NumPy.
"""
from fractions import Fraction as Rat
from functools import lru_cache
from itertools import product
from time import monotonic
from math import log
import numpy as np
import hashlib

NX,NZ,D,NG = 80,20,16,160
GX,GZ,GG = 512,384,1024
SHIFT = 26
S = 1 << SHIFT
H = 3*D//2
R = 3*H
K = ((1,0,0,1),(-1,1,0,1),(0,1,1,0),(1,-1,1,0),(0,1,-1,1),(1,0,1,-1))
B = (2,2,0,3)
ALT = (-2,-1,0,2)
SECTOR = (0,5,3,2,4,1)
def require(ok,msg):
    if not ok: raise ValueError(msg)

def act(M,z):
    a,b,c,d = M
    u,v = z
    return (a*u+b*v,c*u+d*v)

def times(A,B):
    a,c = act(A,B[::2])
    b,d = act(A,B[1::2])
    return a,b,c,d

def adj(M):
    return (M[3],-M[1],-M[2],M[0])

def Q(z):
    return z[0]**2-z[0]*z[1]+z[1]**2

def index(M):
    if M in K: return K.index(M)
    return K.index(tuple(-a for a in M))

def chamber(z):
    for j,h in enumerate(K):
        x,y = act(adj(h),z)
        if x<0: x,y = -x,-y
        if 0<x and 0<=2*y<=x: return j,x,y
    raise ArithmeticError('chamber')

def knot(k,i,n):
    s = SECTOR[k]
    return ((s+1)*n-i if s%2 else s*n+i)%(6*n)

G = tuple(times(B,h) for h in K)
def mesh(n,g):
    # Source knots, inverse images of all target knots, and a regular mesh.
    # The same set works for every input chamber by closure of K.
    pts = {Rat(i,g) for i in range(g//2+1)}
    pts.update(Rat(j,2*n) for j in range(n+1))
    for M,k in product(G,K):
        T = times(adj(M),k)
        for j in range(n+1):
            x,y = act(T,(2*n,j))
            if x and 0<=Rat(y,x)<=Rat(1,2):
                pts.add(Rat(y,x))
    pts = sorted(pts)
    require(pts[0]==0 and pts[-1]==Rat(1,2),'mesh endpoints')
    require(max(y-x for x,y in zip(pts,pts[1:]))<=Rat(1,g),'mesh step')
    return [(t.denominator,t.numerator) for t in pts]

def interp(n,x,y):
    # w = floor(S*f). The two lower weights are max(0,S-w-1),w.
    # For upper weights we take S-w,w+1.
    i = min(2*n*y//x,n-1)
    w = S*(2*n*y-i*x)//x
    require(0<=i<n and 0<=w<=S,'interpolant')
    return i,w

def zcell(n,k,x,y):
    i,w = interp(n,x,y)
    return knot(k,i,n),knot(k,i+1,n),w

def pad(i,mod=D):
    return (i,1) if i<mod else (1,2*(i-mod))

def residue(v,mod=D):
    x,y = v
    if y%2: return (x*pow(y,-1,mod))%mod
    require(x%2==1,'primitive residue')
    return mod+(y*pow(x,-1,mod)%mod)//2

def discrete(M,v):
    # M = BA. All 48 residues at level 32 are used.
    y = act(M,v)
    gain = y[1]%2==0
    if gain:
        require(y[0]%4==2 and y[1]%2==0,'content at 2')
        y = (y[0]//2,y[1]//2)
    return y,gain

def options(A,j,v):
    y = act(A,v)
    j0 = residue(act(A,pad(j,2)),2)
    z,gain = discrete(times(B,A),v)
    w = residue(z,2)
    require(gain==(residue(y,2)==2),'gain and label')
    ry = act(ALT,y)
    for _ in range(2):
        if (ry[0]|ry[1])%2==0: ry = (ry[0]//2,ry[1]//2)
    alt_j = residue(act(K[1],pad(j0,2)),2)
    f = 2 if residue(y,2)==j0 else 5
    fa = 2 if residue(ry,2)==alt_j else 5
    return (4,1,1)[w]*f,(1,4,1)[w]*fa,int(gain)

def new_u(M,h,v):
    w,_ = discrete(M,v)
    return H*residue(act(adj(h),(1,0)),2)+residue(act(adj(h),w))

def pads():
    lifted = [pad(i,2*D) for i in range(2*H)]
    table = [[v for v in lifted if residue(v)==i] for i in range(H)]
    require(all(len(L)==2 for L in table),'lift count')
    return list(zip(*table))

def discrete_tables():
    uv = pads()
    tab = {}
    cats = []
    for a,M in enumerate(G):
        for k,h in enumerate(K):
            tab[a,k] = np.array([[new_u(M,h,v) for v in inputs] for inputs in uv],dtype='int64')
        cells = []
        for j in range(3):
            for v,w in zip(*uv):
                opt = options(K[a],j,v)
                require(opt==options(K[a],j,w),'score should be lift invariant')
                cells.append(opt)
        cats.append(cells)
    return tab,cats

def inspect(F,diag):
    n = NG if diag else NX
    target = (n+1,R) if diag else (n+1,6*NZ,R)
    require(F.dtype==np.int64 and F.shape==target,'shape or dtype')
    require(10*int(F.min())>=9*S and 10*int(F.max())<=14*S,'size')
    require(2*n*np.abs(np.diff(F,axis=0)).max()*2<=5*S,'x slope')
    if not diag:
        require(2*NZ*np.abs(F-np.roll(F,1,axis=1)).max()<=S,'z slope')
    for A in K:
        require(abs(A[0]*A[3]-A[1]*A[2])==1,'unimodular')
        require(all(Q(act(A,t))==Q(t) for t in [(1,0),(0,1),(1,1)]),'isometry')
        for h in K: index(times(A,h))
    for i,flip in [(0,K[1]),(n,K[5])]:
        us = [H*residue(act(flip,pad(j,2)),2)+residue(act(flip,pad(u)))
              for j in range(3) for u in range(H)]
        if diag: require(np.array_equal(F[i],F[i,us]),'axis symmetry')
        else:
            for j,h in enumerate(K):
                other = index(times(flip,h))
                for k in range(NZ+1):
                    require(np.array_equal(F[i,knot(j,k,NZ)],F[i,knot(other,k,NZ),us]),'surface symmetry')

def upper(x,y,d,div=1):
    # Compute an upper bound on S*(x/y)^(1/d)/div. The integer
    # comparison is conclusive even if the initial approximation was off.
    require(x>0 and y>0 and d>0 and div>0,'root inputs')
    m = int((x/y)**(1/d)*(S/div))+1
    require(m>0 and (m*div)**d*y >= S**d*x,'root comparison')
    return m

def xweight(case,g,t,diag):
    a,b = 6*Q(t), Q(act(g,t))
    # 1+(c-.65a)/23 or 1-c/23 on the diagonal.
    e,d = ( (87,92),(77,92) )[case] if diag else ( (118,115),(509,460) )[case]
    ux = upper(a**e,b**e,d,6)
    require(0<ux<S//2,'x weight')
    return ux

@lru_cache(maxsize=100000)
def zweight(case,V,oddnum,oddden,gain,diag):
    # Odds = oddnum/oddden times Q(ALT V)/(4Q(V)).
    q0 = oddnum*Q(act(ALT,V))
    q1 = q0+4*oddden*Q(V)
    qnum,qden = 6*q0,q1
    jnum,jden = 6*Q(V),Q(act(B,V))
    if diag:
        x,y = qden**(case+1)*6**(case*2),qnum**(case+1)*4**(2*case*gain)
        val = upper(x,y,23)
    else:
        x = qden**(20*(case+1))*6**(40*case)*jden**(13*(case+1))
        y = qnum**(20*(case+1))*4**(40*case*gain)*jnum**(13*(case+1))
        val = upper(x,y,460)
    require(0<val<2*S,'z weight')
    return val

def wztable(case,points,cats):
    uniq = list(dict.fromkeys(cats[0]))
    vals = np.array([[zweight(case,v,*opt,False) for opt in uniq] for v in points],dtype=np.int64)
    res = []
    for a in range(6):
        keys = [uniq.index(v) for v in cats[a]]
        p = len(points)//6
        ind = [index(times(K[a],h))*p+i for h in K for i in range(p)]
        res.append(vals[np.ix_(ind,keys)].reshape(len(points),3,H))
    return res

def up(left,right,t):
    return ((S-t)*left+(t+1)*right+(S-1))>>SHIFT

def down(left,right,t):
    return (np.maximum(0,S-1-t)*left+t*right)>>SHIFT

def high(x,y):
    return (x*y+S-1)>>SHIFT

def split_z(vs):
    source = np.array([zcell(NZ,j,*t) for j in range(6) for t in vs],dtype=np.int64).T
    targets = {}
    # Geometric breaks for Z are unchanged when we fold the X output by h^-1.
    for ia,M in enumerate(G):
        geom = [chamber(act(M,act(C,t))) for C in K for t in vs]
        for k,h in enumerate(K):
            tr = [index(times(adj(h),g)) for g in K]
            targets[ia,k] = np.array([zcell(NZ,tr[j],x,y) for j,x,y in geom],dtype=np.int64).T
    return source,targets

def row_data(x,case,n,diag):
    row = []
    for a,M in enumerate(G):
        k,u,v = chamber(act(M,x))
        i,t = interp(n,u,v)
        row.append((i,t,k,xweight(case,M,x,diag)))
    return row

def ratio(total,base):
    require(base.min()>=S//2,'positive interpolant')
    return (total*S+base-1)//base

def certificate(case,diag,F,verbose=True):
    t0 = monotonic()
    inspect(F,diag)
    n = NG if diag else NX
    xs = mesh(n,GG if diag else GX)
    tab,cats = discrete_tables()
    if not diag:
        vs = mesh(NZ,GZ)
        points = [act(h,t) for h in K for t in vs]
        source,targets = split_z(vs)
        wts = wztable(case,points,cats)
        center = np.zeros((2,len(points),3,H),dtype=np.int64)
    else:
        center = np.zeros((2,3,H),dtype=np.int64)
    elapsed = lambda:round(monotonic()-t0,2)
    if verbose:
        print('case',case,'diagonal',diag,'mesh',len(xs),1 if diag else len(points),
              'setup',elapsed(),flush=True)
    worst,witness = 0,None
    for it,x in enumerate(xs):
        i,t = interp(n,*x)
        base = down(F[i],F[i+1],t)
        if not diag:
            lo,hi,a = source
            base = down(base[lo],base[hi],a[:,None])
        base = base.reshape(center.shape[1:])
        center.fill(0)
        for ia,(j,f,k,wx) in enumerate(row_data(x,case,n,diag)):
            row = up(F[j],F[j+1],f)
            u = tab[ia,k]
            if diag:
                v = act(K[ia],x)
                wz = np.array([zweight(case,v,*opt,True) for opt in cats[ia]],dtype=np.int64).reshape(3,H)
                Y = row[u][:,None,:]
            else:
                left,right,alpha = targets[ia,k]
                sel = u[:,None,:]
                Y = up(row[left[None,:,None],sel],row[right[None,:,None],sel],alpha[None,:,None])[:,:,None,:]
                wz = wts[ia]
            center += high(high(wx,wz)[None,...],Y)
        ratios = ratio(center,base[None,...])
        highval = int(ratios.max())
        if highval>worst:
            pos = tuple(map(int,np.unravel_index(ratios.argmax(),ratios.shape)))
            worst = highval
            witness = (x,None if diag else points[pos[1]],pos[0],*pos[-2:])
        if not diag and verbose and (it+1)%125==0:
            print('row',it+1,'theta',worst,'rate',-23*log(worst/S),'elapsed',elapsed(),flush=True)
    count = int(len(xs)*center.size)
    print('case',case,'diagonal',diag,'count',count,'theta',worst,'ratio',worst/S,
          'rate',-23*log(worst/S),'arg',witness,'seconds',elapsed(),flush=True)
    zweight.cache_clear()
    return worst

def trial(case,diag):
    from moment_tables import generate
    f = generate(case,diag)
    require(f.dtype==np.int64 and f.min()>0 and f.max()<200_000_000,'input integers')
    return (f*S + 50_000_000)//100_000_000


L = (Rat(951,1000),Rat(102485,100000))
TAU = Rat(1146,1000)
def exp_bounds(x):
    require(0<x<2,'positive exponential argument')
    s = term = Rat(1)
    for i in range(1,31):
        term = term*x/i
        s += term
    return s,s+2*term*x/31

def constants():
    # The proof explains the singular-value and interpolation estimates.
    # These rational checks record their numerical margins.
    r,J = Rat(2,1),Rat(222,100)
    require((3*J-4)**2>7,'singular bound')
    r3 = Rat(265,100)
    require(r3**2>7,'root of seven')
    prod = (172-7*r3)/108
    require(prod>exp_bounds(Rat(33,100))[1],'stretch')
    require(Rat(19,4)/(3*prod)<Rat(9,8),'mean derivative')
    require(Rat(9,8)**92*J**15*51**8<r**92,'sum of weights')
    for m in G:
        for a,b in product(K,repeat=2):
            require(abs(times(adj(a),times(m,b))[1])<=4,'linear coefficient')
    require(J*Rat(4,3)<3 and (24**2)*J<18**2*Rat(9,2),'chart derivatives')
    for v,x,y in ((J,Rat(21,10),16),(Rat(5),Rat(56,10),70)):
        require((v-1/v)**2*Rat(4,3)<x*x,'log derivative')
        require(2*(v*v+1)*Rat(4,3)<y,'second log derivative')
    ax,az = Rat(24,10),Rat(61,100)
    require(Rat(509,460)*Rat(21,10)<ax and Rat(509,460)*16<18,'first coordinate')
    qd = 70+Rat(56,10)**2/4
    require((Rat(13,10)*Rat(21,10)+2*Rat(56,10))/23<az,'second coordinate')
    require((Rat(13,10)*16+2*qd)/23<8,'second coordinate curvature')
    require(Rat(21,10)+2*Rat(56,10)/23<3 and 16+2*qd/23<24,'diagonal log')
    for dx,dd,sl,target in ((ax,18,Rat(5,2),230),(az,8,1,68),(3,24,Rat(5,2),275)):
        require(2*((dx*dx+dd)*Rat(7,5)+2*dx*3*sl+18*sl)<target,'interpolation constant')
    margin = Rat(8,1000)
    require(L[0]**23*exp_bounds(TAU+margin)[1]<1,'first exponential gain')
    require(L[1]**23<exp_bounds(TAU/2-margin)[0],'second exponential gain')

def conclude(case,diag,theta):
    err = Rat(275,8*GG**2) if diag else Rat(230,8*GX**2)+Rat(68,8*GZ**2)
    floor = Rat(9,10)
    require(Rat(theta,S)+err/floor<L[case],'insufficient margin')
    print('PASS',case,'diagonal',diag,'strictly below',L[case],flush=True)

if __name__=='__main__':
    constants()
    for diag in (True,False):
        for case in (1,0):
            F = trial(case,diag)
            print('hash',hashlib.sha256(F.astype('<i4').tobytes()).hexdigest(),flush=True)
            theta = certificate(case,diag,F)
            conclude(case,diag,theta)
    print('All four inequalities verified.')
