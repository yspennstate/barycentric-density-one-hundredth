"""Find positive trial functions for the two barycentric moment inequalities.

Only the independently checked inequalities matter. Floating-point iteration
here proposes integers and is not a numerical assumption of the proof.
Python 3.10+ and NumPy. No network or data files needed.
"""
import numpy as np
from math import log, floor
from time import monotonic

# Configurations can be overridden by the caller.
NX, NZ, TWO, NG = 80, 20, 16, 160
SCALE = 100_000_000
STEPS = 76

K = ((1,0,0,1),(-1,1,0,1),(0,1,1,0),(1,-1,1,0),(0,1,-1,1),(1,0,1,-1))
SECT = (0,5,3,2,4,1)
B = (2,2,0,3)
R = (-2,-1,0,2)

def action(A,v):
    a,b,c,d = A
    x,y = v
    return a*x+b*y, c*x+d*y

def inv(A):
    a,b,c,d = A
    return d,-b,-c,a

def q(v):
    x,y = v
    return x*x-x*y+y*y

def fold(v):
    for j,A in enumerate(K):
        x,y = action(inv(A),v)
        if x<0: x,y = -x,-y
        if x and 0<=2*y<=x:
            return j, y/x
    raise ArithmeticError(v)

def coord(v,n):
    k,r = fold(v)
    h = SECT[k]
    a = 2*n*r
    return ((h+1)*n-a if h%2 else h*n+a) % (6*n)

def vector(j,n):
    i,s = divmod(j,n)
    return action(K[SECT.index(i)], (2*n, n-s if i%2 else s))

def ident(v,d):
    x,y = v
    while not (x%2 or y%2):
        if not (x or y): raise ArithmeticError()
        x,y = x//2,y//2
    if y%2: return x*pow(y,-1,d)%d
    return d + (y*pow(x,-1,d)%d)//2

def pad(u,d,lift=0):
    if u<d: return u+lift*d,1
    return 1,2*(u-d)+lift*d

def props(A,m,u,d):
    y = action(A,pad(u,d))
    j = ident(action(A,pad(m,2)),2)
    z = action(B,y)
    w = ident(z,2)
    h = ident(y,2)
    ha = ident(action(R,y),2)
    ja = 2 if j==2 else 1-j
    ratio = (2 if h==j else 5)/(2 if ha==ja else 5)
    return (4,0.25,1)[w]*ratio, 1.5 if h==2 else 6.

def xdata(A,r,n):
    x = (2*n,r)
    y = action(B,action(A,x))
    k,t = fold(y)
    i = min(n-1,floor(t*(2*n)))
    return i,2*n*t-i,k,6*q(x)/q(y)

def zratios(A,v):
    u = action(A,v)
    return q(action(R,u))/(4*q(u)), 6*q(u)/q(action(B,u))

def parameters(case):
    # (a,b,c,half of adjusted sine coefficient, p-2)
    return case+1,2*case,1.25+2.5*case,0.65*(case+1),23

def fixed_endpoints(f,nx,nz,d,diag):
    # Symmetrize rounding at reflection axes.
    h = 3*d//2
    for i in (0,nx):
        v = (2*nx,i)
        ref, = [
            A for A in K[1:] if action(A,v)[1]*v[0]==action(A,v)[0]*v[1]]
        u = [ident(action(ref,pad(m,2)),2)*h + ident(action(ref,pad(j,d)),d)
             for m in range(3) for j in range(h)]
        if diag:
            f[i] = (f[i]+f[i,u])*.5
        else:
            z = [round(coord(action(ref,vector(j,nz)),nz))%(6*nz) for j in range(6*nz)]
            f[i] = (f[i]+f[i][np.ix_(z,u)])*.5

def generate(case=0,diag=False,nx=NX,nz=NZ,d=TWO,ng=NG,steps=STEPS,report=None):
    if diag: nx=ng
    a,b,c,r,P = parameters(case)
    h = 3*d//2
    count = 3*h
    M = 6*nz
    shape = (nx+1,count) if diag else (nx+1,M,count)
    F = np.ones(shape,dtype=np.float64)
    temp = np.empty_like(F)
    start = monotonic()
    tr, rows, w = {}, [], []
    for ia,A in enumerate(K):
        for k,C in enumerate(K):
            def move(v):
                return action(inv(C),action(B,action(A,v)))
            m = ident(action(inv(C),(1,0)),2)
            u = np.array([[ident(move(pad(j,d,l)),d)+m*h for j in range(h)] for l in (0,1)])
            if diag:
                tr[ia,k] = u
            else:
                y = np.array([coord(move(vector(z,nz)),nz) for z in range(M)])
                z0 = y.astype(np.int64)
                alpha = (y-z0)[None,:,None]
                lo = z0[None,:,None]*count+u[:,None,:]
                hi = (z0[None,:,None]+1)%M*count+u[:,None,:]
                tr[ia,k] = lo,hi,alpha
        V = [(2*nx,i) for i in range(nx+1)] if diag else [vector(z,nz) for z in range(M)]
        L,J = np.array([zratios(A,z) for z in V]).T
        odds0,D = np.array([props(A,m,j,d) for m in range(3) for j in range(h)]).T
        odds = L[:,None]*odds0[None,:]
        weight = (D[None,:]**b*(6*odds/(1+odds))**(-a))**(1/P)
        if not diag: weight *= J[:,None]**(-r/P)
        w.append(weight.reshape(-1,3,h))
    for x in range(nx+1):
        row = []
        for ia,A in enumerate(K):
            i,t,k,J = xdata(A,x,nx)
            wx = J**(1+(-c if diag else c-r)/P)/6
            row.append((i,t,tr[ia,k],wx*w[ia][x] if diag else wx))
        rows.append(row)
    if diag:
        xf = np.array([[el[0] for el in row] for row in rows]).T
        fz = np.array([[el[1] for el in row] for row in rows]).T
        u = np.array([[el[2] for el in row] for row in rows]).transpose(1,2,0,3)
        wd = np.array([[el[3] for el in row] for row in rows]).transpose(1,0,2,3)
    for it in range(steps):
        if diag:
            both = np.zeros((2,nx+1,3,h))
            for ia in range(6):
                idx = xf[ia][None,:,None]
                left = F[idx,u[ia]]
                out = left + fz[ia][None,:,None]*(F[idx+1,u[ia]]-left)
                both += wd[ia][None,...]*out[:,:,None,:]
            temp[:] = both.max(axis=0).reshape(nx+1,count)
        else:
            both = np.empty((2,M,3,h))
            for x,row in enumerate(rows):
                both.fill(0)
                for ia,(i,t,(lo,hi,alpha),wx) in enumerate(row):
                    col = (1-t)*F[i]+t*F[i+1]
                    left = col.ravel()[lo]
                    nxt = left+alpha*(col.ravel()[hi]-left)
                    both += (wx*w[ia])[None,...]*nxt[:,:,None,:]
                temp[x] = both.max(axis=0).reshape(M,count)
        if report and ((it+1)%20==0 or it+1==steps):
            ratio = temp/F
            report('step',it+1,'case',case,'diag',diag, 'bounds',
                   round(-P*log(ratio.max()),8), round(-P*log(ratio.min()),8),
                   'elapsed',round(monotonic()-start,2))
        temp /= temp.flat[0]
        F,temp = temp,F
    fixed_endpoints(F,nx,nz,d,diag)
    if report:
        report('node range',F.min(),F.max(),'slopes',2*nx*np.abs(np.diff(F,axis=0)).max(),
               0 if diag else 2*nz*np.abs(F-np.roll(F,1,axis=1)).max())
    return np.rint(SCALE*F).astype(np.int64)

if __name__=='__main__':
    # Show the search diagnostics only. Run certify_moments.py for the proof.
    for flag in (True,False):
        for k in (1,0):
            generate(k,flag,report=print)
