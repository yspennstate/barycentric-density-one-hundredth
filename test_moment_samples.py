"""Check the four near-extremal states with a separate high precision evaluation.

Reuses only the search and the elementary 2-by-2 operations in the decoder
test. This is a diagnostic. The full certificate uses directed integer
bounds in certify_moments.py and does not assume accuracy of Decimal.
"""
from fractions import Fraction as F
from decimal import Decimal, localcontext
from test_moment_decoder import K,B,apply,inv,line,norm,true_odds,check
from moment_tables import generate

S = 2**26
SECTORS = (0,5,3,2,4,1)
def uline(i,bit=0):
    if i<16: return i+16*bit,1
    return 1,2*(i-16)+16*bit

def uindex(w):
    x,y = w
    while (x|y)%2==0: x,y = x//2,y//2
    for i in range(24):
        a,b = uline(i)
        if (a*y-b*x)%16==0: return i
    raise ArithmeticError(w)

def sector(w):
    for i,M in enumerate(K):
        x,y = apply(inv(M),w)
        if x and 0<=F(y,x)<=F(1,2): return i,F(y,x)
    raise ArithmeticError(w)

def candidate(f,X,Z,U,m,diag):
    k,t = sector(X)
    h = inv(K[k])
    j = line(apply(h,m))*24+uindex(apply(h,U))
    y = t*2*(160 if diag else 80)
    a = min(int(y),len(f)-2)
    def interp(i):
        if diag: return F(int(f[i,j]))
        k,r = sector(apply(h,Z))
        s = SECTORS[k]
        pos = (20*(s+1)-40*r if s%2 else 20*s+40*r)%120
        b = int(pos)
        return (1-pos+b)*int(f[i,b,j])+(pos-b)*int(f[i,(b+1)%120,j])
    return (1-y+a)*interp(a)+(y-a)*interp(a+1)

def dec(t):
    return Decimal(int(t.numerator))/Decimal(int(t.denominator))

def replay(f,case,diag,X,Z,U,m):
    a,b,c,k = [(1,0,F(5,4),F(13,10)),(2,2,F(15,4),F(13,5))][case]
    if diag: k=2*c
    ratio = Decimal(0)
    for A in K:
        T,V,Y = (apply(A,v) for v in (X,Z,U))
        Xp,Zp,Up = (apply(B,v) for v in (T,V,Y))
        j = line(apply(A,m))
        odds = true_odds(V,Y,j)
        q = odds/(1+odds)
        e = F(3,2) if line(Y)==2 else 6
        J1,J2 = F(6*norm(X),norm(Xp)),F(6*norm(Z),norm(Zp))
        lx,lz = dec(J1).ln(),dec(J2).ln()
        w = dec(e).ln()*b-dec(6*q).ln()*a+dec(c)*lx-dec(k)*(lx+lz)/2
        ratio += (w/23+lx).exp()*dec(candidate(f,Xp,Zp,Up,(1,0),diag))/6
    return ratio/dec(candidate(f,X,Z,U,m,diag))

def sample(case,diag,x,z,bit,m,u,theta):
    f = (generate(case,diag)*S+50_000_000)//100_000_000
    mark = ((0,1),(1,1),(1,0))[m]
    U = uline(u,bit)
    r = replay(f,case,diag,x,z,U,mark)
    bound = dec(F(theta,S))
    check(r<=bound and bound-r<Decimal('0.000005'),'near-extreme mismatch')
    for A in K:
        t = replay(f,case,diag,*(apply(A,v) for v in (x,z,U,mark)))
        check(abs(r-t)<Decimal('1e-45'),'lack of marking invariance')
    print(case,diag,'evaluated',round(r,11),'integer bound',round(bound,11),flush=True)

if __name__=='__main__':
    with localcontext() as ctx:
        ctx.prec = 64
        sample(0,True,(49,18),(49,18),0,0,15,63226037)
        sample(1,True,(49,18),(49,18),0,1,15,66366898)
        sample(0,False,(601,242),(17,7),0,1,11,63806073)
        sample(1,False,(581,202),(49,18),1,1,5,68761611)
