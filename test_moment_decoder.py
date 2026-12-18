"""Independent exact tests of reverse decoding on complete finite word sets.

Use Python 3.10+. No external packages or data files required.
"""
from fractions import Fraction as F
from itertools import product
from collections import defaultdict
from math import gcd

I = ((1,0),(0,1))
J = ((-1,1),(0,1))
S = ((0,1),(1,0))
B = ((2,2),(0,3))
C = ((-2,1),(-1,2))
V = ((1,0),(1,2))
U = ((1,0),(0,1))

def check(val,why):
    if not val: raise ArithmeticError(why)

def mat(M,N):
    return tuple(tuple(sum(a*b for a,b in zip(row,col)) for col in zip(*N)) for row in M)

def apply(M,v):
    return tuple(a*v[0]+b*v[1] for a,b in M)

def inv(M):
    (a,b),(c,d) = M
    return ((d,-b),(-c,a))

def det(M):
    (a,b),(c,d) = M
    return a*d-b*c

def canonical(M):
    data = sum(M,())
    g = gcd(*data)
    if next(u for u in data if u)<0: g = -g
    return tuple(tuple(e//g for e in row) for row in M)

def line(v,p=2):
    x,y = v
    while x%p==0 and y%p==0:
        check(x or y,'zero line')
        x,y = x//p,y//p
    return x*pow(y,-1,p)%p if y%p else p

def norm(v):
    x,y = v
    return x*x-x*y+y*y

def label(M):
    A = canonical(M)
    labs = {line(col,3) for col in zip(*A) if any(u%3 for u in col)}
    check(len(labs)==1 and 2 not in labs,'rank one at three')
    v = next(iter(labs))
    return 2 if v==3 else v

def seen(W,A,z,u):
    # Guess A, remove it and B, then read the *preceding* image label.
    rest = canonical(mat(inv(mat(A,B)),W))
    V = apply(rest,apply(inv(B),z))
    Y = apply(rest,apply(inv(B),u))
    w = line(apply(B,Y))
    # The two raw first-digit scores have ratio 4, 1/4, or 1.
    score = (F(4),F(1),F(2))[w]*(2 if line(Y)==label(rest) else 5)
    # Keep the norm in the denominator. The action of J preserves the
    # input norm under the alternate branch only up to normalization.
    return rest,score,V,Y

def true_odds(V,Y,j):
    x,y = V
    altY = (-2*Y[0]-Y[1],2*Y[1])
    altj = 1-j if j<2 else 2
    ratio = F(2 if line(Y)==j else 5,2 if line(altY)==altj else 5)
    w = line(apply(B,Y))
    return (F(4),F(1,4),1)[w]*ratio*F(norm((-2*x-y,2*y)),4*norm(V))

def decoded(AB,A,z,u):
    first = seen(AB,A,z,u)
    other = seen(AB,mat(A,J),z,u)
    check(first[0]!=other[0],'distinct residuals')
    y = apply(B,first[2])
    h = apply(B,other[2])
    jh = apply(J,h)
    check(y[0]*jh[1]==y[1]*jh[0],'real branch')
    # The two branches give V and B^-1 J B V. Use common scale through Q(BV).
    odds = first[1]/other[1]*F(norm(other[2])*norm(y),norm(first[2])*norm(h))
    return odds,first[0]

K = (I,J,S,mat(J,S),mat(S,J),mat(mat(S,J),S))
def audit(n):
    fibers = defaultdict(int)
    weights = defaultdict(F)
    decisions = 0
    for choices in product(K,repeat=n):
        W,AB = I,I
        for A in choices:
            W = mat(mat(B,A),W)
            AB = mat(mat(A,B),AB)
        check(canonical(mat(inv(B),mat(W,B)))==canonical(AB),'conjugation')
        g = canonical(mat(C,mat(inv(W),C)))
        D = abs(det(g))
        check(D==abs(det(canonical(W))),'primitive determinant')
        fibers[g] += 1
        det_scores = []
        for z,u in product(V,U):
            Z,Y = z,u
            ratios = []
            d = F(1)
            for A in choices:
                v,y = apply(A,Z),apply(A,Y)
                d *= F(3,2) if line(y)==2 else 6
                ratios.append(true_odds(v,y,line(apply(A,(1,0)))))
                Z,Y = apply(B,v),apply(B,y)
            det_scores.append(d)
            rem = canonical(AB)
            assigned = F(1,2)
            for i in range(n-1,0,-1):
                possible = [a for a in K if line(apply(a,(1,0)))==label(rem)]
                check(len(possible)==2 and choices[i] in possible,'two choices')
                r,nextrem = decoded(rem,choices[i],z,u)
                check(r==ratios[i-1],'true coded odds')
                r2,_ = decoded(rem,mat(choices[i],J),z,u)
                check(r*r2==1,'inverted odds')
                assigned *= r/(1+r)
                rem = nextrem
                decisions += 1
            check(rem==canonical(mat(choices[0],B)),'end of decoding')
            weights[g,z,u] += assigned
        check(max(det_scores)==D,'one column attains the minimum content')
    check(max(fibers.values())<=2**n,'fiber size')
    check(max(weights.values())<=1,'fiber Kraft bound')
    print('length',n,'words',sum(fibers.values()),'products',len(fibers),
          'largest fiber',max(fibers.values()),'decisions',decisions,
          'largest assigned sum',max(weights.values()),flush=True)

if __name__=='__main__':
    for n in range(1,6):
        audit(n)
