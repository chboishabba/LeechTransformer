import itertools as it,random,math
T=(-1,0,1); rng=random.Random(369)
def enc(x): return (sum((v!=0)<<i for i,v in enumerate(x)),sum((v==1)<<i for i,v in enumerate(x)))
def dec(a,n): return tuple(0 if not (a[0]>>i&1) else 1 if a[1]>>i&1 else -1 for i in range(n))
def add(a,b,m):
 s,p=a;t,q=b; n=s^p; r=t^q; z=m^s; w=m^t
 P=(p&w)|(z&q)|(n&r);N=(n&w)|(z&r)|(p&q);return P|N,P
def mul(a,b):
 s,p=a;t,q=b; u=s&t;return u,u&~(p^q)
def choose(a,branches,m):
 s,p=a; masks=(s^p,m^s,p);return tuple(sum(v[k]&mask for v,mask in zip(branches,masks)) for k in (0,1))
def bal(x):return (x+1)%3-1
count=0
for x,y in it.product(T,repeat=2):
 assert dec(add(enc([x]),enc([y]),1),1)==(bal(x+y),)
 assert dec(mul(enc([x]),enc([y])),1)==(bal(x*y),);count+=2
for a,*b in it.product(T,repeat=4):
 assert dec(choose(enc([a]),[enc([v]) for v in b],1),1)==(b[a+1],);count+=1
print('Scalar mask operation checks:',count)
checks=0
for n in (33,384,2048):
 for _ in range(32):
  rows=[tuple(rng.choice(T) for _ in range(n)) for j in range(4)]
  for k in range(0,n,32):
   a,b,c,d=[v[k:k+32] for v in rows];m=(1<<len(a))-1
   A,B,C,D=map(enc,(a,b,c,d))
   assert dec(add(A,B,m),len(a))==tuple(bal(x+y) for x,y in zip(a,b))
   assert dec(mul(A,B),len(a))==tuple(bal(x*y) for x,y in zip(a,b))
   assert dec(choose(A,[B,C,D],m),len(a))==tuple((y,z,w)[x+1] for x,y,z,w in zip(a,b,c,d));checks+=3*len(a)
print('Packed lane checks:',checks)
# Independent full site-specific ternary table evaluation and recentered chart.
checks=0
for n in (33,384):
 table={k:tuple(rng.choice(T) for _ in range(n)) for k in it.product(T,repeat=3)}
 for chart in (0,1):
  for _ in range(27):
   fields=[tuple(rng.choice(T) for _ in range(n)) for _ in range(3)]
   for pos in range(0,n,32):
    f=[v[pos:pos+32] for v in fields];m=(1<<len(f[0]))-1
    if chart: f=[tuple(bal(x+1) for x in v) for v in f]
    def rec(prefix,depth):
     if depth==3:
      key=tuple(bal(x-1) for x in prefix) if chart else prefix
      vals=table[key][pos:pos+32];return enc([bal(v+1) for v in vals] if chart else vals)
     return choose(enc(f[depth]),[rec(prefix+(x,),depth+1) for x in T],m)
    out=dec(rec((),0),len(f[0]));out=tuple(bal(v-1) for v in out) if chart else out
    assert out==tuple(table[tuple(v[i] for v in fields)][i] for i in range(pos,pos+len(out)));checks+=len(out)
print('Site-specific table output checks, two charts:',checks)
print('Original GELU at unit input:',(1+math.erf(1/math.sqrt(2)))/2)
