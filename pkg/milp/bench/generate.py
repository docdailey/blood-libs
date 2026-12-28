# Writes test problems as MPS files: generate.py OUT_DIR (needs highspy, numpy)
import numpy as np, highspy, os, sys, json, time
d=sys.argv[1]; os.makedirs(d,exist_ok=True)
inf=float('inf')
def write(name,c,A,rl,ru,lo,hi,whole):
    n=len(c); out=['NAME '+name,'ROWS',' N OBJ']; kind=[]
    for i in range(len(rl)):
        k='E' if rl[i]==ru[i] else 'L' if ru[i]<inf else 'G'; kind.append(k); out.append(f' {k} R{i}')
    out.append('COLUMNS'); mk=None
    for j in range(n):
        if whole[j]!=mk:
            if mk is not None or whole[j]: out.append(f" M{j} 'MARKER' '{'INTORG' if whole[j] else 'INTEND'}'")
            mk=whole[j]
        out.append(f' X{j} OBJ {float(c[j])!r}')
        for i in np.flatnonzero(A[:,j]): out.append(f' X{j} R{i} {float(A[i,j])!r}')
    if mk: out.append(" MZ 'MARKER' 'INTEND'")
    out.append('RHS')
    for i,k in enumerate(kind): out.append(f' RHS R{i} {float(rl[i] if k=="G" else ru[i])!r}')
    r=[f' RNG R{i} {float(ru[i]-rl[i])!r}' for i,k in enumerate(kind) if k=='L' and rl[i]>-inf]
    if r: out+=['RANGES']+r
    out.append('BOUNDS')
    for j in range(n):
        if lo[j]==-inf: out.append(f' MI B X{j}')
        else: out.append(f' LO B X{j} {float(lo[j])!r}')
        out.append(f' PL B X{j}' if hi[j]==inf else f' UP B X{j} {float(hi[j])!r}')
    out.append('ENDATA'); open(f'{d}/{name}.mps','w').write('\n'.join(out)+'\n')
g=np.random.default_rng(7); I=np.full
for s in range(12): # general mixed
    n=int(g.integers(5,30)); m=int(g.integers(3,20)); A=np.round(g.normal(0,5,(m,n)),2)*(g.random((m,n))<.6); x0=g.integers(0,5,n).astype(float); b=A@x0
    w=g.random(n)<.6; ru=b+g.random(m)*5; rl=np.where(g.random(m)<.4,b-g.random(m)*5,-inf)
    write(f'mixed{s}',np.round(g.normal(0,10,n),2),A,rl,ru,np.zeros(n),I(n,10.),w)
for s,(m,n) in enumerate([(30,60),(60,120),(100,250)]): # LPs
    A=np.round(g.random((m,n))*9,2)*(g.random((m,n))<.3); x0=g.random(n)*3
    write(f'lp{s}',np.round(g.random(n)*10+1,2),A,A@x0,I(m,inf),np.zeros(n),I(n,inf),[False]*n)
for s,(m,n) in enumerate([(5,30),(5,50),(10,50)]): # multi-knapsack
    A=g.integers(5,100,(m,n)).astype(float); c=-(A.mean(0)+g.integers(0,30,n)).round()
    write(f'mknap{s}',c,A,I(m,-inf),np.floor(A.sum(1)/2),np.zeros(n),I(n,1.),[True]*n)
for s,(m,n) in enumerate([(40,120),(80,250)]): # set cover
    A=(g.random((m,n))<.08).astype(float); A[np.arange(m),g.integers(0,n,m)]=1
    write(f'cover{s}',g.integers(1,20,n).astype(float),A,I(m,1.),I(m,inf),np.zeros(n),I(n,1.),[True]*n)
for s,(f,k) in enumerate([(8,20),(12,30)]): # facility location (DC choice)
    n=f+f*k; P=g.random((f,2)); Q=g.random((k,2)); D=np.linalg.norm(P[:,None]-Q[None],axis=2); dem=g.integers(5,30,k)
    c=np.r_[g.integers(80,160,f),np.round(D*10*dem,2).ravel()]; rows=[];rl=[];ru=[]
    for j in range(k): r=np.zeros(n); r[[f+i*k+j for i in range(f)]]=1; rows.append(r);rl.append(1);ru.append(1)
    for i in range(f): r=np.zeros(n); r[f+i*k:f+(i+1)*k]=dem; r[i]=-round(2.5*dem.sum()/f); rows.append(r);rl.append(-inf);ru.append(0)
    write(f'facility{s}',c,np.array(rows),rl,ru,np.zeros(n),I(n,1.),[True]*f+[False]*(f*k))
for s,k in enumerate([10,20]): # assignment w/ capacity (GAP)
    a=5; w=g.integers(5,25,(a,k)); c=g.integers(10,50,(a,k)); n=a*k; rows=[];rl=[];ru=[]
    for j in range(k): r=np.zeros(n); r[j::k]=1; rows.append(r);rl.append(1);ru.append(1)
    for i in range(a): r=np.zeros(n); r[i*k:(i+1)*k]=w[i]; rows.append(r);rl.append(-inf);ru.append(int(.8*w[i].sum()/a)+8)
    write(f'gap{s}',c.ravel(),np.array(rows),rl,ru,np.zeros(n),I(n,1.),[True]*n)
for s,(n,h) in enumerate([(30,1),(45,2)]): # store routes, 1-3 stops
    P=g.random((n,2))*300; v=g.integers(600,1200,n); DC=np.array([150,150]); f=np.linalg.norm(P-DC,axis=1); cols=[];cost=[]
    D=np.linalg.norm(P[:,None]-P[None],axis=2)
    for i in range(n):
        cols.append((i,));cost.append(2*f[i])
        for j in range(i+1,n):
            if v[i]+v[j]<=2850: cols.append((i,j));cost.append(f[i]+D[i,j]+f[j])
            for l in range(j+1,n):
                if v[i]+v[j]+v[l]<=2700 and max(D[i,j],D[i,l],D[j,l])<110: cols.append((i,j,l));cost.append(min(f[a]+D[a,b]+D[b,e]+f[e] for a,b,e in((i,j,l),(i,l,j),(j,i,l))))
    A=np.zeros((n,len(cols)));
    for q,cc in enumerate(cols): A[list(cc),q]=1
    write(f'routes{s}',np.round(cost,1),A,I(n,1.),I(n,1.),np.zeros(len(cols)),I(len(cols),1.),[True]*len(cols))
write('infeas',[1,1],np.array([[2.,4.]]),[7],[7],[0,0],[9,9],[True,True])
