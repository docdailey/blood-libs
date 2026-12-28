"""Writes the large test problems of BENCHMARKS.md, all made up from fixed random seeds.

python3 large.py FOLDER    (needs numpy, scipy and highspy)
"""
import pathlib, random, sys
import highspy
import numpy as np
import scipy.sparse as sp

OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
g = np.random.default_rng(5); inf = highspy.kHighsInf

def write(name,c,A,rl,ru,lo,hi,whole):
    A=sp.csc_matrix(A); m,n=A.shape; h=highspy.Highs(); h.setOptionValue('output_flag',False); lp=highspy.HighsLp(); lp.num_col_=n; lp.num_row_=m
    lp.col_cost_=np.asarray(c,float); lp.col_lower_=np.asarray(lo,float); lp.col_upper_=np.asarray(hi,float); lp.row_lower_=np.asarray(rl,float); lp.row_upper_=np.asarray(ru,float)
    lp.a_matrix_.format_=highspy.MatrixFormat.kColwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data
    if any(whole): lp.integrality_=[highspy.HighsVarType.kInteger if w else highspy.HighsVarType.kContinuous for w in whole]
    h.passModel(lp); h.writeModel(str(OUT/f'{name}.mps')); print(name,m,n,A.nnz)
def facility(name,f,k,near): # open sites, each customer served by one of its nearest
    P=g.random((f,2)); Q=g.random((k,2));d=g.integers(5,30,k).astype(float); r=[]; q=[]; v=[]; c=list(g.integers(300,900,f).astype(float)); n=f; row=k+f
    for j in range(k):
        D=np.linalg.norm(P-Q[j],axis=1)
        for i in np.argsort(D)[:near]:
            c.append(round(D[i]*60*d[j]/10,2)); r+=[j,k+i,row];q+=[n,n,n];v+=[1.,d[j],1.]; r.append(row);q.append(i);v.append(-1.); row+=1;n+=1
    cap=np.round(4*d.sum()/f)
    for i in range(f): r.append(k+i);q.append(i);v.append(-cap)
    A=sp.coo_matrix((v,(r,q)),shape=(row,n)); write(name,c,A,[1.]*k+[-inf]*(row-k),[1.]*k+[0.]*(row-k),np.zeros(n),np.ones(n),[True]*n)
def transport(name,a,b):
    dem=g.integers(5,50,b).astype(float); sup=np.ceil(g.dirichlet(np.ones(a)*5)*dem.sum()*1.15); c=np.round(g.random(a*b)*90+10,1)
    A=sp.vstack([sp.kron(sp.eye(a),np.ones((1,b))),sp.kron(np.ones((1,a)),sp.eye(b))]); write(name,c,A,np.r_[[-inf]*a,dem],np.r_[sup,[inf]*b],np.zeros(a*b),np.full(a*b,inf),[])
def cover(name,m,n,den):
    A=sp.random(m,n,den,random_state=3,data_rvs=np.ones).tolil(); 
    for i in range(m): A[i,g.integers(0,n)]=1; A[i,g.integers(0,n)]=1
    write(name,g.integers(1,30,n),A,np.ones(m),[inf]*m,np.zeros(n),np.ones(n),[True]*n)
def write_text(name,rows,cols):
    with open(OUT/f'{name}.mps','w') as f:
        f.write(f'NAME {name}\nROWS\n N obj\n'+''.join(f' {t} r{i}\n' for i,(t,_) in enumerate(rows))+'COLUMNS\n')
        for j,(c,es) in enumerate(cols): f.write(f' x{j} obj {c}\n'+''.join(f' x{j} r{i} 1\n' for i in es))
        f.write('RHS\n'+''.join(f' RHS r{i} {b}\n' for i,(_,b) in enumerate(rows))+'ENDATA\n')

# The order matters: they share one stream of random numbers.
facility('fac-s', 40, 400, 8); facility('fac-m', 150, 3000, 10)
transport('tr-m', 50, 1000); transport('tr-l', 200, 2500)
cover('cov-m', 1000, 8000, .004); cover('cov-l', 4000, 40000, .002)
R = random.Random(5); m = 20000
write_text('cov-xl', [('G', 1)] * m, ((R.randint(1, 30), R.sample(range(m), 10)) for _ in range(300000)))
a, b = 1000, 1500
write_text('tr-xl', [('G', 10)] * b + [('L', 20)] * a, ((R.randint(5, 99), (t, b + q)) for q in range(a) for t in range(b)))
