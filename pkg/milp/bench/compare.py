# Checks milp-solve against HiGHS: compare.py DIR_OF_MPS PATH_TO_MILP_SOLVE SECONDS [CUT_ROUNDS [THREADS]] (needs highspy, numpy)
import highspy,subprocess,json,sys,glob,time,os,numpy as np
from concurrent.futures import ThreadPoolExecutor
d,exe,lim=sys.argv[1],sys.argv[2],int(sys.argv[3]); fs=sorted(glob.glob(d+'/*.mps'))
def ours(f):
    r=subprocess.run([exe,f,str(lim)]+sys.argv[4:],capture_output=True,text=True,timeout=lim+30)
    return json.loads(r.stdout) if r.returncode==0 else {'status':'CRASH '+(r.stderr or '')[-200:],'objective':None,'values':[],'nodes':0,'pivots':0,'cuts':0,'ms':0,'bound':None}
with ThreadPoolExecutor(6) as ex: O=list(ex.map(ours,fs))
bad=0
for f,o in zip(fs,O):
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.setOptionValue('time_limit',float(lim)); h.setOptionValue('mip_rel_gap',1e-6); h.readModel(f)
    t=time.time(); h.run(); ht=1000*(time.time()-t); st=h.modelStatusToString(h.getModelStatus()); hv=h.getInfo().objective_function_value; lp=h.getLp()
    note='ok'
    if o['status'] in('optimal','feasible'):
        x=np.array(o['values']); s=highspy.HighsSolution(); s.col_value=list(x); 
        A=lp.a_matrix_; ax=np.zeros(lp.num_row_); 
        for j in range(lp.num_col_):
            for k in range(A.start_[j],A.start_[j+1]): ax[A.index_[k]]+=A.value_[k]*x[j]
        rl,ru=np.array(lp.row_lower_),np.array(lp.row_upper_); viol=max([0]+list(np.maximum(rl-ax,ax-ru)/np.maximum(1,np.minimum(abs(rl),abs(ru)))))
        if viol>2e-6: note=f'WRONG violates {viol:.1e}'; bad+=1
        elif o['status']=='optimal' and st=='Optimal' and abs(o['objective']-hv)>2e-6*max(1,abs(hv)): note='WRONG objective'; bad+=1
        elif o['status']=='feasible': note=f"limit, gap to best {100*abs(o['objective']-hv)/max(1,abs(hv)):.2f}%"
    elif not(o['status']=='infeasible' and st=='Infeasible') and not (o['status']=='unbounded' and 'nbounded' in st): note='CHECK'; bad+=o['status']!='unknown'
    print(f"{os.path.basename(f)[:-4]:12} {lp.num_row_:4}x{lp.num_col_:<5} {o['status'][:60]:11} {o['objective'] if o['objective'] is None else round(o['objective'],4)!s:>12} | HiGHS {st[:10]:10} {hv:12.4f} | {o['ms']:9.1f} ms vs {ht:8.1f} | nodes {o['nodes']} pivots {o['pivots']} cuts {o['cuts']} | {note}")
print('wrong:',bad,'of',len(fs))
