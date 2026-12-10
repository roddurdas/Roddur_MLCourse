"""Recreate source transcriptions and compute latent/physical benchmark comparison."""
import csv
from pathlib import Path
from vasist.settings import ROOT, NAMES, LOWER, UPPER, BENCHMARK, physical

out=ROOT/'tables'; out.mkdir(exist_ok=True)
def write(name,header,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n'); w.writerow(header); w.writerows(rows)

write('latent_parameters.csv',['index','parameter','lower','upper','benchmark_latent'],
      [[i,n,l,u,t] for i,(n,l,u,t) in enumerate(zip(NAMES,LOWER,UPPER,BENCHMARK))])
priors=[['T1','K','uniform(0,T2)','hierarchical'],['T2','K','uniform(0,T3)','hierarchical'],
        ['T3','K','uniform(0,Tconnect)','Tconnect at tau=0.1'],
        ['log_delta','cgs','Pphot in [1e-3,1e2] bar','released code uniform in log10(Pphot); paper wording ambiguous'],
        ['alpha','dimensionless','uniform(1,2)',''],['T0 / T_int','K','uniform(300,2300)',''],
        ['C/O','number ratio','uniform(0.1,1.6)',''],['Fe/H','dex','uniform(-1.5,1.5)',''],
        ['log_X_Fe','dex','uniform(-2.3,1)','relative equilibrium cloud abundance'],
        ['log_X_MgSiO3','dex','uniform(-2.3,1)','relative equilibrium cloud abundance'],
        ['fsed','dimensionless','uniform(0,10)',''],['log_Kzz','log10(cm^2/s)','uniform(5,13)',''],
        ['sigma_g','dimensionless','uniform(1.05,3)',''],['R_P','R_J','uniform(0.9,2)',''],
        ['log_g','log10(cm/s^2)','uniform(2,5.5)',''],['log_Pquench','log10(bar)','uniform(-6,3)','']]
write('table1_priors.csv',['parameter','unit','printed_prior','implementation_note'],priors)
printed={0:.55,1:0,2:-5,3:-.86,4:-.65,5:3,6:8.5,7:2,8:3.75,9:1,10:1063.6,
         11:687.6,12:484.7,13:330.6,14:1.39,15:-7.51}
t=physical(BENCHMARK)
write('table2_benchmark.csv',['parameter','paper_table2','code_transformed','code_latent'],
      [[NAMES[i],printed[i],t[i],BENCHMARK[i]] for i in range(16)])
write('paper_compute.csv',['quantity','value','unit','source_or_assumption'],[
    ['training_pairs',12000000,'pairs','paper section 3.1'],
    ['upstream_pairs',1024*4096,'pairs','upstream generate.py'],
    ['simulation_time',4.5,'seconds/pair','paper section 3.4'],
    ['generation_cpu_hours',15000,'CPU hours','12e6 * 4.5 / 3600'],
    ['ideal_days_at_30_cores',15000/30/24,'days','perfect scaling estimate; not measurement'],
    ['paper_gpu_training',13,'hours','GTX 1080 Ti; not CPU estimate'],
    ['paper_multinest_wall_time',134,'hours','440 CPUs'],
    ['paper_posterior_samples',30740,'draws/retrieval','paper section 3.4'],
    ['sigma_code',1.25754e-17,'W m^-2 um^-1','upstream ees.py'],
    ['sigma_printed',.1257e-17,'W m^-2 um^-1','PDF section 3.2']])
