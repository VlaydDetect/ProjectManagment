#!/usr/bin/env python3
"""Phase 4: two reproducible Monte Carlo models for the *academic* Phase 5.
Historical actual data are NOT present. Default input is explicitly a planning proxy.
Usage: python forecast_phase5.py [--history weekly_history_PLANNED_PROXY.csv] [--simulations 50000] [--seed 20261205]
Actual input must have columns completed_tasks_actual and person_hours_actual filled for ALL weeks.
"""
import argparse,csv,json,math,sys
from pathlib import Path
from datetime import date,timedelta
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DIR=Path(__file__).resolve().parent
ROOT=DIR.parent

def load_history(path):
    with open(path,encoding='utf-8-sig',newline='') as fh: rows=list(csv.DictReader(fh))
    if not rows: raise ValueError('История пуста')
    if 'planned_tasks_proxy' in rows[0]:
        kind='PLANNED_PROXY_NOT_OBSERVED'
        counts=np.array([int(r['planned_tasks_proxy']) for r in rows],int)
        hours=np.array([float(r['planned_person_hours_proxy']) for r in rows],float)
    else:
        kind='ACTUAL_HISTORY'
        if any(not r['completed_tasks_actual'].strip() or not r['person_hours_actual'].strip() for r in rows):
            raise ValueError('Фактическая история не заполнена для всех недель: заполните weekly_history_ACTUAL_TEMPLATE.csv')
        counts=np.array([int(r['completed_tasks_actual']) for r in rows],int)
        hours=np.array([float(r['person_hours_actual']) for r in rows],float)
    if np.any(counts<0) or np.any(hours<0): raise ValueError('Отрицательные значения статистики недопустимы')
    if not np.any(counts) or not np.any(hours): raise ValueError('В истории нет положительного throughput либо часов')
    return kind,rows,counts,hours

def simulate(n,seed,counts,hours,tasks,limit=500):
    rng=np.random.default_rng(seed)
    task_count=len(tasks)
    low=np.array([float(t['optimistic_h']) for t in tasks]); mode=np.array([float(t['most_likely_h']) for t in tasks]); high=np.array([float(t['pessimistic_h']) for t in tasks])
    if not np.all(low<=mode) or not np.all(mode<=high):raise ValueError('Некорректные triangular triples')
    w1=np.empty(n,dtype=np.int32);w2=np.empty(n,dtype=np.int32);sums=np.empty(n,float)
    # batches keep RAM bounded
    block=1000
    for a in range(0,n,block):
        b=min(n,a+block)
        choices1=rng.choice(counts,size=(b-a,limit),replace=True)
        achieved1=np.cumsum(choices1,axis=1)>=task_count
        if np.any(~achieved1.any(axis=1)):raise RuntimeError('Model 1 exceed max weeks')
        w1[a:b]=achieved1.argmax(axis=1)+1
        req=rng.triangular(low,mode,high,size=(b-a,len(tasks))).sum(axis=1)
        sums[a:b]=req
        choices2=rng.choice(hours,size=(b-a,limit),replace=True)
        achieved2=np.cumsum(choices2,axis=1)>=req[:,None]
        if np.any(~achieved2.any(axis=1)):raise RuntimeError('Model 2 exceed max weeks')
        w2[a:b]=achieved2.argmax(axis=1)+1
    return w1,w2,sums

def stat(a):
    return {'mean_weeks':round(float(np.mean(a)),3),'p50_weeks':int(np.quantile(a,.50,method='higher')),'p80_weeks':int(np.quantile(a,.80,method='higher')),'p90_weeks':int(np.quantile(a,.90,method='higher')),'std_weeks':round(float(np.std(a)),3)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--history',default=str(ROOT/'input'/'weekly_history_PLANNED_PROXY.csv'))
    ap.add_argument('--simulations',type=int,default=50000);ap.add_argument('--seed',type=int,default=20261205)
    ap.add_argument('--output-dir',default=str(DIR));args=ap.parse_args()
    assert args.simulations>=1000
    kind,weekly,counts,hours=load_history(Path(args.history))
    with open(ROOT/'input'/'academic_phase5_tasks_3point.csv',encoding='utf-8-sig') as f:tasks=list(csv.DictReader(f))
    weeks1,weeks2,effort=simulate(args.simulations,args.seed,counts,hours,tasks)
    active1,active2,_=simulate(20000,args.seed+1,counts[counts>0],hours[hours>0],tasks)
    seed_alt1,seed_alt2,_=simulate(10000,args.seed+2,counts,hours,tasks)
    start=date(2026,12,14)
    r={
      'status':'ILLUSTRATIVE_NOT_VERIFIED_ACTUAL_HISTORY' if kind.startswith('PLANNED') else 'OBSERVED_DATA',
      'history_kind':kind, 'history_weeks':[x['week'] for x in weekly],
      'historical_task_throughput_empirical_values':counts.tolist(),
      'historical_team_weekly_hours_empirical_values':hours.tolist(),
      'num_academic_phase5_tasks':len(tasks),
      'threepoint_total_hours':{k:round(sum(float(t[v]) for t in tasks),2) for k,v in [('optimistic','optimistic_h'),('most_likely','most_likely_h'),('pessimistic','pessimistic_h')]},
      'simulations':args.simulations,'seed':args.seed,
      'model_1_throughput':stat(weeks1),'model_2_hours_triangular':stat(weeks2),
      'sampled_phase5_hours_mean':round(float(effort.mean()),2),
      'sensitivity_active_only':{'model_1':stat(active1),'model_2':stat(active2)},
      'sensitivity_alternative_seed':{'model_1':stat(seed_alt1),'model_2':stat(seed_alt2)},
      'forecast_start_monday':start.isoformat(),
      'p80_projected_friday':{'model_1':(start+timedelta(days=(stat(weeks1)['p80_weeks']-1)*7+4)).isoformat(),'model_2':(start+timedelta(days=(stat(weeks2)['p80_weeks']-1)*7+4)).isoformat()},
      'definitions':{'P80':'Минимальное целое число недель, в которое укладывается не менее 80% симуляций',
                     'model_1':'Каждую неделю случайно выбираем число задач из дискретной истории с возвращением, пока не выполнено N работ.',
                     'model_2':'На каждой итерации суммируем 16 независимых triangular оценок трудозатрат; по неделям берём мощность в часах из дискретной истории, пока не покрыт объём работ.',
                     'no_actual':'Недельный план не является наблюдением; прогноз пока нельзя считать эмпирическим.'}
    }
    out=Path(args.output_dir);out.mkdir(exist_ok=True,parents=True)
    with open(out/'forecast_results.json','w',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
    maxima=max(np.quantile(weeks1,.99),np.quantile(weeks2,.99))
    with open(out/'forecast_histogram.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['week','model1_probability','model2_probability','model1_cdf','model2_cdf'])
        for k in range(1,int(maxima)+4):
            writer.writerow([k,round(float(np.mean(weeks1==k)),5),round(float(np.mean(weeks2==k)),5),round(float(np.mean(weeks1<=k)),5),round(float(np.mean(weeks2<=k)),5)])
    fig,ax=plt.subplots(figsize=(9,4.4))
    upper=int(maxima)+3
    xx=np.arange(1,upper+1)
    ax.plot(xx,[float(np.mean(weeks1<=i)) for i in xx],marker='o',ms=2,label='Модель 1 · задачи/неделю')
    ax.plot(xx,[float(np.mean(weeks2<=i)) for i in xx],marker='s',ms=2,label='Модель 2 · часы/неделю + Triangular')
    ax.axhline(.8,linestyle='--',linewidth=1,label='P80 = 80%')
    ax.set_xlabel('Календарные недели от старта фазы 5');ax.set_ylabel('Вероятность завершения к этой неделе')
    ax.set_ylim(0,1.02);ax.grid(alpha=.22);ax.legend(loc='lower right',fontsize=8)
    fig.tight_layout();fig.savefig(out/'forecast_cdf.png',dpi=180);plt.close(fig)
    print(json.dumps({k:r[k] for k in ('history_kind','model_1_throughput','model_2_hours_triangular','threepoint_total_hours','sensitivity_active_only','p80_projected_friday')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
