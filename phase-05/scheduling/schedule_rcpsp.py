#!/usr/bin/env python3
"""Reproducible heuristic RCPSP for CampusEvents 24 implementation activities.
2-hour *working* slots, 4 slots/day (09-11, 11-13, 14-16, 16-18), Mon-Fri.
Three renewable role capacities: Frontend:1, Backend:1, QA_UX:1.
Serial schedule generation scheme (SGS), 12 priority rules + seeded random eligible lists.
DOES NOT claim global optimality; chooses best observed feasible schedule.
"""
from pathlib import Path
from datetime import datetime,timedelta,date,time
import argparse,json,csv,math,random,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DIR=Path(__file__).resolve().parent
ROOT=DIR.parent
SLOT_H=2
START=date(2027,1,11)

def read_input(path):
    obj=json.loads(Path(path).read_text(encoding='utf-8')); cap=obj['resources'];tasks=obj['tasks']
    ids=[t['id'] for t in tasks];assert len(tasks)==24 and len(set(ids))==len(ids)
    taskmap={t['id']:t for t in tasks}
    for t in tasks:
        assert t['duration_hours']>0 and t['duration_hours']%2==0
        assert all(p in taskmap and p!=t['id'] for p in t['predecessors'])
        assert all(0<=n<=cap[r] for r,n in t['resource_requirements'].items())
    # topological order via Kahn
    depcount={i:len(taskmap[i]['predecessors']) for i in ids};suc={i:[] for i in ids}
    for i in ids:
        for p in taskmap[i]['predecessors']:suc[p].append(i)
    q=[x for x in ids if depcount[x]==0];order=[]
    while q:
        i=q.pop(0);order.append(i)
        for j in suc[i]:
            depcount[j]-=1
            if depcount[j]==0:q.append(j)
    assert len(order)==len(ids),'Cycle detected'
    return cap,tasks,taskmap,suc,order

def static_metrics(taskmap,suc,top):
    es={};ef={}
    for i in top:
        es[i]=max((ef[p] for p in taskmap[i]['predecessors']),default=0)
        ef[i]=es[i]+taskmap[i]['duration_hours']//SLOT_H
    cp=max(ef.values())
    ls={};lf={}
    for i in reversed(top):
        lf[i]=min((ls[j] for j in suc[i]),default=cp)
        ls[i]=lf[i]-taskmap[i]['duration_hours']//SLOT_H
    free={i:min((es[j] for j in suc[i]),default=cp)-ef[i] for i in top}
    return dict(es=es,ef=ef,ls=ls,lf=lf,slack={i:ls[i]-es[i] for i in top},free=free,cp_slots=cp)

HEURISTICS=['SLK','FREE','LST','LFT','LSTLFT','GRPW','LPT','MIS','GRD','GRWC','GCRWC','ROT']
def score(task_id,rule,taskmap,suc,met,capacity):
    t=taskmap[task_id];d=t['duration_hours']//SLOT_H;weight=sum(t['resource_requirements'].values());successors=suc[task_id]
    a={'SLK':met['slack'][task_id], 'FREE':met['free'][task_id], 'LST':met['ls'][task_id],
       'LFT':met['lf'][task_id], 'LSTLFT':met['ls'][task_id]+met['lf'][task_id],
       'GRPW':-(d+sum(taskmap[j]['duration_hours']//SLOT_H for j in successors)),
       'LPT':-d, 'MIS':-len(successors),'GRD':-d*weight,'GRWC':-weight,
       'GCRWC':-(weight+sum(sum(taskmap[j]['resource_requirements'].values()) for j in successors)),
       'ROT':-sum(v/capacity[k] for k,v in t['resource_requirements'].items())/d}
    return a[rule]

def serial_sgs(capacity,taskmap,suc,metrics,top,rule,random_order=None):
    done={};usage={r:collections.defaultdict(int) for r in capacity}
    ids=list(taskmap)
    while len(done)<len(ids):
        feasible=[i for i in ids if i not in done and all(p in done for p in taskmap[i]['predecessors'])]
        if not feasible:raise AssertionError('No eligible nodes')
        if random_order is None:
            j=min(feasible,key=lambda i:(score(i,rule,taskmap,suc,metrics,capacity),i))
        else:
            j=min(feasible,key=lambda i:(random_order[i],i))
        dur=taskmap[j]['duration_hours']//SLOT_H
        earliest=max((done[p][1] for p in taskmap[j]['predecessors']),default=0)
        demands=taskmap[j]['resource_requirements']
        start=earliest
        while True:
            # Non-preemptive within the work-slot calendar
            if all(all(usage[r][q]+need<=capacity[r] for q in range(start,start+dur)) for r,need in demands.items()):break
            start+=1
            if start>10000:raise RuntimeError('No feasible schedule found')
        done[j]=(start,start+dur)
        for r,need in demands.items():
            for k in range(start,start+dur):usage[r][k]+=need
    return done,usage

def check_schedule(done,cap,taskmap):
    assert len(done)==len(taskmap)
    makespan=max(v[1] for v in done.values())
    arr={r:np.zeros(makespan,dtype=int) for r in cap}
    checks=0
    for id_,(s,e) in done.items():
        t=taskmap[id_];assert e-s==t['duration_hours']//SLOT_H
        for pred in t['predecessors']:
            assert done[pred][1]<=s,('precedence',id_,pred);checks+=1
        for r,v in t['resource_requirements'].items():arr[r][s:e]+=v
    for r,a in arr.items():assert np.all(a<=cap[r]),r
    return {'precedence_edges_checked':checks,'slots_checked':makespan,'resource_capacities_respected':True,'nonpreemption_respected':True,'all_tasks_scheduled':True}

def slot_start(slot,base=START):
    day=slot//4;part=slot%4;weekday=base+timedelta(days=(day//5)*7+day%5)
    return datetime.combine(weekday,time(hour=[9,11,14,16][part]))
def slot_end(slot_exclusive,base=START):
    prev=slot_exclusive-1;day=prev//4;part=prev%4;weekday=base+timedelta(days=(day//5)*7+day%5)
    return datetime.combine(weekday,time(hour=[11,13,16,18][part]))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',default=str(ROOT/'input'/'product_WBS_24.json'))
    ap.add_argument('--random',type=int,default=1500);ap.add_argument('--seed',type=int,default=20261205)
    ap.add_argument('--start',default=str(START));ap.add_argument('--output-dir',default=str(DIR))
    args=ap.parse_args();base=date.fromisoformat(args.start)
    assert base.weekday()==0,'Start must be a Monday'
    cap,tasks,taskmap,suc,top=read_input(args.input);met=static_metrics(taskmap,suc,top)
    comparisons=[];solutions={}
    for rule in HEURISTICS:
        done,usage=serial_sgs(cap,taskmap,suc,met,top,rule);check_schedule(done,cap,taskmap)
        makespan=max(y for x,y in done.values());solutions[rule]=done
        comparisons.append({'heuristic':rule,'iterations':1,'duration_work_hours':makespan*SLOT_H,'duration_workdays':math.ceil(makespan/4),'duration_workweeks':round(makespan/20,3)})
    rnd=random.Random(args.seed);random_results=[];random_best=None;random_best_schedule=None
    for j in range(args.random):
        numbers=list(taskmap);rnd.shuffle(numbers);ranking={t:i for i,t in enumerate(numbers)}
        done,usage=serial_sgs(cap,taskmap,suc,met,top,'LPT',ranking)
        duration=max(e for s,e in done.values());random_results.append(duration)
        if random_best is None or duration<random_best:
            random_best=duration;random_best_schedule=done
    comparisons.append({'heuristic':'RANDOM_BEST','iterations':args.random,'duration_work_hours':random_best*SLOT_H,'duration_workdays':math.ceil(random_best/4),'duration_workweeks':round(random_best/20,3)})
    comparisons=sorted(comparisons,key=lambda x:(x['duration_work_hours'],x['heuristic']))
    best_rule=comparisons[0]['heuristic'];best=random_best_schedule if best_rule=='RANDOM_BEST' else solutions[best_rule]
    validation=check_schedule(best,cap,taskmap)
    endslot=max(v[1] for v in best.values())
    total_effort=sum(t['effort_person_hours'] for t in tasks)
    lower_roles={r:sum(t['duration_hours']*t['resource_requirements'].get(r,0) for t in tasks)/cap[r] for r in cap}
    lower_hours=max(met['cp_slots']*SLOT_H, max(lower_roles.values()))
    # rows sorted chronologically
    calendar=[]
    for t in tasks:
        i=t['id'];s,e=best[i]
        calendar.append({'id':i,'stage':t['stage'],'title':t['title'],'start_slot':s,'end_slot':e,
                         'start':slot_start(s,base).strftime('%Y-%m-%d %H:%M'), 'end':slot_end(e,base).strftime('%Y-%m-%d %H:%M'),
                         'duration_hours':t['duration_hours'],'person_hours':t['effort_person_hours'],
                         'Frontend':t['resource_requirements'].get('Frontend',0),
                         'Backend':t['resource_requirements'].get('Backend',0),
                         'QA_UX':t['resource_requirements'].get('QA_UX',0),
                         'predecessors':','.join(t['predecessors']),'uc_trace':','.join(t['uc_trace'])})
    calendar.sort(key=lambda t:(t['start_slot'],t['id']))
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    def save_csv(name,rows,columns=None):
        with open(out/name,'w',encoding='utf-8-sig',newline='') as f:
            cols=columns or list(rows[0]);wr=csv.DictWriter(f,fieldnames=cols);wr.writeheader();wr.writerows(rows)
    save_csv('heuristics_comparison.csv',comparisons)
    save_csv('project_schedule.csv',calendar)
    usage2={r:np.zeros(endslot,dtype=int) for r in cap}
    for t in calendar:
        for r in cap:usage2[r][t['start_slot']:t['end_slot']]+=t[r]
    profile=[]
    for working_day in range(math.ceil(endslot/4)):
        sl0=working_day*4;sl1=min(endslot,sl0+4)
        day=(base+timedelta(days=(working_day//5)*7+working_day%5))
        profile.append({'business_day':working_day+1,'date':day.isoformat(),
                        **{r+'_person_hours':int(np.sum(usage2[r][sl0:sl1]))*SLOT_H for r in cap},
                        'total_person_hours':int(sum(np.sum(usage2[r][sl0:sl1]) for r in cap))*SLOT_H})
    save_csv('resource_profile_daily.csv',profile)
    stage_summary=[]
    for stage in dict.fromkeys(t['stage'] for t in tasks):
        subset=[t for t in calendar if t['stage']==stage]
        s=min(t['start_slot'] for t in subset);e=max(t['end_slot'] for t in subset)
        stage_summary.append({'stage':stage,'start':slot_start(s,base).strftime('%Y-%m-%d %H:%M'),'finish':slot_end(e,base).strftime('%Y-%m-%d %H:%M'),
                              'workdays_span':math.ceil((e-s)/4),'person_hours':sum(t['person_hours'] for t in subset)})
    save_csv('stage_milestones.csv',stage_summary)
    result={'status':'HEURISTIC_FEASIBLE_NOT_PROVEN_OPTIMAL','project':'CampusEvents', 'seed':args.seed,'random_trials':args.random,
            'best_rule':best_rule,'start_date':base.isoformat(),'finish_datetime':slot_end(endslot,base).strftime('%Y-%m-%d %H:%M'),
            'project_calendar':'Mon–Fri 09–13, 14–18 (8h/day, 40h/week); holidays ignored; nonpreemptive 2h working slots',
            'makespan_working_hours':endslot*SLOT_H,'makespan_business_days':math.ceil(endslot/4),'makespan_40h_weeks':round(endslot/20,3),
            'lower_bound_working_hours':lower_hours,'unconstrained_critical_path_hours':met['cp_slots']*SLOT_H,
            'resource_workload_lower_bounds_hours':lower_roles,'gap_to_simple_lower_bound_hours':endslot*SLOT_H-lower_hours,
            'roles_capacity':cap,'implementation_total_person_hours':total_effort,
            'heuristics_tested':HEURISTICS,'random_best_hours':random_best*SLOT_H,
            'random_mean_hours':round(float(np.mean(random_results)*SLOT_H),2),
            'resource_hours':{r:int(np.sum(arr))*SLOT_H for r,arr in usage2.items()},
            'validation':validation,'stage_milestones':stage_summary,
            'comparison':comparisons,
            'remark':'490 person-hours is a model from phase 3, not observed effort; best found among rules and random schedules, not certified global optimum.'}
    with open(out/'schedule_results.json','w',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    # Visualizations: one Gantt, separate capacity plot; output in both report references and analysis
    colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
    stagecol={s:colors[i%len(colors)] for i,s in enumerate(dict.fromkeys(t['stage'] for t in tasks))}
    fig,ax=plt.subplots(figsize=(11,9))
    for i,t in enumerate(calendar):
        ax.barh(i,t['end_slot']-t['start_slot'],left=t['start_slot'],height=.78,color=stagecol[t['stage']])
    ax.set_yticks(range(len(calendar)),[t['id']+' '+t['title'][:45] for t in calendar],fontsize=7.5);ax.invert_yaxis()
    ax.set_xlabel('Рабочие слоты по 2 часа (4 слота в рабочий день)')
    ax.set_title('CampusEvents · эвристический график работ · '+best_rule)
    ax.grid(axis='x',alpha=.15)
    fig.subplots_adjust(left=.43,right=.98,top=.95,bottom=.07)
    fig.savefig(out/'project_gantt.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,3.8))
    xx=np.arange(len(profile))
    for r in cap:ax.plot(xx,[x[r+'_person_hours'] for x in profile],label=r,marker='o',ms=2)
    ax.axhline(8,linestyle='--',linewidth=1,label='8 ч/день на специалиста')
    ax.set_ylim(0,9);ax.set_xlabel('Рабочий день проекта');ax.set_ylabel('Загрузка роли, чел·ч/день')
    ax.legend(loc='lower right');ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(out/'resource_usage_daily.png',dpi=180);plt.close(fig)
    print(json.dumps({k:result[k] for k in ('best_rule','start_date','finish_datetime','makespan_business_days','makespan_40h_weeks','implementation_total_person_hours','lower_bound_working_hours','gap_to_simple_lower_bound_hours','resource_hours','validation')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
