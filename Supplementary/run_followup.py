"""Transparent follow-up: natural policies and schedule-level summaries.

This analysis was designed on 19 November after inspecting the previous stress
test. It is a diagnostic follow-up, not a prospectively registered experiment.
No control uses a budget derived from another run. Original results are retained.
"""
from pathlib import Path
from temporal_protocol import trigger_records
import sys, json, hashlib, math
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp, wilcoxon
ROOT = Path(__file__).resolve().parent
PKG = ROOT
sys.path.insert(0,str(PKG))
from run_irregular_drift_stress_test import make_irregular_drift, SCHEDULE_SEEDS
from run_adaptation_controls import SEEDS, prepare_split, rpa_features, choose_gate
from run_component_sensitivity_analysis import dataframe_to_windows, simulate_general, static_predictions
RES=PKG/'results'

def summarize(frame, prefix):
    frame.groupby('model').agg(RMSE_mean=('RMSE','mean'),RMSE_std=('RMSE','std'),n_runs=('RMSE','size')).to_csv(RES/f'{prefix}_summary.csv')
    schedules=frame.groupby(['schedule_seed','model']).RMSE.mean().unstack()
    schedules.to_csv(RES/f'{prefix}_schedule_means.csv')
    pairs=[('AE-RPA combined','Static RPA (gated)'),('AE-RPA combined','Periodic-refresh-only'),('Drift-refresh-only','Periodic-refresh-only'),('AE-RPA combined','Local-update-only')]
    rows=[]
    for a,b in pairs:
        d=schedules[a]-schedules[b]; n=len(d); se=d.std(ddof=1)/np.sqrt(n); hw=t.ppf(.975,n-1)*se
        rows.append(dict(comparison=a+' minus '+b,n_schedules=n,mean_difference=d.mean(),ci95_low=d.mean()-hw,ci95_high=d.mean()+hw,t_p=ttest_1samp(d,0).pvalue,wilcoxon_p=wilcoxon(d,method='exact').pvalue,positive_schedules=int((d>0).sum()),negative_schedules=int((d<0).sum())))
    pd.DataFrame(rows).to_csv(RES/f'{prefix}_schedule_contrasts.csv',index=False)
    return rows

def main():
    rows=[]; audits=[]; triggers=[]
    for sch in SCHEDULE_SEEDS:
        df,onsets=make_irregular_drift(sch)
        data=dataframe_to_windows(df,'IrregularDrift')
        base=prepare_split(data)
        for seed in SEEDS:
            split=dict(base)
            split['embedding']=rpa_features(split['xs'],seed=seed)
            split['gate']=choose_gate(split)
            sp=static_predictions(split)
            err=sp-split['target'][split['test_idx']]
            sm=dict(RMSE=math.sqrt(float(np.mean(err**2))),MAE=float(np.mean(np.abs(err))),MASE=float(np.mean(np.abs(err)))/split['mase_den'])
            rows.append(dict(schedule_seed=sch,model_seed=seed,model='Static RPA (gated)',**sm))
            for label,mode in [('Local-update-only','local'),('Periodic-refresh-only','periodic'),('Drift-refresh-only','drift'),('AE-RPA combined','combined')]:
                metrics,audit,_,ph,periodic=simulate_general(split,mode,target_budget=None)
                triggers.extend(trigger_records(split['test_idx'],24,24,ph,periodic,schedule_seed=sch,model_seed=seed,model=label))
                rows.append(dict(schedule_seed=sch,model_seed=seed,model=label,**metrics))
                audits.append(dict(schedule_seed=sch,model_seed=seed,model=label,**audit))
        print('completed natural policies schedule',sch,flush=True)
    frame=pd.DataFrame(rows); frame.to_csv(RES/'followup_natural_metrics.csv',index=False)
    pd.DataFrame(triggers).to_csv(RES/'followup_natural_all_triggers.csv',index=False)
    af=pd.DataFrame(audits);af.to_csv(RES/'followup_natural_audit.csv',index=False)
    af.groupby('model').mean(numeric_only=True).to_csv(RES/'followup_natural_cost_summary.csv')
    finish_summaries()

def finish_summaries():
    schedules = pd.read_csv(RES/'irregular_drift_schedules.csv')
    schedules['interval_kind'] = np.where(schedules.event_index == 1, 'initial_offset', 'between_onsets')
    schedules.to_csv(RES/'followup_schedule_interval_audit.csv', index=False)
    frame = pd.read_csv(RES/'followup_natural_metrics.csv')
    stats=summarize(frame,'followup_natural')
    original=pd.read_csv(RES/'irregular_drift_metrics.csv')
    oldstats=summarize(original,'followup_original_budget')
    (RES/'followup_manifest.json').write_text(json.dumps(dict(design_date='2026-11-19',corrected_run_date='2026-11-20',status='follow-up after inspecting earlier results; no preregistration claimed',schedule_seeds=SCHEDULE_SEEDS,model_seeds=SEEDS,natural_policy='target_budget=None; no equalizer or future-run budget',inference='Five schedule-level means, averaging the same 20 initialization seeds; fixed baseline noise seed 7. Intervals are exploratory conditional summaries, not population inference over transformers.',script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),natural_stats=stats,original_budget_stats=oldstats),indent=2),encoding='utf-8')
    print(pd.read_csv(RES/'followup_natural_summary.csv').to_string(index=False),flush=True)
    print(pd.DataFrame(stats).to_string(index=False),flush=True)

if __name__=='__main__':main()

