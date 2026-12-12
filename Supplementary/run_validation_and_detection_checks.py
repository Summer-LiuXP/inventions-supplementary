"""2026-11-30 additions: detection null, logged validation choices and reporting.

Existing forecasting outputs are retained. This script replays the original
validation code, with an early return before primary test simulations, to expose
previously unexported deterministic baseline choices. No test tuning is used.
"""
from pathlib import Path
import ast
import json
import platform
import subprocess
import sys
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_experiment as primary
import run_component_sensitivity_analysis as r3
ROOT = Path(__file__).resolve().parent
R = ROOT/'results'

def detection_null():
    data, switches = r3.load_variant('ETTSwitch')
    split = r3.prepare_split(data)
    idx = split['test_idx']
    issue_rows = idx + r3.LOOKBACK - 1
    triggers = pd.read_csv(R/'adaptation_trigger_events.csv')
    triggers = triggers[(triggers.dataset=='ETTSwitch') & (triggers.model=='AE-RPA combined') & (triggers.kind=='PH')]
    out=[]
    for seed in r3.SENSITIVITY_SEEDS:
        ph = triggers.loc[triggers.seed==seed, 'test_step'].astype(int).tolist()
        schedules = [('PH', -1, ph)]
        # Identical warmup: first eligible replay holds >128 released samples.
        # Each phase is defined relative to test step zero, independently of changes.
        schedules += [('Blind168', phase, [s for s in range(len(idx)) if s>=r3.HORIZON+r3.DRIFT_REPLAY_MIN and s%168==phase]) for phase in range(168)]
        for policy, phase, steps in schedules:
            for window in [24,48,168]:
                _, row=r3.detection_diagnostics('ETTSwitch', seed, steps, issue_rows, switches, window)
                row.update(policy=policy, phase=phase, window_hours=window,
                           precision=row['detected_switches']/row['drift_events'] if row['drift_events'] else 0.,
                           recall=row['detected_switches']/row['true_switches'],
                           observation_first_issue_row=int(issue_rows[0]), observation_last_issue_row=int(issue_rows[-1]),
                           first_eligible_step=r3.HORIZON+r3.DRIFT_REPLAY_MIN)
                out.append(row)
    df=pd.DataFrame(out)
    df.to_csv(R/'blind168_detection_by_seed_phase.csv',index=False)
    cols=['drift_events','detected_switches','false_drifts','precision','recall','median_detection_delay_hours']
    grouped=df.groupby(['policy','phase','window_hours'])[cols].agg(['mean','std']).reset_index()
    grouped.columns=['_'.join(filter(None,x)) if isinstance(x,tuple) else x for x in grouped.columns]
    grouped.to_csv(R/'blind168_detection_summary.csv',index=False)
    summary=[]
    for w in [24,48,168]:
        ph=df[(df.policy=='PH')&(df.window_hours==w)]
        blind=df[(df.policy=='Blind168')&(df.window_hours==w)]
        default=blind[blind.phase==0]
        phase_mean=blind.groupby('phase')[cols].mean()
        row={'window_hours':w, 'PH':ph[cols].mean().to_dict(), 'blind_phase0':default[cols].mean().to_dict(),
             'blind_all_phase_mean':phase_mean.mean().to_dict(), 'blind_phase_min':phase_mean.min().to_dict(),
             'blind_phase_max':phase_mean.max().to_dict()}
        row['fraction_blind_phases_recall_at_least_PH']=float((phase_mean.recall>=ph.recall.mean()).mean())
        summary.append(row)
    observable=[s for s in switches if issue_rows[0]<=s<=issue_rows[-1]]
    observable_df=df.copy()
    observable_df['true_switches']=len(observable)
    observable_df['recall']=observable_df.detected_switches/len(observable)
    observable_df['missed_switches']=len(observable)-observable_df.detected_switches
    observable_df.to_csv(R/'blind168_observable_switch_sensitivity.csv',index=False)
    return {'protocol':'One-to-one earliest matching on issue rows; same entire test observation span and warmup >128 released samples; window [0,w); Blind168 phase=step modulo168, all phases0..167; phase0 fixed reference; no error/change inputs.',
            'results':summary, 'known_switches':switches,'n_test':len(idx),
            'issue_span':[int(issue_rows[0]),int(issue_rows[-1])],
            'denominator_note':'Main comparisons retain original20 constructed boundaries; final boundary15992 lies beyond final detector issue15975. Companion observable-switch sensitivity excludes it, denominator19, identical event matching and precision.',
            'observable_switches':len(observable)}

def persist_boundary():
    out=[]
    for name in r3.DATASETS:
        data,switches=r3.load_variant(name)
        split=r3.prepare_split(data)
        test=split['test_idx']
        prediction=data['y_last'][test]
        for seed in r3.SENSITIVITY_SEEDS:
            out.extend(r3.boundary_metrics(name,seed,'Persistence',prediction,split['target'][test],test+r3.LOOKBACK+r3.HORIZON-1,switches))
    path=R/'switch_boundary_metrics_by_seed.csv'
    original=pd.read_csv(path)
    original=original[original.model!='Persistence']
    df=pd.concat([original,pd.DataFrame(out)],ignore_index=True)
    df.to_csv(path,index=False)
    summary=df.groupby(['dataset','model','window_hours'],as_index=False).agg(pre_rmse_mean=('pre_rmse','mean'),post_rmse_mean=('post_rmse','mean'),delta_mean=('post_minus_pre','mean'),delta_std=('post_minus_pre','std'))
    summary.to_csv(R/'switch_boundary_summary.csv',index=False)
    return summary[summary.model=='Persistence'].to_dict('records')

def selection_replay():
    import inspect
    source=inspect.getsource(primary.run_one_dataset)
    marker='    rows=[]; seed_rows=[]; stats_by_seed=[];'
    source=source[:source.index(marker)]+"    return {'meta':meta, 'det_metrics':{k:met(y[test_idx],p) for k,p in preds.items()}, 'pred_differences':{'fastslow_vs_ridge_max_abs':float(np.max(np.abs(fs_pred-preds['Residual Ridge-ARX (gated)']))), 'sgd_vs_ridge_max_abs':float(np.max(np.abs(od_pred-preds['Residual Ridge-ARX (gated)'])))}}\n"
    namespace=primary.__dict__.copy()
    exec(compile(source,str(ROOT/'run_experiment.py'),'exec'),namespace)
    comm=pd.read_csv(R/'communication_by_dataset_seed.csv')
    gates=comm[['dataset','seed','gate']].copy().rename(columns={'gate':'lambda'})
    gates['model']='Static RPA / AE-RPA (shared validation choice)'
    gates['provenance']='original primary run seed-level communication log; both models call same validation gate selector'
    gates.to_csv(R/'residual_gate_selection_by_seed.csv',index=False)
    gs=gates.groupby('dataset')['lambda'].agg(['count','mean','std','min','max']).reset_index()
    gs['values_and_counts']=[json.dumps(gates[gates.dataset==n]['lambda'].value_counts().sort_index().to_dict()) for n in gs.dataset]
    gs.to_csv(R/'residual_gate_selection_summary.csv',index=False)
    chosen=[]; checks=[]
    existing=pd.read_csv(R/'metrics_summary_by_dataset.csv')
    for name in ['ETTh1','ETTh2','ETTm1','ETTSwitch','ControlledDrift']:
        print('Validation replay',name,flush=True)
        data=primary.load_dataset(name)
        result=namespace['run_one_dataset'](data,seeds=[])
        data['raw_ot']=data['df']['OT'].values.astype('float32')
        split=r3.prepare_split(data)
        for seed in primary.SEEDS:
            split['embedding']=primary.rpa_features(split['xs'],seed=seed)
            gate=r3.choose_gate(split)
            mask=(gates.dataset==name)&(gates.seed==seed)
            gates.loc[mask,'replayed_lambda']=gate
            gates.loc[mask,'absolute_replay_difference']=abs(gate-float(gates.loc[mask,'lambda'].iloc[0]))
        assert gates.loc[gates.dataset==name,'absolute_replay_difference'].max()<1e-12
        for model,meta in result['meta'].items():
            chosen.append({'dataset':name,'model':model,**meta,'provenance':'exact original validation algorithm replay; no test selection'})
        for model,metrics in result['det_metrics'].items():
            old=float(existing[(existing.dataset==name)&(existing.model==model)].RMSE_mean.iloc[0])
            checks.append({'dataset':name,'model':model,'original_RMSE':old,'replay_RMSE':metrics['RMSE'],'absolute_difference':abs(old-metrics['RMSE'])})
        for label,difference in result['pred_differences'].items():
            checks.append({'dataset':name,'model':label,'prediction_max_abs_difference':difference})
    pd.DataFrame(chosen).to_csv(R/'baseline_selection_hyperparameters.csv',index=False)
    gates['provenance']='original seed log verified by independent validation-only replay using original fixed features and gate grid'
    gates.to_csv(R/'residual_gate_selection_by_seed.csv',index=False)
    pd.DataFrame(checks).to_csv(R/'validation_replay_verification.csv',index=False)
    return {'lambda':gs.to_dict('records'),'lambda_replay_max_difference':float(gates.absolute_replay_difference.max()),'baseline_choices':chosen,'replay_checks':checks}

def ordinary_ph():
    df=pd.read_csv(R/'communication_by_dataset_seed.csv')
    out=df.groupby('dataset',as_index=False).agg(seeds=('seed','count'),PH_mean=('num_drift_triggers','mean'),PH_sd=('num_drift_triggers','std'),PH_min=('num_drift_triggers','min'),PH_max=('num_drift_triggers','max'))
    out.to_csv(R/'primary_ph_trigger_counts.csv',index=False)
    return out.to_dict('records')

def figure3():
    df=pd.read_csv(R/'metrics_summary_by_dataset.csv')
    models=['Persistence','Delayed online SGD residual','Delayed fast-slow residual','Static RPA observer (gated)','AE-RPA observer (gated)','Local-update-only','Periodic-refresh-only','Drift-refresh-only']
    names=['Persistence','Delayed SGD','Fast-slow','Static RPA','AE-RPA','Local-update-only','Periodic-refresh-only','Drift-refresh-only']
    controls=pd.read_csv(R/'adaptation_control_summary.csv')
    df=pd.concat([df,controls[controls.model.isin(models[-3:])]],ignore_index=True)
    datasets=['ControlledDrift']
    fig,ax=plt.subplots(figsize=(7.4,4.8))
    figdata=[]
    colors=['#8796a5','#b3c2dd','#8c96c6','#74c476','#ee8b36','#6baed6','#9ecae1','#a1d99b']
    for ax,name in zip([ax],datasets):
        sub=df[df.dataset==name].set_index('model').loc[models]
        ax.barh(np.arange(len(models)),sub.RMSE_mean,xerr=sub.RMSE_std,color=colors,capsize=2)
        ax.set_yticks(np.arange(len(models)),names,fontsize=8); ax.invert_yaxis()
        ax.set_xlabel('OT RMSE (deg C)'); ax.set_title('ETTm1-hourly' if name=='ETTm1' else name); ax.grid(axis='x',alpha=.2)
        figdata.extend(sub.reset_index().to_dict('records'))
    fig.suptitle('Controlled recurring-drift stress test: all Table 3 models\nError bars: SD across 20 encoder seeds; deterministic baselines: zero seed SD',fontsize=10)
    ax.set_title('')
    fig.tight_layout(rect=[0,0,1,.92])
    for ext in ['pdf','png']:
        fig.savefig(ROOT/'figures'/('controlled_drift_rmse.'+ext),dpi=300,bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(figdata).to_csv(R/'controlled_drift_model_comparison_source.csv',index=False)
    return {'models':models,'datasets':datasets,'source':'metrics_summary_by_dataset.csv + adaptation_control_summary.csv (20 seeds, not reviewer3 5-seed component sensitivity)','error_bars':'sample SD across20 encoder seeds; deterministic baselines single run, SD0'}

def benchmark():
    measured_date=datetime.now().date().isoformat()
    if platform.system()=='Windows':
        cpu=json.loads(subprocess.check_output(['powershell','-NoProfile','-Command','Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress'],text=True))
    else:
        cpu={'Name':platform.processor() or 'unavailable','NumberOfCores':None,'NumberOfLogicalProcessors':__import__('os').cpu_count()}
        if Path('/proc/cpuinfo').exists():
            for line in Path('/proc/cpuinfo').read_text().splitlines():
                if line.startswith('model name'):
                    cpu['Name']=line.split(':',1)[1].strip(); break
    old=R/'cpu_runtime_benchmark.csv'
    if not (R/'cpu_runtime_benchmark_original_hardware_unrecorded.csv').exists():
        (R/'cpu_runtime_benchmark_original_hardware_unrecorded.csv').write_bytes(old.read_bytes())
    timing,resources=r3.runtime_and_resource_analysis()
    timing['cpu_model']=cpu['Name']; timing['provenance']=f'remeasured {measured_date}; original benchmark CPU unrecorded'
    timing.to_csv(old,index=False)
    return {'CPU':cpu,'date':measured_date,'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform(), 'timings':timing.to_dict('records'),'resource_total_KiB':float(resources[resources.component=='Total persistent edge buffer estimate'].KiB.iloc[0]),'original_benchmark_CPU':'not recorded; cannot retroactively attribute','threads':'BLAS/OMP/MKL/NUMEXPR/BLIS=1; software proxy, no field latency claim'}

if __name__=='__main__':
    def clean_json(value):
        if isinstance(value,dict): return {k:clean_json(v) for k,v in value.items()}
        if isinstance(value,list): return [clean_json(v) for v in value]
        if isinstance(value,(float,np.floating)) and not np.isfinite(value): return None
        if isinstance(value,np.integer): return int(value)
        return value
    summary={'date':'2026-11-30','prediction_policy':'Existing primary scientific predictions retained; only validation selections replayed and synthetic CPU costs remeasured.'}
    for label,fn in [('blind168',detection_null),('persistence_boundary',persist_boundary),('ordinary_PH_counts',ordinary_ph),('figure3',figure3),('benchmark',benchmark),('validation_selections',selection_replay)]:
        print('Running',label,flush=True)
        summary[label]=fn()
        (R/'validation_detection_summary.json').write_text(json.dumps(clean_json(summary),indent=2,allow_nan=False),encoding='utf-8')
    print('Validation and detection checks complete',flush=True)
