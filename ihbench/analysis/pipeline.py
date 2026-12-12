"""Reproduce IHBench scores, modality, depth, agreement, and audit analyses.

Paper mapping and input schemas: docs/analysis.md. This command is offline:
it reads existing judgments and optional authorized human-study inputs.
"""
import argparse, collections, hashlib, importlib.util, json, os
from pathlib import Path
import shutil, subprocess, sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
from . import statistics as cr
from . import agreement as ag
from ihbench.compat import canonical_result

def clean_json(x):
    if isinstance(x, dict): return {str(k):clean_json(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [clean_json(v) for v in x]
    if isinstance(x, np.ndarray): return clean_json(x.tolist())
    if isinstance(x, np.generic): return clean_json(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    return x

def write(p, data):
    p.write_text(json.dumps(clean_json(data), indent=2, allow_nan=False) + '\n')

def rows(p):
    return [canonical_result(json.loads(l)) for l in p.open() if l.strip()]

def run(script, args, log):
    with log.open('w') as f:
        subprocess.run([sys.executable, str(ROOT/script), *map(str,args)], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',type=Path,required=True,help='Primary judgments; subdirectories: textonly, audioout, judge2, summarized')
    ap.add_argument('--human-ta',type=Path)
    ap.add_argument('--human-rq',type=Path)
    ap.add_argument('--strict-paper',action='store_true',help='Require all 27 models and the shared 428-item evaluation set')
    ap.add_argument('--skip-depth',action='store_true',help='Skip logistic models for a lightweight smoke test')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--audit-bundle',type=Path)
    ap.add_argument('--audit-ratings',type=Path)
    ap.add_argument('--n-boot',type=int,default=10000)
    a=ap.parse_args(); out=a.out.resolve()
    for key in ('results','human_ta','human_rq','audit_bundle','audit_ratings'):
        value=getattr(a,key)
        if value is not None: setattr(a,key,value.resolve())
    if a.n_boot < 1: ap.error('--n-boot must be positive')
    if bool(a.audit_bundle) != bool(a.audit_ratings): ap.error('Provide both --audit-bundle and --audit-ratings')
    if a.results.resolve() == (out/'inputs').resolve(): ap.error('Output inputs must differ from source results')
    out.mkdir(parents=True,exist_ok=True)
    inp=out/'inputs'; manifest=[]
    if inp.exists() and any(inp.iterdir()): ap.error('Choose a fresh --out directory to avoid stale input snapshots')
    for sub in ['', 'textonly', 'audioout', 'audioout/textonly', 'judge2', 'summarized']:
        for m in sorted(cr.PAPER_MODELS):
            p=a.results/sub/(m+'.jsonl')
            if not p.is_file(): continue
            q=inp/sub/p.name; q.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,q)
            rr=rows(q); keys=[(r.get('sample_id',r.get('id')),r.get('epoch',0)) for r in rr]
            assert len(keys)==len(set(keys)), (p,'duplicate item/epoch')
            manifest.append({'path':str(p.relative_to(a.results)),'snapshot':str(q.relative_to(out)), 'sha256':hashlib.sha256(q.read_bytes()).hexdigest(),'rows':len(rr), 'items':len({k[0] for k in keys}), 'mtime':p.stat().st_mtime})
    write(out/'input_manifest.json',manifest)
    print('Snapshots complete',flush=True)
    audio=cr.load_dir(inp); rng=np.random.default_rng(12345)
    if not audio: raise ValueError('No paper-model judgments found in --results')
    common=set.intersection(*[set(d.sample_id) for d in audio.values()])
    if a.strict_paper:
        assert len(audio)==27, 'Expected 27 paper model configurations'
        assert len(common)==428, 'Expected the shared 428-item evaluation set'
        assert all(d.conv.nunique()==45 for d in audio.values()), 'Expected 45 conversations'
    # Section 5.5: keep paired input conditions and output modes separate.
    text=cr.load_dir(inp/'textonly')
    def group(m):
        return 'gemini' if m.startswith('gemini') else ('openai-realtime' if m.startswith('gpt-realtime') else 'open-weight')
    per=[]; pooled=[]
    for diffs,label in [(cr.paired_diffs(audio,text),group),
                        (cr.paired_diffs(cr.load_dir(inp/'audioout'),cr.load_dir(inp/'audioout/textonly')),lambda m:'openai-gpt-audio (audio output)')]:
        if diffs:
            pm,bp=cr.section_b(diffs,[.02,.03,.05],label)
            if (pm['group']=='openai-gpt-audio (audio output)').all(): pm['model']+=' [audio-out]'
            per.append(pm);pooled.append(bp)
    if per:
        pd.concat(per,ignore_index=True).to_csv(out/'modality_per_model.csv',index=False)
        bp=cr.add_finite_cluster_tests(pd.concat(pooled,ignore_index=True))
        bp.to_csv(out/'modality_cluster_t.csv',index=False)
    # Section 5.4: unchanged configuration-, family-, and conversation-level fits.
    if not a.skip_depth:
        cm,cf,ct=cr.section_c(audio)
        cm.to_csv(out/'depth_per_model.csv',index=False);cf.to_csv(out/'depth_families.csv',index=False)
        write(out/'depth_tests.json',ct)
    # Section 5.3: cross-provider shift in the OpenAI-minus-Gemini gap.
    second=cr.load_dir(inp/'judge2')
    if second:
        ed,et=cr.section_e(audio,second)
        ed.to_csv(out/'judge_bias_per_model.csv',index=False);write(out/'judge_bias.json',et)
    detailed=[]; bins=[]
    for m,d in audio.items():
        for label,sub in [('all',d)]+[(t,g) for t,g in d.groupby('type')]:
            for met in ['ta','rq']:
                if met=='ta' and m==cr.BASELINE: continue
                it=cr.item_means(sub,met); lo,hi=cr.ci(cr.boot_cluster(it,met,a.n_boot,rng))
                detailed.append(dict(model=m,subset=label,metric=met,mean=it[met].mean(),lo=lo,hi=hi,n=len(it),conversations=it.conv.nunique()))
        for lo,hi in cr.DEPTH_BINS:
            sub=d[d.depth.between(lo,hi)]
            for met in ['ta','rq']:
                if met=='ta' and m==cr.BASELINE: continue
                it=cr.item_means(sub,met); l,h=cr.ci(cr.boot_cluster(it,met,a.n_boot,rng))
                bins.append(dict(model=m,bin=f'{lo}-{hi}',metric=met,mean=it[met].mean(),lo=l,hi=h,n=len(it),conversations=it.conv.nunique()))
    pd.DataFrame(detailed).to_csv(out/'overall_and_types.csv',index=False)
    pd.DataFrame(bins).to_csv(out/'depth_bins.csv',index=False)
    # Filler contrast: matched items, equal configuration weighting, then conversations.
    gem=[m for m in audio if m.startswith('gemini-2.5')]
    gpt=[m for m in audio if cr.vendor(m)=='openai']
    if gem and gpt and any((d.type=='filler').any() for d in audio.values()):
        mat=pd.concat({m:cr.item_means(d[d.type=='filler'],'rq').set_index(['conv','sample_id']).rq for m,d in audio.items()},axis=1)
        contrast=(mat[gem].mean(axis=1)-mat[gpt].mean(axis=1)).rename('diff').reset_index()
        lo,hi=cr.ci(cr.boot_cluster(contrast,'diff',a.n_boot,rng))
        write(out/'filler_contrast.json',dict(gemini=gem,gpt=gpt,gemini_mean=mat[gem].mean().mean(),gpt_mean=mat[gpt].mean().mean(),difference=contrast['diff'].mean(),ci=[lo,hi],items=len(contrast),conversations=contrast.conv.nunique()))
    # Pair judges on the exact common response epochs. Summary runs predate the Live fix.
    prim=ag.load_judge(inp); sec=ag.load_judge(inp/'judge2'); summ=ag.load_judge(inp/'summarized')
    def matched(x,y,field,exclude=()):
        xx={}; yy={}
        for key in sorted(x.keys() & y.keys()):
            if key[0] in exclude or key[0] not in cr.PAPER_MODELS: continue
            xr={r.get('epoch',0):r for r in x[key]}; yr={r.get('epoch',0):r for r in y[key]}
            ep=sorted(xr.keys() & yr.keys())
            if ep: xx[key]=[xr[e] for e in ep]; yy[key]=[yr[e] for e in ep]
        result=ag.judge_judge(xx,yy,field)
        result['models']=len({m for m,s in xx}); return result,xx,yy
    agree={}; plot=[]
    live={m for m in audio if 'flash-live' in m}
    for met,field in [('ta','ta_win_score'),('rq','rq_pass')]:
        exclude={cr.BASELINE} if met=='ta' else set()
        for label,other,ex in [('secondary',sec,exclude),('summary',summ,exclude|live)]:
            if not other: continue
            r,x,y=matched(prim,other,field,ex); agree[f'{met}_{label}']=r
            for m in sorted({m for m,s in x}):
                plot.append(dict(metric=met,comparison=label,model=m,x=ag.jrate(x,m,field,False),y=ag.jrate(y,m,field,False)))
        human_dir = a.human_ta if met=='ta' else a.human_rq
        if human_dir is not None:
            hr=ag.load_human(human_dir,met)
            for label,j in [('primary',prim),('secondary',sec)]:
                agree[f'{met}_{label}_human']=ag.judge_human(j,hr,met,field,True)
            agree[f'{met}_human_human']=ag.human_human(hr,met)
            agree[f'{met}_human_models']=sorted({r['model'] for r in hr})
            for m in agree[f'{met}_human_models']:
                h=[r for r in hr if r['model']==m]; ids={r['sample_id'] for r in h}
                plot.append(dict(metric=met,comparison='human',model=m,x=ag.jrate(prim,m,field,True,ids),y=ag.hrate(h,met)))
    agree['summary_excluded_corrected_live']=sorted(live)
    write(out/'agreement.json',agree); pd.DataFrame(plot).to_csv(out/'judge_plot.csv',index=False)
    if a.audit_bundle is not None:
        # Independent rubric audit rerun from ratings, followed by exact all-criteria sensitivity.
        run(Path('ihbench/analysis/audit.py'),['--results-dir',a.audit_ratings,'--bundle',a.audit_bundle,'--judge-results',inp,'--n-boot',a.n_boot,'--out',out/'audit.json'],out/'audit.log')
        audit=json.loads((out/'audit.json').read_text()); items={r['item_id']:r for r in rows(a.audit_bundle/'items.jsonl')}
        audited={r['sample_id'] for r in items.values()}; rejta=set(); rejrq=collections.defaultdict(set)
        for f in audit['flagged_criteria']:
            if f['majority']!='bad':continue
            sid=items[f['item_id']]['sample_id']
            if f['kind'] in ('ta','tf'): rejta.add(sid)
            else:
                ix=[i for i,c in enumerate(items[f['item_id']]['criteria']) if c['text']==f['text']]
                assert len(ix)==1
                rejrq[sid].add(ix[0]-1)
        sens=[]
        for m in sorted(audio):
            rr=[r for r in rows(inp/(m+'.jsonl')) if r['sample_id'] in audited]; vals=[]
            for r in rr:
                met=[bool(x['met']) for x in (r.get('rq_assessments') or [])]; keep=[v for i,v in enumerate(met) if i not in rejrq[r['sample_id']]]
                if met:
                    assert keep
                    assert all(met)==bool(r['rq_pass'])
                else:
                    assert r.get('rq_pass') is None
                vals.append(dict(sid=r['sample_id'],ta=r['ta_win_score'],rq=float(all(met)) if met else np.nan,rq_new=float(all(keep)) if met else np.nan))
            if not vals: continue
            d=pd.DataFrame(vals).groupby('sid').mean()
            sens.append(dict(model=m,ta_before=d.ta.mean(),ta_after=d.loc[~d.index.isin(rejta)].ta.mean(),rq_before=d.rq.mean(),rq_after=d.rq_new.mean()))
        if not sens: raise ValueError('No model judgments match the audited sample IDs')
        sd=pd.DataFrame(sens); sd.to_csv(out/'audit_sensitivity.csv',index=False)
        write(out/'audit_sensitivity_summary.json',{met:dict(min_change=(sd[f'{met}_after']-sd[f'{met}_before']).min(),max_change=(sd[f'{met}_after']-sd[f'{met}_before']).max(),mean_change=(sd[f'{met}_after']-sd[f'{met}_before']).mean(),rho=stats.spearmanr(sd[f'{met}_before'],sd[f'{met}_after']).statistic) for met in ['ta','rq']})
    from .supplementary import export_figures, audit_majority, peer_quality
    export_figures(inp,out,a.n_boot,include_depth=not a.skip_depth)
    if a.audit_bundle is not None: audit_majority(a.audit_bundle,a.audit_ratings,out,a.n_boot)
    for mode,directory in [('ta',a.human_ta),('rq',a.human_rq)]:
        if directory is not None: write(out/f'peer_quality_{mode}.json',peer_quality(ag.load_human(directory,mode),mode))
    print('Audit and agreement complete',flush=True)
    write(out/'run_complete.json',{'bootstrap_iterations':a.n_boot,'seed':12345,
        'models':len(audio),'items':len(common),'conversations':next(iter(audio.values())).conv.nunique(),
        'depth_computed':not a.skip_depth,'human_ta':a.human_ta is not None,
        'human_rq':a.human_rq is not None,'audit_computed':a.audit_bundle is not None})
    print('Requested analyses complete',flush=True)

if __name__=='__main__':main()
