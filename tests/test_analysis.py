"""Offline checks of the published statistical protocol and compatibility."""
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ihbench.analysis import statistics as st, agreement as ag
from ihbench.analysis.pipeline import clean_json
from ihbench.analysis.supplementary import audit_majority, peer_quality


def test_cluster_bootstrap_keeps_whole_conversations():
    # Unequal cluster sizes distinguish a conversation bootstrap from item resampling.
    data=pd.DataFrame(dict(conv=['a','a','b'],ta=[0.,0.,1.]))
    result=st.boot_cluster(data,'ta',1000,np.random.default_rng(12345))
    assert set(np.round(result,8))=={0.,round(1/3,8),1.}
    assert np.array_equal(result,st.boot_cluster(data,'ta',1000,np.random.default_rng(12345)))


def test_cluster_se_matches_sandwich_estimator():
    import statsmodels.api as sm
    values=np.array([0.,1.,.25,.5,1.,.75]);groups=['a','a','b','b','c','c']
    fit=sm.OLS(values,np.ones((len(values),1))).fit(cov_type='cluster',cov_kwds={'groups':groups})
    assert st.cluster_se(values,groups)==pytest.approx(fit.bse[0])


def test_modality_tost_uses_conversation_degrees_of_freedom():
    # Published Gemini group mean and cluster SE, 45 conversations.
    frame=pd.DataFrame([dict(n_conversations=45,d_ta_mean=-.0066848390446521,
        d_ta_se_cluster=.0076997830745978,d_rq_mean=-.0013629283489096,
        d_rq_se_cluster=.0068197451635177)])
    result=st.add_finite_cluster_tests(frame).iloc[0]
    assert result['ta_tost_cluster_t_0.02']==pytest.approx(.045384094356795766)
    assert result['rq_tost_cluster_t_0.02']==pytest.approx(.004504075280812565)
    assert result['ta_ci_lo']==pytest.approx(-.022202732183447413)


def test_pairs_align_items_before_subtracting():
    audio=pd.DataFrame(dict(conv=['a','a','b'],sample_id=['x','y','z'],ta=[1.,0.,.5],rq=[1.,0.,1.]))
    text=pd.DataFrame(dict(conv=['b','a','a'],sample_id=['z','x','other'],ta=[0.,.5,1.],rq=[0.,1.,1.]))
    result=st.paired_diffs({'m':audio},{'m':text})['m'].set_index('sample_id')
    assert set(result.index)=={'x','z'}
    assert result.loc['x','d_ta']==.5 and result.loc['z','d_ta']==.5


def test_spearman_uses_average_ranks_for_ties():
    assert ag.spearman([1,2,2,4],[1,2,3,4])==pytest.approx(stats.spearmanr([1,2,2,4],[1,2,3,4]).statistic)
    assert ag.jbin([dict(epoch=1,ta_win_score=1)],'ta_win_score',True) is None


def test_clean_json_handles_undefined_values():
    assert clean_json(dict(a=np.nan,b=np.float64(.5),c=np.array([np.inf])))==dict(a=None,b=.5,c=[None])


def write_jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


def synthetic_inputs(tmp_path):
    results=tmp_path/'results'
    names=['gemini-2.5-flash-nothinking','gpt-realtime-2','qwen2-audio-7b']
    items=[]
    for i in range(8):
        sid=f'c{i//2}_{i}'
        items.append(dict(item_id=sid+'__audit',sample_id=sid,interruption_type='filler',
            criteria=[dict(kind='tf',text='advance'),dict(kind='rq',text='continue'),dict(kind='rq',text='do not repeat')]))
    for mi,model in enumerate(names):
        for condition in ['', 'textonly','judge2','summarized']:
            rows=[]
            for i,item in enumerate(items):
                for epoch in range(2):
                    passed=(i+mi+epoch)%3!=0
                    rows.append(dict(sample_id=item['sample_id'],conversation_id=f'c{i//2}',
                        interruption_type='filler',turn_depth=i*2,epoch=epoch,
                        **{('ta_win_score' if condition=='textonly' else 'tf_win_score'):(i+mi+epoch)%2},
                        rq_pass=passed,rq_score=float(passed),
                        rq_assessments=[dict(met=True),dict(met=passed)]))
            write_jsonl(results/condition/(model+'.jsonl'),rows)
    bundle=tmp_path/'bundle';write_jsonl(bundle/'items.jsonl',items)
    ratings=tmp_path/'ratings';human_ta=tmp_path/'human-ta';human_rq=tmp_path/'human-rq'
    for aid in range(3):
        write_jsonl(ratings/f'r{aid}.jsonl',[
            dict(mode='audit',annotator_id=f'private-id-{aid}',item_id=item['item_id'],
                 missing='PRIVATE TEXT MUST NOT APPEAR',verdicts=[dict(label='good'),dict(label='good'),dict(label='bad',note='PRIVATE TEXT MUST NOT APPEAR')]) for item in items])
        for mode,directory in [('tf',human_ta),('rq',human_rq)]:
            write_jsonl(directory/f'r{aid}.jsonl',[
                dict(mode=mode,annotator_id=f'private-id-{aid}',item_id=f'{item["sample_id"]}-{model}',
                     sample_id=item['sample_id'],model=model,chosen='model' if (i+mi)%2 else 'baseline',
                     rq_pass=(i+mi)%3!=0)
                for mi,model in enumerate(names) for i,item in enumerate(items)])
    return results,bundle,ratings,human_ta,human_rq


def test_end_to_end_offline_analysis_and_response_level_audit(tmp_path):
    results,bundle,ratings,hta,hrq=synthetic_inputs(tmp_path);out=tmp_path/'analysis'
    command=[sys.executable,str(ROOT/'scripts/analyze_results.py'),'--results',str(results),
        '--out',str(out),'--n-boot','40','--skip-depth','--audit-bundle',str(bundle),
        '--audit-ratings',str(ratings),'--human-ta',str(hta),'--human-rq',str(hrq)]
    run=subprocess.run(command,cwd=tmp_path,text=True,capture_output=True)
    assert run.returncode==0,run.stdout+run.stderr
    sensitivity=pd.read_csv(out/'audit_sensitivity.csv')
    assert (sensitivity.rq_after==1).all()
    assert (sensitivity.rq_before<1).all()  # removing one failed criterion flips response-level pass
    majority=json.loads((out/'audit_majority.json').read_text())
    assert majority['all']['n']==24 and majority['all']['endorsed']==16
    assert 'PRIVATE TEXT' not in (out/'audit.json').read_text()
    assert 'private-id-' not in (out/'peer_quality_ta.json').read_text()
    agree=json.loads((out/'agreement.json').read_text())
    assert agree['ta_secondary']['agree']==1
    assert agree['rq_primary_human']['agree']==1
    manifest=json.loads((out/'run_complete.json').read_text())
    assert manifest['audit_computed'] and not manifest['depth_computed']
    # Reusing a nonempty snapshot directory must not accidentally mix stale results.
    again=subprocess.run(command,cwd=tmp_path,text=True,capture_output=True)
    assert again.returncode!=0 and 'fresh --out' in again.stderr


def test_depth_kernel_with_small_synthetic_data():
    rng=np.random.default_rng(13);models={}
    for m,intercept,slope in [('gemini-2.5-flash-nothinking',.5,-.02),('gpt-realtime',.8,-.03),
                              ('qwen2-audio-7b',.4,-.12),('voxtral-small-24b',.6,-.10)]:
        rows=[]
        for c in range(12):
            for depth in [1,5,9,13,17]:
                for epoch in range(3):
                    rows.append(dict(conv=f'c{c}',sample_id=f'c{c}_{depth}',depth=depth,epoch=epoch,
                        ta=float(rng.random()<1/(1+np.exp(-(intercept+slope*depth)))),rq=1.,type='filler'))
        models[m]=pd.DataFrame(rows)
    per,families,tests=st.section_c(models)
    assert len(per)==4 and len(families)==4
    assert tests['pooled_glm_conv_cluster']['n_conversations']==12
    assert np.isfinite(tests['within_conversation_glm']['p_x'])
    assert tests['winrate_drop_depth2_to_17']['open']['mean_drop_pp']>0
