"""Figure data, rubric endorsement and annotator QC (Appendices B, D, E, G)."""
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from scipy import stats
from . import statistics as st
from . import agreement, audit


def export_figures(inputs, out, n_boot=10000, include_depth=True):
    """Figures 3-5/S1-S2: export plotted values without redesigning the plots."""
    rng = np.random.default_rng(12345)
    rows = []
    for condition, subdir in [('audio',''),('textonly','textonly'),
                             ('audio-output','audioout'),('audio-output-textonly','audioout/textonly')]:
        for model, data in st.load_dir(inputs/subdir).items():
            for metric in ('ta','rq'):
                if model == st.BASELINE and metric == 'ta': continue
                items = st.item_means(data,metric)
                lo,hi = st.ci(st.boot_cluster(items,metric,n_boot,rng))
                rows.append(dict(condition=condition,model=model,metric=metric,
                                 mean=float(items[metric].mean()),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(out/'figure_modality.csv',index=False)
    if include_depth:
        rows=[]
        for model,data in st.load_dir(inputs).items():
            if model == st.BASELINE: continue
            slope,_,fit = st.logit_slope(data,'ta',cluster=True)
            intercept = float(fit.params[0])
            rows.append(dict(model=model,intercept=intercept,slope=slope,
                             **{f'pred_{x}':float(1/(1+np.exp(-(intercept+slope*x)))) for x in [2,7,12,17]}))
        pd.DataFrame(rows).to_csv(out/'figure_depth_fits.csv',index=False)


def audit_majority(bundle, ratings, out, n_boot=10000):
    """Appendix E: majority endorsement is criterion-level; ties are not endorsements."""
    from .pipeline import write
    items=audit.load_bundle(bundle)
    votes=defaultdict(list)
    for row in audit.load_results(ratings):
        for index,verdict in enumerate(row['verdicts']):
            votes[row['item_id'],index].append(verdict['label'])
    rows=[]
    for iid,item in items.items():
        for index,criterion in enumerate(item['criteria']):
            labels=votes[iid,index]
            if not labels: raise ValueError(f'No audit ratings for {iid}, criterion {index}')
            counts=Counter(labels)
            rows.append(dict(conv=item['sample_id'].rsplit('_',1)[0],
                             type=item['interruption_type'],good=int(counts['good']>counts['bad'])))
    table=pd.DataFrame(rows);result={};rng=np.random.default_rng(12345)
    for label,data in [('all',table)]+list(table.groupby('type')):
        lo,hi=st.ci(st.boot_cluster(data,'good',n_boot,rng))
        result[label]=dict(n=len(data),endorsed=int(data.good.sum()),mean=float(data.good.mean()),ci=[lo,hi])
    write(out/'audit_majority.json',result)


def peer_quality(human, mode):
    """Appendix D: leave-one-out peer majority and Holm-adjusted binomial tests.

    Tied peer majorities are omitted. The null rate is the pooled cohort's
    agreement with peer majority, as in the reported study. Output uses local
    pseudonyms instead of participant identifiers; no free-text notes are emitted.
    """
    items=defaultdict(dict)
    for row in human:
        vote=agreement.hvote(row,mode)
        if vote is not None: items[row['item_id']][row['annotator_id']]=vote
    outcomes=defaultdict(list)
    for votes in items.values():
        for aid,vote in votes.items():
            others=[value for other,value in votes.items() if other!=aid]
            if not others or 2*sum(others)==len(others): continue
            outcomes[aid].append(vote==(sum(others)>len(others)/2))
    total=[x for values in outcomes.values() for x in values]
    if not total: return dict(n=0,annotators=[],null_rate=None)
    rate=float(np.mean(total));rows=[]
    for index,aid in enumerate(sorted(outcomes)):
        values=outcomes[aid];n=len(values);k=sum(values)
        rows.append(dict(annotator=f'annotator_{index+1:03d}',n=n,agree=k/n,
                         p_raw=float(stats.binom.cdf(k,n,rate))))
    rows.sort(key=lambda row:row['p_raw']);running=0.
    for index,row in enumerate(rows):
        running=max(running,min(1.,row['p_raw']*(len(rows)-index)))
        row['p_holm']=running;row['flagged']=running<.05
    return dict(n=len(total),null_rate=rate,annotators=rows)
