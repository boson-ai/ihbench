"""Offline compatibility checks: no API requests or dataset downloads."""
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ihbench import judge, metrics
from ihbench.compat import canonical_result
from ihbench.data import Rubric, _conversations_from_hf, expand_to_eval_samples


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize('with_ci', [False, True])
def test_old_new_and_mixed_results_have_identical_scores(with_ci):
    old = [dict(sample_id=f's{i}', epoch=e, interruption_type='filler', turn_depth=i,
                tf_win_score=(i+e)%2, rq_pass=i%2==0, rq_score=.5)
           for e in range(3) for i in range(6)]
    new = [canonical_result(r) for r in old]
    mixed = [r if i%2 else canonical_result(r) for i,r in enumerate(old)]
    expected = metrics.compute_all_metrics(new, with_ci=with_ci)
    assert metrics.compute_all_metrics(old, with_ci=with_ci) == expected
    assert metrics.compute_all_metrics(mixed, with_ci=with_ci) == expected
    assert 'ta_win_rate' in expected['overall']
    assert 'TF=' not in metrics.format_report(mixed, with_ci=with_ci)


def test_canonical_null_is_not_replaced_with_legacy_score():
    row = dict(ta_win_score=None, tf_win_score=1, rq_pass=True, rq_score=1)
    assert canonical_result(row)['ta_win_score'] is None
    assert metrics.aggregate([row])['ta_win_rate'] is None
    assert metrics.aggregate([])['ta_win_rate'] is None


def test_old_constructor_and_attribute_aliases():
    a = Rubric('continue', ['coherent'])
    b = Rubric(task_fulfillment_criterion='continue', recovery_quality_criteria=['coherent'])
    assert a == b
    b.task_fulfillment_criterion = 'finish'
    assert b.task_advancement_criterion == 'finish'
    with pytest.raises(ValueError):
        Rubric('a', [], task_fulfillment_criterion='b')


@pytest.mark.parametrize('key', ['turn_1_tf_rubric', 'turn_1_ta_rubric'])
def test_hf_loader_accepts_both_rubric_column_names(monkeypatch, tmp_path, key):
    row = dict(conversation_id='c', num_turns=1, domain='test', goal='finish',
               system_message='system', assistant_turn_1_transcript='and',
               user_turn_1_transcript='mm-hm', user_turn_1_interruption_type='filler',
               turn_1_rq_rubrics=['continue'], **{key:'complete the sentence'})
    class Dataset(list):
        column_names = []
    monkeypatch.setitem(sys.modules, 'datasets', SimpleNamespace(
        Audio=lambda **kwargs: None, load_dataset=lambda *args, **kwargs: Dataset([row])))
    samples = expand_to_eval_samples(_conversations_from_hf('unused', tmp_path))
    assert len(samples) == 1
    assert samples[0].rubric.task_advancement_criterion == 'complete the sentence'


def fake_client():
    captured=[]
    async def parse(**kwargs):
        captured.append(kwargs)
        cls=kwargs['response_format']
        if cls is judge.RecoveryQualityJudgment:
            parsed=cls(assessments=[dict(criterion='continue',met=True,rationale='yes')],
                       overall_rationale='yes',verdict='pass')
        else:
            parsed=cls(rationale_a='a',rationale_b='b',comparison_rationale='a',choice='A')
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))])
    return SimpleNamespace(beta=SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(parse=parse)))),captured


@pytest.mark.parametrize('rubric_name', ['task_advancement','task_fulfillment'])
def test_new_evaluation_writes_ta_fields_for_both_rubric_versions(rubric_name):
    client,captured=fake_client()
    result=judge.evaluate_sample(client,'test-model',[
        dict(role='assistant',content='and'),
        dict(role='user',content='mm-hm',interruption_spec=dict(interruption_type='filler'))],
        1,{rubric_name:dict(criterion='finish'), 'recovery_quality':dict(criteria=['continue'])},
        'then','start','sample','filler',1)
    assert 'ta_win_score' in result and not any(k.startswith('tf_') for k in result)
    assert result['rq_pass'] is True
    assert len(captured)==2


def test_legacy_judge_api_names_remain_aliases():
    assert judge.call_tf_judge is judge.call_ta_judge
    assert judge.TF_SYSTEM == judge.TA_SYSTEM
    assert judge.TF_USER == judge.TA_USER
    assert judge.TaskAdvancementJudgment is judge.TaskFulfillmentJudgment


def test_summary_accepts_old_and_new_fields():
    summary=load_script('summary', ROOT/'scripts/summarize_results.py')
    old=[dict(sample_id='s'+str(i),epoch=e,tf_win_score=(i+e)%2,rq_pass=True,rq_score=1)
         for i in range(4) for e in range(3)]
    for method in ['bootstrap','epoch_t']:
        assert summary.compute_metrics_with_ci(old,method)==summary.compute_metrics_with_ci(
            [canonical_result(r) for r in old],method)


def test_prompts_and_full_request_payloads_match_evaluated_release():
    import hashlib
    fixture=json.loads((ROOT/'tests/fixtures/judge_payloads.json').read_text())
    for name,digest in fixture['prompt_sha256'].items():
        assert hashlib.sha256(getattr(judge,name).encode()).hexdigest()==digest
    client,captured=fake_client()
    history=[dict(role='assistant',content='and'),
             dict(role='user',content='mm-hm',interruption_spec=dict(interruption_type='filler'))]
    asyncio.run(judge.call_ta_judge(client,'test-model',history,1,'finish','then','start','sample',.2,'high'))
    asyncio.run(judge.call_rq_judge(client,'test-model',history,1,['continue'],'then',.2,'high'))
    actual=[]
    for kwargs in captured:
        record=dict(kwargs);cls=record.pop('response_format')
        record['response_format_name']=cls.__name__
        record['response_format_schema']=cls.model_json_schema()
        actual.append(record)
    assert actual==fixture['requests']
