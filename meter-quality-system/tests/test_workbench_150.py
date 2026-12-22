"""End-to-end checks with isolated workspaces; never write the user's archive."""
import csv
import io
import json
import zipfile
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook
from remf_app.schema import OBS, FEATURES, BUNDLE
from remf_app.web import create_app
from remf_app.ingest import parse_file, validate_rows


@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.delenv('REMF_DESKTOP_MODE',raising=False)
    with TestClient(create_app(tmp_path,seed=False,load_model=False)) as c:
        yield c


def ok(r):
    assert r.status_code==200,r.text
    return r.json()


def book(rows,formats):
    wb=Workbook()
    ws=wb.active
    keys=list(rows[0])
    ws.append(keys)
    for i,r in enumerate(rows,2):
        ws.append([r[k] for k in keys])
        for k,fmt in formats[i-2].items():
            ws.cell(i,keys.index(k)+1).number_format=fmt
    stream=io.BytesIO()
    wb.save(stream)
    return stream.getvalue()


def sample():
    if not (BUNDLE/'demo.csv').exists():
        pytest.skip('Full V7.3 demo data required')
    with (BUNDLE/'demo.csv').open(encoding='utf-8-sig') as f:
        x=next(csv.DictReader(f))
    return {'sample_id':'000009','batch_id':'B1',**{k:float(x[k]) for k in FEATURES},**dict.fromkeys(OBS,0)}


def preview(client,data):
    return ok(client.post('/api/import/preview',files={'file':('test.xlsx',data)},data={'origin':'synthetic'}))


@pytest.mark.parametrize('raw,fmt,expected,failed',[(.018,'0.00%',1.8,True),(-.018,'0%;[Red](0%)',-1.8,True),
    (.015,'0.00%',1.5,False),(1.8,'General',1.8,True),(.018,'General',.018,False)])
def test_percent_roundtrip(client,raw,fmt,expected,failed):
    ratio='aoi_wetting_fraction_sim'
    x={**sample(),OBS[0]:raw,ratio:.82}
    p=preview(client,book([x],[{OBS[0]:fmt,ratio:'0%'}]))
    assert p['error_count']==0 and p['unit_count']==(2 if '%' in fmt else 1)
    assert client.get('/api/record/000009').status_code==404
    ok(client.post('/api/import/commit',json={'token':p['token']}))
    r=ok(client.get('/api/record/000009'))
    assert r['values'][OBS[0]]==expected and r['inspection']['failed']==failed
    assert r['values'][ratio]==.82


@pytest.mark.parametrize('fmt',['0.0"%"','0.00\\%','0%%','0.0%;0.00','[<1]0%;General'])
def test_ambiguous_percentage(fmt):
    with pytest.raises(ValueError,match='格式'):
        parse_file(book([sample()],[{OBS[0]:fmt}]),'t.xlsx')


def test_mixed_or_incompatible_units():
    with pytest.raises(ValueError,match='混用'):
        parse_file(book([sample(),sample()],[{OBS[0]:'0%'},{}]),'t.xlsx')
    with pytest.raises(ValueError,match='不能用百分比'):
        parse_file(book([sample()],[{OBS[10]:'0%'}]),'t.xlsx')


def detail(c,sid='000009'):
    return ok(c.get('/api/capture/product',params={'sample_id':sid}))


def header(sid='000009',kind='first_inspection',**extra):
    return dict(sample_id=sid,operator='测试',event_type=kind,occurred_at='2026-10-01 09:00:00',
                protocol_version='V7.3',inspection_id='F' if kind=='first_inspection' else 'R',**extra)


@pytest.mark.parametrize('long',[True,False])
def test_capture_percent_audit(client,long):
    x=dict(**header(),validity='valid')
    x.update(dict(parameter_code=OBS[0],value=.018,unit='%') if long else {OBS[0]:.018})
    raw=book([x],[{'value' if long else OBS[0]:'0.00%'}])
    p=ok(client.post('/api/capture/upload',files={'file':('test.xlsx',raw)},data={'operator':'T'}))
    assert p['unit_count']==1 and p['unit_examples'][0]['raw']==.018
    assert p['unit_examples'][0]['parsed']==1.8
    ok(client.post('/api/capture/upload/'+str(p['id'])+'/commit'))
    assert detail(client)['readiness']['values'][OBS[0]]==1.8
    assert client.get('/api/capture/upload/'+str(p['id'])+'/original').content==raw


def product(c,sid='000009',origin='enterprise'):
    return ok(c.post('/api/capture/product',json=dict(sample_id=sid,origin=origin,operator='T',batch_id='B1')))


def comm(n):
    return {'comm_failures':dict(raw_value=n,validity='valid',unit='次')}


def test_counts_omit_retest_other_origin_missing_and_inactive(client):
    for i in range(10):
        product(client,str(i))
        if i<9:
            event=header(str(i),values=comm(11 if i<3 else 10))
            if i==8:event['values']['comm_failures']['validity']='unverified'
            d=ok(client.post('/api/capture/event',json=event))
            if i==2:
                ok(client.post('/api/capture/event/%s/correction'%d['events'][-1]['id'],
                               json={**event,'reason':'核对','values':comm(0)}))
            ok(client.post('/api/capture/event',json=header(str(i),'retest',values=comm(18))))
    product(client,'demo','synthetic')
    data=ok(client.get('/api/quality?source=capture&origin=enterprise'))
    assert data['counts']['total']==10 and data['counts']['pending']==1
    g=next(g for g in data['batches'] if g['protocol']=='V7.3')
    assert g['domains']['通信']=={'valid':8,'failed':2}
    assert g['domains']['显示']['valid']==0


def test_closed_loop_revision_and_evidence(client):
    p=product(client)
    def send(kind,**kw):
        return client.post('/api/capture/event',json=header(kind=kind,**kw))
    ok(send('first_inspection',values=comm(18),expected_revision=p['revision']))
    assert send('repair',action='旧版',expected_revision=p['revision']).status_code==422
    assert send('closure',notes='处理',evidence_ref='报告').status_code==422
    ok(send('repair',action='检查焊接'))
    bad=header(kind='retest',values=comm(2))
    bad['inspection_id']='F'
    assert client.post('/api/capture/event',json=bad).status_code==422
    d=ok(send('retest',values=comm(2),factory_result='PASS'))
    assert d['workflow']['first']['values']['comm_failures']==18
    assert d['workflow']['retests'][0]['values']=={'comm_failures':2}
    assert d['workflow']['retests'][0]['domains']['显示'] is None and not d['confirmation']
    assert send('retest',values=comm(1)).status_code==422
    ok(send('confirmation',confirmation_status='unknown'))
    d=ok(send('closure',notes='转现场跟进',evidence_ref='报告'))
    assert d['workflow']['stage']=='已结案' and d['factory_result']=='UNKNOWN'
    assert ok(send('repair',action='继续核查'))['workflow']['stage']=='待复测'


def test_conflict_and_stale_snapshot(client):
    product(client)
    ok(client.post('/api/capture/event',json=header(values=comm(18))))
    with client.app.state.store.db() as db:
        cutoff=db.execute("SELECT MAX(id) FROM capture_events").fetchone()[0]
        db.execute("INSERT INTO capture_predictions(sample_id,task,created,input_snapshot,output) VALUES(?,?,?,?,?)",
            ('000009','diagnosis','2026-01-01',json.dumps(dict(input_event_id=cutoff)),
             json.dumps({'result':{'review_baseline':{'top1_disagreement':True}}})))
    query='/api/quality?filter_by=disagreement'
    assert ok(client.get(query))['total']==1 and detail(client)['workflow']['disagreement']
    ok(client.post('/api/capture/event',json=header(kind='repair',action='复核')))
    assert ok(client.get(query))['total']==1
    ok(client.post('/api/capture/event',json=header(values={OBS[0]:{'raw_value':0,'validity':'valid'}})))
    assert ok(client.get(query))['total']==0 and detail(client)['workflow']['stale']


def test_process_isolation_and_export(client):
    r=dict(operator='测试',source_ref='记录1',recipe='R',zones=[{'upper_sp':130}]+[{}]*9,probes=[{}]*6)
    r['probes'][0]={'peak_degC':245.5}
    def send():
        return client.post('/api/telemetry/process',data={'report':json.dumps(r)})
    assert send().status_code==422
    r['board_id']='B001'
    ok(send())
    assert ok(client.get('/api/capture/products'))['total']==0
    assert ok(client.get('/api/telemetry/uploads'))['total']==0
    result=ok(client.get('/api/telemetry/process'))[0]
    assert result['zones'][0]['upper_pv'] is None and result['probes'][0]['peak_degC']==245.5
    assert ok(client.get('/api/telemetry/process?origin=synthetic'))==[]
    with zipfile.ZipFile(io.BytesIO(client.get('/api/telemetry/export').content)) as archive:
        assert len(json.loads(archive.read('process_runs.json')))==1
    r['probes'][0]['rise_25_150_s']=-1
    assert send().status_code==422


def test_scenario_guard(client):
    base=sample()
    ok(client.post('/api/record',json={'origin':'synthetic','row':base}))
    client.app.state.gpu.predict=lambda v,task:dict(model_name='test',model_version='test',probabilities=[.2,.1,.1,.1],
                                                   out_of_range=[],tail_features=[])
    m={k:base[k] for k in FEATURES}
    key='conveyor_scenario_cm_min'
    body=dict(sample_id='000009',name='对照方案',baseline=m,current={**m,key:110},
              rule=dict(field=key,lower=95,upper=105,reference='测试规程'))
    result=ok(client.post('/api/risk/scenario',json=body))
    saved=ok(client.get('/api/risk/scenario/%s'%result['id']))
    assert saved['rule']['exceeded'] and saved['name']=='对照方案'
    assert ok(client.get('/api/summary'))['scenarios'][0]['base']==saved['baseline_hash']
    body['baseline']={**m,key:121}
    assert client.post('/api/risk/scenario',json=body).status_code==409


def test_legacy_xlsx_requires_refresh_and_committed_is_preserved(client):
    x=dict(**header(),validity='valid',parameter_code=OBS[0],value=.018,unit='%')
    raw=book([x],[{'value':'0.0%'}])
    p=ok(client.post('/api/capture/upload',files={'file':('test.xlsx',raw)},data={'operator':'T'}))
    url='/api/capture/upload/'+str(p['id'])
    with client.app.state.store.db() as db:
        data=json.loads(db.execute('SELECT parsed FROM capture_uploads').fetchone()[0])
        data[0].pop('_unit_audit')
        data[0]['event']['values'][OBS[0]]['normalized']=.018
        old=json.dumps(data)
        db.execute('UPDATE capture_uploads SET parsed=?',(old,))
    assert client.post(url+'/commit').status_code==422
    assert ok(client.get(url))['unit_examples'][0]['parsed']==1.8
    ok(client.post(url+'/commit'))
    assert detail(client)['readiness']['values'][OBS[0]]==1.8
    with client.app.state.store.db() as db:
        db.execute('UPDATE capture_uploads SET parsed=?',(old,))
    assert '旧版' in ok(client.get(url))['legacy_check']
    with client.app.state.store.db() as db:
        assert db.execute('SELECT parsed FROM capture_uploads').fetchone()[0]==old


def test_demo_cannot_be_mislabeled_enterprise(tmp_path,monkeypatch):
    monkeypatch.setenv('REMF_DESKTOP_MODE','demo')
    with TestClient(create_app(tmp_path,seed=False,load_model=False)) as c:
        assert c.post('/api/record',json={'origin':'enterprise','row':sample()}).status_code==422
        assert c.post('/api/import/preview',files={'file':('test.xlsx',book([sample()],[{}]))},
                      data={'origin':'enterprise'}).status_code==422
        assert c.get('/api/quality?origin=enterprise').status_code==422
        assert ok(c.get('/api/summary'))['total']==0


def test_capture_scenario_snapshot_rejects_stale(client):
    product(client)
    full=sample()
    m={k:full[k] for k in FEATURES}
    ok(client.post('/api/capture/event',json=header(kind='manufacturing',
        values={k:dict(raw_value=v,validity='valid') for k,v in m.items()})))
    ok(client.post('/api/capture/mapping',json=dict(sample_id='000009',operator='测试',
        note='只在隔离测试中核对字段和单位',protocol='V7.3',confirmed=True)))
    src=ok(client.get('/api/risk/capture?sample_id=000009'))
    assert src['values']==m
    client.app.state.gpu.predict=lambda v,task:dict(model_name='test',model_version='test',probabilities=[.2,.1,.1,.1],
                                                    out_of_range=[],tail_features=[])
    body=dict(sample_id='000009',source='capture',baseline=m,current=m,revision=src['revision'])
    ok(client.post('/api/risk/scenario',json=body))
    ok(client.post('/api/capture/event',json=header(kind='repair',action='复查')))
    assert client.post('/api/risk/scenario',json=body).status_code==409
    assert len(detail(client)['predictions'])==0


def test_retest_invalid_protocol_and_missing_time(client):
    product(client)
    ok(client.post('/api/capture/event',json=header(values={**comm(12),'comm_trials':{'raw_value':50}})))
    r=header(kind='retest',values=comm(5))
    r['occurred_at']=''
    d=ok(client.post('/api/capture/event',json=r))
    assert d['workflow']['first']['domains']['通信'] is None
    assert not d['workflow']['retests'][0]['values']
