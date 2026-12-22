# -*- coding: utf-8 -*-
"""Enterprise capture invariants; no writes to developer/production databases."""
import csv
import io
import json
import os
import zipfile
from datetime import datetime,timezone,timedelta
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from remf_app.web import create_app
from remf_app.schema import FEATURES,OBS,FIELDS
from remf_app.capture import canonical_unit

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setenv('REMF_DESKTOP_MODE','enterprise')
    app=create_app(state=tmp_path,seed=False,load_model=False)
    with TestClient(app) as c:yield c

def ok(response):
    assert response.status_code==200,response.text
    return response.json()

def product(c,sid='000001',**kw):
    return ok(c.post('/api/capture/product',json={'sample_id':sid,'batch_id':'B-01','operator':'工程师','origin':'enterprise',**kw}))

def detail(c,sid='000001'):return ok(c.get('/api/capture/product',params={'sample_id':sid}))

def event(c,kind='manufacturing',sid='000001',**kw):
    return c.post('/api/capture/event',json={'sample_id':sid,'event_type':kind,'occurred_at':'2026-11-01T08:00:00+08:00','operator':'工程师',**kw})

def value(k,v):return {'raw_value':v,'unit':canonical_unit(k),'validity':'valid','granularity':'unit'}

def test_shipped_excel_template_partial_rows_and_text_ids(client):
    # Edit fixture XML directly: preserve the shipped workbook and all cell formats.
    import xml.etree.ElementTree as ET
    from openpyxl import load_workbook
    template=Path(__file__).parents[1]/'remf_app/templates/企业数据采集模板.xlsx'
    wb=load_workbook(template,read_only=True)
    assert wb['产品档案']['A2'].number_format=='@'
    assert wb['工序长表']['A2'].number_format=='@'
    assert len(list(wb['参数字典'].values))>=47
    wb.close()
    ns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    def fill_sheet(data,cells):
        root=ET.fromstring(data);body=root.find('{'+ns+'}sheetData')
        row=next((x for x in body if x.get('r')=='2'),None)
        if row is None:row=ET.SubElement(body,'{'+ns+'}row',r='2')
        for address,value in cells.items():
            cell=next((x for x in row if x.get('r')==address),None)
            if cell is None:cell=ET.SubElement(row,'{'+ns+'}c',r=address)
            for child in list(cell):cell.remove(child)
            cell.set('t','inlineStr')
            ET.SubElement(ET.SubElement(cell,'{'+ns+'}is'),'{'+ns+'}t').text=value
        return ET.tostring(root,encoding='utf-8',xml_declaration=True)
    output=io.BytesIO()
    edits={'xl/worksheets/sheet2.xml':{'A2':'0000123'},
           'xl/worksheets/sheet3.xml':{'A2':'0000123','C2':'manufacturing','H2':'wave_solder_temp_c','I2':'295','J2':'℃'}}
    with zipfile.ZipFile(template) as source,zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            data=source.read(item.filename)
            target.writestr(item,fill_sheet(data,edits[item.filename]) if item.filename in edits else data)
    uploaded=ok(client.post('/api/capture/upload',files={'file':('采集测试.xlsx',output.getvalue())},data={'operator':'模板测试','origin':'enterprise'}))
    assert uploaded['error_count']==0,uploaded
    assert uploaded['valid_rows']==2
    ok(client.post(f'/api/capture/upload/{uploaded["id"]}/commit'))
    saved=detail(client,'0000123')
    assert saved['factory_result']=='UNKNOWN'
    item=saved['events'][-1]['payload']['values']['wave_solder_temp_c']
    assert item['raw_value']=='295' and item['validity']=='unverified'
    assert not saved['readiness']['risk_ready']

def complete_values():
    # Realistic frozen synthetic values used only as test fixtures, never as enterprise defaults.
    source=Path(os.environ.get('REMF_TEST_SOURCE',str(Path(__file__).resolve().parents[1]/'remf_app/research_bundle')))/'demo.csv'
    if not source.exists():
        pytest.skip('Full V7.3 demo data required')
    with source.open(encoding='utf-8-sig',newline='') as f:
        row=next(r for r in csv.DictReader(f) if r['sample_id']=='SIM73-U013801')
    return {k:value(k,float(row[k])) for k in FIELDS}

def map_model(c):return ok(c.post('/api/capture/mapping',json={'sample_id':'000001','operator':'工程师','protocol':'V7.3','confirmed':True,'note':'仅用于测试的已定义测量方法与代理量映射依据'}))

def test_partial_profile_survives_restart_and_old_db(tmp_path,monkeypatch):
    monkeypatch.setenv('REMF_DESKTOP_MODE','enterprise')
    with TestClient(create_app(state=tmp_path,seed=False,load_model=False)) as c:
        p=product(c,batch_id='')
        assert p['readiness']['manufacturing_count']==0
        d=ok(event(c,values={FEATURES[0]:value(FEATURES[0],150),'custom_flux_density':{'raw_value':.83,'unit':'g/cm³','validity':'valid'}}))
        assert d['readiness']['manufacturing_count']==1 and not d['readiness']['risk_ready']
        assert c.post('/api/capture/predict',json={'sample_id':'000001','task':'risk'}).status_code==409
    with TestClient(create_app(state=tmp_path,seed=False,load_model=False)) as c:
        assert detail(c)['events'][-1]['payload']['values']['custom_flux_density']['raw_value']==.83

def test_profile_revision_and_origin_boundary(client):
    p=product(client)
    assert client.post('/api/capture/product',json={'sample_id':'SIM','operator':'工程师','origin':'synthetic'}).status_code==422
    assert client.post('/api/record',json={}).status_code==409
    assert client.post('/api/import/preview').status_code==409
    bad={'sample_id':'000001','operator':'工程师','revision':p['revision']-1,'reason':'改正批次'}
    assert client.post('/api/capture/product',json=bad).status_code==422
    updated=product(client,revision=p['revision'],reason='核对原始记录修正批次',batch_id='B-02')
    assert updated['profile']['batch_id']=='B-02'
    assert updated['events'][-1]['payload']['before']['batch_id']=='B-01'

def test_first_retest_and_unknown_fault_are_distinct(client):
    product(client)
    ok(event(client,'first_inspection',inspection_id='FIRST-1',protocol_version='厂内耐压2026',factory_result='FAIL',fault_description='耐压不合格',values={'leakage_ma':{'raw_value':4,'unit':'mA','validity':'valid'}}))
    ok(event(client,'retest',inspection_id='RETEST-1',protocol_version='厂内耐压2026',factory_result='PASS',occurred_at='2026-11-01T09:00:00+08:00'))
    d=detail(client)
    assert d['factory_result']=='FAIL' and not d['readiness']['diagnosis_ready']
    assert event(client,'first_inspection',inspection_id='OTHER-FIRST').status_code==422

def test_partial_first_inspection_and_explicit_correction(client):
    product(client)
    d=ok(event(client,'first_inspection',inspection_id='F-1',protocol_version='V7.3',values={OBS[0]:value(OBS[0],.1)}))
    original=d['events'][-1]
    ok(event(client,'first_inspection',inspection_id='F-1',protocol_version='V7.3',values={OBS[1]:value(OBS[1],.2)}))
    assert detail(client)['readiness']['observation_count']==2
    assert event(client,'first_inspection',inspection_id='F-1',protocol_version='V7.3',values={OBS[0]:value(OBS[0],.3)}).status_code==422
    payload={**original['payload'],'values':{OBS[0]:value(OBS[0],.3)},'reason':'核查仪器导出记录后更正误录'}
    d=ok(client.post(f"/api/capture/event/{original['id']}/correction",json=payload))
    assert not next(e for e in d['events'] if e['id']==original['id'])['active']
    assert d['readiness']['values'][OBS[0]]==.3
    assert client.post(f"/api/capture/event/{original['id']}/correction",json=payload).status_code==422

def test_confirmations_require_evidence_not_model_top1(client):
    product(client)
    assert event(client,'confirmation',confirmation_status='confirmed',cause_codes='RS485_JOINT').status_code==422
    d=ok(event(client,'confirmation',confirmation_status='multiple',cause_codes='接口焊接异常；供电异常',evidence_ref='补焊及更换稳压器后同工况复测；证据 #1',notes='工程人工确认'))
    assert d['confirmation']['confirmation_status']=='multiple'
    assert not d['readiness']['risk_ready']

def test_units_granularity_quality_and_time_gates(client):
    product(client)
    speed='conveyor_scenario_cm_min'
    d=ok(event(client,values={speed:{'raw_value':'1.2','unit':'m/min','validity':'valid'},FEATURES[0]:{'raw_value':150,'unit':canonical_unit(FEATURES[0]),'validity':'valid','granularity':'batch'}}))
    assert d['readiness']['values'][speed]==120
    assert FEATURES[0] not in d['readiness']['values']
    ok(event(client,occurred_at='',values={FEATURES[1]:value(FEATURES[1],160)}))
    assert FEATURES[1] not in detail(client)['readiness']['values']
    ok(event(client,occurred_at='2026-11-01T08:01:00+08:00',values={speed:{'raw_value':'bad','unit':'m/min','validity':'invalid'}}))
    assert speed not in detail(client)['readiness']['values']

def test_future_time_and_temporal_leakage(client):
    product(client)
    future=(datetime.now(timezone.utc)+timedelta(days=1)).isoformat()
    assert event(client,occurred_at=future).status_code==422
    ok(event(client,'first_inspection',inspection_id='F',protocol_version='V7.3',occurred_at='2026-11-01T07:00:00+08:00'))
    d=ok(event(client,values={FEATURES[0]:value(FEATURES[0],150)}))
    assert FEATURES[0] not in d['readiness']['values']
    ok(event(client,'repair',action='更换器件',values={FEATURES[1]:value(FEATURES[1],160)}))
    assert FEATURES[1] not in detail(client)['readiness']['values']

def test_protocol_mismatch_not_disguised_by_mapping(client):
    product(client);v=complete_values()
    ok(event(client,values={k:v[k] for k in FEATURES}));map_model(client)
    d=ok(event(client,'first_inspection',occurred_at='2026-11-01T09:00:00+08:00',inspection_id='F',protocol_version='V7.3',factory_result='FAIL',values={**{k:v[k] for k in OBS},'comm_trials':{'raw_value':100}}))
    assert not d['readiness']['diagnosis_ready']
    assert any('不兼容' in s for s in d['readiness']['diagnosis_reasons'])

def csv_bytes(rows):
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows);return stream.getvalue().encode('utf-8-sig')

def upload(c,rows,name='企业.csv'):
    return ok(c.post('/api/capture/upload',files={'file':(name,csv_bytes(rows))},data={'operator':'导入人员','origin':'enterprise'}))

def test_longtable_import_unknown_fields_original_and_duplicate(client):
    rows=[{'表号':'000009','批次':'B9','事件类型':'制造工序','时间戳':'2026-11-01 08:00:00','工位ID':'WAVE01','参数编码':'wave_solder_temp_c','数值':295,'单位':'℃','有效标志':'有效','采集粒度':'设备设定','关联依据':'工位记录对应过站时间'}]
    p=upload(client,rows)
    assert p['valid_rows']==1 and p['error_count']==0
    assert ok(client.get('/api/capture/products'))['total']==0
    assert client.get(f"/api/capture/upload/{p['id']}/original").content==csv_bytes(rows)
    ok(client.post(f"/api/capture/upload/{p['id']}/commit"))
    d=detail(client,'000009');e=d['events'][-1]['payload']
    assert e['station_id']=='WAVE01' and e['values']['wave_solder_temp_c']['raw_value']=='295'
    assert upload(client,rows)['id']==p['id']
    assert not ok(client.post(f"/api/capture/upload/{p['id']}/commit"))['committed']

def test_bad_rows_preserve_original_and_atomic_commit(client):
    rows=[{'表号':'000009','事件类型':'manufacturing','参数编码':'x','数值':'1'}, {'表号':'','事件类型':'manufacturing','参数编码':'x','数值':'2'}]
    p=upload(client,rows);assert p['error_count']==1 and p['valid_rows']==1
    assert client.post(f"/api/capture/upload/{p['id']}/commit").status_code==422
    assert client.get(f"/api/capture/upload/{p['id']}/original").content==csv_bytes(rows)
    assert ok(client.get('/api/capture/products'))['total']==0

def test_transaction_conflict_rolls_back_all_rows(client):
    product(client)
    rows=[{'表号':'NEW','批次':'B','事件类型':'manufacturing','参数编码':'x','数值':'1'}, {'表号':'000001','批次':'DIFFERENT','事件类型':'manufacturing','参数编码':'x','数值':'2'}]
    p=upload(client,rows)
    assert client.post(f"/api/capture/upload/{p['id']}/commit").status_code==422
    assert client.get('/api/capture/product',params={'sample_id':'NEW'}).status_code==422

def test_wide_extra_fields_and_export_are_lossless(client):
    rows=[{'sample_id':'000006','batch_id':'B6','event_type':'manufacturing','occurred_at':'2026-11-01 08:00:00','station_id':'S1','supplier':'真实供应商','custom_unknown':'=HYPERLINK("test")',FEATURES[0]:'150','validity':'valid'}]
    p=upload(client,rows);ok(client.post(f"/api/capture/upload/{p['id']}/commit"))
    d=detail(client,'000006');assert d['profile']['supplier']=='真实供应商'
    assert d['events'][-1]['payload']['values']['custom_unknown']['raw_value']=='=HYPERLINK("test")'
    blob=client.get('/api/capture/export');assert blob.status_code==200
    with zipfile.ZipFile(io.BytesIO(blob.content)) as z:
        assert json.loads(z.read('manifest.json'))['counts']['capture_products']==1
        assert z.read('originals/'+str(p['id'])+'_企业.csv')==csv_bytes(rows)
        assert "'=HYPERLINK" in z.read('measurements.csv').decode('utf-8-sig').replace('""','"')

def test_evidence_file_can_archive_without_parsing(client):
    data=b'%PDF-1.7 test evidence'
    r=ok(client.post('/api/capture/upload',files={'file':('证据.pdf',data)},data={'operator':'工程师','origin':'enterprise'}))
    assert r['status']=='needs_review'
    response=client.get(f"/api/capture/upload/{r['id']}/original")
    assert response.content==data and 'filename*=' in response.headers['content-disposition']

def test_real_models_snapshot_and_diagnosis_after_first(tmp_path,monkeypatch):
    monkeypatch.setenv('REMF_DESKTOP_MODE','enterprise')
    monkeypatch.setenv('REMF_INFERENCE_PYTHON',os.environ.get('REMF_TEST_PYTHON',os.sys.executable))
    app=create_app(state=tmp_path,seed=False,load_model=True)
    with TestClient(app) as c:
        product(c);v=complete_values();ok(event(c,values={k:v[k] for k in FEATURES}));map_model(c)
        p=ok(c.post('/api/capture/predict',json={'sample_id':'000001','task':'risk'}))
        assert len(p['result']['probabilities'])==4
        d=detail(c);snap=d['predictions'][0]['input_snapshot']
        assert set(snap['values'])==set(FEATURES)
        assert d['predictions'][0]['output']['bundle_hashes']
        ok(event(c,'first_inspection',inspection_id='F',protocol_version='V7.3',factory_result='FAIL',occurred_at='2026-11-01T09:00:00+08:00',values={k:v[k] for k in OBS}))
        assert c.post('/api/capture/predict',json={'sample_id':'000001','task':'risk'}).status_code==409
        p=ok(c.post('/api/capture/predict',json={'sample_id':'000001','task':'diagnosis'}))
        assert len(p['result']['probabilities'])==8
        assert detail(c)['confirmation'] is None

def test_concurrent_edit_during_prediction_does_not_save_stale_result(client):
    product(client);v=complete_values();ok(event(client,values={k:v[k] for k in FEATURES}));map_model(client)
    def predict(values,task):
        client.app.state.capture.append({'sample_id':'000001','event_type':'repair','operator':'维修员','action':'新增维修记录'})
        return {'probabilities':[.1,.04,.03,.03],'model_version':'test-ensemble'}
    client.app.state.gpu.predict=predict
    assert client.post('/api/capture/predict',json={'sample_id':'000001','task':'risk'}).status_code==409
    assert detail(client)['predictions']==[]


def test_old_mapping_cannot_authorize_v73(client):
    product(client)
    resp=client.post('/api/capture/mapping',json={'sample_id':'000001','operator':'工程师','protocol':'V6','confirmed':True,'note':'旧协议'})
    assert resp.status_code==422
    assert not detail(client)['readiness']['risk_ready']

def test_template_dictionary_and_inference_match():
    from openpyxl import load_workbook
    path=Path(__file__).resolve().parents[1]/'remf_app/templates/企业数据采集模板.xlsx'
    wb=load_workbook(path,read_only=True)
    assert list(next(wb['模型宽表'].values))[13:]==list(FIELDS)
    mapped={row[0]:row[3] for row in wb['参数字典'].values}
    assert len(FEATURES)==36 and len(OBS)==12
    assert all(mapped[k]==(canonical_unit(k) or None) for k in FIELDS)
    wb.close()
