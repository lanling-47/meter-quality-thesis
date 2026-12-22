# -*- coding: utf-8 -*-
"""Append-only enterprise capture, independent of the fixed model input table."""
import csv
import hashlib
import io
import json
import math
import re
import sqlite3
import uuid
from urllib.parse import quote
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

from fastapi import HTTPException, UploadFile, File, Form, Query
from fastapi.responses import Response, FileResponse
from openpyxl import load_workbook

from .schema import FEATURES, OBS, FIELDS, LABELS, ALIASES, CAUSES, BUNDLE, clean_row, inspect_values
from .store import now
from .quality import workflow, quality_summary, LIMITS
from .units import excel_values, audit_preview

TYPES = {'manufacturing':'制造工序','first_inspection':'首次检测','retest':'复测','repair':'维修 / 拆解','confirmation':'原因确认','closure':'人工结案'}
PROFILE = ['sample_id','batch_id','product_model','pcb_id','ct_lot','supplier','line_id','notes']
META = ['event_id','sample_id','event_type','occurred_at','operator','station_id','device_id','inspection_id',
        'protocol_version','factory_result','fault_description','action','confirmation_status','cause_codes',
        'evidence_ref','notes','parameter_code','value','unit','validity','granularity','link_basis']
ALIASES_CAPTURE = {**ALIASES, **{
    '表号':'sample_id','电表编号':'sample_id','批次':'batch_id','生产批次':'batch_id','型号':'product_model','产品型号':'product_model',
    'PCBA编号':'pcb_id','CT批次':'ct_lot','供应商':'supplier','产线':'line_id','备注':'notes',
    '事件编号':'event_id','事件类型':'event_type','时间戳':'occurred_at','发生时间':'occurred_at','记录人':'operator',
    '工位ID':'station_id','设备ID':'device_id','检测编号':'inspection_id','检测标准版本':'protocol_version',
    '企业判定':'factory_result','异常现象':'fault_description','维修动作':'action','确认状态':'confirmation_status',
    '确认原因':'cause_codes','证据说明':'evidence_ref','参数编码':'parameter_code','数值':'value','单位':'unit',
    '有效标志':'validity','采集粒度':'granularity','关联依据':'link_basis'}}
TYPE_ALIASES = {**{v:k for k,v in TYPES.items()},'制造':'manufacturing','工序':'manufacturing','维修':'repair','拆解':'repair','确认':'confirmation'}
RESULTS = {'通过':'PASS','不合格':'FAIL','合格':'PASS','异常':'FAIL','未判定':'UNKNOWN','待判定':'UNKNOWN'}
VALIDITY = {'有效':'valid','无效':'invalid','待核对':'unverified','缺失':'missing'}
GRANULARITY = {'逐台实测':'unit','批次抽检':'batch','设备设定':'setting','推导特征':'derived'}
ZONE = timezone(timedelta(hours=8))


def dumps(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def text(value, limit=2000):
    if value is None:return ''
    result=str(value).strip()
    if len(result)>limit:raise ValueError(f'文本长度超过 {limit} 字')
    return result


def identity(value):
    if not isinstance(value,str) or not value.strip() or len(value.strip())>100:
        raise ValueError('表号必须为 1～100 字文本，Excel 请使用文本格式以保留前导零')
    if any(ord(c)<32 for c in value):raise ValueError('表号不能包含控制字符')
    return value.strip()


def timestamp(value):
    if not value:return ''
    if isinstance(value,datetime):value=value.isoformat()
    try:
        d=datetime.fromisoformat(str(value).strip().replace('Z','+00:00'))
        if d.tzinfo is None:d=d.replace(tzinfo=ZONE)
        if d>datetime.now(ZONE)+timedelta(minutes=5):raise ValueError()
        return d.astimezone(ZONE).isoformat(timespec='seconds')
    except (ValueError,TypeError):raise ValueError('发生时间须为有效日期时间且不得在未来；无时区时按北京时间保存')


def canonical_unit(key):
    if key.endswith('_slope_per_s'):return '读数/s'
    if key.startswith('reflow_point_'):return '读数/s' if key.endswith('_slope_per_s') else '读数'
    if key.endswith('_C'):return '℃'
    if key.endswith('_cm_min'):return 'cm/min'
    if key.endswith('_mm'):return 'mm'
    if key.endswith('_arcmin'):return '角分'
    if key.endswith('_ug_cm2'):return 'μg/cm²'
    if key.endswith('_pct'):return '%'
    if key=='comm_failures':return '次'
    if key=='lcd_missing_segments':return '段'
    return '1'


def normalize_measurement(key,value,unit,validity):
    """Unknown parameters stay raw; no guessed semantics or synthetic imputation."""
    if key not in FIELDS:return None,'模型暂未映射的参数，仅保存原值'
    if validity!='valid':return None,'该值尚未标记有效'
    if value in ('',None):return None,'缺失'
    if isinstance(value,bool):return None,'布尔值不能作为实测数值'
    target=canonical_unit(key)
    unit=str(unit or target).strip().replace('°C','℃').replace('ug/cm2','μg/cm²').replace('μg/cm2','μg/cm²')
    raw=str(value).strip()
    if raw.startswith('='):return None,'公式只保留原文，请提供实际测量值'
    try:
        if raw.endswith('%') and target=='%':
            if unit!='%':return None,'百分号与填写单位冲突'
            raw=raw[:-1]
        number=float(raw)
        if not math.isfinite(number):raise ValueError()
        if unit==target:pass
        elif (unit,target)==('m/min','cm/min'):number*=100
        elif (unit,target)==('μm','mm'):number/=1000
        elif (unit,target)==('°','角分'):number*=60
        else:return None,f'单位 {unit} 与模型要求 {target} 未确认换算'
        if key.endswith('_proxy') or key=='aoi_wetting_fraction_sim':
            if not 0<=number<=1:return None,'模型字段要求 0～1'
        if key.endswith('_trailing_std') and number<0:return None,'反馈标准差不能为负数'
        if key=='conveyor_scenario_cm_min' and not 0<number<=1000:return None,'速度超出模型输入范围'
        if key=='cleaning_ionic_measurement_sim_ug_cm2' and number<0:return None,'离子测量值不能为负'
        if key in ('comm_failures','lcd_missing_segments'):
            cap=200 if key=='comm_failures' else 42
            if number!=int(number) or not 0<=number<=cap:return None,'次数 / 段数不符合 V7.3 协议'
        return number,''
    except (ValueError,TypeError):return None,'无法标准化为有限数值，原值已保留'


def event_payload(raw):
    if not isinstance(raw,dict):raise ValueError('事件须为字段对象')
    event=dict(raw)
    event['sample_id']=identity(raw.get('sample_id'))
    kind=TYPE_ALIASES.get(raw.get('event_type'),raw.get('event_type','manufacturing'))
    if kind not in TYPES:raise ValueError('不支持的事件类型')
    event['event_type']=kind
    event['occurred_at']=timestamp(raw.get('occurred_at'))
    event['operator']=text(raw.get('operator'),80)
    if not event['operator']:raise ValueError('请填写记录人（本地声明姓名或工号）')
    for field in ['station_id','device_id','inspection_id','protocol_version','fault_description','action','evidence_ref','notes','link_basis']:
        event[field]=text(raw.get(field))
    result=text(raw.get('factory_result') or 'UNKNOWN').upper()
    event['factory_result']=RESULTS.get(result,result)
    if event['factory_result'] not in ('PASS','FAIL','UNKNOWN'):raise ValueError('企业判定须为 PASS、FAIL 或 UNKNOWN')
    if kind in ('first_inspection','retest') and not event['inspection_id']:
        raise ValueError('首检和复测必须填写检测编号；同次检测可分行追加项目')
    if event['factory_result']!='UNKNOWN' and (not event['occurred_at'] or not event['protocol_version']):
        raise ValueError('填写企业判定时须同时填写发生时间与检测标准版本')
    if kind=='repair' and not event['action']:raise ValueError('请填写维修、替换或拆解动作')
    event['confirmation_status']=text(raw.get('confirmation_status') or 'unconfirmed')
    if event['confirmation_status'] not in ('unconfirmed','candidate','confirmed','multiple','unknown'):
        raise ValueError('确认状态须为 unconfirmed/candidate/confirmed/multiple/unknown')
    if kind=='confirmation' and event['confirmation_status'] in ('confirmed','multiple'):
        if not all(raw.get(k) and text(raw.get(k)) for k in ('cause_codes','evidence_ref','occurred_at')):
            raise ValueError('已确认或多原因结论须填写原因、证据说明和发生时间')
    if kind=='closure' and not (event['evidence_ref'] and event['occurred_at'] and event['notes']):
        raise ValueError('结案须填写发生时间、证据说明及处置结论（备注）')
    values=raw.get('values',{})
    if not isinstance(values,dict) or len(values)>300:raise ValueError('参数须为对象，每次最多 300 项')
    values=dict(values)
    if raw.get('parameter_code'):
        key=text(raw['parameter_code'],120)
        values[key]={'raw_value':raw.get('value'),'unit':raw.get('unit',''),'validity':raw.get('validity','unverified'),
            'granularity':raw.get('granularity','unit'),'link_basis':raw.get('link_basis','')}
    event['values']={}
    for key,value in values.items():
        key=ALIASES_CAPTURE.get(str(key).strip(),str(key).strip())
        if len(key)>160:raise ValueError('参数编码过长')
        if key in event['values']:raise ValueError('重复参数或别名冲突：'+key)
        item=dict(value) if isinstance(value,dict) else {'raw_value':value}
        raw_value=item.get('raw_value',item.get('value'))
        if isinstance(raw_value,(dict,list)):raw_value=dumps(raw_value)
        if isinstance(raw_value,str) and len(raw_value)>10000:raise ValueError('单项参数内容过长')
        quality=VALIDITY.get(item.get('validity'),item.get('validity') or 'unverified')
        grain=GRANULARITY.get(item.get('granularity'),item.get('granularity') or 'unit')
        if quality not in ('valid','invalid','unverified','missing'):raise ValueError('有效标志不支持')
        if grain not in ('unit','batch','setting','derived'):raise ValueError('采集粒度不支持')
        unit=text(item.get('unit',canonical_unit(key) if key in FIELDS else ''),80)
        normalized,issue=normalize_measurement(key,raw_value,unit,quality)
        event['values'][key]={'raw_value':raw_value,'unit':unit,'validity':quality,'granularity':grain,
            'link_basis':text(item.get('link_basis')),'normalized':normalized,'normalized_unit':canonical_unit(key) if key in FIELDS else '', 'issue':issue}
    if len(dumps(event).encode('utf-8'))>300000:raise ValueError('单条事件超过 300 KB')
    return event


class Capture:
    def __init__(self,store):self.store=store

    def initialize(self):
        with self.store.db() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS capture_products(id TEXT PRIMARY KEY, origin TEXT NOT NULL, payload TEXT NOT NULL,
                revision INTEGER NOT NULL, created TEXT NOT NULL, updated TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS capture_events(id INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL,
                sample_id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, created TEXT NOT NULL,
                supersedes INTEGER UNIQUE, reason TEXT NOT NULL DEFAULT '', upload_id INTEGER);
            CREATE INDEX IF NOT EXISTS capture_event_product ON capture_events(sample_id,id);
            CREATE TABLE IF NOT EXISTS capture_uploads(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
                sha256 TEXT NOT NULL, content BLOB NOT NULL, parsed TEXT NOT NULL, errors TEXT NOT NULL,
                status TEXT NOT NULL, operator TEXT NOT NULL, origin TEXT NOT NULL, created TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS capture_predictions(id INTEGER PRIMARY KEY AUTOINCREMENT, sample_id TEXT NOT NULL,
                task TEXT NOT NULL, created TEXT NOT NULL, input_snapshot TEXT NOT NULL, output TEXT NOT NULL);
            ''')

    def origin(self,requested):
        import os
        mode=os.environ.get('REMF_DESKTOP_MODE')
        expected='enterprise' if mode=='enterprise' else 'synthetic' if mode=='demo' else None
        requested=requested or expected or 'enterprise'
        if requested not in ('enterprise','synthetic'):raise ValueError('数据来源不支持')
        if expected and requested!=expected:raise ValueError('来源与当前工作区不符，请切换企业 / 模拟入口')
        return requested

    def product(self,payload):
        sid=identity(payload.get('sample_id'));origin=self.origin(payload.get('origin'))
        operator=text(payload.get('operator'),80)
        if not operator:raise ValueError('请填写记录人')
        profile={k:text(payload.get(k),1000 if k=='notes' else 150) for k in PROFILE if k!='sample_id'}
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT * FROM capture_products WHERE id=?',(sid,)).fetchone()
            if old:
                if old['origin']!=origin:raise ValueError('同表号已存在不同来源')
                if payload.get('revision')!=old['revision']:raise ValueError('档案已更新，请重新打开后修改')
                reason=text(payload.get('reason'))
                if not reason:raise ValueError('修改已有档案须填写更正原因')
                before=json.loads(old['payload']);revision=old['revision']+1
                db.execute('UPDATE capture_products SET payload=?,revision=?,updated=? WHERE id=?',(dumps(profile),revision,now(),sid))
            else:
                if db.execute('SELECT 1 FROM records WHERE id=?',(sid,)).fetchone():
                    raise ValueError('该表号位于旧版模型记录中，请先使用“接续旧版记录”建立采集档案')
                before=None;reason='首次建档';revision=1
                db.execute('INSERT INTO capture_products VALUES(?,?,?,?,?,?)',(sid,origin,dumps(profile),revision,now(),now()))
            db.execute('INSERT INTO capture_events(event_id,sample_id,kind,payload,created,reason) VALUES(?,?,?,?,?,?)',
                (uuid.uuid4().hex,sid,'profile',dumps({'before':before,'after':profile,'operator':operator,'revision':revision}),now(),reason))
        return self.get(sid)

    def adopt(self,sid,operator):
        sid=identity(sid);operator=text(operator,80)
        if not operator:raise ValueError('请填写记录人')
        legacy=self.store.get(sid)
        if not legacy:raise ValueError('旧版记录不存在')
        self.origin(legacy['origin'])
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT 1 FROM capture_products WHERE id=?',(sid,)).fetchone():raise ValueError('采集档案已存在')
            profile={k:'' for k in PROFILE if k!='sample_id'};profile['batch_id']=legacy['batch_id']
            profile['notes']='接续旧版模型记录。旧记录未提供真实工序时间和测量依据，模型映射须另行核对。'
            db.execute('INSERT INTO capture_products VALUES(?,?,?,?,?,?)',(sid,legacy['origin'],dumps(profile),1,now(),now()))
            for kind,keys in [('manufacturing',FEATURES),('first_inspection',OBS)]:
                vals={k:legacy['values'][k] for k in keys if k in legacy['values']}
                if not vals:continue
                e=event_payload({'sample_id':sid,'operator':operator,'event_type':kind,'inspection_id':'LEGACY-FIRST' if kind=='first_inspection' else '',
                    'values':vals,'notes':'旧版值转入，标记待核对；旧版入库时间不冒充业务发生时间','legacy_created_at':legacy['created']})
                self._append(db,e)
        return self.get(sid)

    def _append(self,db,event,upload_id=None,supersedes=None,reason=''):
        sid=event['sample_id']
        if not db.execute('SELECT 1 FROM capture_products WHERE id=?',(sid,)).fetchone():raise ValueError('请先按表号建档')
        eid=text(event.get('event_id'),150) or uuid.uuid4().hex
        existing=db.execute('SELECT * FROM capture_events WHERE event_id=?',(eid,)).fetchone()
        if existing:
            if existing['payload']==dumps(event) and existing['sample_id']==sid:return existing['id']
            raise ValueError('事件编号已存在且内容不同')
        active=db.execute('SELECT * FROM capture_events WHERE sample_id=? AND id NOT IN (SELECT supersedes FROM capture_events WHERE supersedes IS NOT NULL)',(sid,)).fetchall()
        current=[r for r in active if r['id']!=supersedes]
        if event['event_type']=='closure':
            history=[(r['kind'],json.loads(r['payload'])) for r in sorted(current,key=lambda r:r['id'])
                     if r['kind'] in ('first_inspection','repair','retest','confirmation','closure')]
            if not history or history[-1][0]!='confirmation' or not any(k=='first_inspection' for k,_ in history):
                raise ValueError('请核实首检及处置记录，再登记原因核查结论后人工结案')
            if history[-1][1]['confirmation_status'] not in ('confirmed','multiple','unknown'):
                raise ValueError('请明确登记已确认或原因不明，工程候选不能结案')
            if any(p.get('occurred_at','')>event['occurred_at'] for _,p in history):
                raise ValueError('结案时间不能早于处置记录')
            last_repair=max((i for i,(k,_) in enumerate(history) if k=='repair'),default=-1)
            if last_repair>=0 and not any(k=='retest' and p['factory_result']!='UNKNOWN' and
                    p['occurred_at']>=history[last_repair][1]['occurred_at'] for k,p in history[last_repair+1:]):
                raise ValueError('维修后请先登记复测和企业判定，再登记核查结论')
        if event['event_type'] in ('first_inspection','retest'):
            for row in current:
                if row['kind'] not in ('first_inspection','retest'):continue
                other=json.loads(row['payload'])
                if other['inspection_id']!=event['inspection_id']:continue
                if row['kind']!=event['event_type']:
                    raise ValueError('复测请使用新的检测编号，不能复用首检编号')
                if event['event_type']=='retest':
                    for key in ('occurred_at','protocol_version'):
                        if other.get(key) and event.get(key) and other[key]!=event[key]:
                            raise ValueError('同次复测时间或标准版本冲突')
                    if 'UNKNOWN' not in (other['factory_result'],event['factory_result']) and other['factory_result']!=event['factory_result']:
                        raise ValueError('同次复测判定冲突')
                    if any(k in other['values'] and other['values'][k]!=v for k,v in event['values'].items()):
                        raise ValueError('同次复测项目冲突，请使用更正或新的检测编号')
        if event['event_type']=='first_inspection':
            for row in active:
                if row['id']==supersedes or row['kind']!='first_inspection':continue
                other=json.loads(row['payload'])
                if other['inspection_id']!=event['inspection_id']:raise ValueError('已有首次检测编号；后续请记录复测，不得覆盖首检')
                for k in ('occurred_at','protocol_version'):
                    if other.get(k) and event.get(k) and other[k]!=event[k]:raise ValueError('同次首检时间 / 标准版本冲突；请更正原事件')
                if other['factory_result']!='UNKNOWN' and event['factory_result']!='UNKNOWN' and other['factory_result']!=event['factory_result']:
                    raise ValueError('同次首检判定冲突；请更正原事件并说明原因')
                for key,val in event['values'].items():
                    if key in other['values'] and other['values'][key]!=val:raise ValueError('同次首检项目重复且值不同；请使用更正功能')
        cursor=db.execute('INSERT INTO capture_events(event_id,sample_id,kind,payload,created,supersedes,reason,upload_id) VALUES(?,?,?,?,?,?,?,?)',
            (eid,sid,event['event_type'],dumps(event),now(),supersedes,reason,upload_id))
        db.execute('UPDATE capture_products SET revision=revision+1,updated=? WHERE id=?',(now(),sid))
        return cursor.lastrowid

    def append(self,payload):
        event=event_payload(payload)
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            self.check_revision(db,payload)
            self._append(db,event)
        return self.get(event['sample_id'])

    @staticmethod
    def check_revision(db,payload):
        if 'expected_revision' in payload:
            row=db.execute('SELECT revision FROM capture_products WHERE id=?',(identity(payload.get('sample_id')),)).fetchone()
            if not row or row[0]!=payload['expected_revision']:
                raise ValueError('档案已更新，请先核对当前输入，再刷新履历重新提交')

    def correct(self,event_id,payload):
        reason=text(payload.get('reason'))
        if not reason:raise ValueError('须填写更正原因')
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            self.check_revision(db,payload)
            old=db.execute('SELECT * FROM capture_events WHERE id=?',(event_id,)).fetchone()
            if not old or old['kind'] in ('profile','mapping'):raise ValueError('该事件不可在此更正')
            if db.execute('SELECT 1 FROM capture_events WHERE supersedes=?',(event_id,)).fetchone():raise ValueError('该事件已经更正，请打开最新事件')
            event=event_payload(payload)
            if event['sample_id']!=old['sample_id'] or event['event_type']!=old['kind']:raise ValueError('更正不能变更表号或事件类型')
            event.pop('event_id',None)
            self._append(db,event,supersedes=event_id,reason=reason)
        return self.get(old['sample_id'])

    def mapping(self,sid,payload):
        self.get(sid)
        note=text(payload.get('note'));operator=text(payload.get('operator'),80)
        if not operator or len(note)<10:raise ValueError('请填写核对人和至少 10 字的测量 / 代理量映射依据')
        if payload.get('protocol')!='V7.3':raise ValueError('当前仅部署 V7.3 协议；其他协议可采集但不能使用此模型')
        if payload.get('confirmed') is not True:raise ValueError('请明确确认已核对型号、测量含义、单位与 V7.3 协议')
        body={'operator':operator,'note':note,'protocol':'V7.3','confirmed':True,'comm_trials':200,'lcd_expected_segments':42}
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT INTO capture_events(event_id,sample_id,kind,payload,created) VALUES(?,?,?,?,?)',
                (uuid.uuid4().hex,sid,'mapping',dumps(body),now()))
            db.execute('UPDATE capture_products SET revision=revision+1,updated=? WHERE id=?',(now(),sid))
        return self.get(sid)

    def get(self,sid):
        with self.store.db() as db:
            db.execute('BEGIN')
            p=db.execute('SELECT * FROM capture_products WHERE id=?',(sid,)).fetchone()
            if not p:raise ValueError('未找到采集档案')
            events=[{**dict(r),'payload':json.loads(r['payload'])} for r in db.execute('SELECT * FROM capture_events WHERE sample_id=? ORDER BY id',(sid,))]
            predictions=[{**dict(r),'input_snapshot':json.loads(r['input_snapshot']),'output':json.loads(r['output'])} for r in db.execute('SELECT * FROM capture_predictions WHERE sample_id=? ORDER BY id DESC LIMIT 30',(sid,))]
        superseded={e['supersedes'] for e in events if e['supersedes']}
        for event in events:event['active']=event['id'] not in superseded
        active=[e for e in events if e['active']]
        first=[e for e in active if e['kind']=='first_inspection']
        first_time=min((e['payload']['occurred_at'] for e in first if e['payload']['occurred_at']),default='')
        mapping=next((e for e in reversed(active) if e['kind']=='mapping'),None)
        values={};provenance={};issues=[]
        # A late-recorded measurement cannot replace an earlier physical event by import order alone.
        relevant=sorted([e for e in active if e['kind'] in ('manufacturing','first_inspection')],key=lambda e:(e['payload']['occurred_at'],e['id']))
        for event in relevant:
            data=event['payload'];keys=FEATURES if event['kind']=='manufacturing' else OBS
            for k,item in data['values'].items():
                if k not in keys:continue
                if first_time and event['kind']=='manufacturing' and data['occurred_at']>first_time:
                    issues.append(f'{LABELS[k]}：发生于首次检测后，未作为制造输入');continue
                values.pop(k,None);provenance.pop(k,None)
                eligible=item['normalized'] is not None and bool(data['occurred_at'])
                if item['granularity']!='unit' and not item['link_basis']:eligible=False
                if eligible:values[k]=item['normalized'];provenance[k]={'event_id':event['id'],'occurred_at':data['occurred_at'],'granularity':item['granularity'],'link_basis':item['link_basis']}
                else:issues.append(f'{LABELS[k]}：'+(item['issue'] or '缺少业务时间或非逐台数据关联依据'))
        missing_m=[k for k in FEATURES if k not in values];missing_o=[k for k in OBS if k not in values]
        reasons=[]
        if not mapping or mapping['payload'].get('protocol')!='V7.3':reasons.append('尚未完成 V7.3 测量含义与协议核对')
        if not json.loads(p['payload']).get('batch_id'):reasons.append('尚未填写生产批次')
        if missing_m:reasons.append(f'缺少 {len(missing_m)} 项有效制造输入（未补模拟值）')
        ready=not reasons
        protocols={e['payload']['protocol_version'] for e in first}
        diagnosis_reasons=list(reasons)
        if not first:diagnosis_reasons.append('尚无首次检测记录')
        if missing_o:diagnosis_reasons.append(f'缺少 {len(missing_o)} 项有效首检输入')
        if first and protocols!={'V7.3'}:diagnosis_reasons.append('首次检测协议不是已核对的 V7.3')
        for event in first:
            for key,expected in [('comm_trials',200),('lcd_expected_segments',42)]:
                item=event['payload']['values'].get(key)
                if item:
                    try:matches=float(item['raw_value'])==expected
                    except (ValueError,TypeError):matches=False
                    if not matches:diagnosis_reasons.append('实际通信次数 / 显示段数与 V7.3 不兼容')
        covered=inspect_values(values)
        if covered['ready'] and not covered['failed']:diagnosis_reasons.append('模型覆盖的计量 / 通信 / 显示项目未触发异常')
        factory=[e['payload']['factory_result'] for e in first if e['payload']['factory_result']!='UNKNOWN']
        factory_result='FAIL' if 'FAIL' in factory else 'PASS' if factory else 'UNKNOWN'
        confirmations=[e for e in active if e['kind']=='confirmation']
        last_input=max((e['id'] for e in active if e['kind'] in ('first_inspection','manufacturing','mapping','profile')),default=0)
        for prediction in predictions:
            prediction['stale']=prediction['task']=='diagnosis' and last_input>prediction['input_snapshot'].get('input_event_id',-1)
            prediction['temporal_status']='not_applicable'
            if prediction['task']=='risk':
                prediction['temporal_status']='awaiting_first_inspection'
                if first:
                    prediction['temporal_status']='time_unverified' if not first_time else ('historical_backfill' if first_time<=prediction['created'] else 'precedes_recorded_first_inspection')
        return {'sample_id':sid,'origin':p['origin'],'profile':json.loads(p['payload']),'revision':p['revision'],
            'created':p['created'],'updated':p['updated'],'events':events,'predictions':predictions,'workflow':workflow(active,predictions),'factory_result':factory_result,
            'first_inspection_at':first_time,'confirmation':confirmations[-1]['payload'] if confirmations else None,
            'readiness':{'risk_ready':ready and not first,'risk_reasons':reasons+(['已有首检，不再登记为真实检前预测'] if first else []),
                'diagnosis_ready':not diagnosis_reasons,'diagnosis_reasons':diagnosis_reasons,'manufacturing_count':len(FEATURES)-len(missing_m),'observation_count':12-len(missing_o),
                'missing_manufacturing':missing_m,'missing_observations':missing_o,'issues':issues,'values':values,'provenance':provenance,
                'covered_inspection':covered,'mapping':mapping['payload'] if mapping else None}}

    def listing(self,q='',page=1):
        escaped=q.replace('\\','\\\\').replace('%','\\%').replace('_','\\_')
        where="id LIKE ? ESCAPE '\\' OR payload LIKE ? ESCAPE '\\'";arg='%'+escaped+'%'
        with self.store.db() as db:
            total=db.execute('SELECT COUNT(*) FROM capture_products WHERE '+where,(arg,arg)).fetchone()[0]
            rows=db.execute('SELECT id,origin,payload,revision,updated FROM capture_products WHERE '+where+' ORDER BY updated DESC,id LIMIT 20 OFFSET ?',(arg,arg,(page-1)*20)).fetchall()
            uploads=[{k:r[k] for k in r.keys()} for r in db.execute('SELECT id,name,sha256,status,operator,created FROM capture_uploads ORDER BY id DESC LIMIT 20')]
        return {'total':total,'page':page,'pages':max(1,math.ceil(total/20)), 'items':[{'sample_id':r['id'],'origin':r['origin'],'profile':json.loads(r['payload']),'revision':r['revision'],'updated':r['updated']} for r in rows], 'uploads':uploads}

    def parse(self,data,name,operator):
        records=[];errors=[]
        if len(data)>30*1024*1024:raise ValueError('单个原文件最多 30 MB')
        def consume(headers,rows,sheet,xlsx=False):
            styles={}
            keys=[ALIASES_CAPTURE.get(str(k).strip(),str(k).strip()) if k is not None else '' for k in headers]
            nonempty=[k for k in keys if k]
            if len(nonempty)!=len(set(nonempty)):raise ValueError(sheet+' 存在重复列名或别名冲突')
            if 'sample_id' not in keys:return
            for number,cells in enumerate(rows,2):
                vals=[c.value for c in cells] if xlsx else cells
                if not any(v is not None and v!='' for v in vals):continue
                if len(records)+len(errors)>=20000:raise ValueError('单次最多 20,000 行')
                raw={k:(v.isoformat() if isinstance(v,datetime) else v) for k,v in zip(keys,vals) if k}
                loc=f'{sheet} 第 {number} 行'
                try:
                    sid=identity(raw.get('sample_id'))
                    if raw.get('event_type')=='profile' or sheet=='产品档案':
                        records.append({'row':loc,'kind':'profile','raw':raw,'sample_id':sid});continue
                    if not raw.get('event_type'):raise ValueError('请填写事件类型，不能猜测该行属于首检还是复测')
                    if any(k in raw for k in ('excel_units','_unit_audit')):
                        raise ValueError('表头含保留字段，请重命名')
                    incoming=raw.copy()
                    audit=[]
                    if xlsx:
                        code=text(raw.get('parameter_code'),120)
                        converted,audit=excel_values(cells,keys,loc,styles,ALIASES_CAPTURE.get(code,code),raw.get('unit'))
                        for entry in audit:
                            col='value' if code else entry['field']
                            incoming[col]=converted[col]
                    if raw.get('parameter_code') and any(raw.get(k) not in ('',None) for k in FIELDS):
                        raise ValueError('同一行不能混填工序长表及模型宽表')
                    e={**incoming,'operator':raw.get('operator') or operator}
                    if not raw.get('parameter_code'):
                        e['values']={k:{'raw_value':v,'validity':raw.get('validity','unverified'),
                            'granularity':raw.get('granularity','unit'),'link_basis':raw.get('link_basis',''),
                            'unit':canonical_unit(k) if k in FIELDS else ''} for k,v in incoming.items() if k not in PROFILE+META and v not in (None,'')}
                    normalized=event_payload(e)
                    if audit:normalized['excel_units']=audit
                    records.append({'row':loc,'_unit_audit':audit,'kind':'event','raw':raw,'event':normalized,'sample_id':sid})
                except ValueError as exc:errors.append({'row':loc,'message':str(exc)})
        if name.lower().endswith('.csv'):
            try:reader=csv.reader(io.StringIO(data.decode('utf-8-sig')));consume(next(reader,[]),reader,'CSV')
            except UnicodeDecodeError:raise ValueError('CSV 须为 UTF-8 编码')
        elif name.lower().endswith('.xlsx'):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if len(z.infolist())>2000 or sum(i.file_size for i in z.infolist())>250*1024*1024:raise ValueError('Excel 解压大小超限')
            wb=load_workbook(io.BytesIO(data),read_only=True,data_only=False,keep_links=False)
            try:
                for ws in wb:
                    if ws.title in ('填写说明','字段字典','参数字典','填写示例'):continue
                    iterator=ws.iter_rows();consume([c.value for c in next(iterator,[])],iterator,ws.title,True)
            finally:wb.close()
        else:raise ValueError('解析只支持 .xlsx 或 UTF-8 .csv；证据原件可另行归档')
        if not records and not errors:errors.append({'row':'文件','message':'未找到含“表号 / sample_id”的采集表；原文件已归档'})
        return records,errors

    def upload(self,data,name,operator,origin):
        origin=self.origin(origin);operator=text(operator,80)
        if not operator:raise ValueError('请填写导入记录人')
        name=Path(name.replace('\\','/')).name[:180]
        if len(data)>30*1024*1024:raise ValueError('单个原文件最多 30 MB')
        digest=hashlib.sha256(data).hexdigest()
        try:records,errors=self.parse(data,name,operator)
        except Exception as exc:records=[];errors=[{'row':'文件','message':str(exc) if isinstance(exc,ValueError) else '无法解析，原文件已归档，可下载核对'}]
        with self.store.db() as db:
            found=db.execute('SELECT id FROM capture_uploads WHERE sha256=? AND origin=?',(digest,origin)).fetchone()
            if found:return self.upload_info(found[0])
            cur=db.execute('INSERT INTO capture_uploads(name,sha256,content,parsed,errors,status,operator,origin,created) VALUES(?,?,?,?,?,?,?,?,?)',
                (name,digest,data,dumps(records),dumps(errors),'needs_review' if errors else 'staged',operator,origin,now()))
            uid=cur.lastrowid
        return self.upload_info(uid)

    def upload_info(self,uid):
        with self.store.db() as db:
            r=db.execute('SELECT * FROM capture_uploads WHERE id=?',(uid,)).fetchone()
            if r and r['status']=='staged' and r['name'].lower().endswith('.xlsx') and any(
                    row['kind']=='event' and '_unit_audit' not in row for row in json.loads(r['parsed'])):
                rows,errors=self.parse(r['content'],r['name'],r['operator'])
                db.execute("UPDATE capture_uploads SET parsed=?, errors=?, status=? WHERE id=? AND status='staged'",
                    (dumps(rows),dumps(errors),'needs_review' if errors else 'staged',uid))
                r=db.execute('SELECT * FROM capture_uploads WHERE id=?',(uid,)).fetchone()
        if not r:raise ValueError('原文件不存在')
        rows=json.loads(r['parsed']);errors=json.loads(r['errors'])
        legacy_check=None
        if r['status']=='committed' and r['name'].lower().endswith('.xlsx') and any(
                row['kind']=='event' and '_unit_audit' not in row for row in rows):
            try:
                proposed,problems=self.parse(r['content'],r['name'],r['operator'])
                count=audit_preview(proposed)['unit_count']
                if count or problems:
                    legacy_check=(f'此表由旧版导入。重读发现 {count} 个百分比单元格、{len(problems)} 项校验问题。'
                                  '请下载原件并按行核查，必要时使用事件更正。既有记录未修改。')
            except Exception:
                legacy_check='旧版原件未能重读，请下载核对百分比和单位，既有记录未修改。'
        return {**audit_preview(rows),'legacy_check':legacy_check,'id':uid,'name':r['name'],'sha256':r['sha256'],'status':r['status'],'valid_rows':len(rows),'errors':errors[:100],
            'error_count':len(errors),'preview':[{'row':x['row'],'sample_id':x['sample_id'],'kind':x['kind']} for x in rows[:8]],
            'note':('此文件的采集档案已入库。' if r['status']=='committed' else '原文件已归档，尚未写入采集档案。')+'未知参数仅保存原值。'}

    def commit(self,uid):
        with self.store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            r=db.execute('SELECT * FROM capture_uploads WHERE id=?',(uid,)).fetchone()
            if not r:raise ValueError('文件不存在')
            self.origin(r['origin'])
            if r['status']=='committed':return {'committed':False,'message':'文件已经入库，不重复写入'}
            if json.loads(r['errors']):raise ValueError('存在解析错误；原文件已保留，请修正后重新上传')
            rows=json.loads(r['parsed']);count=0
            if r['name'].lower().endswith('.xlsx') and any(
                    x['kind']=='event' and '_unit_audit' not in x for x in rows):
                raise ValueError('旧版 Excel 预览已失效，请先重新查看解析结果')
            for row in rows:
                sid=row['sample_id'];raw=row['raw']
                old=db.execute('SELECT * FROM capture_products WHERE id=?',(sid,)).fetchone()
                incoming={k:text(raw.get(k),1000 if k=='notes' else 150) for k in PROFILE if k!='sample_id' and raw.get(k) not in (None,'')}
                if old:
                    if old['origin']!=r['origin']:raise ValueError(sid+' 来源冲突')
                    profile=json.loads(old['payload'])
                    if any(profile.get(k) and profile[k]!=v for k,v in incoming.items() if k!='notes'):
                        raise ValueError(sid+' 档案字段冲突，请使用档案更正；本次未写入')
                    for k,v in incoming.items():
                        if not profile.get(k):profile[k]=v
                    if profile!=json.loads(old['payload']):
                        db.execute('UPDATE capture_products SET payload=?,revision=revision+1,updated=? WHERE id=?',(dumps(profile),now(),sid))
                        db.execute('INSERT INTO capture_events(event_id,sample_id,kind,payload,created,upload_id) VALUES(?,?,?,?,?,?)',
                            (uuid.uuid4().hex,sid,'profile',dumps({'before':json.loads(old['payload']),'after':profile,'operator':r['operator']}),now(),uid))
                else:
                    if db.execute('SELECT 1 FROM records WHERE id=?',(sid,)).fetchone():raise ValueError(sid+' 位于旧版记录，请先接续')
                    db.execute('INSERT INTO capture_products VALUES(?,?,?,?,?,?)',(sid,r['origin'],dumps(incoming),1,now(),now()))
                    db.execute('INSERT INTO capture_events(event_id,sample_id,kind,payload,created,upload_id) VALUES(?,?,?,?,?,?)',
                        (uuid.uuid4().hex,sid,'profile',dumps({'before':None,'after':incoming,'operator':r['operator']}),now(),uid))
                if row['kind']=='event':
                    e=row['event'];e['event_id']=e.get('event_id') or hashlib.sha256((r['sha256']+row['row']).encode()).hexdigest()
                    self._append(db,e,uid)
                count+=1
            db.execute("UPDATE capture_uploads SET status='committed' WHERE id=?",(uid,))
        return {'committed':True,'rows':count,'message':'采集档案已写入，原文件保留'}

    def export(self):
        """One SQLite read snapshot; exact originals and JSON, Excel-safe CSV derivatives."""
        tables={};files=[]
        with self.store.db() as db:
            db.execute('BEGIN')
            for table in ('capture_products','capture_events','capture_predictions','records','events','runs','scenarios','imports'):
                tables[table]=[dict(r) for r in db.execute('SELECT * FROM '+table)]
            for row in db.execute('SELECT * FROM capture_uploads'):
                obj=dict(row);data=obj.pop('content');files.append((obj,data))
        def cell(v):
            if v is None:return ''
            s=str(v)
            return "'"+s if s.lstrip().startswith(('=','+','-','@')) and not re.fullmatch(r'-?\d+(\.\d+)?',s) else s
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
            for table,rows in tables.items():
                z.writestr(table+'.json',dumps(rows))
                if rows:
                    stream=io.StringIO();writer=csv.writer(stream);writer.writerow(rows[0].keys())
                    writer.writerows([[cell(v) for v in row.values()] for row in rows]);z.writestr(table+'.csv',stream.getvalue().encode('utf-8-sig'))
            flattened=[]
            for row in tables['capture_events']:
                event=json.loads(row['payload'])
                for key,item in event.get('values',{}).items():
                    flattened.append({'sample_id':row['sample_id'],'event_id':row['id'],'event_type':row['kind'],'occurred_at':event.get('occurred_at',''),
                        'operator':event.get('operator',''),'station_id':event.get('station_id',''),'parameter_code':key,**item,'supersedes':row['supersedes']})
            if flattened:
                stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(flattened[0]));writer.writeheader()
                writer.writerows([{k:cell(v) for k,v in row.items()} for row in flattened]);z.writestr('measurements.csv',stream.getvalue().encode('utf-8-sig'))
            file_list=[]
            for meta,data in files:
                safe=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',meta['name'])
                path=f'originals/{meta["id"]}_{safe}';z.writestr(path,data)
                file_list.append({'path':path,**meta})
            z.writestr('original_files.json',dumps(file_list))
            z.writestr('manifest.json',dumps({'version':'1.5.0','exported_at':now(),'counts':{k:len(v) for k,v in tables.items()},'original_files':len(files)}))
            z.writestr('README.txt','本包含全部本机采集档案、事件、更正链、模型快照及原文件；也保留旧版记录。JSON 为无损原值，CSV 为 Excel 安全显示。\n'
                '按 sample_id 关联产品；supersedes 指向被更正旧事件，旧事件仍保留。kind=profile/mapping 是档案/映射审核。\n'
                '只使用未被 supersedes 引用的有效事件重建最新视图；首次检测、复测与维修确认不得混用。\n'
                'origin 区分真实与模拟；validity、granularity、link_basis 区分有效性、逐台/批次/设定/推导与关联依据。\n'
                'occurred_at 为业务时间，created 为系统入库时间；历史回填不能作为前瞻验证。CSV 文本以单引号防止公式执行，精确值以 JSON/原文件为准。\n')
        return buf.getvalue()


def attach_capture(app,store,gpu):
    capture=Capture(store);app.state.capture=capture
    def safe(fn,*args,**kwargs):
        try:return fn(*args,**kwargs)
        except (ValueError,TypeError,sqlite3.IntegrityError) as exc:raise HTTPException(422,str(exc))
    @app.get('/api/capture/schema')
    def capture_schema():
        import os
        return {'event_types':TYPES,'mode':os.environ.get('REMF_DESKTOP_MODE','enterprise'),'profile_fields':PROFILE,
            'fields':[{'key':k,'label':LABELS[k],'unit':canonical_unit(k),'limit':LIMITS.get(k,{}).get('limit'),'stage':'manufacturing' if k in FEATURES else 'first_inspection'} for k in FIELDS],
            'protocol':'V7.3','version':'1.5.0','causes':CAUSES}
    @app.get('/api/quality')
    def quality(source:str='capture',origin:str='',batch:str='',filter_by:str='priority',page:int=Query(1,ge=1)):
        return safe(quality_summary,store,source,safe(capture.origin,origin),batch,filter_by,page)

    @app.get('/api/capture/products')
    def products(q:str='',page:int=Query(1,ge=1)):return capture.listing(q[:100],page)
    @app.get('/api/capture/product')
    def product_detail(sample_id:str):return safe(capture.get,sample_id)
    @app.post('/api/capture/product')
    def product_save(payload:dict):return safe(capture.product,payload)
    @app.post('/api/capture/adopt')
    def adopt(payload:dict):return safe(capture.adopt,payload.get('sample_id'),payload.get('operator'))
    @app.post('/api/capture/event')
    def event_save(payload:dict):return safe(capture.append,payload)
    @app.post('/api/capture/event/{event_id}/correction')
    def event_correct(event_id:int,payload:dict):return safe(capture.correct,event_id,payload)
    @app.post('/api/capture/mapping')
    def mapping_save(payload:dict):return safe(capture.mapping,payload.get('sample_id'),payload)
    @app.post('/api/capture/upload')
    def upload(file:UploadFile=File(...),operator:str=Form(...),origin:str=Form('enterprise')):
        return safe(capture.upload,file.file.read(30*1024*1024+1),file.filename or '原文件',operator,origin)
    @app.get('/api/capture/upload/{uid}')
    def upload_info(uid:int):return safe(capture.upload_info,uid)
    @app.post('/api/capture/upload/{uid}/commit')
    def commit(uid:int):return safe(capture.commit,uid)
    @app.get('/api/capture/upload/{uid}/original')
    def original(uid:int):
        with store.db() as db:r=db.execute('SELECT name,content FROM capture_uploads WHERE id=?',(uid,)).fetchone()
        if not r:raise HTTPException(404,'原文件不存在')
        return Response(r['content'],media_type='application/octet-stream',headers={'Content-Disposition':f"attachment; filename*=UTF-8''{quote(r['name'])}"})
    @app.get('/api/capture/export')
    def export():return Response(capture.export(),media_type='application/zip',headers={'Content-Disposition':'attachment; filename="meter-capture-export.zip"'})
    @app.get('/api/capture/template/{name}')
    def template(name:str):
        allowed={'workbook':'企业数据采集模板.xlsx','guide':'企业数据采集字段与格式.md'}
        if name not in allowed:raise HTTPException(404,'模板不存在')
        path=Path(__file__).parent/'templates'/allowed[name]
        if not path.exists():raise HTTPException(404,'模板文件未安装')
        return FileResponse(path,filename=allowed[name])
    @app.post('/api/capture/predict')
    def predict(payload:dict):
        sid=payload.get('sample_id');task=payload.get('task','risk')
        if task not in ('risk','diagnosis'):raise HTTPException(422,'任务不支持')
        detail=safe(capture.get,sid);ready=detail['readiness']
        if payload.get('expected_revision',detail['revision'])!=detail['revision']:raise HTTPException(409,'档案已更新，请刷新后再推理')
        if not ready[task+'_ready']:raise HTTPException(409,'；'.join(ready[task+'_reasons']))
        values={k:ready['values'][k] for k in (FEATURES if task=='risk' else FIELDS)}
        try:checked=clean_row({'sample_id':sid,'batch_id':detail['profile']['batch_id'],**values},manufacturing_only=task=='risk')
        except ValueError as exc:raise HTTPException(409,str(exc))
        try:result=gpu.predict(checked['values'],task='preinspection' if task=='risk' else 'diagnosis')
        except Exception as exc:raise HTTPException(503,'模型不可用：'+str(exc))
        snapshot={'sample_id':sid,'input_event_id':max((e['id'] for e in detail['events']),default=0),'revision':detail['revision'],'profile':detail['profile'],'values':values,'provenance':ready['provenance'],
            'mapping':ready['mapping'],'data_cutoff':now(),'note':'在系统中首检尚未登记时保存；真实前瞻性仍须核对业务发生时间与后续回填记录'}
        hashes=gpu.health.get('hashes',{})
        output={'task':task,'model':result['model_version'],'result':result,'bundle_hashes':hashes,
            'scope':'模拟数据模型辅助输出；不是企业实测故障率或已确认根因。'}
        with store.db() as db:
            db.execute('BEGIN IMMEDIATE')
            current=db.execute('SELECT revision FROM capture_products WHERE id=?',(sid,)).fetchone()
            if not current or current[0]!=detail['revision']:raise HTTPException(409,'推理期间档案已更新，请重新计算；本次结果未保存')
            cur=db.execute('INSERT INTO capture_predictions(sample_id,task,created,input_snapshot,output) VALUES(?,?,?,?,?)',
                (sid,task,now(),dumps(snapshot),dumps(output)))
        return {'prediction_id':cur.lastrowid,**output}
    return capture
