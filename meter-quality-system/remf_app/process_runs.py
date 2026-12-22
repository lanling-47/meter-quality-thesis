"""Unpaired process reports. A report never populates the four model channels."""
import hashlib
import json
import math
from .capture import text, timestamp, dumps
from .store import now

ZONE_FIELDS = ('upper_sp','upper_pv','lower_sp','lower_pv')
PROBE_FIELDS = ('rise_25_150_s','soak_100_180_s','reflow_217_s','peak_degC')


def number(v, nonnegative=False):
    if v is None or v == '':
        return None
    try:
        if isinstance(v, bool):
            raise ValueError
        f = float(v)
        if not math.isfinite(f) or (nonnegative and f < 0):
            raise ValueError
        return f
    except (ValueError,TypeError,OverflowError):
        raise ValueError('请核对数值，时间长度不能为负，缺项请留空')


def read_rows(raw, keys, n):
    if not isinstance(raw, list) or len(raw)!=n or not all(isinstance(r,dict) for r in raw):
        raise ValueError(f'请保留全部 {n} 行，允许留空')
    return [{k:number(r.get(k),k.endswith('_s')) for k in keys} for r in raw]


def put_run(store, origin_check, data, image):
    origin=origin_check(data.get('origin'))
    record={k:text(data.get(k),150) for k in ('device_id','lane_id','board_id','recipe','operator','source_ref','notes')}
    if not all(record[k] for k in ('operator','recipe','source_ref')):
        raise ValueError('请填写记录人、配方版本和原始依据')
    record['observed_at']=timestamp(data.get('observed_at'))
    record['speed_cm_min']=number(data.get('speed_cm_min'))
    if record['speed_cm_min'] is not None and record['speed_cm_min']<=0:
        raise ValueError('实测链速须大于零，未知时留空')
    record['zones']=read_rows(data.get('zones'),ZONE_FIELDS,10)
    record['probes']=read_rows(data.get('probes'),PROBE_FIELDS,6)
    if not any(v is not None for r in record['zones']+record['probes'] for v in r.values()):
        raise ValueError('请至少填写一项温区或探头实测记录')
    if any(v is not None for r in record['probes'] for v in r.values()) and not record['board_id']:
        raise ValueError('随板探头记录须填写测试板编号或独立试验编号')
    if len(image)>5*1024*1024:
        raise ValueError('布点图须小于 5 MB')
    mime=None
    if image:
        if image.startswith(b'\x89PNG\r\n\x1a\n'):
            mime='image/png'
        elif image.startswith(b'\xff\xd8\xff'):
            mime='image/jpeg'
        else:
            raise ValueError('布点图仅支持 PNG 或 JPEG')
        record['image_sha256']=hashlib.sha256(image).hexdigest()
    marks=data.get('marks',{})
    if not isinstance(marks,dict) or (marks and not image):
        raise ValueError('探头标记须对应本次上传的布点图')
    for k,point in marks.items():
        if k not in ('1','2','3','4','5','6') or not isinstance(point,list) or len(point)!=2 or not all(
                type(v) in (float,int) and 0<=v<=1 for v in point):
            raise ValueError('探头位置须位于布点图内')
    record['marks']=marks
    with store.db() as db:
        cur=db.execute('INSERT INTO process_runs(origin,created,payload,image,mime) VALUES(?,?,?,?,?)',
                       (origin,now(),dumps(record),image or None,mime))
        return {'id':cur.lastrowid}


def runs(store,origin):
    with store.db() as db:
        return [dict(id=r['id'],created=r['created'],origin=origin,**json.loads(r['payload']))
                for r in db.execute('SELECT id,created,payload FROM process_runs WHERE origin=? ORDER BY id DESC LIMIT 50',(origin,))]
