"""Resolve Excel percentages by the field contract, never by magnitude."""
import re
from decimal import Decimal
from .schema import FIELDS, LABELS

RATIOS = {k for k in FIELDS if k.endswith('_proxy') or k == 'aoi_wetting_fraction_sim'}
PERCENTAGES = {k for k in FIELDS if k.endswith('_pct')}


def excel_values(cells, keys, loc, styles, code=None, unit=None):
    """Return values for normalization plus audit entries. Caller keeps raw cells."""
    values = {}
    audit = []
    for col, cell in zip(keys, cells):
        if not col:
            continue
        v = cell.value
        values[col] = v
        key = code if col == 'value' and code else col
        if key not in FIELDS or v in (None, ''):
            continue
        label = LABELS[key]
        fmt = cell.number_format or ''
        display_pct = False
        if isinstance(v, (int, float)) and not isinstance(v, bool) and ('%' in fmt or '％' in fmt):
            # Literal percent signs and conditional or mixed section scaling
            # can display a different unit. Require an unambiguous source.
            sections = re.sub(r'"[^"]*"|\\.|[_*].', '', fmt).split(';')[:3]
            if (re.search(r'\[[<>=]', fmt) or '％' in fmt or
                    any(s.count('%') != 1 for s in sections if re.search(r'[0#?]', s)) or
                    not any('%' in s and re.search(r'[0#?]', s) for s in sections)):
                raise ValueError(f'{label} 原值 {v} 的百分比格式有歧义，请改为普通数值或标准百分比格式')
            display_pct = True
        if display_pct and key not in PERCENTAGES | RATIOS:
            raise ValueError(f'{label} 原值 {v} 不能用百分比格式，请按字段规定单位填写')
        if key not in PERCENTAGES | RATIOS:
            continue
        if display_pct and col == 'value' and unit and str(unit).strip() != ('%' if key in PERCENTAGES else '1'):
            raise ValueError(f'{label} 原值 {v} 的百分比格式与单位 {unit} 冲突，请核对后重填')
        if not isinstance(v, (float, int)) or isinstance(v, bool):
            continue
        mode = '百分比' if display_pct else '普通数值'
        prior = styles.setdefault(key, mode)
        if prior != mode:
            raise ValueError(f'{label} 原值 {v} 与前行混用普通数值及百分比，请统一格式后再导入')
        if display_pct:
            if key in PERCENTAGES:
                values[col] = float(Decimal(str(v)) * 100)
            audit.append(dict(row=loc, field=key, label=label, raw=v, parsed=values[col],
                              unit='%' if key in PERCENTAGES else '比例', format=fmt[:100]))
    return values, audit


def audit_preview(rows):
    total = 0
    examples = []
    for row in rows:
        entries = row.get('_unit_audit', [])
        total += len(entries)
        examples.extend(entries[:max(0, 10-len(examples))])
    return {'unit_count': total, 'unit_examples': examples}
