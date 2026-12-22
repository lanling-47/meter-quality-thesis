"""Offline research preparation. Does not modify the product database or models."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from remf_app.reflow_windows import export_windows

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='四测点设备日志按日期隔离构建连续窗口，保留来源，不生成产品标签')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device-id', default='')
    parser.add_argument('--unit', choices=['degC', 'unverified'], default='unverified')
    parser.add_argument('--sensor-object', default='unknown')
    parser.add_argument('--length', type=int, default=50)
    args = parser.parse_args()
    print(json.dumps(export_windows(args.source, args.output, args.device_id, args.unit, args.sensor_object, args.length),
                     ensure_ascii=False, indent=2))
