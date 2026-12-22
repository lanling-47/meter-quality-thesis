# -*- coding: utf-8 -*-
"""Persistent JSONL inference worker in the existing Conda CUDA environment."""
import sys, json, hashlib, os
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

def main():
    # Exit if the packaged desktop host is forcibly closed, avoiding orphan workers.
    if os.name=='nt' and os.environ.get('REMF_DESKTOP_PARENT_PID'):
        import ctypes, threading
        from ctypes import wintypes
        parent_pid=int(os.environ['REMF_DESKTOP_PARENT_PID'])
        def watch_parent():
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
            kernel.OpenProcess.restype=wintypes.HANDLE
            kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
            handle=kernel.OpenProcess(0x00100000,False,parent_pid)
            if not handle:os._exit(0)
            if kernel.WaitForSingleObject(handle,0xFFFFFFFF)==0:os._exit(0)
        threading.Thread(target=watch_parent,daemon=True).start()
    elif sys.platform.startswith('linux') and os.environ.get('REMF_DESKTOP_PARENT_PID'):
        # Linux kernel terminates this child if the packaged host dies, even on SIGKILL.
        import ctypes, signal
        parent_pid=int(os.environ['REMF_DESKTOP_PARENT_PID'])
        if ctypes.CDLL(None,use_errno=True).prctl(1,signal.SIGTERM,0,0,0)!=0:
            raise RuntimeError('Cannot configure Linux inference worker parent-death signal')
        if os.getppid()!=parent_pid:os._exit(0)
    bundle=Path(sys.argv[1])
    sys.path.insert(0,str(bundle))
    import torch
    from research_runtime import Ensemble
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ensemble = Ensemble(bundle, device)
    print(json.dumps({'ready': True, 'device': device, 'hardware': torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',
                      'torch': torch.__version__, 'hashes': ensemble.hashes, 'temperature': ensemble.cfg['temperature'],
                      'model_version': ensemble.cfg['version'], 'risk_ready': True,
                      'diagnosis_profile': ensemble.cfg['diagnosis_profile']['version'],
                      'risk_profile': ensemble.cfg['risk_profile']['version']}), flush=True)
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            result = ensemble.predict(request['values'], request.get('task', 'diagnosis'))
            print(json.dumps(dict(result, id=request['id']), allow_nan=False), flush=True)
        except Exception as exc:
            print(json.dumps({'id': request.get('id'), 'error': str(exc)}, ensure_ascii=False), flush=True)

if __name__=='__main__':
    main()
