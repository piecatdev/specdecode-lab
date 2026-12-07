"""Read-only macOS power/thermal telemetry. Never change host settings."""
import ctypes
import os
import platform
import subprocess
import time


def process_state():
    if platform.system()!='Darwin':return {'thermal_state':None,'low_power_mode':None}
    try:
        ctypes.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation')
        objc=ctypes.CDLL('/usr/lib/libobjc.A.dylib')
        objc.objc_getClass.argtypes=[ctypes.c_char_p];objc.objc_getClass.restype=ctypes.c_void_p
        objc.sel_registerName.argtypes=[ctypes.c_char_p];objc.sel_registerName.restype=ctypes.c_void_p
        send_ptr=ctypes.CFUNCTYPE(ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p)(('objc_msgSend',objc))
        send_int=ctypes.CFUNCTYPE(ctypes.c_long,ctypes.c_void_p,ctypes.c_void_p)(('objc_msgSend',objc))
        info=send_ptr(objc.objc_getClass(b'NSProcessInfo'),objc.sel_registerName(b'processInfo'))
        return {'thermal_state':int(send_int(info,objc.sel_registerName(b'thermalState'))),
                'low_power_mode':bool(send_int(info,objc.sel_registerName(b'isLowPowerModeEnabled')))}
    except (OSError,AttributeError) as e:
        return {'thermal_state':None,'low_power_mode':None,'state_error':str(e)}


def command(args):
    try:
        p=subprocess.run(args,text=True,capture_output=True,timeout=5)
        return p.stdout.strip() if p.returncode==0 else 'unavailable: '+p.stderr.strip()
    except (OSError,subprocess.TimeoutExpired) as e:return 'unavailable: '+str(e)


def snapshot():
    battery=command(['pmset','-g','batt'])
    # ps reports averaged CPU usage, not instantaneous accelerator utilization.
    process_cpu=command(['ps','-A','-o','pid=,pcpu='])
    background=[]
    for line in process_cpu.splitlines():
        try:
            pid,cpu=line.split()
            if int(pid)!=os.getpid():background.append(float(cpu))
        except ValueError:pass
    return {'timestamp_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            **process_state(),'ac_power':"'AC Power'" in battery,'battery':battery,
            'load_average':list(os.getloadavg()),'logical_cpus':os.cpu_count(),
            'background_cpu_percent_sum':sum(background) if background else None,
            'gpu_background_load':'not measured'}


def eligible(s,max_load_per_cpu=0.4):
    return (s['ac_power'] and s['thermal_state']==0 and s['low_power_mode'] is False
            and s['load_average'][0]/s['logical_cpus']<=max_load_per_cpu)


def wait_ready(timeout=120):
    begin=time.monotonic();observations=[]
    while True:
        s=snapshot();observations.append(s)
        if eligible(s):return observations
        if time.monotonic()-begin>=timeout:
            raise RuntimeError('Host did not meet AC/nominal-thermal/low-power-off/load gates: '+str(s))
        print('Waiting for host readiness; no settings or other processes changed.',flush=True)
        time.sleep(5)
