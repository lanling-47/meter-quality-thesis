"""Forward, dimensionless RS485 process hypotheses. No label or model inputs.

The old common failure probability is replaced by an intermittent connector
and a receiver threshold crossing. These mechanisms can co-occur on any unit.
"""
from display import illuminate
import math
import numpy as np


def interface_state(batch, local_wetting, offset, driver_noise, receiver_noise, cfg):
    # Standardized batch paste departure and absolute local position error.
    # Center |offset| at E|N(0, sigma^2)| and scale by its standard deviation.
    z_off = (abs(offset) / cfg['offset_sd_mm'] - math.sqrt(2/math.pi)) / math.sqrt(1-2/math.pi)
    stress = (cfg['paste_loading'] * batch['paste'] / cfg['paste_sd'] +
              cfg['offset_loading'] * z_off + cfg['local_loading'] * local_wetting)
    joint = max(0., stress - cfg['wetting_threshold'])
    margin = (batch['rs_lot_margin'] + cfg['driver_sd'] * driver_noise -
              cfg['receiver_sd'] * receiver_noise)
    # A replacement removes a shortfall relative to the nominal reserve.
    device = max(0., cfg['nominal_reserve'] - margin) / cfg['repair_scale']
    return joint, device, stress, margin


class Process:
    """Keep prior communication, metering and evidence conventions."""
    def __init__(self, legacy, cfg, display_cfg=None):
        self.display_cfg = display_cfg
        self.legacy = legacy
        self.cfg = cfg
        self.ix = np.arange(legacy.C['comm_trials'])

    def __getattr__(self, key):
        return getattr(self.legacy, key)

    def make_round(self, rng):
        rd = self.legacy.make_round(rng)
        # Reuse the two now-unused activation draws to seed an independent
        # frame stream. This keeps other domains and repair random draws paired.
        extra = np.random.default_rng((rd['activation'][[3,6]] * 2**53).astype(np.uint64))
        n = self.ix.size
        rd['refresh'], rd['open'], rd['drop'] = extra.random((3,n))
        rd['rx_noise'] = extra.standard_normal(n)
        rd['round_drift'] = extra.standard_normal()
        return rd

    def communication(self, a, rd, d, act):
        cfg = self.cfg
        # Stationary two-state process, refreshed independently of opening
        # probability. Reuse the innovations under all same-round repairs.
        duty = cfg['max_open_duty'] * (-math.expm1(-d[3]))
        last = np.maximum.accumulate(np.where(rd['refresh'] >= a['contact_memory'], self.ix, 0))
        opened = rd['open'][last] < duty
        intermittent = opened & (rd['drop'] < cfg['open_frame_loss'])
        supply = -math.expm1(-d[5]*act[5])
        reserve = a['healthy_reserve'] - cfg['repair_scale'] * d[6]
        effective = reserve - cfg['supply_coupling']*supply + cfg['drift_sd']*rd['round_drift']
        electrical = effective + cfg['frame_sd']*rd['rx_noise'] < cfg['load_threshold']
        common = rd['comm'] < cfg['background_loss'] + cfg['common_supply_loss']*supply
        return intermittent | electrical | common

    def evaluate(self, a, rd, factors=None):
        # Metering and RS485 are held fixed relative to v7.2.
        fac = np.ones(8) if factors is None else np.asarray(factors)
        d = a['defect']*fac
        act = .35+.65*(rd['activation']<a['intermittency'])
        rr = a['ratio']*fac[0]
        pp = a['phase']*fac[0]*math.pi/(180*60)
        ct = 100*((1+rr/100)*np.cos(self.PFANGLE+pp)/np.cos(self.PFANGLE)-1)
        sol = -a['solder_scale']*d[1]*a['solder_curve']*act[1]
        leak = a['leak_sign']*2.1*d[2]*a['leakage_curve']
        power = a['power_sign']*.65*d[5]*(.60+.4*np.tile([0,1],5))*act[5]
        err = np.round(a['base']+ct+sol+leak+power+rd['error']+rd['common'],6)
        frames = self.communication(a, rd, d, act)
        comm = int(frames.sum())
        missing = illuminate(a, rd, d, act, self.display_cfg)
        mf,cf,lf = int((abs(err)>self.LIMITS).any()),int(comm>10),int(bool(missing))
        obs = np.r_[err,comm,len(missing)]
        burden = float(np.max(abs(err)/self.LIMITS)+comm/10+len(missing))
        return dict(error=err,comm_failures=comm,comm_success_rate=1-comm/self.C['comm_trials'],
                    missing=missing,metering_fail=mf,communication_fail=cf,display_fail=lf,
                    any_fail=int(mf or cf or lf),obs=obs,burden=burden,
                    effects=np.array([ct,sol,leak,power]),frames=frames)
