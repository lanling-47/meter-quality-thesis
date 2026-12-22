"""Hypothetical LCD signal path, shared by all histories and all retests.

Six logical digit commons x seven logical segment lines are an equivalent
address map for the 42 simulated indicators, not a measured pin assignment.
The comparator uses a dimensionless brightness reserve, not volts.
"""
import math
import numpy as np

def assemble(batch, line_draw, compression, fit_error, part_error, channel_rng, cfg):
    ncom=cfg['logical_com']
    if ncom not in (3,6):
        raise ValueError('Expected 6 logical common lines or sensitivity map with 3')
    nseg=42//ncom
    # The same batch placement setting is seen through a noisy existing proxy.
    # Individual fit error is independent of the RS485 local position error.
    fit = batch['offset'] + cfg['fit_noise_mm'] * fit_error
    zfit = (abs(fit) / cfg['fit_population_sd_mm'] - math.sqrt(2/math.pi)) / math.sqrt(1-2/math.pi)
    stress = cfg['fit_loading'] * zfit + cfg['pressure_loading'] * compression
    contact = 1 / (1 + math.exp(-cfg['pressure_slope']*(stress-cfg['pressure_midpoint'])))
    line = int(line_draw * (ncom+nseg))
    # Attenuation on one contact pad impacts all intersections on that line.
    pads = np.zeros(ncom+nseg)
    pads[line] = 1.
    pattern = pads[:ncom,None] + pads[None,ncom:]
    reserve = batch['lcd_lot_margin'] + cfg['part_sd']*part_error
    driver = max(0., cfg['nominal']-reserve) / cfg['repair_scale']
    # Fixed within-unit differences under a shared drive supply. Either a
    # COM row or a SEG column may be weak, independently of the contact pad.
    com = channel_rng.normal(0,cfg['com_sd'],size=(ncom,1))
    seg = channel_rng.normal(0,cfg['seg_sd'],size=(1,nseg))
    cell = channel_rng.normal(0,cfg['cell_sd'],size=(ncom,nseg))
    return contact, driver, dict(lcd_line=line, lcd_fit_mm=fit, lcd_stress=stress,
        lcd_reserve=reserve, lcd_pattern=pattern.ravel(), lcd_offset=(com+seg+cell).ravel())


def illuminate(a, rd, d, act, cfg):
    """One all-on test, with the same cell threshold for every mechanism."""
    pressure = 1 + cfg['pressure_wobble']*(2*rd['activation'][4]-1)
    drive_drift = cfg['drive_wobble']*(2*rd['activation'][7]-1)
    pad_loss = cfg['pad_loss'] * d[4] * pressure * a['lcd_pattern']
    drive = max(cfg['nominal'], a['lcd_reserve']) - cfg['repair_scale']*d[7] + drive_drift
    sag = cfg['supply_coupling'] * (-math.expm1(-d[5]*act[5]))
    signal = drive + a['lcd_offset'] - pad_loss - sag + cfg['read_noise']*(2*rd['seg']-1)
    return np.flatnonzero(signal < cfg['threshold']).tolist()
