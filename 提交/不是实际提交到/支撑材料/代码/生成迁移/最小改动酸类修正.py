"""仅处理经验带/风格范围外点；三坐标盒与残差带的欧氏投影。"""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 验证.生成多种子与局部多样性 import repair


def acid_contract(state, style):
    js = state['block']
    T = state['U'][state['styles'] == style][:, js]
    lower, upper = T.min(axis=0), T.max(axis=0)
    slope = state['beta'][1]
    a = np.array([-slope/np.sqrt(2), -slope/np.sqrt(2), 1.])
    return lower, upper, a, float(state['beta'][0]), float(state['cutoff'])


def feasible(v, lower, upper, a, b, c, tol):
    return ((v >= lower-tol).all(axis=1) & (v <= upper+tol).all(axis=1) &
        (abs(v@a-b) <= c+tol))


def box_band_projection(v, lower, upper, a, b, c, iterations=80):
    """min ||z-v||²/2, lower<=z<=upper, b-c<=a.z<=b+c; signed dual stored."""
    box = np.clip(v, lower, upper)
    residual = box@a-b
    active = abs(residual) > c
    target = np.where(residual > c, b+c, b-c)
    sign = np.where(residual > c, 1., -1.)
    lo, hi = np.zeros(len(v)), np.ones(len(v))
    for _ in range(80):
        at_hi = np.clip(v-(sign*hi)[:, None]*a, lower, upper)
        need = active & (sign*(at_hi@a-target) > 0)
        if not need.any():
            break
        hi[need] *= 2
    else:
        raise RuntimeError('对偶根未能括住：检查经验带与范围是否相交')
    for _ in range(iterations):
        mid = (lo+hi)/2
        x = np.clip(v-(sign*mid)[:, None]*a, lower, upper)
        positive = sign*(x@a-target) > 0
        lo = np.where(active & positive, mid, lo)
        hi = np.where(active & ~positive, mid, hi)
    dual = np.where(active, sign*hi, 0.)
    x = np.clip(v-dual[:, None]*a, lower, upper)
    assert feasible(x, lower, upper, a, b, c, 1e-10).all()
    np.testing.assert_allclose(x, np.clip(v-dual[:, None]*a, lower, upper), atol=1e-12)
    return x, dual


def minimally_repair(state, candidate, style, variant, cfg):
    g, js = state['pack']['generator'], state['block']
    v = g['scaler'].transform(candidate)[:, js]
    lower, upper, a, b, c = acid_contract(state, style)
    accepted = feasible(v, lower, upper, a, b, c, cfg['feasible_tolerance'])
    out = candidate.copy()
    dual = np.zeros(len(v))
    if (~accepted).any():
        if variant == 'gated_segment':
            fixed, _ = repair(state, candidate[~accepted], style)
            out[~accepted] = fixed
        elif variant == 'minimum_band_box':
            x, multipliers = box_band_projection(v[~accepted], lower, upper, a, b, c,
                cfg['projection_iterations'])
            out[np.ix_(~accepted, js)] = x*g['scaler'].scale_[js]+g['scaler'].mean_[js]
            dual[~accepted] = multipliers
        else:
            raise ValueError(variant)
    u = g['scaler'].transform(out)[:, js]
    assert feasible(u, lower, upper, a, b, c, cfg['feasible_tolerance']).all()
    np.testing.assert_array_equal(out[accepted], candidate[accepted])
    other = [j for j in range(candidate.shape[1]) if j not in js]
    np.testing.assert_array_equal(out[:, other], candidate[:, other])
    if variant == 'minimum_band_box':
        np.testing.assert_allclose(u, np.clip(v-dual[:, None]*a, lower, upper), atol=2e-10, rtol=0)
        positive, negative = dual > 1e-12, dual < -1e-12
        np.testing.assert_allclose((u@a)[positive], b+c, atol=2e-10, rtol=0)
        np.testing.assert_allclose((u@a)[negative], b-c, atol=2e-10, rtol=0)
    return out, dict(initial_feasible=accepted, dual=dual,
        squared_block_movement=np.square(u-v).sum(axis=1), lower=lower, upper=upper, a=a, b=b, c=c)
