"""CPU inertial math. State order: right theta, world v/p, camera bg/ba, world g.

Gravity has three stored error coordinates and a fixed norm (two physical DOF).
The radial covariance floor only regularizes information-form inverses.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def skew(x):
    x, y, z = x
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def exp(x):
    return Rotation.from_rotvec(x).as_matrix()


def right_jacobian(x):
    t = np.linalg.norm(x)
    X = skew(x)
    if t < 1e-5:
        return np.eye(3) - .5 * X + X @ X / 6.
    return np.eye(3) - (1 - np.cos(t)) / t**2 * X + (t - np.sin(t)) / t**3 * X @ X


def tangent_basis(g):
    n = g / np.linalg.norm(g)
    axis = np.eye(3)[np.argmin(np.abs(n))]
    u = np.cross(n, axis)
    u /= np.linalg.norm(u)
    return np.column_stack([u, np.cross(n, u)])


def camera_imu_lever_arm(dataset, cfg):
    T = getattr(dataset, 'oxts_cam_from_imu', None)
    if T is None or not cfg.get('lio_eskf_use_camera_imu_lever_arm', True):
        return np.zeros(3)
    return np.asarray(T[:3, 3], dtype=np.float64).copy()


def accel_translation_enabled(state, cfg):
    return bool(cfg.get('raw_imu_use_accel_translation', False)) and (
        not cfg.get('lio_eskf_require_static_init_for_accel', True)
        or bool(state.get('bias_initialized', False)))


def inject_gravity(state, covariance, delta, gravity_norm):
    """Inject additive world gravity, normalize, and transport ALL cross blocks."""
    if covariance.shape[0] < 18:
        return .5 * (covariance + covariance.T)  # Legacy states/tests.
    candidate = np.asarray(state['gravity_world']) + np.asarray(delta)
    length = np.linalg.norm(candidate)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError('invalid gravity correction')
    n = candidate / length
    J = np.eye(covariance.shape[0])
    J[15:18, 15:18] = gravity_norm / length * (np.eye(3) - np.outer(n, n))
    P = J @ covariance @ J.T
    P[15:18, 15:18] += 1e-9 * np.outer(n, n)
    state['gravity_world'] = n * gravity_norm
    return .5 * (P + P.T)


def inertial_update_rejection(state, delta, cfg):
    """Reject a complete candidate before mutating any state or covariance."""
    if not np.isfinite(delta).all():
        return 'nonfinite_state_correction'
    if state.get('bias_initialized', False):
        max_ba = float(cfg.get('lio_eskf_max_accel_bias',
                              2 * cfg.get('lio_dynamic_init_max_accel_bias', 3.)))
        max_bg = float(cfg.get('lio_eskf_max_gyro_bias',
                              2 * cfg.get('lio_dynamic_init_max_gyro_bias', .2)))
        if np.linalg.norm(state['ba'] + delta[12:15]) > max_ba:
            return 'accel_bias_limit'
        if np.linalg.norm(state['bg'] + delta[9:12]) > max_bg:
            return 'gyro_bias_limit'
    if len(delta) >= 18:
        g = np.asarray(state['gravity_world']) + delta[15:18]
        if not np.isfinite(g).all() or np.linalg.norm(g) < 1e-6:
            return 'invalid_gravity_correction'
    return None


def limit_error_step(dx, rotation_limit, translation_limit):
    """Use one step length for the coupled pose/velocity/bias/gravity solve."""
    factor = 1.
    for part, limit in ((dx[:3], rotation_limit), (dx[6:9], translation_limit)):
        length = np.linalg.norm(part)
        if limit > 0. and length > limit:
            factor = min(factor, limit / length)
    return dx * factor


def constant_velocity_process_noise(dt, acceleration_density, state_size=18):
    """Integrated white acceleration for a constant WORLD velocity prior.

    Unknown acceleration must excite velocity too; position-only noise makes
    P_vv shrink forever and locks the direction during turns. Density has
    units m/s^2/sqrt(Hz). Q is the exact continuous-time discretization.
    """
    q = float(acceleration_density)**2
    Q = np.zeros((state_size, state_size))
    Q[3:6, 3:6] = np.eye(3) * q * dt
    Q[3:6, 6:9] = Q[6:9, 3:6] = np.eye(3) * q * dt**2 / 2.
    Q[6:9, 6:9] = np.eye(3) * q * dt**3 / 3.
    return Q


def propagate_sample(R, p, v, bg, ba, g, gyro, accel, previous_gyro, dt, lever,
                     use_accel=True, state_size=18):
    """Midpoint IMU-origin integration, then exact rigid-origin conversion.

    previous_gyro is the previous raw camera gyro sample, before bias removal.
    Subtract today's bg from both samples so a bias update cannot create a
    fictitious angular acceleration. lever is camera-origin -> IMU-origin.
    F differentiates this discrete model, including its lever and gyro terms.
    L differentiates the current gyro/accel samples (per-sample noise).
    """
    omega = gyro - bg
    omega0 = previous_gyro - bg
    E = exp(omega * dt)
    Eh = exp(omega * (.5 * dt))
    J = right_jacobian(omega * dt)
    Jh = right_jacobian(omega * (.5 * dt))
    Rn, Rm = R @ E, R @ Eh
    F, L = np.eye(state_size), np.zeros((state_size, 6))
    F[:3, :3] = E.T
    F[:3, 9:12] = -J * dt
    L[:3, :3] = J * dt
    F[6:9, 3:6] = np.eye(3) * dt
    if not use_accel:
        return Rn, p + v * dt, v.copy(), F, L

    q = accel - ba
    u0, u1 = np.cross(omega0, lever), np.cross(omega, lever)
    aw = Rm @ q + g
    pn = p + R @ lever + (v + R @ u0) * dt + .5 * aw * dt**2 - Rn @ lever
    vn = v + R @ u0 + aw * dt - Rn @ u1
    F[3:6, :3] = -R @ skew(u0 + Eh @ q * dt - E @ u1)
    F[6:9, :3] = -R @ skew(lever + u0 * dt + .5 * Eh @ q * dt**2 - E @ lever)
    F[3:6, 12:15] = -Rm * dt
    F[6:9, 12:15] = -.5 * Rm * dt**2
    midpoint_bg = Rm @ skew(q) @ Jh * (.5 * dt)
    F[3:6, 9:12] = R @ skew(lever) + midpoint_bg * dt - Rn @ (
        skew(u1) @ J * dt + skew(lever))
    F[6:9, 9:12] = R @ skew(lever) * dt + .5 * midpoint_bg * dt**2 - Rn @ skew(lever) @ J * dt
    if state_size >= 18:
        F[3:6, 15:18] = np.eye(3) * dt
        F[6:9, 15:18] = np.eye(3) * (.5 * dt**2)
    L[3:6, :3] = -F[3:6, 9:12] + R @ skew(lever)
    L[6:9, :3] = -F[6:9, 9:12] + R @ skew(lever) * dt
    L[3:6, 3:6] = Rm * dt
    L[6:9, 3:6] = .5 * Rm * dt**2
    return Rn, pn, vn, F, L


def solve_gravity_velocity_bias(A, b, gravity_norm, position_noise, max_bias=np.inf):
    """Joint constrained fit and covariance on [v0, tangent(g), ba].

    Position differences share the first noisy pose. Whiten that correlation
    before fitting; SVD avoids squaring the condition number in covariance.
    """
    count = A.shape[0] // 3
    chol = np.linalg.cholesky(np.eye(count) + np.ones((count, count))) * position_noise
    Aw = np.linalg.solve(chol, A.reshape(count, -1)).reshape(A.shape)
    bw = np.linalg.solve(chol, b.reshape(count, 3)).ravel()
    linear = np.linalg.lstsq(Aw, bw, rcond=None)[0]
    seed = linear[3:6]
    if not np.isfinite(seed).all() or np.linalg.norm(seed) < 1e-6:
        raise ValueError('invalid linear gravity')
    reduced = np.column_stack([Aw[:, :3], Aw[:, 6:9]])
    candidates = []
    # Both hemispheres are needed when a weak unconstrained solution flips g.
    for sign in (1., -1.):
        anchor = sign * seed / np.linalg.norm(seed)
        B = tangent_basis(anchor)

        def unpack(y):
            u = anchor + B @ y[3:5]
            g = gravity_norm * u / np.linalg.norm(u)
            return np.r_[y[:3], g, y[5:8]]

        def jac(y):
            u = anchor + B @ y[3:5]
            n = u / np.linalg.norm(u)
            dg = gravity_norm / np.linalg.norm(u) * (np.eye(3) - np.outer(n, n)) @ B
            return np.column_stack([Aw[:, :3], Aw[:, 3:6] @ dg, Aw[:, 6:9]])

        vb = np.linalg.lstsq(reduced, bw - Aw[:, 3:6] @ (anchor * gravity_norm), rcond=None)[0]
        fit = least_squares(lambda y: Aw @ unpack(y) - bw,
                            np.r_[vb[:3], 0., 0., vb[3:]], jac=jac,
                            max_nfev=150, x_scale='jac', ftol=1e-10,
                            xtol=1e-10, gtol=1e-10)
        if fit.success and np.isfinite(fit.x).all():
            x_fit = unpack(fit.x)
            if np.linalg.norm(x_fit[6:9]) <= max_bias:
                candidates.append((np.linalg.norm(fit.fun), x_fit))
    if not candidates:
        raise ValueError('constrained gravity fit failed or bias exceeds initialization limit')
    _, x = min(candidates, key=lambda item: item[0])
    M = np.zeros((9, 8))
    M[:3, :3] = np.eye(3)
    M[3:6, 3:5] = tangent_basis(x[3:6])
    M[6:9, 5:8] = np.eye(3)
    J = Aw @ M
    _, singular, Vt = np.linalg.svd(J, full_matrices=False)
    scaled = J / np.maximum(np.linalg.norm(J, axis=0), 1e-15)
    condition = np.linalg.cond(scaled)
    if singular[-1] < singular[0] * 1e-10:
        raise ValueError('unobservable constrained gravity/bias system')
    C = (Vt.T / singular**2) @ Vt
    # Do not claim configured position noise when the residual is larger.
    C *= max(1., float(np.sum((Aw @ x - bw)**2)) / max(len(b) - 8, 1))
    return x, M @ C @ M.T, condition


def endpoint_covariance(C, coeff_v, R, omega, lever, pose_rot_std, pose_pos_std,
                        bg_cov, vel_std, ba_std, inflation, attitude_cov=None,
                        attitude_bg_cov=None):
    """Map [v_first_IMU,g,ba] into the LAST camera state, including cross terms."""
    J = np.zeros((18, 9))
    J[3:6] = coeff_v
    J[12:15, 6:9] = np.eye(3)
    J[15:18, 3:6] = np.eye(3)
    P = J @ C @ J.T
    # Independent endpoint attitude/gyro uncertainty also changes v_camera.
    N = np.zeros((18, 6))
    N[:3, :3] = np.eye(3)
    N[9:12, 3:6] = np.eye(3)
    N[3:6, :3] = R @ skew(np.cross(omega, lever))
    N[3:6, 3:6] = -R @ skew(lever)
    cov = np.zeros((6, 6))
    cov[:3, :3] = np.eye(3) * pose_rot_std**2
    if attitude_cov is not None:
        # The gyro-only experiment must retain propagated attitude uncertainty,
        # including its lever-arm coupling to endpoint camera velocity.
        cov[:3, :3] = np.asarray(attitude_cov) / max(inflation, 1.)
    cov[3:6, 3:6] = bg_cov
    if attitude_bg_cov is not None:
        # Already propagated/calibrated joint uncertainty, including cross
        # terms; the common initialization inflation must not count it twice.
        cov = np.asarray(attitude_bg_cov) / max(inflation, 1.)
    P += N @ cov @ N.T
    P[6:9, 6:9] += np.eye(3) * pose_pos_std**2
    P[3:6, 3:6] += np.eye(3) * vel_std**2
    P[12:15, 12:15] += np.eye(3) * ba_std**2
    return .5 * max(inflation, 1.) * (P + P.T)


def synchronize_camera_pose(state, T, cfg, *, visual_correction=True, quality_scale=2.):
    """Commit an external pose without inventing a velocity measurement.

    Treat an external correction as an additive uncertain pose displacement,
    not an independent Kalman observation of the same map. Transport the full
    covariance to the new attitude tangent, retaining pose/velocity/bias cross
    terms, and add pose uncertainty. Clearing these terms after every visual
    step erases the history needed to observe velocity during a turn.
    """
    R, p = T[:3, :3], T[:3, 3]
    dtheta = Rotation.from_matrix(state['R_w_c'].T @ R).as_rotvec()
    delta = np.r_[dtheta, p - state['p_w_c']]
    adaptive = bool(visual_correction and cfg.get('use_lio_tracking_adaptive_covariance', False))
    if np.linalg.norm(delta) < 1e-7:
        return
    P = np.asarray(state['P']).copy()
    before = np.diag(P).copy()
    ids = np.r_[0:3, 6:9]
    G = np.eye(P.shape[0])
    G[:3, :3] = right_jacobian(dtheta)
    P = G @ P @ G.T
    if adaptive:
        # Float32 camera round-trips are not new measurements. Keep the mean
        # and tangent transport, but add noise only for a material correction.
        rotation_changed = np.linalg.norm(dtheta) > np.deg2rad(1e-4)
        position_changed = np.linalg.norm(delta[3:]) > 5e-4
        uncertain_delta = delta.copy()
        if not rotation_changed:
            uncertain_delta[:3] = 0.
        if not position_changed:
            uncertain_delta[3:] = 0.
        dt = float(state.get('last_propagation_dt', .1))
        dt = dt if np.isfinite(dt) and dt > 0 else .1
        quality = float(np.clip(quality_scale, 1., 4.)) if np.isfinite(quality_scale) else 4.
        floors = np.r_[np.full(3, np.deg2rad(cfg.get('lio_tracking_sync_rot_noise_deg_sqrt_s', .05))
                              * np.sqrt(dt) * rotation_changed),
                       np.full(3, cfg.get('lio_tracking_sync_pos_noise_m_sqrt_s', .02)
                               * np.sqrt(dt) * position_changed)]
        addition = quality * (float(cfg.get('lio_tracking_sync_delta_scale', 1.))
                              * np.outer(uncertain_delta, uncertain_delta) + np.diag(floors**2))
    else:
        floors = np.r_[np.full(3, np.deg2rad(cfg.get('lio_tracking_sync_rot_std_deg', 1.))),
                       np.full(3, cfg.get('lio_tracking_sync_pos_std', .1))]
        addition = np.outer(delta, delta) + np.diag(floors**2)
    P[np.ix_(ids, ids)] += addition
    state['R_w_c'] = R.copy()
    state['p_w_c'] = p.copy()
    state['P'] = .5 * (P + P.T)
    if adaptive:
        return dict(mode='actual_visual_correction', rotation_deg=float(np.rad2deg(np.linalg.norm(dtheta))),
                    translation_m=float(np.linalg.norm(delta[3:])), quality_scale=quality,
                    material_rotation=bool(rotation_changed), material_translation=bool(position_changed),
                    added_pose_variance=np.diag(addition).tolist(),
                    pose_variance_before=before[ids].tolist(), pose_variance_after=np.diag(P)[ids].tolist())
