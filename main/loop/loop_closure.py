"""CPU loop retrieval, geometric verification and metric pose graph.

No renderer, GT, ROS or neural weights are required. Called at the existing
blocking keyframe boundary; the backend remains the only map writer.
"""
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def as_numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def camera_pose(camera):
    T = np.eye(4)
    T[:3, :3] = as_numpy(camera.R)
    T[:3, 3] = as_numpy(camera.T).reshape(3)
    return np.linalg.inv(T)


def pose_error(Z, A, B):
    """Rotation log and translation in the measured target frame, radians/metres."""
    predicted = np.linalg.inv(A) @ B
    error = np.linalg.inv(Z) @ predicted
    return np.r_[Rotation.from_matrix(error[:3, :3]).as_rotvec(), error[:3, 3]]


def downsample(points, voxel=.4, maximum=12000):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return points
    _, ids = np.unique(np.floor(points / voxel).astype(np.int64), axis=0, return_index=True)
    points = points[np.sort(ids)]
    if len(points) > maximum:
        points = points[np.linspace(0, len(points)-1, maximum).astype(int)]
    return points


def scan_context(points, radius=80., rings=20, sectors=60):
    """Max-height polar descriptor; +2 m places typical road returns above zero."""
    p = np.asarray(points)
    d = np.linalg.norm(p[:, :2], axis=1)
    p, d = p[(d > 1.5) & (d < radius)], d[(d > 1.5) & (d < radius)]
    descriptor = np.zeros((rings, sectors))
    if len(p):
        r = np.minimum((d / radius * rings).astype(int), rings-1)
        s = ((np.arctan2(p[:, 1], p[:, 0]) % (2*np.pi)) / (2*np.pi) * sectors).astype(int)
        np.maximum.at(descriptor, (r, s), np.maximum(p[:, 2] + 2., .01))
    return descriptor


def descriptor_distance(target, source):
    best = (float('inf'), 0.)
    for shift in range(source.shape[1]):
        moved = np.roll(source, shift, axis=1)
        denom = np.linalg.norm(target, axis=0) * np.linalg.norm(moved, axis=0)
        valid = denom > 1e-8
        if valid.sum() < source.shape[1] // 4:
            continue
        similarity = (target[:, valid] * moved[:, valid]).sum(axis=0) / denom[valid]
        distance = float(1. - np.mean(similarity))
        if distance < best[0]:
            best = distance, shift * 2*np.pi/source.shape[1]
    return best


class PoseGraph:
    def __init__(self, cfg):
        self.cfg, self.ids, self.poses, self.edges = cfg, [], [], []

    def add(self, uid, pose, odometry_sigma=None, odometry_quality=None):
        if uid in self.ids:
            raise ValueError('Duplicate loop keyframe')
        base_sigma = np.r_[np.full(3, np.deg2rad(self.cfg.get('loop_odom_rot_std_deg', 1.))),
                           np.full(3, self.cfg.get('loop_odom_trans_std', .10))]
        sigma = base_sigma
        if odometry_sigma is not None:
            requested = np.asarray(odometry_sigma, dtype=float)
            if requested.shape != (6,) or not np.isfinite(requested).all() or np.any(requested <= 0):
                raise ValueError('Invalid odometry sigma override')
            # Admission can weaken a pose prior, never invent extra precision.
            sigma = np.maximum(base_sigma, requested)
        quality = None
        if odometry_quality is not None:
            if not isinstance(odometry_quality, dict):
                raise ValueError('Invalid odometry quality metadata')
            quality = json.loads(json.dumps(odometry_quality, allow_nan=False))
        if self.ids:
            Z = np.linalg.inv(self.poses[-1]) @ pose
            if quality is not None:
                if not hasattr(self, 'odometry_quality_history'):
                    self.odometry_quality_history = []
                self.odometry_quality_history.append(dict(edge_index=len(self.edges),
                    previous_uid=int(self.ids[-1]), current_uid=int(uid),
                    original_sigma=base_sigma.tolist(), assigned_sigma=sigma.tolist(), quality=quality))
            self.edges.append((len(self.ids)-1, len(self.ids), Z, sigma, False))
        self.ids.append(uid)
        self.poses.append(pose.copy())

    def propose(self, i, j, Z):
        """Return a checked proposal without mutating existing nodes or edges."""
        if self.cfg.get("loop_preserve_odom_prefix", False):
            loop_starts = [min(a, b) for a, b, _, _, loop in self.edges if loop]
            boundary = min(i, j, *loop_starts)
            if boundary:
                return self._propose_with_odom_prefix(i, j, Z, boundary)
        return self._solve_proposal(i, j, Z)

    def _propose_with_odom_prefix(self, i, j, Z, boundary):
        # A prefix with no loop factors can satisfy all its odometry factors
        # exactly. Fix that chain and apply a shared gauge shift to the suffix.
        chain = {}
        suffix_edges = []
        for a, b, measurement, sigma, loop in self.edges:
            if a >= boundary and b >= boundary:
                suffix_edges.append((a - boundary, b - boundary, measurement, sigma, loop))
            elif loop or b != a + 1 or b in chain:
                return self._solve_proposal(i, j, Z)
            else:
                chain[b] = measurement
        if len(chain) != boundary:
            return self._solve_proposal(i, j, Z)
        prefix = [self.poses[0]]
        for node in range(1, boundary + 1):
            prefix.append(prefix[-1] @ chain[node])
        shift = prefix[-1] @ np.linalg.inv(self.poses[boundary])
        suffix = PoseGraph(self.cfg)
        suffix.ids = self.ids[boundary:]
        suffix.poses = [shift @ pose for pose in self.poses[boundary:]]
        suffix.edges = suffix_edges

        proposal, stats = suffix._solve_proposal(i - boundary, j - boundary, Z)
        if proposal is None:
            return None, stats
        suffix_poses, (a, b, measurement, sigma, loop) = proposal
        poses = np.concatenate((prefix[:-1], suffix_poses), axis=0)
        stats["max_translation_correction"] = float(
            np.linalg.norm(poses[:, :3, 3] - np.asarray(self.poses)[:, :3, 3], axis=1).max()
        )
        stats["fixed_odom_prefix_nodes"] = boundary
        return (poses, (a + boundary, b + boundary, measurement, sigma, loop)), stats

    def _solve_proposal(self, i, j, Z):
        sigma = np.r_[np.full(3, np.deg2rad(self.cfg.get('loop_edge_rot_std_deg', 1.))),
                      np.full(3, self.cfg.get('loop_edge_trans_std', .15))]
        edge = (i, j, Z, sigma, True)
        edges = self.edges + [edge]
        base = np.asarray(self.poses)
        ei = np.array([e[0] for e in edges]); ej = np.array([e[1] for e in edges])
        zs = np.array([e[2] for e in edges]); sigmas = np.array([e[3] for e in edges])
        loops = np.array([e[4] for e in edges])
        zr = zs[:, :3, :3].transpose(0, 2, 1)
        sparsity = lil_matrix((6*len(edges), 6*(len(base)-1)), dtype=int)
        for row, (a, b) in enumerate(zip(ei, ej)):
            for node in (a, b):
                if node:
                    sparsity[6*row:6*row+6, 6*(node-1):6*node] = 1

        def unpack(x):
            delta = np.vstack((np.zeros((1, 6)), x.reshape(-1, 6)))
            R = Rotation.from_rotvec(delta[:, :3]).as_matrix() @ base[:, :3, :3]
            p = base[:, :3, 3] + delta[:, 3:]
            return R, p

        def residual(x, robust=True):
            R, p = unpack(x)
            Ri = R[ei].transpose(0, 2, 1)
            er = zr @ Ri @ R[ej]
            et = (zr @ ((Ri @ (p[ej]-p[ei])[..., None])[..., 0] - zs[:, :3, 3])[..., None])[..., 0]
            r = np.c_[Rotation.from_matrix(er).as_rotvec(), et] / sigmas
            if robust:
                # Block pseudo-Huber on loop factors only; retain odometry support.
                s = np.sum(r[loops]**2, axis=1)
                d = float(self.cfg.get('loop_robust_delta', 5.))
                r[loops] *= np.sqrt(2. / (np.sqrt(1.+s/d**2)+1.))[:, None]
            return r.ravel()

        x0 = np.zeros(6*(len(base)-1))
        fit = least_squares(residual, x0, jac_sparsity=sparsity.tocsr(), method='trf',
                            max_nfev=int(self.cfg.get('loop_graph_max_nfev', 60)),
                            ftol=1e-5, xtol=1e-5, gtol=1e-5)
        R, p = unpack(fit.x)
        poses = base.copy(); poses[:, :3, :3] = R; poses[:, :3, 3] = p
        raw = residual(fit.x, False).reshape(-1, 6)
        error = pose_error(Z, poses[i], poses[j])
        stats = dict(nfev=fit.nfev, solver_status=int(fit.status),
                     cost_before=float(np.sum(residual(x0)**2)), cost_after=float(np.sum(residual(fit.x)**2)),
                     loop_translation_error=float(np.linalg.norm(error[3:])),
                     loop_rotation_error_deg=float(np.rad2deg(np.linalg.norm(error[:3]))),
                     max_odom_sigma=float(np.max(np.abs(raw[~loops]))),
                     max_translation_correction=float(np.linalg.norm(p-base[:, :3, 3], axis=1).max()))
        valid = (np.isfinite(fit.x).all() and stats['cost_after'] < stats['cost_before']
                 and stats['loop_translation_error'] < self.cfg.get('loop_graph_max_error_m', .5)
                 and stats['loop_rotation_error_deg'] < self.cfg.get('loop_graph_max_error_deg', 5.)
                 and stats['max_odom_sigma'] < self.cfg.get('loop_graph_max_odom_sigma', 8.))
        return (poses, edge) if valid else None, stats

    def commit(self, proposal):
        poses, edge = proposal
        self.poses = [T.copy() for T in poses]
        self.edges.append(edge)


def verify_registration(target, source, initial, cfg):
    """Independent static geometry gate. No Gaussian surface supplies loop evidence."""
    import open3d as o3d
    reg = o3d.pipelines.registration

    def cloud(p, voxel):
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)).voxel_down_sample(voxel)
        c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel*3., max_nn=30))
        return c

    def refine(a, b, T):
        for voxel in (1., .5, .25):
            ca, cb = cloud(a, voxel), cloud(b, voxel)
            result = reg.registration_generalized_icp(cb, ca, voxel*2., T,
                reg.TransformationEstimationForGeneralizedICP(), reg.ICPConvergenceCriteria(max_iteration=35))
            T = result.transformation
        return T

    # Multiple translation seeds; place recognition must still work under drift.
    seeds = [initial.copy()]
    zero = initial.copy(); zero[:3, 3] = 0.; seeds.append(zero)
    candidates = [refine(target, source, T) for T in seeds]
    tc, sc = cloud(target, .25), cloud(source, .25)
    t, s = np.asarray(tc.points), np.asarray(sc.points)
    tree = cKDTree(t)
    def distances(T):
        moved = s @ T[:3, :3].T + T[:3, 3]
        d, ids = tree.query(moved)
        return moved, d, ids
    limit = float(cfg.get('loop_max_correspondence', .6))
    T = min(candidates, key=lambda T: float(np.mean(np.minimum(distances(T)[1], limit))))
    moved, d, ids = distances(T)
    if np.mean(d < limit) < cfg.get('loop_min_overlap', .45) and cfg.get('loop_global_registration', True):
        # Descriptor yaw does not estimate translation. Recover a coarse pose
        # even when odometry and zero-translation seeds lie outside ICP's basin.
        ct, cs = cloud(target, 1.), cloud(source, 1.)
        search = o3d.geometry.KDTreeSearchParamHybrid(radius=5., max_nn=100)
        ft = reg.compute_fpfh_feature(ct, search)
        fs = reg.compute_fpfh_feature(cs, search)
        coarse = reg.registration_ransac_based_on_feature_matching(
            cs, ct, fs, ft, True, 2., reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(.9), reg.CorrespondenceCheckerBasedOnDistance(2.)],
            reg.RANSACConvergenceCriteria(int(cfg.get('loop_ransac_iterations', 20000)), .999))
        alternate = refine(target, source, coarse.transformation)
        if np.mean(np.minimum(distances(alternate)[1], limit)) < np.mean(np.minimum(d, limit)):
            T = alternate
            moved, d, ids = distances(T)
    good = d < limit
    reverse_d = cKDTree(moved).query(t)[0]
    stats = dict(overlap=float(good.mean()), reverse_overlap=float(np.mean(reverse_d < limit)),
                 inliers=int(good.sum()), rmse=float(np.sqrt(np.mean(d[good]**2))) if good.any() else 1e6)
    valid = (stats['overlap'] >= cfg.get('loop_min_overlap', .45)
             and stats['reverse_overlap'] >= cfg.get('loop_min_reverse_overlap', .25)
             and stats['inliers'] >= cfg.get('loop_min_inliers', 300)
             and stats['rmse'] <= cfg.get('loop_max_rmse', .25))
    if not valid:
        return None, dict(stats, reason='geometry_gate')
    # Normalized lever distances make the rank test less range-dependent.
    n = np.asarray(tc.normals)[ids[good]]
    lever = (moved[good] - T[:3, 3]) / 20.
    J = np.c_[np.cross(lever, n), n]
    eig = np.linalg.eigvalsh(J.T @ J / len(J))
    stats['geometry_eigenvalues'] = eig.tolist()
    if eig[0] < cfg.get('loop_min_geometry_eigenvalue', 1e-4):
        return None, dict(stats, reason='degenerate_geometry')
    reverse = refine(source, target, np.linalg.inv(T))
    # Reverse overlap plus inverse refinement is a numerical consistency gate;
    # it is not an independent loop observation and contributes no extra edge.
    cycle = reverse @ T
    stats['cycle_translation'] = float(np.linalg.norm(cycle[:3, 3]))
    stats['cycle_rotation_deg'] = float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(cycle[:3, :3]).as_rotvec())))
    if stats['cycle_translation'] > .3 or stats['cycle_rotation_deg'] > 3.:
        return None, dict(stats, reason='cycle_gate')
    return T, dict(stats, reason='verified')


class LoopClosure:
    def __init__(self, cfg, save_dir=None, logger=None):
        self.cfg, self.graph = cfg, PoseGraph(cfg)
        self.directory = Path(save_dir) / 'loop_closure' if save_dir else None
        if self.directory:
            self.directory.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self.descriptors, self.times, self.scans = [], [], OrderedDict()
        self.scan_sizes = []
        self.version = 0
        self.last_query = self.last_closure = -float('inf')
        self.confirmation = None
        self.confirmation_started_at = None

    def log(self, event, **fields):
        record = dict(event=event, version=self.version, **fields)
        line = json.dumps(record, allow_nan=False)
        if self.logger:
            self.logger('LoopDiag ' + line)
        if self.directory:
            with (self.directory / 'events.jsonl').open('a') as f:
                f.write(line + '\n')

    def scan(self, index):
        uid = self.graph.ids[index]
        if uid not in self.scans:
            with np.load(str(self.directory / ('scan_%08d.npz' % uid))) as f:
                self.scans[uid] = f['points']
        self.scans.move_to_end(uid)
        result = self.scans[uid]
        if self.directory:
            while len(self.scans) > 16:
                self.scans.popitem(last=False)
        return result

    def _query_schedule(self, j, timestamp):
        """Use sensor time to briefly accelerate independent confirmations."""
        interval = max(0., float(self.cfg.get('loop_query_interval_s', 1.)))
        if self.confirmation is None:
            return interval, 'search'
        i, old_j, _, count = self.confirmation
        elapsed = timestamp - self.confirmation_started_at
        timeout = max(0., float(self.cfg.get('loop_confirmation_timeout_s', 2.)))
        if elapsed > timeout or j-old_j > 40:
            self.log('confirmation_expired', frame=self.graph.ids[j], candidate=self.graph.ids[i],
                     count=count, elapsed_s=float(elapsed),
                     reason='timeout' if elapsed > timeout else 'keyframe_gap')
            self.confirmation = None
            self.confirmation_started_at = None
            return interval, 'search'
        return min(interval, max(0., float(self.cfg.get('loop_confirmation_interval_s', .2)))), 'confirmation'

    def add(self, uid, timestamp, pose, points, allow_closure=True,
            odometry_sigma=None, odometry_quality=None):
        points = downsample(points, self.cfg.get('loop_scan_voxel', .4), self.cfg.get('loop_max_scan_points', 12000))
        if odometry_sigma is None and odometry_quality is None:
            self.graph.add(uid, pose)
        else:
            self.graph.add(uid, pose, odometry_sigma=odometry_sigma, odometry_quality=odometry_quality)
        self.times.append(float(timestamp))
        self.scan_sizes.append(len(points))
        self.descriptors.append(scan_context(points, self.cfg.get('loop_max_range', 80.)))
        self.scans[uid] = points.astype(np.float32)
        if self.directory:
            np.savez_compressed(str(self.directory / ('scan_%08d.npz' % uid)), points=self.scans[uid])
            self.scan(len(self.graph.ids)-1)  # bounded RAM, permanent disk store
        # A measured recovery owns this blocking boundary. Register its actual
        # current node/scan before repairing the suffix, without proposing a
        # competing closure or consuming the query/confirmation schedule.
        if not allow_closure:
            return None
        j = len(self.graph.ids)-1
        interval, query_mode = self._query_schedule(j, timestamp)
        if timestamp-self.last_query < interval:
            return None
        self.last_query = timestamp
        if timestamp-self.last_closure < self.cfg.get('loop_cooldown_s', 20.):
            return None
        eligible = [i for i, t in enumerate(self.times[:-1])
                    if timestamp-t >= self.cfg.get('loop_min_separation_s', 30.)
                    and self.scan_sizes[i] >= self.cfg.get('loop_min_inliers', 300)]
        if len(points) < self.cfg.get('loop_min_inliers', 300) or not eligible:
            return None
        started = time.perf_counter()
        key = self.descriptors[j].mean(axis=1)
        ranked = sorted(eligible, key=lambda i: np.linalg.norm(self.descriptors[i].mean(axis=1)-key))[:20]
        ranked = sorted(((*descriptor_distance(self.descriptors[i], self.descriptors[j]), i) for i in ranked))
        self.log('query', frame=uid, database_size=j+1, eligible=len(eligible),
                 query_mode=query_mode, query_interval_s=interval,
                 best_distance=float(ranked[0][0]) if np.isfinite(ranked[0][0]) else None)
        for distance, yaw, i in ranked[:int(self.cfg.get('loop_candidates', 3))]:
            if distance > self.cfg.get('loop_descriptor_threshold', .25):
                continue
            Ti, Tj = self.graph.poses[i], self.graph.poses[j]
            target_parts = []
            neighbors = int(self.cfg.get('loop_submap_neighbors', 2))
            for k in range(max(0, i-neighbors), min(j, i+neighbors+1)):
                if timestamp-self.times[k] < self.cfg.get('loop_min_separation_s', 30.):
                    continue  # never verify against the recent source itself
                transform = np.linalg.inv(Ti) @ self.graph.poses[k]
                scan = self.scan(k)
                target_parts.append(scan @ transform[:3, :3].T + transform[:3, 3])
            target = downsample(np.concatenate(target_parts), .3, 30000)
            initial = np.linalg.inv(Ti) @ Tj
            initial[:3, :3] = Rotation.from_euler('z', yaw).as_matrix()
            try:
                Z, stats = verify_registration(target, points, initial, self.cfg)
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
                self.log('candidate', frame=uid, candidate=self.graph.ids[i],
                         reason='registration_error', detail=str(error))
                continue
            self.log('candidate', frame=uid, candidate=self.graph.ids[i], distance=float(distance), **stats)
            if Z is None:
                continue
            D = Ti @ Z @ np.linalg.inv(Tj)
            previous = self.confirmation
            consistent = False
            if previous is not None:
                old_i, old_j, old_D, count = previous
                delta = np.linalg.inv(old_D) @ D
                consistent = (abs(i-old_i) <= 15 and j > old_j and j-old_j <= 40
                              and timestamp > self.times[old_j]
                              and np.linalg.norm(delta[:3, 3]) < 2.
                              and np.linalg.norm(Rotation.from_matrix(delta[:3, :3]).as_rotvec()) < np.deg2rad(5.))
            count = previous[3]+1 if consistent else 1
            self.confirmation = (i, j, D, count)
            if not consistent:
                self.confirmation_started_at = float(timestamp)
            if count < int(self.cfg.get('loop_confirmations', 2)):
                next_interval, _ = self._query_schedule(j, timestamp)
                self.log('await_confirmation', frame=uid, candidate=self.graph.ids[i], count=count,
                         next_query_interval_s=next_interval)
                return None
            # Consume the confirmation even if graph/map validation later fails;
            # a rejected proposal must not keep high-rate queries armed.
            self.confirmation = None
            self.confirmation_started_at = None
            proposal, graph_stats = self.graph.propose(i, j, Z)
            self.log('graph_proposal', frame=uid, candidate=self.graph.ids[i], accepted=proposal is not None,
                     elapsed_s=time.perf_counter()-started, **graph_stats)
            if proposal is not None:
                return dict(proposal=proposal, frame=uid, candidate=self.graph.ids[i], timestamp=timestamp)
        return None

    def commit(self, result):
        poses_before = np.asarray(self.graph.poses).copy()
        self.graph.commit(result['proposal'])
        self.version += 1
        self.last_closure = result['timestamp']
        self.confirmation = None
        self.confirmation_started_at = None
        if self.directory:
            payload=dict(
                                ids=self.graph.ids, poses=self.graph.poses,
                                poses_before=poses_before, pose_frame='lidar_to_world',
                                T_camera_lidar=getattr(self, 'extrinsic', np.eye(4)),
                                edge_i=[e[0] for e in self.graph.edges], edge_j=[e[1] for e in self.graph.edges],
                                measurements=[e[2] for e in self.graph.edges])
            for audit in ('metric_odometry_history', 'odometry_quality_history'):
                if not hasattr(self.graph, audit):
                    continue
                def numpy_json(value):
                    if isinstance(value,(np.ndarray,np.generic)):return value.tolist()
                    raise TypeError('Unsupported metric odometry audit type: '+str(type(value)))
                payload[audit]=json.dumps(getattr(self.graph, audit),
                    default=numpy_json,allow_nan=False,separators=(',',':'))
            if hasattr(self.graph, 'odometry_quality_history'):
                payload['edge_sigmas'] = [e[3] for e in self.graph.edges]
                payload['edge_is_loop'] = [e[4] for e in self.graph.edges]
            np.savez_compressed(str(self.directory / ('graph_%04d.npz' % self.version)),**payload)
