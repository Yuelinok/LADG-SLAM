"""Conservative GPU voxel index; global Gaussian/Adam rows never move.

Cells contain spatial neighbours, not adjacent insertion-order rows. Hash
collisions only enlarge a cell's AABB; exact candidate filtering prevents false
positives from changing the selected support. Moved points expand their old
cell until a periodic rebuild, so no stale bound can exclude a moved point.
"""
import weakref
import time
from collections import Counter
import torch


def camera_signature(view):
    values = []
    for name in ('R', 'T', 'cam_rot_delta', 'cam_trans_delta'):
        value = getattr(view, name, None)
        values.append((id(value), value._version) if torch.is_tensor(value) else None)
    return (int(view.uid), view.image_width, view.image_height,
            float(view.fx), float(view.fy), float(view.cx), float(view.cy), *values)


def camera_planes(view, like, margin):
    mx, my = view.image_width * margin + 2., view.image_height * margin + 2.
    normals = like.new_tensor([[0, 0, 1], [view.fx, 0, view.cx + mx],
        [-view.fx, 0, view.image_width + mx - view.cx],
        [0, view.fy, view.cy + my], [0, -view.fy, view.image_height + my - view.cy]])
    normals = normals / normals.norm(dim=1, keepdim=True)
    r, t = view.R.detach().to(like), view.T.detach().to(like).reshape(3)
    theta, rho = getattr(view, 'cam_rot_delta', None), getattr(view, 'cam_trans_delta', None)
    if (torch.is_tensor(theta) and torch.is_tensor(rho) and
            theta.numel() == rho.numel() == 3):
        # Detached increments still move the rendered camera; frustum queries
        # must use the same delta @ world_to_camera pose as camera_delta_geometry.
        from utils.pose_utils import SE3_exp
        delta = SE3_exp(torch.cat((rho.detach().to(like).reshape(3), theta.detach().to(like).reshape(3))))
        r, t = delta[:3, :3] @ r, delta[:3, :3] @ t + delta[:3, 3]
    return normals @ r, normals @ t


class GaussianSpatialIndex:
    def __init__(self, training):
        self.training = training
        self.cell_size = max(.01, float(training.get('mapping_spatial_cell_size', 2.)))
        self.sigma = max(3., float(training.get('mapping_local_sigma', 6.)))
        self.batch = max(1, int(training.get('mapping_local_query_batch_size', 262144)))
        self.count = -1
        self.parameter = lambda: None
        self.rebuilds = self.append_updates = self.updates = self.queries = 0
        self.epoch = 0
        self._since_rebuild = 0
        self.last_coarse = self.last_fine = 0
        self.coarse_total = self.fine_total = 0
        self._versions = None
        self.rebuild_reasons = Counter()
        self.rebuild_host_ms = 0.
        self._invalid_reason = 'initial'
        self.pending_rows = None
        self.deferred_updates = self.deferred_flushes = self.deferred_rows = 0
        self.deferred_host_ms = 0.

    @staticmethod
    def _model_versions(model):
        return tuple((id(v), v._version) if torch.is_tensor(v) else None
                     for v in (getattr(model, name, None) for name in ('_xyz', '_scaling', 'filter_3D', 'dygs')))

    def _same_rows(self, model):
        return self.count == len(model._xyz) and self.parameter() is model._xyz

    def tracked(self, model):
        """All changes are known, though deferred bounds may still be stale."""
        return self._same_rows(model) and self._versions == self._model_versions(model)

    def valid(self, model):
        return self.pending_rows is None and self.tracked(model)

    def invalidate(self, reason='explicit'):
        self.parameter = lambda: None
        self.epoch += 1
        self._invalid_reason = reason
        self.pending_rows = None

    def _can_update(self, model):
        if not self._same_rows(model):
            return False
        versions = self._model_versions(model)
        # Row updates describe xyz/scaling edits, not external support filters,
        # dynamic labels, or replacement Parameter objects.
        if (self._versions is None or versions[2:] != self._versions[2:] or
                any(a[0] != b[0] for a, b in zip(versions[:2], self._versions[:2]))):
            self.invalidate('external_geometry')
            return False
        return True

    @torch.no_grad()
    def defer_updated(self, model, ids):
        """Bound memory by N bytes; repeated visits mark the same dirty rows."""
        if ids is None:
            self.invalidate()
            return
        if not self._can_update(model):
            return
        if len(ids):
            if self.pending_rows is None:
                self.pending_rows = torch.zeros(self.count, dtype=torch.bool, device=model._xyz.device)
            self.pending_rows[ids] = True
        self.deferred_updates += 1
        self._versions = self._model_versions(model)

    @torch.no_grad()
    def flush_deferred(self, model):
        if self.pending_rows is None or not self.tracked(model):
            return
        started = time.perf_counter()
        ids = torch.nonzero(self.pending_rows).flatten()
        self.pending_rows = None
        self.updated(model, ids)
        self.deferred_flushes += 1
        self.deferred_rows += len(ids)
        self.deferred_host_ms += (time.perf_counter() - started) * 1000

    def _support(self, model, ids):
        xyz = model._xyz.detach().index_select(0, ids)
        radius = model._scaling.detach().index_select(0, ids).exp().amax(dim=-1)
        filt = getattr(model, 'filter_3D', None)
        if torch.is_tensor(filt) and len(filt) == len(model._xyz):
            radius = torch.sqrt(radius.square() + filt.index_select(0, ids).reshape(-1).square())
        radius = radius * self.sigma
        invalid = ~torch.isfinite(xyz).all(dim=-1) | ~torch.isfinite(radius)
        return xyz, radius, invalid

    @torch.no_grad()
    def _segment(self, model, ids):
        xyz, radius, invalid = self._support(model, ids)
        voxel = torch.floor(torch.nan_to_num(xyz, nan=0., posinf=0., neginf=0.) / self.cell_size).to(torch.int64)
        keys = voxel[:, 0] * 73856093 ^ voxel[:, 1] * 19349663 ^ voxel[:, 2] * 83492791
        order = torch.argsort(keys, stable=True)
        _, group_sorted, lengths = torch.unique_consecutive(keys[order], return_inverse=True, return_counts=True)
        groups = torch.empty_like(group_sorted)
        groups[order] = group_sorted
        cells = len(lengths)
        lo = xyz.new_full((cells, 3), float('inf'))
        hi = xyz.new_full((cells, 3), -float('inf'))
        lo.scatter_reduce_(0, groups[:, None].expand(-1, 3), torch.nan_to_num(xyz-radius[:, None]), reduce='amin')
        hi.scatter_reduce_(0, groups[:, None].expand(-1, 3), torch.nan_to_num(xyz+radius[:, None]), reduce='amax')
        dynamic = getattr(model, 'dygs', None)
        if torch.is_tensor(dynamic) and len(dynamic) == len(model._xyz):
            invalid |= dynamic.index_select(0, ids.to(dynamic.device)).to(device=ids.device, dtype=torch.bool)
        always = torch.zeros(cells, dtype=torch.int64, device=ids.device)
        always.scatter_reduce_(0, groups, invalid.long(), reduce='amax')
        return dict(order=ids[order], groups=groups, lengths=lengths,
                    low=lo, high=hi, always=always.bool())

    @torch.no_grad()
    def rebuild(self, model):
        started = time.perf_counter()
        ids = torch.arange(len(model._xyz), device=model._xyz.device)
        dynamic = getattr(model, 'dygs', None)
        self.dynamic_rows = (dynamic.detach().to(device=ids.device, dtype=torch.bool)
                             if torch.is_tensor(dynamic) and len(dynamic) == len(ids)
                             else torch.zeros(len(ids), dtype=torch.bool, device=ids.device))
        # Sort once per topology generation, never at each training step.
        data = self._segment(model, ids)
        self.order, self.row_to_cell = data['order'], data['groups']
        self.lengths, self.low, self.high, self.always = (data[k] for k in ('lengths', 'low', 'high', 'always'))
        self.starts = self.lengths.cumsum(0) - self.lengths
        self.count, self.parameter = len(ids), weakref.ref(model._xyz)
        self.rebuilds += 1
        self.epoch += 1
        self._since_rebuild = 0
        self._versions = self._model_versions(model)
        self.rebuild_host_ms += (time.perf_counter() - started) * 1000
        self._invalid_reason = None
        self.pending_rows = None

    @torch.no_grad()
    def appended(self, model, previous_count):
        # Only explicit append callers may preserve old spatial membership.
        # The previous Parameter may already have been released by an explicit
        # append. An explicit invalidation, unlike an expired weakref, forbids
        # preserving its old row membership.
        if self._invalid_reason is not None or self.count != previous_count or len(model._xyz) <= previous_count:
            return
        ids = torch.arange(previous_count, len(model._xyz), device=model._xyz.device)
        data = self._segment(model, ids)
        cells = len(self.lengths)
        self.order = torch.cat((self.order, data['order']))
        self.row_to_cell = torch.cat((self.row_to_cell, data['groups'] + cells))
        for name in ('lengths', 'low', 'high', 'always'):
            setattr(self, name, torch.cat((getattr(self, name), data[name])))
        self.starts = self.lengths.cumsum(0) - self.lengths
        self.count, self.parameter = len(model._xyz), weakref.ref(model._xyz)
        if self.pending_rows is not None:
            self.pending_rows = torch.cat((self.pending_rows, torch.zeros(len(ids), dtype=torch.bool, device=ids.device)))
        dynamic = getattr(model, 'dygs', None)
        self.dynamic_rows = (dynamic.detach().to(device=ids.device, dtype=torch.bool)
                             if torch.is_tensor(dynamic) and len(dynamic) == self.count
                             else torch.zeros(self.count, dtype=torch.bool, device=ids.device))
        self.append_updates += 1
        self.epoch += 1
        self._versions = self._model_versions(model)

    @torch.no_grad()
    def updated(self, model, ids):
        if not self._can_update(model):
            return  # Query rebuilds after prune/reorder/parameter replacement.
        if ids is None:
            self.invalidate()
            return
        if self.pending_rows is not None:
            self.defer_updated(model, ids)
            return  # Merge all known changes until the next actual query.
        for start in range(0, len(ids), self.batch):
            rows = ids[start:start+self.batch]
            xyz, radius, invalid = self._support(model, rows)
            cells = self.row_to_cell[rows]
            self.low.scatter_reduce_(0, cells[:, None].expand(-1, 3), torch.nan_to_num(xyz-radius[:, None]), reduce='amin')
            self.high.scatter_reduce_(0, cells[:, None].expand(-1, 3), torch.nan_to_num(xyz+radius[:, None]), reduce='amax')
            self.always[cells[invalid]] = True
        self.updates += 1
        self._since_rebuild += 1
        self._versions = self._model_versions(model)

    @torch.no_grad()
    def filter_rows(self, model, view, rows, planes=None):
        """Exact conservative support test, also used to repair candidate plans."""
        normals, offsets = planes if planes is not None else camera_planes(view, model._xyz, max(0., float(self.training.get('mapping_local_frustum_margin', .1))))
        result = []
        for start in range(0, len(rows), self.batch):
            ids = rows[start:start+self.batch]
            xyz, radius, keep = self._support(model, ids)
            keep |= (xyz @ normals.T + offsets + radius[:, None] >= 0).all(dim=1)
            keep |= self.dynamic_rows.index_select(0, ids)
            result.append(ids[keep])
        return torch.cat(result) if result else rows[:0]

    @torch.no_grad()
    def query(self, model, view):
        every = max(1, int(self.training.get('mapping_spatial_rebuild_updates', 128)))
        if not self.tracked(model) or self._since_rebuild >= every:
            reason = (self._invalid_reason or
                      ('topology' if not self._same_rows(model) else
                       'external_geometry' if not self.tracked(model) else 'periodic'))
            self.rebuild_reasons[reason] += 1
            self.rebuild(model)
        else:
            self.flush_deferred(model)
        self.queries += 1
        normals, offsets = camera_planes(view, model._xyz, max(0., float(self.training.get('mapping_local_frustum_margin', .1))))
        center, extent = (self.low+self.high)*.5, (self.high-self.low)*.5
        chosen = self.always | (center @ normals.T + offsets + extent @ normals.abs().T >= 0).all(dim=1)
        cells = torch.nonzero(chosen).flatten()
        lengths = self.lengths[cells]
        bases = torch.repeat_interleave(self.starts[cells] - (lengths.cumsum(0)-lengths), lengths)
        rows = self.order[bases + torch.arange(len(bases), device=bases.device)]
        self.last_coarse = len(rows)
        # Preserve original row ordering for visibility and random sampling.
        out = torch.sort(self.filter_rows(model, view, rows, (normals, offsets))).values
        self.last_fine = len(out)
        self.coarse_total += self.last_coarse
        self.fine_total += self.last_fine
        return out
