"""Dynamic supervision with joint occlusion and explicit gradient ownership.

The normal scene render remains the output and static mapping objective. An
auxiliary RGB render shares its geometry, but only currently trusted dynamic
rows receive gradients. Marker colors measure each object's *contribution*
through the same depth ordering, without needing a native extension change.
"""
import torch


class _OwnedGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, mask):
        ctx.save_for_backward(mask)
        return value

    @staticmethod
    def backward(ctx, grad):
        mask, = ctx.saved_tensors
        return torch.where(mask, grad, 0), None


class OwnedDynamicRenderModel:
    """Read-only view; detach unowned rows without changing their occlusion."""

    _row_values = frozenset({
        'get_xyz', 'get_xyz_without_dynamic_residual', 'get_rotation',
        'get_scaling', 'get_opacity', 'get_opacity_with_3D_filter', 'get_features',
        'get_sg_axis', 'get_sg_sharpness', 'get_sg_color',
        '_xyz', '_rotation', '_scaling', '_opacity', '_features_dc', '_features_rest',
    })

    def __init__(self, model, owned, *, alias_inputs=False):
        self._source = model
        self._owned = owned
        self._alias_inputs = alias_inputs
        self._cache = {}
        self._dynamic_training_pass = True

    def _gate(self, value):
        if (not torch.is_tensor(value) or value.ndim == 0
                or value.shape[0] != self._owned.numel() or not value.requires_grad):
            return value
        mask = self._owned.to(device=value.device).reshape(
            (len(self._owned),) + (1,) * (value.ndim - 1))
        # All renderer inputs are read-only. Route gradients without allocating
        # a second full-size input containing exactly the same values.
        if self._alias_inputs:
            return _OwnedGradient.apply(value, mask)
        return torch.where(mask, value, value.detach())

    def __getattr__(self, name):
        if name in self._row_values:
            if name not in self._cache:
                self._cache[name] = self._gate(getattr(self._source, name))
            return self._cache[name]
        if name == 'get_scaling_n_opacity_with_3D_filter':
            if name not in self._cache:
                self._cache[name] = tuple(self._gate(v) for v in getattr(self._source, name))
            return self._cache[name]
        return getattr(self._source, name)

    def get_covariance(self, scaling_modifier=1.):
        key = ('covariance', float(scaling_modifier))
        if key not in self._cache:
            self._cache[key] = self._gate(self._source.get_covariance(scaling_modifier))
        return self._cache[key]


def render_owned_dynamic(renderer, viewpoint, model, pipeline, background, object_ids, *,
                         viewspace_points=None, loss_roi=None, marker_color_only=False,
                         reuse_geometry=False, full_view_visibility=None,
                         share_owned_storage=False):
    """Return joint RGB and per-object visible contribution alpha.

    One RGB pass and one marker pass per three objects. Static/untrusted rows
    retain their exact values, depth ordering and opacity, with detached inputs.
    RGB and marker gradients may couple trusted dynamic instances through their
    physical occlusion; they cannot train the static background or recovery rows.
    """
    object_ids = tuple(sorted(set(map(int, object_ids))))
    ids = model.dynamic_obj_ids
    # Metadata lives on the same device as world centers; no MLP/XYZ forward is
    # needed just to allocate ID markers.
    coordinates = getattr(model, '_xyz', None)
    if coordinates is None:
        coordinates = model.get_xyz
    device, dtype = coordinates.device, coordinates.dtype
    row_cache = getattr(model, "_dynamic_render_row_cache", None)
    if (row_cache is not None and ids.ndim == model.dygs.ndim == 1
            and len(ids) == len(model.dygs) == len(coordinates)
            and all(obj_id in row_cache for obj_id in object_ids)):
        rows = {obj_id: row_cache[obj_id].to(device) for obj_id in object_ids}
        owned = torch.zeros(len(ids), device=device, dtype=torch.bool)
        for indices in rows.values():
            owned.index_fill_(0, indices, True)
    else:
        rows = None
        ids_device = ids.to(device=device)
        dynamic = model.dygs.to(device=device, dtype=torch.bool)
        owned = dynamic & torch.isin(ids_device, torch.tensor(object_ids, device=device, dtype=ids_device.dtype))
    alias_inputs = share_owned_storage or full_view_visibility is not None
    proxy = OwnedDynamicRenderModel(model, owned, alias_inputs=alias_inputs)
    kwargs = {}
    if full_view_visibility is not None:
        # Preserve native row order, including equal-depth static occluders.
        indices = torch.nonzero(full_view_visibility, as_tuple=False).flatten()
        # Native P=0 uses a different background path and cannot replay colors.
        if indices.numel():
            kwargs['auxiliary_indices'] = indices
    if viewspace_points is not None:
        kwargs['viewspace_points'] = proxy._gate(viewspace_points)
    if loss_roi is not None:
        kwargs['loss_roi'] = loss_roi
    # Both passes use one proxy, camera, ROI and exact ordered row population.
    # The setting is local to this graph and never retained on the model.
    if reuse_geometry and marker_color_only and getattr(renderer, "supports_geometry_replay", False):
        kwargs["geometry_replay"] = {}
    package = renderer(viewpoint, proxy, pipeline, background, **kwargs)
    if package is None:
        return None, {}
    contribution = {}
    holder = kwargs.get("geometry_replay")
    draw_marker = holder.pop("draw_marker", None) if holder is not None else None
    marker_kwargs = dict(kwargs)
    if marker_color_only and getattr(renderer, "supports_color_only", False):
        marker_kwargs["color_only"] = True
    for offset in range(0, len(object_ids), 3):
        group = object_ids[offset:offset + 3]
        markers = torch.zeros((len(ids), 3), device=device, dtype=dtype)
        for channel, obj_id in enumerate(group):
            if rows is not None:
                markers[:, channel].index_fill_(0, rows[obj_id], 1.)
            else:
                markers[:, channel] = (dynamic & (ids_device == obj_id)).to(markers.dtype)
        # Black background is essential: RGB then equals sum(T_i * alpha_i)
        # for this channel's object, including all static/dynamic occluders.
        if draw_marker is not None:
            marker_image = draw_marker(markers)
        else:
            marker_package = renderer(viewpoint, proxy, pipeline, torch.zeros_like(background),
                                      override_color=markers, **marker_kwargs)
            if marker_package is None:
                raise RuntimeError('Dynamic contribution render unexpectedly returned no image')
            marker_image = marker_package['render']
        for channel, obj_id in enumerate(group):
            contribution[obj_id] = marker_image[channel:channel + 1]
    if holder is not None and alias_inputs:
        # Each autograd node saves its own CUDA buffers. Release the replay
        # dictionary's extra references after the final marker forward.
        holder.clear()
    return package, contribution
