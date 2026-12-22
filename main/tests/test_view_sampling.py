import ast
import random
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from main.mapping.mapping_config import MappingConfig
from main.mapping.view_sampling import choose_mapping_viewpoint_ids


# Exercise real dispatch/sampling methods without loading CUDA renderers.
def method(filename, class_name, name):
    path = Path(__file__).resolve().parents[1] / 'mapping' / filename
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == class_name)
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name == name)
    namespace = dict(choose_mapping_viewpoint_ids=choose_mapping_viewpoint_ids,
                     Log=Mock())
    module = ast.Module(body=[ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    ), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]

class ViewSamplingTests(unittest.TestCase):
    def sample(self, ids, **overrides):
        options = dict(
            steps=100, max_train_keyframes=100, force_recent_mapping=True,
            mapping_recent_keyframes=10, mapping_recent_iterations=30,
            rng=random.Random(0), use_history_window=True,
            history_window_keyframes=200,
        )
        options.update(overrides)
        return choose_mapping_viewpoint_ids(ids, **options)

    def test_window_preserves_recent_quota_and_total_steps(self):
        selected = self.sample(range(1000))
        self.assertEqual(len(selected), 100)
        self.assertTrue(set(selected) <= set(range(800, 1000)))
        counts = Counter(selected)
        for frame_idx in range(990, 1000):
            self.assertGreaterEqual(counts[frame_idx], 3)

    def test_nonkeyframes_are_bounded_unique_and_resampled(self):
        nonkeyframes = set(range(100)) - set(range(0, 100, 10))
        rng = random.Random(42)
        batches = []
        for _ in range(5):
            selected = self.sample(range(100), nonkeyframe_ids=nonkeyframes,
                                   nonkeyframe_sample_count=3, rng=rng)
            sampled = [uid for uid in selected if uid in nonkeyframes]
            self.assertEqual(len(selected), 100)
            self.assertEqual(len(sampled), 3)
            self.assertEqual(len(set(sampled)), 3)
            self.assertIn(90, selected)
            batches.append(frozenset(sampled))
        self.assertGreater(len(set(batches)), 1)

    def test_nonkeyframe_window_counts_actual_keyframes(self):
        selected = self.sample(range(100), nonkeyframe_ids=set(range(100)) - {0, 50, 90},
                               history_window_keyframes=2, nonkeyframe_sample_count=20)
        self.assertEqual(len(selected), 100)
        self.assertTrue(all(uid >= 50 for uid in selected))
        self.assertIn(50, selected)
        self.assertIn(90, selected)

    def test_nonkeyframe_limits_and_short_budget(self):
        for limit, steps, expected in [(0, 100, 0), (8, 100, 2), (8, 2, 1), (8, 0, 0)]:
            with self.subTest(limit=limit, steps=steps):
                selected = self.sample([0, 1, 2], nonkeyframe_ids=[1, 2],
                                       nonkeyframe_sample_count=limit, steps=steps)
                self.assertEqual(len(selected), steps)
                self.assertEqual(len(set(selected) & {1, 2}), expected)

    def test_nonkeyframe_config(self):
        self.assertEqual(MappingConfig.from_dict({}).nonkeyframe_sample_count, 3)
        params = MappingConfig.from_dict({'Backend': {'Mapping': {
            'use_nonkeyframe_mapping': True, 'nonkeyframe_sample_count': -2}}})
        self.assertTrue(params.use_nonkeyframe_mapping)
        self.assertEqual(params.nonkeyframe_sample_count, 0)

    def test_nonkeyframe_arrival_only_caches_and_acknowledges(self):
        path = Path(__file__).resolve().parents[1] / 'mapping' / 'backend.py'
        cls = next(n for n in ast.parse(path.read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == 'MappingBackend')
        node = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                    and n.name == '_handle_nonkeyframe_mapping')
        namespace = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
        owner = SimpleNamespace(config={}, viewpoints={}, current_window=[0],
            _refresh_history_view_residency=Mock(), _release_history_view_cache_blocks=Mock(),
            _maintain_training_quality_cache=Mock(),
            frontend_queue=SimpleNamespace(put=Mock()), map=Mock(), optimize_keyframe_poses=Mock())
        for uid in range(1, 10):
            namespace[node.name](owner, ['nonkeyframe', uid, SimpleNamespace(uid=uid), [0]])
        self.assertEqual(set(owner.viewpoints), set(range(1, 10)))
        self.assertTrue(all(v.is_mapping_nonkeyframe for v in owner.viewpoints.values()))
        self.assertEqual(owner.current_window, [0])
        owner.map.assert_not_called()
        owner.optimize_keyframe_poses.assert_not_called()
        self.assertEqual(owner.frontend_queue.put.call_count, 9)
        owner.frontend_queue.put.assert_called_with(['nonkeyframe_cached', 9])

    def test_window_counts_unique_keyframes_not_input_frame_distance(self):
        ids = list(range(0, 1000, 5))
        selected = self.sample(list(reversed(ids)) + ids[-10:],
                               history_window_keyframes=20)
        self.assertTrue(set(selected) <= set(ids[-20:]))
        self.assertIn(ids[-1], selected)

    def test_window_applies_without_forced_recent_sampling(self):
        selected = self.sample(range(1000), force_recent_mapping=False)
        self.assertTrue(set(selected) <= set(range(800, 1000)))

    def test_short_and_empty_history(self):
        self.assertEqual(len(self.sample([4, 9])), 100)
        self.assertEqual(set(self.sample([4, 9])), {4, 9})
        self.assertEqual(self.sample([]), [])
        self.assertEqual(self.sample(range(1000), steps=0), [])

    def test_disabled_window_preserves_original_random_sequence(self):
        options = dict(steps=100, max_train_keyframes=100,
                       force_recent_mapping=True, mapping_recent_keyframes=10,
                       mapping_recent_iterations=30)
        original = choose_mapping_viewpoint_ids(
            range(1000), rng=random.Random(0), **options)
        disabled = self.sample(range(1000), use_history_window=False,
                               history_window_keyframes=1)
        self.assertEqual(disabled, original)
        self.assertTrue(any(frame_idx < 800 for frame_idx in disabled))

    def test_config_defaults_and_explicit_switch(self):
        self.assertFalse(MappingConfig.from_dict({}).use_history_window)
        params = MappingConfig.from_dict({"Backend": {"Mapping": {
            "use_history_window": "false", "history_window_keyframes": 0,
        }}})
        self.assertFalse(params.use_history_window)
        self.assertEqual(params.history_window_keyframes, 1)
        params = MappingConfig.from_dict({"Backend": {"Mapping": {
            "use_history_window": "true", "history_window_keyframes": 200,
        }}})
        self.assertTrue(params.use_history_window)
        self.assertEqual(params.history_window_keyframes, 200)

    def test_mapper_separates_nonkeyframes_online_and_offline(self):
        choose = method("mapper.py", "GaussianMapper", "choose_viewpoints")
        views = {i: SimpleNamespace(uid=i, is_mapping_nonkeyframe=(i % 10 != 0))
                 for i in range(100)}
        for enabled in (False, True):
            mapper = SimpleNamespace(params=MappingConfig(
                use_nonkeyframe_mapping=enabled, nonkeyframe_sample_count=3,
                use_history_window=True, history_window_keyframes=2,
                force_recent_mapping=True), rng=random.Random(0))
            for window in (False, True):
                with self.subTest(enabled=enabled, window=window):
                    selected = choose(mapper, views, views.keys(), 100, window)
                    nonkeys = [v.uid for v in selected if v.is_mapping_nonkeyframe]
                    self.assertEqual(len(selected), 100)
                    self.assertEqual(len(nonkeys), 3 if enabled else 0)
                    if window:
                        self.assertTrue(all(v.uid >= 80 for v in selected))
                    self.assertEqual(len(views), 100)

    def test_offline_refinement_bypasses_window(self):
        choose = method("mapper.py", "GaussianMapper", "choose_viewpoints")
        refine = method("backend.py", "MappingBackend", "color_refinement")
        params = MappingConfig(use_history_window=True, history_window_keyframes=200,
                                   force_recent_mapping=True)
        views = {i: SimpleNamespace(uid=i) for i in range(1000)}
        mapper = SimpleNamespace(params=params, rng=random.Random(0))
        online = choose(mapper, views, views.keys(), 100)
        self.assertTrue(all(v.uid >= 800 for v in online))
        backend = SimpleNamespace(params=params, viewpoints=views, save_results=False,
                                  map=Mock())
        refine(backend)
        args, kwargs = backend.map.call_args
        self.assertFalse(kwargs["apply_history_window"])
        selected = choose(mapper, views, args[0], kwargs["steps"],
                          kwargs["apply_history_window"])
        self.assertTrue(any(v.uid < 800 for v in selected))
        self.assertEqual(len(views), 1000)

    def test_recent_and_global_mapping_are_mixed(self):
        selected = choose_mapping_viewpoint_ids(
            range(300),
            steps=100,
            max_train_keyframes=100,
            force_recent_mapping=True,
            mapping_recent_keyframes=10,
            mapping_recent_iterations=30,
            rng=random.Random(0),
        )
        counts = Counter(selected)
        self.assertEqual(len(selected), 100)
        self.assertIn(299, selected)
        for frame_idx in range(290, 300):
            self.assertGreaterEqual(counts[frame_idx], 3)
        self.assertTrue(any(frame_idx < 290 for frame_idx in selected))

    def test_newest_is_forced_when_global_pool_would_omit_it(self):
        selected = choose_mapping_viewpoint_ids(
            range(1000),
            steps=10,
            max_train_keyframes=2,
            force_recent_mapping=True,
            mapping_recent_keyframes=5,
            mapping_recent_iterations=1,
            rng=random.Random(4),
        )
        self.assertIn(999, selected)

    def test_disabled_policy_uses_only_global_sampling(self):
        selected = choose_mapping_viewpoint_ids(
            range(20),
            steps=10,
            max_train_keyframes=10,
            force_recent_mapping=False,
            mapping_recent_keyframes=5,
            mapping_recent_iterations=5,
            rng=random.Random(1),
        )
        self.assertEqual(len(selected), 10)


if __name__ == "__main__":
    unittest.main()
