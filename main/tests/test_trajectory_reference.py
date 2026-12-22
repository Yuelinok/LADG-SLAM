import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import evo
import numpy as np
import torch
from evo.core import metrics, sync
from evo.core.metrics import PoseRelation
from evo.core.trajectory import PoseTrajectory3D
from scipy.spatial.transform import Rotation

from main.evaluation.trajectory_reference import (TrajectoryReference, from_config, checkpoint_errors,
                                       evaluate_trajectory)
from utils.terminal_summary import append_terminal_summary


def poses():
    result=np.repeat(np.eye(4)[None],5,axis=0)
    result[:,:3,3]=[[0,0,0],[1,0,0],[2,1,0],[2,2,1],[3,3,2]]
    result[:,:3,:3]=Rotation.from_euler('z',[.2,.25,.3,.5,.7]).as_matrix()
    return result


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'reference.tum'
        self.gt=poses();self.stamps=1e9+np.arange(5)*.1
        rows=np.column_stack((self.stamps,self.gt[:,:3,3],Rotation.from_matrix(self.gt[:,:3,:3]).as_quat()))
        np.savetxt(self.path,rows,fmt='%.10f')

    def test_imu_reference_is_converted_with_inverse_camera_extrinsic(self):
        extrinsic=np.eye(4);extrinsic[:3,:3]=Rotation.from_euler('x',.7).as_matrix();extrinsic[:3,3]=[.3,-.2,1.]
        reference=TrajectoryReference(self.path,'imu',extrinsic,max_time_diff=.01)
        np.testing.assert_allclose(reference.poses,self.gt@np.linalg.inv(extrinsic),atol=1e-9)
        self.assertIsNone(reference.match(self.stamps[0]+.04))
        self.assertEqual(reference.match(self.stamps[0]+.001)[0],0)
        self.assertFalse(reference.poses.flags.writeable)

    def test_missing_calibration_and_bad_reference_are_rejected(self):
        cfg={'Results':{'trajectory_reference_path':str(self.path),'trajectory_reference_sensor':'imu'}}
        with self.assertRaisesRegex(ValueError,'calibrated'):
            from_config(cfg,SimpleNamespace(oxts_cam_from_imu=np.eye(4),oxts_cam_from_imu_calibrated=False))
        rows=np.loadtxt(self.path);rows[1,0]=rows[0,0];np.savetxt(self.path,rows)
        with self.assertRaisesRegex(ValueError,'increasing'):TrajectoryReference(self.path)

    def test_sim3_scale_cannot_hide_error_in_se3_or_unscaled_rpe(self):
        reference=TrajectoryReference(self.path)
        est=self.gt.copy();est[:,:3,3]*=2
        stats,ids,_,_=evaluate_trajectory(reference,est,self.stamps,list(range(5)))
        self.assertEqual(ids,list(range(5)))
        self.assertLess(stats['sim3']['ate_rmse_m'],1e-8)
        self.assertAlmostEqual(stats['sim3']['scale'],.5)
        self.assertGreater(stats['se3']['ate_rmse_m'],1.)
        self.assertGreater(stats['rpe']['translation_rmse_m'],1.)
        self.assertEqual(stats['rpe']['min_frame_gap'],1)

    def test_rigid_gauge_and_duplicate_timestamp_association(self):
        reference=TrajectoryReference(self.path)
        transform=np.eye(4);transform[:3,:3]=Rotation.from_euler('z',.8).as_matrix();transform[:3,3]=[5,2,-3]
        est=transform@self.gt
        stats,_,_,_=evaluate_trajectory(reference,est,self.stamps,list(range(5)))
        self.assertLess(stats['se3']['ate_rmse_m'],1e-8)
        self.assertLess(stats['rpe']['translation_rmse_m'],1e-8)
        stats,_,_,_=evaluate_trajectory(reference,[est[0],est[0]],[self.stamps[0]]*2,[0,1])
        self.assertEqual(stats['matched_frames'],1)
        self.assertEqual(stats['dropped_frame_ids'],[1])
        self.assertIsNone(stats['se3']['ate_rmse_m'])

    def test_checkpoint_reference_is_fixed_and_does_not_change_pose(self):
        def camera(i):
            w2c=np.linalg.inv(self.gt[i])
            return SimpleNamespace(uid=i,timestamp=self.stamps[i],R=torch.tensor(w2c[:3,:3]),T=torch.tensor(w2c[:3,3]))
        owner=SimpleNamespace(config={'Results':{'trajectory_reference_path':str(self.path)}},
                              dataset=None,cameras={0:camera(0)})
        view=camera(1);before=view.T.clone()
        meta,a=checkpoint_errors(owner,view,np.linalg.inv(self.gt[1]))
        perturbed=np.linalg.inv(self.gt[1]);perturbed[0,3]+=.1
        _,b=checkpoint_errors(owner,view,perturbed)
        self.assertLess(a['reference_translation_error_m'],1e-8)
        self.assertAlmostEqual(b['reference_translation_error_m'],.1)
        self.assertEqual(meta['alignment'],'fixed_initial_camera_se3')
        self.assertTrue(torch.equal(view.T,before))
        self.assertEqual(owner.cameras[0].timestamp,self.stamps[0])

    def test_external_eval_replaces_placeholder_reference_only_in_output(self):
        source=Path(__file__).resolve().parents[2]/'utils/eval_utils.py'
        methods=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)
                 and n.name in {'eval_ate','_eval_reference_ate'}]
        scope=dict(np=np,Path=Path,json=json,Log=Mock(),wandb=Mock())
        exec(compile(ast.Module(body=methods,type_ignores=[]),str(source),'exec'),scope)
        views={}
        for i,p in enumerate(self.gt):
            w2c=np.linalg.inv(p)
            views[i]=SimpleNamespace(uid=i,timestamp=self.stamps[i],R=torch.tensor(w2c[:3,:3]),
                                     T=torch.tensor(w2c[:3,3]),R_gt=torch.eye(3),T_gt=torch.zeros(3))
        cfg={'Results':{'trajectory_reference_path':str(self.path),'trajectory_reference_correct_scale':True}}
        result=scope['eval_ate'](views,list(views),self.temp.name,0,True,config=cfg,dataset=None)
        self.assertLess(result,1e-8)
        out=json.loads((Path(self.temp.name)/'plot/trj_final.json').read_text())
        np.testing.assert_allclose(out['trj_gt'],self.gt,atol=1e-9)
        for view in views.values():self.assertTrue(torch.equal(view.T_gt,torch.zeros(3)))

    def test_final_terminal_summary_scores_keyframes_and_full_trajectory(self):
        source = Path(__file__).resolve().parents[2] / 'utils/eval_utils.py'
        names = {'_rotation_matrix_to_quaternion_xyzw', '_tum_trajectory_lines',
                 '_trajectory_ape_fields', 'append_final_trajectory_accuracy'}
        methods = [node for node in ast.parse(source.read_text()).body
                   if isinstance(node, ast.FunctionDef) and node.name in names]
        scope = dict(np=np, evo=evo, metrics=metrics, sync=sync, PoseRelation=PoseRelation,
                     PoseTrajectory3D=PoseTrajectory3D, append_terminal_summary=append_terminal_summary)
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), 'exec'), scope)
        frames = {}
        for uid, pose in enumerate(self.gt):
            estimate = pose.copy()
            estimate[:3, 3] = 2 * pose[:3, 3] + [1, -2, 3]
            w2c = np.linalg.inv(estimate)
            frames[uid] = SimpleNamespace(uid=uid, timestamp=self.stamps[uid],
                                         R=torch.tensor(w2c[:3, :3]), T=torch.tensor(w2c[:3, 3]))
        cfg = {'Results': {'trajectory_reference_path': str(self.path),
                           'trajectory_reference_max_time_diff': .1,
                           'trajectory_reference_correct_scale': True}}

        scope['append_final_trajectory_accuracy'](frames, [0, 2, 4], self.temp.name, cfg, None)

        text = (Path(self.temp.name) / 'terminal_summary.txt').read_text()
        self.assertIn(f'gt_path={self.path}', text)
        self.assertIn('alignment=sim3', text)
        self.assertIn('max_time_diff_s=0.1', text)
        self.assertIn('keyframes matched=3/3 ate_rmse_m=0.000000', text)
        self.assertIn('all_frames matched=5/5 ate_rmse_m=0.000000', text)
        self.assertEqual(text.count('scale=0.500000000'), 2)
        self.assertFalse((Path(self.temp.name) / 'plot').exists())


if __name__=='__main__':unittest.main()
