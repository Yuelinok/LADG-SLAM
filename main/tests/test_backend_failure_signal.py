"""Run the real worker and frontend event loops at their CPU IPC boundaries."""
import ast
from contextlib import nullcontext
import multiprocessing as mp
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock
import time
import traceback
import unittest
import torch

from main.runtime.backend_health import ensure_backend_alive


def method(path, cls_name, scope, name='run'):
    cls=next(n for n in ast.parse(Path(path).read_text()).body if isinstance(n,ast.ClassDef) and n.name==cls_name)
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
    scope.setdefault('__name__', str(Path(path).with_suffix('')).replace('/', '.'))
    scope.setdefault('__package__', scope['__name__'].rpartition('.')[0])
    exec(compile(ast.Module(body=[node],type_ignores=[]),path,'exec'),scope)
    return scope[name]


def frontend_fixture(outgoing=None, process=None):
    class Dataset:
        fx=fy=cx=cy=1.;width=height=1
        def __len__(self):return 2762
    timer=Mock();timer.due.return_value=False
    owner=SimpleNamespace(config={}, save_dir=None, _stage_timer=timer,
        _memory_pressure_reclaimer=Mock(),dataset=Dataset(),device='cpu',
        q_vis2main=Queue(),pause=False,frontend_queue=outgoing if outgoing is not None else Queue(),
        _backend_process=process,_finish_progress=Mock(),_report_pipeline_timing=Mock(),
        requested_init=False,requested_keyframe=0,requested_extra_mapping=0,
        requested_nonkeyframe_mapping=1,_pending_nonkeyframe_mapping_wait_start_frame=2677,
        _pending_nonkeyframe_mapping_wait_start_time=0.,
        _last_pending_nonkeyframe_mapping_wait_log_time=0.,_print_progress=Mock())
    scope=dict(torch=SimpleNamespace(cuda=SimpleNamespace(Event=Mock())),
        Log=Mock(),stage=lambda *a,**kw:nullcontext(),getProjectionMatrix2=lambda **kw:torch.eye(4))
    return owner,scope


class BackendFailureTests(unittest.TestCase):
    def test_worker_exception_reaches_frontend_as_failure(self):
        outgoing=Queue();incoming=Queue();incoming.put(['keyframe'])
        backend=SimpleNamespace(_stage_timer=Mock(),_enable_chunk_memory_history=Mock(),
            params=SimpleNamespace(seed=1),config={},backend_queue=incoming,frontend_queue=outgoing,
            _handle_command=Mock(side_effect=ValueError('bad camera rotation')),
            _report_pipeline_timing=Mock(),_clear_queue=Mock())
        scope=dict(torch=SimpleNamespace(manual_seed=Mock(),cuda=SimpleNamespace(is_available=lambda:False)),
            Log=Mock(),stage=lambda *a,**kw:nullcontext(),traceback=traceback,chunk_cache_enabled=lambda c:False)
        run=method('main/mapping/backend.py','MappingBackend',scope)
        with self.assertRaisesRegex(ValueError,'bad camera rotation'):run(backend)
        self.assertEqual(outgoing.qsize(),1)
        # A queued Python traceback wins over the generic process-death report.
        process=SimpleNamespace(is_alive=Mock(return_value=False),pid=42210,exitcode=1)
        frontend,scope=frontend_fixture(outgoing,process)
        run=method('utils/slam_frontend.py','FrontEnd',scope,name='_run_main')
        with self.assertRaisesRegex(RuntimeError,'bad camera rotation'):run(frontend)
        process.is_alive.assert_not_called()
        frontend._finish_progress.assert_called_once_with(0,2762,status='failed')
        frontend._report_pipeline_timing.assert_called_once_with(0,final=True)

    def test_dead_worker_without_error_packet_fails_instead_of_waiting(self):
        for exitcode,paused in ((code,paused) for code in (-9,-11,1,0) for paused in (False,True)):
            with self.subTest(exitcode=exitcode,paused=paused):
                process=SimpleNamespace(is_alive=Mock(return_value=False),pid=42210,exitcode=exitcode)
                frontend,scope=frontend_fixture(process=process)
                frontend.pause=paused
                scope['time']=SimpleNamespace(sleep=Mock(side_effect=AssertionError('must not wait')))
                run=method('utils/slam_frontend.py','FrontEnd',scope,name='_run_main')
                with self.assertRaises(RuntimeError) as caught:run(frontend)
                message=str(caught.exception)
                for field in ('pid=42210','exitcode='+str(exitcode),'frame=0',
                              'pending_init=False','pending_keyframe=0',
                              'pending_nonkeyframe_mapping=1','pending_extra_mapping=0',
                              'pending_nonkeyframe_frame=2677'):
                    self.assertIn(field,message)
                scope['time'].sleep.assert_not_called()
                self.assertEqual(frontend.requested_nonkeyframe_mapping,1)
                frontend._finish_progress.assert_called_once_with(0,2762,status='failed')
                frontend._report_pipeline_timing.assert_called_once_with(0,final=True)

    def test_queued_backend_error_is_consumed_even_when_ui_pauses(self):
        for already_paused in (False,True):
            with self.subTest(already_paused=already_paused):
                outgoing=Queue();outgoing.put(['backend_error','original worker traceback'])
                process=SimpleNamespace(is_alive=Mock(return_value=False),pid=42210,exitcode=1)
                frontend,scope=frontend_fixture(outgoing,process)
                frontend.pause=already_paused
                frontend.backend_queue=Queue()
                if not already_paused:
                    frontend.q_vis2main.put(SimpleNamespace(flag_pause=True))
                run=method('utils/slam_frontend.py','FrontEnd',scope,name='_run_main')
                with self.assertRaisesRegex(RuntimeError,'original worker traceback'):run(frontend)
                process.is_alive.assert_not_called()

    def test_other_pending_waits_and_empty_queue_also_detect_worker_exit(self):
        for pending in ('requested_init','requested_keyframe','requested_extra_mapping',None):
            with self.subTest(pending=pending):
                process=SimpleNamespace(is_alive=Mock(return_value=False),pid=42210,exitcode=-9)
                frontend,scope=frontend_fixture(process=process)
                frontend.requested_nonkeyframe_mapping=0
                if pending is not None:setattr(frontend,pending,1)
                run=method('utils/slam_frontend.py','FrontEnd',scope,name='_run_main')
                with self.assertRaisesRegex(RuntimeError,'exitcode=-9'):run(frontend)

    def test_killed_real_worker_is_detected_before_frontend_waits(self):
        process=mp.get_context('spawn').Process(target=time.sleep,args=(30,))
        process.start()
        try:
            pid=process.pid
            process.kill()
            process.join(timeout=5)
            self.assertFalse(process.is_alive())
            self.assertEqual(process.exitcode,-9)
            frontend,scope=frontend_fixture(process=process)
            scope['time']=SimpleNamespace(sleep=Mock(side_effect=AssertionError('must not wait')))
            run=method('utils/slam_frontend.py','FrontEnd',scope,name='_run_main')
            with self.assertRaises(RuntimeError) as caught:run(frontend)
            self.assertIn('pid='+str(pid),str(caught.exception))
            self.assertIn('exitcode=-9',str(caught.exception))
            self.assertIn('pending_nonkeyframe_mapping=1',str(caught.exception))
            scope['time'].sleep.assert_not_called()
            self.assertEqual(frontend.requested_nonkeyframe_mapping,1)
        finally:
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            process.close()

    def test_live_worker_keeps_waiting_without_a_new_timeout_or_dropped_frame(self):
        class WaitObserved(Exception):pass
        process=SimpleNamespace(is_alive=Mock(return_value=True),pid=42210,exitcode=None)
        frontend,scope=frontend_fixture(process=process)
        # Simulate the same >78 minute wait; only actual worker exit is fatal.
        scope['time']=SimpleNamespace(time=lambda:5000.,sleep=Mock(side_effect=WaitObserved))
        run=method('utils/slam_frontend.py','FrontEnd',scope,name='_run_main')
        with self.assertRaises(WaitObserved):run(frontend)
        process.is_alive.assert_called_once_with()
        scope['time'].sleep.assert_called_once_with(.01)
        self.assertEqual(frontend.requested_nonkeyframe_mapping,1)
        frontend._finish_progress.assert_not_called()

    def test_standalone_frontend_without_owned_process_is_unchanged(self):
        ensure_backend_alive(SimpleNamespace(),2678)


if __name__=='__main__':unittest.main()
