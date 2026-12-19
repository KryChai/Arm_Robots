"""No hardware: focus quality, owner-thread dispatch, cancellation and fresh frames."""
import threading
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np
import camera_autofocus as focus
import test_robot_esd_visual_assembly as baseline

module = baseline.task_module
ibvs = module.ibvs
trigger_autofocus = ibvs.trigger_autofocus
SETTINGS = dict(timeout_s=1., min_wait_s=.2, stable_frames=3, stable_ratio=.05)


class FocusQualityTests(unittest.TestCase):
    def run_focus(self, scores, setter=None):
        clock = [0.]
        values = iter(scores)
        last = [scores[-1]]
        camera = Mock()
        camera.read.return_value = (True, object())
        camera.set.side_effect = setter or (lambda *args: True)
        def score(frame):
            last[0] = next(values, last[0])
            return last[0]
        with patch.object(focus.time, "monotonic", side_effect=lambda: clock[0]), \
                patch.object(focus.time, "sleep", side_effect=lambda seconds: clock.__setitem__(0, clock[0]+.05)), \
                patch.object(focus, "sharpness", side_effect=score):
            result = focus.focus_capture(camera, SETTINGS)
        self.assertEqual(camera.set.call_args.args, (ibvs.cv2.CAP_PROP_AUTOFOCUS, 0))
        return result

    def test_blurred_plateau_is_not_success(self):
        result = self.run_focus([100.,60.,60.,60.])
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["peak"],100.)

    def test_sweep_recovers_then_locks(self):
        result = self.run_focus([100.,40.,80.,120.,120.,120.,120.,120.])
        self.assertEqual(result["status"],"stable")
        self.assertEqual(result["score"],120.)

    def test_already_sharp_without_visible_lens_motion_is_usable(self):
        self.assertEqual(self.run_focus([100.]*20)["status"],"stable")

    def test_disabling_af_that_resets_focus_is_detected(self):
        result = self.run_focus([100.]*6+[40.]*20)
        self.assertEqual(result["status"],"failed")

    def test_unsupported_property_is_not_claimed_as_refocus_success(self):
        result = self.run_focus([100.]*20, setter=lambda *args: False)
        self.assertEqual(result["status"],"unsupported")

    def test_enable_ack_without_disable_ack_fails(self):
        result = self.run_focus([100.]*20, setter=lambda prop,value: value==1)
        self.assertEqual(result["status"],"failed")

    def test_capture_failure_and_cancellation_still_request_af_off(self):
        camera=Mock();camera.read.return_value=(False,None)
        for cancelled in (lambda:False,lambda:True):
            result=focus.focus_capture(camera,SETTINGS,cancelled=cancelled)
            self.assertEqual(result["status"],"failed")
            self.assertEqual(camera.set.call_args.args,(ibvs.cv2.CAP_PROP_AUTOFOCUS,0))


class FocusDispatchTests(unittest.TestCase):
    def test_requests_execute_on_capture_thread_and_next_photo_is_fresh(self):
        frame=np.ones((24,32,3),dtype=np.uint8)
        accesses=[]
        class Capture:
            def isOpened(self): return True
            def set(self,*args): accesses.append(threading.get_ident());return True
            def read(self):
                accesses.append(threading.get_ident());time.sleep(.002);return True,frame
            def release(self): accesses.append(threading.get_ident())
        preview=module.CameraPreview()
        def perform(capture,settings,**kwargs):
            capture.set(ibvs.cv2.CAP_PROP_AUTOFOCUS,1)
            capture.read()
            capture.set(ibvs.cv2.CAP_PROP_AUTOFOCUS,0)
            return dict(status="stable",score=100.,enable_ack=True,lock_ack=True)
        with patch.object(ibvs.cv2,"VideoCapture",return_value=Capture()), \
                patch.object(ibvs,"CAM_WIDTH",32),patch.object(ibvs,"CAM_HEIGHT",24), \
                patch.object(preview,"_display"),patch.object(focus,"focus_capture",side_effect=perform):
            try:
                self.assertTrue(preview.start())
                result=preview.autofocus(SETTINGS)
                sequence=preview._last_read_sequence
                self.assertEqual(result["status"],"stable")
                self.assertTrue(preview.read()[0])
                self.assertGreater(preview._sequence,sequence)
                self.assertTrue(all(owner==preview._thread.ident for owner in accesses))
                self.assertNotEqual(preview._thread.ident,threading.get_ident())
            finally:
                preview.release()

    def test_shutdown_unblocks_focus_waiter(self):
        preview=module.CameraPreview();preview._opened=True
        result=[]
        waiter=threading.Thread(target=lambda: result.append(preview.autofocus(SETTINGS)))
        waiter.start()
        deadline=time.monotonic()+1
        while preview._focus_request is None and time.monotonic()<deadline:
            time.sleep(.001)
        preview.release();waiter.join(timeout=1)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(result[0]["status"],"failed")

    def test_force_bypasses_success_cache_and_failures_are_not_cached(self):
        camera=Mock();camera.isOpened.return_value=True
        stable=dict(status="stable",score=100.,enable_ack=True,lock_ack=True)
        with patch.object(ibvs,"AUTOFOCUS_CONTINUOUS",False), \
                patch.object(ibvs,"_focus_camera",None),patch.object(ibvs,"_focus_at",None), \
                patch.object(ibvs,"_focus_result",None), \
                patch.object(focus,"focus_capture",return_value=stable) as operation:
            ibvs.trigger_autofocus(camera,force=True)
            ibvs.trigger_autofocus(camera)
            self.assertEqual(operation.call_count,1)
            ibvs.trigger_autofocus(camera,force=True)
            self.assertEqual(operation.call_count,2)
            operation.return_value=dict(status="failed",reason="blur")
            self.assertIsNone(ibvs.trigger_autofocus(camera,force=True,required=True))
            self.assertIsNone(ibvs.trigger_autofocus(camera,required=True))
            self.assertEqual(operation.call_count,4)


class CriticalFocusNodesTests(baseline._RobotFixture):
    def test_photo_height_focus_is_after_arrival_and_before_measurement(self):
        self.joints=list(module.PHOTO_JOINT_ANGLES)
        events=[]
        self._patch(ibvs,"trigger_autofocus",side_effect=lambda **kw: events.append(("focus",kw)))
        self._patch(self.task,"_photo_coarse_align",side_effect=lambda *args: events.append(("measure",None)))
        self.assertTrue(self.task.coarse_align_at_photo())
        self.assertEqual([event[0] for event in events],["focus","measure"])
        self.assertEqual(events[0][1],dict(force=True,required=True))

    def test_descended_handoff_requests_focus_before_detector(self):
        self.task._photo_cycle_active=True
        self.detect.return_value = None
        self.assertFalse(self.task.move_to_assembly_position())
        self.assertEqual(self.capture.call_args.kwargs,dict(prefix="HANDOFF",autofocus=True))
        baseline.fake_sdk.cr_move_joint.assert_not_called()

    def test_required_focus_failure_continues_photo_coarse_alignment(self):
        self.joints=list(module.PHOTO_JOINT_ANGLES)
        self._patch(ibvs,"trigger_autofocus",side_effect=trigger_autofocus)
        self._patch(focus,"focus_capture",return_value=dict(status="failed",reason="unstable",score=178.5))
        measurement=self._patch(self.task,"_photo_coarse_align")
        self.assertTrue(self.task.coarse_align_at_photo())
        measurement.assert_called_once()
        baseline.fake_sdk.cr_move_joint.assert_not_called()


class ContinuousFocusTests(unittest.TestCase):
    def operation(self, scores, *, cancelled=lambda: False, enabled_ack=None):
        clock=[0.]
        samples=iter(scores)
        camera=Mock()
        camera.set.return_value=True
        camera.read.return_value=(True,object())
        settings={**SETTINGS,"continuous":True}
        if enabled_ack is not None:
            settings["enabled_ack"]=enabled_ack
        with patch.object(focus.time,"monotonic",side_effect=lambda:clock[0]), \
                patch.object(focus.time,"sleep",side_effect=lambda seconds:clock.__setitem__(0,clock[0]+.05)), \
                patch.object(focus,"sharpness",side_effect=lambda frame: next(samples,scores[-1])):
            result=focus.focus_capture(camera,settings,cancelled=cancelled)
        self.assertTrue(all(call.args==(ibvs.cv2.CAP_PROP_AUTOFOCUS,1) for call in camera.set.call_args_list))
        return result,camera

    def test_continuous_sweep_never_disables_focus(self):
        result,camera=self.operation([100.,40.,80.,120.,120.,120.,120.])
        self.assertEqual(result["status"],"stable")
        self.assertEqual(result["mode"],"continuous")
        self.assertIsNone(result["lock_ack"])
        self.assertEqual(camera.set.call_count,1)

    def test_unstable_timeout_keeps_af_enabled_and_reports_scores(self):
        result,_=self.operation([100.,60.,60.,60.])
        self.assertEqual(result["status"],"failed")
        self.assertEqual(result["score"],60.)
        self.assertEqual(result["peak"],100.)
        self.assertGreater(result["samples"],3)

    def test_cancellation_never_sends_disable(self):
        result,_=self.operation([100.],cancelled=lambda:True)
        self.assertEqual(result["status"],"failed")

    def test_owner_startup_ack_avoids_resetting_af(self):
        result,camera=self.operation([100.]*20,enabled_ack=True)
        self.assertEqual(result["status"],"stable")
        camera.set.assert_not_called()

    def test_unconfirmed_startup_property_is_explicit(self):
        result,camera=self.operation([100.]*20,enabled_ack=False)
        self.assertEqual(result["status"],"unsupported")
        camera.set.assert_not_called()

    def test_real_owner_only_enables_af_once_across_two_key_nodes(self):
        frame=((np.indices((24,32)).sum(axis=0)%2)*255).astype(np.uint8)
        frame=np.repeat(frame[:,:,None],3,axis=2)
        calls=[]
        class Capture:
            def isOpened(self): return True
            def set(self,prop,value): calls.append((prop,value,threading.get_ident()));return True
            def read(self): time.sleep(.002);return True,frame
            def release(self): pass
        preview=module.CameraPreview()
        settings={**SETTINGS,"continuous":True,"min_wait_s":.04}
        with patch.object(ibvs.cv2,"VideoCapture",return_value=Capture()), \
                patch.object(ibvs,"CAM_WIDTH",32),patch.object(ibvs,"CAM_HEIGHT",24), \
                patch.object(ibvs,"AUTOFOCUS_CONTINUOUS",True),patch.object(preview,"_display"):
            try:
                self.assertTrue(preview.start())
                for index in range(2):
                    self.assertEqual(preview.autofocus(settings)["status"],"stable")
                    self.assertTrue(preview.read()[0])
                af=[entry for entry in calls if entry[0]==ibvs.cv2.CAP_PROP_AUTOFOCUS]
                self.assertEqual([(prop,value) for prop,value,_ in af],[(ibvs.cv2.CAP_PROP_AUTOFOCUS,1)])
                self.assertTrue(all(owner==preview._thread.ident for _,_,owner in af))
            finally:
                preview.release()


if __name__=="__main__":
    unittest.main()
