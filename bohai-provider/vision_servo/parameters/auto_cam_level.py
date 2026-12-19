"""自动调平参数；真机必须提供实测 JSON，示例值不能驱动硬件。"""
BBOX_EXPANSION_FRACTION = .10
PERCEPTION_VERSION = "backend-ellipse-area-v2-roi10"
CONTROL = dict(gain=.5, damping_ratio=.03, max_step_deg=.5, probe_deg=.3,
               max_excursion_deg=12., max_travel_deg=60., arrival_deg=.03,
               position_mm=.1, max_age_s=90., min_singular=.01,
               max_condition=200., beta=.3, stable_frames=3,
               max_iterations=100, max_non_improving=12, online=True)
CONTROL_GATES = dict(noise_norm=.4, stable_spread=.35, return_error=.5,
                     calibration_residual=.5, noise_sigmas=3., min_probe_signal=.05,
                     min_update_motion_deg=.0001, min_update_signal=.01,
                     max_relative_update=.3, max_reference_change=1., improvement_ratio=.999)
VIRTUAL_INITIAL_TILT_DEG = [6., -4.]  # 仅仿真：在观察位施加真实 SO(3) 扰动。
XY_PROBE_MM = .5
MEASUREMENT_SAMPLES = 3
SETTLE_S = .2
# 调平后的圆环 XY 在线辨识；远端大步继续控制，但超出局部范围的运动对不学习。
XY_LEARNING = dict(mode='online',forgetting=.99,initial_covariance=25.,
                   min_motion_mm=.05,max_pair_motion_mm=1.2,min_pixel_motion_px=2.)
# 围绕标定档位搜索；位移阈值用于保护原有标定和 UV 参考。
FOCUS_LEARNING = dict(search_radius=24, coarse_step=8, fine_step=2, samples=3,
                      settle_s=.2, min_gain=.05, max_shift_px=1.)
FOCUS_LIVE_VIEW = True  # 真机对焦时显示实时图像、档位、清晰度和评分区域。
