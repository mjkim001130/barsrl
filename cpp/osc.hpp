// Hybrid operational-space controller, written to match Isaac Lab's OperationalSpaceController exactly as the
// BARS sim uses it (bars/sim/env_cfg.py `_osc`, bars/sim/mdp/actions.py `PostureOSCAction`):
//
//   target_types           = ["pose_rel", "wrench_abs"],  impedance_mode = "fixed"
//   inertial decoupling    = on, PARTIAL (translation and rotation blocks inverted separately)
//   gravity compensation   = off (the real Franka adds gravity itself; the sim has gravity off)
//   force axes             = selection vector in the TASK frame (one force axis), motion axes = the other five
//   contact_wrench_stiffness = 0.1 on the force axis (closed loop on the measured force, see FeedbackMode)
//   null space             = "position", Moore-Penrose projector, tau_null = N M (kp (q0 - q) - kd dq)
//   + joint viscous damping (the sim arm actuators carry damping 5 N m s/rad)
//
// Everything is expressed in the arm's own base frame O. The sim works in the bench root frame, but the root and
// each base differ by a constant transform, and every target here is relative (pose_rel) or given in the task
// frame, so the torques are identical.
//
// Pure Eigen, no libfranka: the same header is used by the robot server and by the offline test (osc_test.cpp)
// that compares it against Isaac Lab's own code.
#pragma once
#include <Eigen/Dense>
#include <array>
#include <cmath>

namespace bars {

using Vec3 = Eigen::Vector3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Vec7 = Eigen::Matrix<double, 7, 1>;
using Mat3 = Eigen::Matrix3d;
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat7 = Eigen::Matrix<double, 7, 7>;
using Jac = Eigen::Matrix<double, 6, 7>;

enum class FeedbackMode : int {
  kZero = 0,       // measured force = 0  -> command = (1 + kf) * F_des.  Sim equivalent when the ee body has no collider.
  kEstimated = 1,  // measured force = Franka's estimate at the ee (base frame), sign-corrected by the caller
};

struct OscParams {
  Vec6 kp = (Vec6() << 300, 300, 300, 80, 80, 80).finished();  // task-frame stiffness (before selection)
  double damping_ratio = 1.0;
  Vec6 force_sel = (Vec6() << 0, 1, 0, 0, 0, 0).finished();  // task-frame force axes (1 = force), torque part unused
  double force_gain = 0.1;                                     // contact_wrench_stiffness on the force axes
  double null_kp = 10.0, null_zeta = 1.0;
  double joint_damping = 5.0;
  FeedbackMode feedback = FeedbackMode::kZero;
};

// Desired pose, held between 30 Hz policy commands (Isaac: set_command at process_actions, compute every substep)
struct OscTarget {
  Vec3 p_des = Vec3::Zero();
  Mat3 R_des = Mat3::Identity();
  Vec6 wrench_des_b = Vec6::Zero();  // already rotated to the base frame (force part used)
  Mat3 R_task = Mat3::Identity();    // task frame orientation in the base frame at command time
  Vec7 q_null = Vec7::Zero();
  bool valid = false;
};

inline Mat3 skew(const Vec3& v) {
  Mat3 S;
  S << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return S;
}

// axis-angle (Isaac axis_angle_from_quat on q_err = q_des * q_cur^-1, w >= 0)
inline Vec3 rot_error(const Mat3& R_cur, const Mat3& R_des) {
  Eigen::Quaterniond q(R_des * R_cur.transpose());
  if (q.w() < 0) q.coeffs() *= -1.0;
  const Vec3 v(q.x(), q.y(), q.z());
  const double mag = v.norm();
  const double half = std::atan2(mag, q.w());
  const double angle = 2.0 * half;
  const double s = std::abs(angle) > 1e-6 ? std::sin(half) / angle : 0.5 - angle * angle / 48.0;
  return v / s;
}

// Isaac apply_delta_pose in the task frame, mapped back to the base frame:
//   p_des = p + R_task dp,   R_des = R_task * Rot(dr) * R_task^T * R
// `delta` and `wrench` are the PROCESSED action (already scaled), in the task frame.
inline void set_command(OscTarget& t, const Vec3& p_cur, const Mat3& R_cur, const Mat3& R_task, const Vec6& delta,
                        const Vec6& wrench_task) {
  t.R_task = R_task;
  t.p_des = p_cur + R_task * delta.head<3>();
  const Vec3 dr = delta.tail<3>();
  const double ang = dr.norm();
  Mat3 Rd = Mat3::Identity();
  if (ang > 1e-6) Rd = Eigen::AngleAxisd(ang, dr / ang).toRotationMatrix();
  t.R_des = R_task * Rd * R_task.transpose() * R_cur;
  t.wrench_des_b.head<3>() = R_task * wrench_task.head<3>();
  t.wrench_des_b.tail<3>() = R_task * wrench_task.tail<3>();  // moment part is never selected (force_sel[3:6] = 0)
  t.valid = true;
}

struct OscDebug {
  Vec6 pose_err = Vec6::Zero();
  Vec6 force_cmd_b = Vec6::Zero();
};

// One control tick. J = 6x7 ee Jacobian in the base frame (linear; angular), M = 7x7 mass matrix,
// v = J dq, f_meas_b = measured contact force on the ee (base frame) when feedback == kEstimated.
inline Vec7 compute(const OscParams& P, const OscTarget& t, const Jac& J, const Mat7& M, const Vec7& q,
                    const Vec7& dq, const Vec3& p, const Mat3& R, const Vec3& f_meas_b, OscDebug* dbg = nullptr) {
  Vec7 tau = Vec7::Zero();
  const Mat3& Rt = t.R_task;
  // selection matrices in the task frame -> base frame (block-wise rotation)
  Vec6 sel_m = Vec6::Ones() - P.force_sel;
  Mat6 Sm = Mat6::Zero(), Sf = Mat6::Zero(), Kp = Mat6::Zero(), Kd = Mat6::Zero(), Kf = Mat6::Zero();
  for (int b = 0; b < 2; ++b) {
    const Eigen::Vector3d sm = sel_m.segment<3>(3 * b), sf = P.force_sel.segment<3>(3 * b);
    const Eigen::Vector3d kp = P.kp.segment<3>(3 * b).cwiseProduct(sm);
    const Eigen::Vector3d kd = 2.0 * kp.cwiseSqrt() * P.damping_ratio;
    Sm.block<3, 3>(3 * b, 3 * b) = Rt * sm.asDiagonal() * Rt.transpose();
    Sf.block<3, 3>(3 * b, 3 * b) = Rt * sf.asDiagonal() * Rt.transpose();
    Kp.block<3, 3>(3 * b, 3 * b) = Rt * kp.asDiagonal() * Rt.transpose();
    Kd.block<3, 3>(3 * b, 3 * b) = Rt * kd.asDiagonal() * Rt.transpose();
    Kf.block<3, 3>(3 * b, 3 * b) = Rt * (sf * P.force_gain).asDiagonal() * Rt.transpose();
  }
  // motion part
  Vec6 e;
  e.head<3>() = t.p_des - p;
  e.tail<3>() = rot_error(R, t.R_des);
  const Vec6 v = J * dq;
  const Vec6 acc = Kp * e - Kd * v;
  const Mat7 Minv = M.inverse();
  Mat6 Lambda = Mat6::Zero();
  Lambda.block<3, 3>(0, 0) = (J.topRows<3>() * Minv * J.topRows<3>().transpose()).inverse();
  Lambda.block<3, 3>(3, 3) = (J.bottomRows<3>() * Minv * J.bottomRows<3>().transpose()).inverse();
  tau += J.transpose() * Sm * (Lambda * acc);
  // force part (Isaac: feedback only on the force components, moments open loop)
  Vec6 meas = t.wrench_des_b;
  meas.head<3>() = (P.feedback == FeedbackMode::kEstimated) ? f_meas_b : Vec3::Zero();
  const Vec6 fcmd = t.wrench_des_b + Kf * (t.wrench_des_b - meas);
  tau += J.transpose() * Sf * fcmd;
  // null space
  const Eigen::Matrix<double, 7, 6> Jpinv = J.completeOrthogonalDecomposition().pseudoInverse();
  const Mat7 N = Mat7::Identity() - J.transpose() * Jpinv.transpose();
  const double kd_null = 2.0 * std::sqrt(P.null_kp) * P.null_zeta;
  tau += N * M * (P.null_kp * (t.q_null - q) - kd_null * dq);
  // the sim's actuator damping
  tau -= P.joint_damping * dq;
  if (dbg) {
    dbg->pose_err = e;
    dbg->force_cmd_b = Sf * fcmd;
  }
  return tau;
}

// ee pose / Jacobian from the flange ones: ee = flange * F_T_ee
inline void ee_from_flange(const Eigen::Matrix4d& O_T_F, const Jac& J_F, const Eigen::Matrix4d& F_T_ee,
                           Eigen::Matrix4d& O_T_ee, Jac& J_ee) {
  O_T_ee = O_T_F * F_T_ee;
  const Vec3 r = O_T_ee.block<3, 1>(0, 3) - O_T_F.block<3, 1>(0, 3);
  J_ee = J_F;
  J_ee.topRows<3>() = J_F.topRows<3>() - skew(r) * J_F.bottomRows<3>();
}

}  // namespace bars
