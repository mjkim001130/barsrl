// Offline check of osc.hpp: reads cases from stdin, prints joint torques.
// One case per line, whitespace separated:
//   J(42, row-major 6x7)  M(49, row-major)  q(7)  dq(7)  p(3)  R(9 row-major)  p_cmd(3)  R_cmd(9)  R_task(9)
//   delta(6)  wrench(6)  q_null(7)  f_meas(3)  kp(6)  zeta  force_sel(6)  force_gain  null_kp  null_zeta
//   joint_damping  feedback
// The target is set from (p_cmd, R_cmd) = the ee pose when the command arrived, then the torque is computed at
// (p, R, q, dq): exactly Isaac's set_command / compute split.
// Used by bars/real/testing/check_osc.py, which feeds the same cases to Isaac Lab's OperationalSpaceController.
#include <iostream>
#include <vector>

#include "osc.hpp"

using namespace bars;

int main() {
  std::cout.precision(12);
  std::vector<double> v;
  double x;
  const int n = 42 + 49 + 7 + 7 + 3 + 9 + 3 + 9 + 9 + 6 + 6 + 7 + 3 + 6 + 1 + 6 + 1 + 1 + 1 + 1 + 1;
  while (true) {
    v.clear();
    for (int i = 0; i < n && std::cin >> x; ++i) v.push_back(x);
    if (static_cast<int>(v.size()) < n) break;
    int k = 0;
    auto take = [&](int m) {
      std::vector<double> o(v.begin() + k, v.begin() + k + m);
      k += m;
      return o;
    };
    Jac J;
    auto a = take(42);
    for (int r = 0; r < 6; ++r)
      for (int c = 0; c < 7; ++c) J(r, c) = a[7 * r + c];
    Mat7 M;
    a = take(49);
    for (int r = 0; r < 7; ++r)
      for (int c = 0; c < 7; ++c) M(r, c) = a[7 * r + c];
    auto vec = [&](int m) {
      auto o = take(m);
      return Eigen::VectorXd(Eigen::Map<Eigen::VectorXd>(o.data(), m));
    };
    auto mat3 = [&]() {
      auto o = take(9);
      Mat3 R;
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) R(r, c) = o[3 * r + c];
      return R;
    };
    Vec7 q = vec(7), dq = vec(7);
    Vec3 p = vec(3);
    Mat3 R = mat3();
    Vec3 pc = vec(3);
    Mat3 Rc = mat3();
    Mat3 Rt = mat3();
    Vec6 delta = vec(6), wrench = vec(6);
    Vec7 qn = vec(7);
    Vec3 fm = vec(3);
    OscParams P;
    P.kp = vec(6);
    P.damping_ratio = take(1)[0];
    P.force_sel = vec(6);
    P.force_gain = take(1)[0];
    P.null_kp = take(1)[0];
    P.null_zeta = take(1)[0];
    P.joint_damping = take(1)[0];
    P.feedback = take(1)[0] > 0.5 ? FeedbackMode::kEstimated : FeedbackMode::kZero;
    OscTarget t;
    t.q_null = qn;
    set_command(t, pc, Rc, Rt, delta, wrench);
    Vec7 tau = compute(P, t, J, M, q, dq, p, R, fm);
    for (int i = 0; i < 7; ++i) std::cout << tau[i] << (i < 6 ? " " : "\n");
  }
  return 0;
}
