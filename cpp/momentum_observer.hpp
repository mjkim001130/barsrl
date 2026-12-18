// Generalized momentum observer (De Luca & Mattone 2005; Haddadin, De Luca, Albu-Schaeffer 2017).
// Same equations and discretisation as bars/real/testing/momentum_observer.py; see that file for the derivation.
#pragma once
#include <Eigen/Dense>

template <int N>
struct MomentumObserver {
  using Vec = Eigen::Matrix<double, N, 1>;
  using Mat = Eigen::Matrix<double, N, N>;
  double K = 0.0;
  bool ready = false;
  Mat M_prev;
  Vec p0, I_beta, I_r, r = Vec::Zero();

  void set_cutoff(double hz) { K = 2.0 * M_PI * hz; }
  void reset() { ready = false; r.setZero(); }

  // tau: joint torque on the links, c = C(q,dq) dq, g = gravity torque. Returns r ~ tau_ext (low-passed at K/2pi Hz).
  const Vec& update(const Mat& M, const Vec& dq, const Vec& tau, const Vec& c, const Vec& g, double dt) {
    const Vec p = M * dq;
    if (!ready) {
      M_prev = M; p0 = p; I_beta.setZero(); I_r.setZero(); r.setZero(); ready = true;
      return r;
    }
    const Vec Mdot_dq = (M - M_prev) * dq / dt;
    M_prev = M;
    I_beta += (tau + Mdot_dq - c - g) * dt;
    r = K * (p - p0 - I_beta - I_r) / (1.0 + K * dt);
    I_r += r * dt;
    return r;
  }
};

// least-squares wrench with J^T F = r, damped near singular postures
template <int N>
inline Eigen::Matrix<double, 6, 1> wrench_from_torque(const Eigen::Matrix<double, 6, N>& J, const Eigen::Matrix<double, N, 1>& r,
                                                      double damping = 0.02) {
  const Eigen::Matrix<double, 6, 6> A = J * J.transpose() + damping * damping * Eigen::Matrix<double, 6, 6>::Identity();
  return A.ldlt().solve(J * r);
}
