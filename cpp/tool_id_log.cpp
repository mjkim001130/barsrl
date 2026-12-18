// tool_id_log: move a Franka slowly through static poses and log averaged joint torques for load identification.
//
// Uses only libfranka API that is identical in 0.9.x (Panda) and 0.10+ (FR3): build it once per libfranka.
//
//   tool_id_log <robot-ip> <poses.txt> <out.csv> [--max-vel 0.25] [--hold 2.5] [--no-rt]
//
// For every pose: move (quintic, joint space, <= max-vel rad/s on the largest joint), wait, then read the state
// for <hold> s at 1 kHz, drop the first 0.5 s, and write the average of q, tau_J (+ std) and the libfranka
// gravity torque computed with the load forced to ZERO (so the Desk end-effector setting does not matter).
// After the last pose the robot returns to the first line of poses.txt (home).
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <franka/exception.h>
#include <franka/model.h>
#include <franka/robot.h>

using Q = std::array<double, 7>;

static std::vector<Q> read_poses(const std::string& path) {
  std::ifstream f(path);
  std::vector<Q> out;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream s(line);
    Q q;
    for (double& v : q) s >> v;
    if (s) out.push_back(q);
  }
  return out;
}

static void move_to(franka::Robot& robot, const Q& goal, double max_vel) {
  Q start{};
  double T = 0.0, t = 0.0;
  bool init = false;
  robot.control([&](const franka::RobotState& st, franka::Duration dt) -> franka::JointPositions {
    if (!init) {
      init = true;
      start = st.q_d;
      double dmax = 0.0;
      for (int i = 0; i < 7; ++i) dmax = std::max(dmax, std::abs(goal[i] - start[i]));
      T = std::max(3.0, 1.875 * dmax / max_vel);  // quintic peak velocity = 1.875 * d / T
    }
    t += dt.toSec();
    double s = std::min(t / T, 1.0);
    double h = s * s * s * (10.0 - 15.0 * s + 6.0 * s * s);  // zero velocity and acceleration at both ends
    Q q;
    for (int i = 0; i < 7; ++i) q[i] = start[i] + h * (goal[i] - start[i]);
    franka::JointPositions cmd(q);
    if (s >= 1.0) return franka::MotionFinished(cmd);
    return cmd;
  });
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "usage: tool_id_log <robot-ip> <poses.txt> <out.csv> [--max-vel 0.25] [--hold 2.5] [--no-rt]\n";
    return 2;
  }
  double max_vel = 0.25, hold = 2.5;
  bool rt = true;
  for (int i = 4; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--max-vel" && i + 1 < argc) max_vel = std::stod(argv[++i]);
    else if (a == "--hold" && i + 1 < argc) hold = std::stod(argv[++i]);
    else if (a == "--no-rt") rt = false;
  }
  max_vel = std::min(max_vel, 0.5);
  auto poses = read_poses(argv[2]);
  if (poses.empty()) { std::cerr << "no poses\n"; return 2; }
  std::ofstream out(argv[3]);
  out << "pose";
  for (const char* k : {"q", "tau_J", "tau_J_std", "g0_", "g_desk_", "tau_ext"})
    for (int i = 0; i < 7; ++i) out << ',' << k << i;
  for (int i = 0; i < 6; ++i) out << ",O_F_ext" << i;
  for (int i = 0; i < 16; ++i) out << ",O_T_F" << i;
  out << ",m_ee,m_load\n";

  try {
    franka::Robot robot(argv[1], rt ? franka::RealtimeConfig::kEnforce : franka::RealtimeConfig::kIgnore);
    franka::Model model = robot.loadModel();
    // moderate collision thresholds: an unmodelled ~1 kg hand must not trip them, a real bump still does
    robot.setCollisionBehavior({{30, 30, 28, 28, 24, 20, 16}}, {{30, 30, 28, 28, 24, 20, 16}},
                               {{30, 30, 30, 30, 30, 30}}, {{30, 30, 30, 30, 30, 30}});
    robot.setJointImpedance({{3000, 3000, 3000, 2500, 2500, 2000, 2000}});
    const std::array<double, 3> zero3{{0.0, 0.0, 0.0}};
    const std::array<double, 3> g_earth{{0.0, 0.0, -9.81}};

    std::vector<Q> plan(poses);
    plan.push_back(poses[0]);
    for (size_t p = 0; p < plan.size(); ++p) {
      std::cout << "pose " << p << "/" << plan.size() - 1 << " moving..." << std::flush;
      move_to(robot, plan[p], max_vel);
      if (p == plan.size() - 1) { std::cout << " home\n"; break; }
      // hold: robot.read keeps streaming states while the (now stopped) motion holds position
      const int n_total = static_cast<int>(hold * 1000.0), n_skip = 500;
      int n = 0;
      std::array<double, 7> sq{}, st{}, st2{}, sg0{}, sgd{}, se{};
      std::array<double, 6> sf{};
      std::array<double, 16> T{};
      double m_ee = 0, m_load = 0;
      robot.read([&](const franka::RobotState& s) {
        ++n;
        if (n <= n_skip) return true;
        Q g0 = model.gravity(s.q, 0.0, zero3, g_earth);  // arm only, load forced to zero
        Q gd = model.gravity(s);                          // with whatever Desk/setLoad currently says
        for (int i = 0; i < 7; ++i) {
          sq[i] += s.q[i]; st[i] += s.tau_J[i]; st2[i] += s.tau_J[i] * s.tau_J[i];
          sg0[i] += g0[i]; sgd[i] += gd[i]; se[i] += s.tau_ext_hat_filtered[i];
        }
        for (int i = 0; i < 6; ++i) sf[i] += s.O_F_ext_hat_K[i];
        T = model.pose(franka::Frame::kFlange, s);
        m_ee = s.m_ee; m_load = s.m_load;
        return n < n_total;
      });
      const double k = static_cast<double>(n - n_skip);
      out << p;
      for (auto* a : {&sq, &st}) for (int i = 0; i < 7; ++i) out << ',' << (*a)[i] / k;
      for (int i = 0; i < 7; ++i) out << ',' << std::sqrt(std::max(0.0, st2[i] / k - (st[i] / k) * (st[i] / k)));
      for (auto* a : {&sg0, &sgd, &se}) for (int i = 0; i < 7; ++i) out << ',' << (*a)[i] / k;
      for (int i = 0; i < 6; ++i) out << ',' << sf[i] / k;
      for (int i = 0; i < 16; ++i) out << ',' << T[i];
      out << ',' << m_ee << ',' << m_load << '\n';
      out.flush();
      std::cout << " logged " << static_cast<int>(k) << " samples\n";
    }
  } catch (const franka::Exception& e) {
    std::cerr << "\nfranka exception: " << e.what() << "\nlog so far is in " << argv[3]
              << "; clear the error in Desk (or robot.automaticErrorRecovery) before retrying\n";
    return 1;
  }
  return 0;
}
