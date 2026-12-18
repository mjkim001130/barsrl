// bars_arm_server: one process per Franka arm. Runs the 1 kHz torque loop (hold / joint move / BARS hybrid OSC),
// takes commands over UDP from the policy runner (bars/real/runner.py), and streams the robot state
// back every tick.
//
//   bars_arm_server <robot-ip> [--name fr3] [--cmd-port 50111] [--state-host 127.0.0.1] [--state-port 50110]
//                              [--no-rt]
//
// Uses only libfranka API present in both 0.9.x (Panda) and 0.10+ (FR3): build it once per libfranka.
// The OSC law lives in osc.hpp (shared with the offline check against Isaac Lab).
//
// Safety: torques are clipped, libfranka rate limiting is on, and in MOVE/OSC the arm drops to HOLD when the
// external force, the ee speed or the ee box limit is exceeded, or when OSC commands stop arriving.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <franka/exception.h>
#include <franka/model.h>
#include <franka/robot.h>

#include "momentum_observer.hpp"
#include "osc.hpp"
#include "protocol.hpp"

using namespace bars;

namespace {

using StateBuf = std::array<double, S::N>;

// ------------------------------------------------------------------ single-producer single-consumer ring
struct Ring {
  static constexpr size_t kSize = 8192;
  std::vector<StateBuf> buf = std::vector<StateBuf>(kSize);
  std::atomic<uint64_t> head{0};  // written by the control thread
  void push(const StateBuf& s) {
    const uint64_t h = head.load(std::memory_order_relaxed);
    buf[h % kSize] = s;
    head.store(h + 1, std::memory_order_release);
  }
};

struct Pending {  // written by the UDP thread, consumed by the control thread
  bool has_cmd = false;
  int type = 0;
  std::array<double, C::N> data{};
  bool has_osc = false;
  std::array<double, C::N> osc{};
};

struct Shared {
  std::mutex mtx;
  Pending pending;
  std::atomic<bool> quit{false};
  std::atomic<bool> recover{false};
};

Eigen::Matrix4d mat4(const std::array<double, 16>& a) {
  return Eigen::Map<const Eigen::Matrix4d>(a.data());  // column-major, like libfranka
}

struct Config {
  bool ok = false;
  OscParams osc;
  Eigen::Matrix4d F_T_ee = Eigen::Matrix4d::Identity();
  Vec7 tau_limit = (Vec7() << 87, 87, 87, 87, 12, 12, 12).finished();
  double f_stop = 80.0, v_stop = 0.5, watchdog = 0.2, fb_sign = 1.0;
  int est_mode = 0;      // 0 libfranka estimate, 1 momentum observer
  double obs_hz = 5.0;
  Vec3 box_min = Vec3::Zero(), box_max = Vec3::Zero();
  bool has_box() const { return (box_max - box_min).norm() > 1e-9; }
};

void parse_config(const std::array<double, C::N>& d, Config& c) {
  const double* p = d.data() + C::P;
  std::array<double, 16> T{};
  std::copy(p + CFG::F_T_EE, p + CFG::F_T_EE + 16, T.begin());
  c.F_T_ee = mat4(T);
  for (int i = 0; i < 6; ++i) c.osc.kp[i] = p[CFG::KP + i];
  c.osc.damping_ratio = p[CFG::ZETA];
  for (int i = 0; i < 6; ++i) c.osc.force_sel[i] = p[CFG::FORCE_SEL + i];
  c.osc.force_gain = p[CFG::FORCE_GAIN];
  c.osc.null_kp = p[CFG::NULL_KP];
  c.osc.null_zeta = p[CFG::NULL_ZETA];
  c.osc.joint_damping = p[CFG::JOINT_DAMPING];
  for (int i = 0; i < 7; ++i) c.tau_limit[i] = std::min(std::abs(p[CFG::TAU_LIMIT + i]), i < 4 ? 87.0 : 12.0);
  c.f_stop = p[CFG::F_STOP];
  c.v_stop = p[CFG::V_STOP];
  c.osc.feedback = p[CFG::FEEDBACK] > 0.5 ? FeedbackMode::kEstimated : FeedbackMode::kZero;
  c.watchdog = p[CFG::WATCHDOG];
  for (int i = 0; i < 3; ++i) c.box_min[i] = p[CFG::BOX_MIN + i], c.box_max[i] = p[CFG::BOX_MAX + i];
  c.fb_sign = p[CFG::FB_SIGN] < 0 ? -1.0 : 1.0;
  c.est_mode = p[CFG::EST_MODE] > 0.5 ? 1 : 0;
  c.obs_hz = std::clamp(p[CFG::OBS_HZ] > 0 ? p[CFG::OBS_HZ] : 5.0, 0.5, 50.0);
  c.ok = true;
}

// joint impedance used for HOLD and MOVE (libfranka example gains)
const Vec7 kHoldK = (Vec7() << 600, 600, 600, 600, 250, 150, 50).finished();
const Vec7 kHoldD = (Vec7() << 50, 50, 50, 50, 30, 25, 15).finished();

struct Controller {
  Shared* sh;
  Ring* ring;
  franka::Model* model;
  Config cfg;
  int mode = MODE_HOLD;
  int flags = 0;
  double t = 0.0;
  uint64_t seq = 0;
  double cmd_seq = 0;
  // hold / move
  Vec7 q_hold = Vec7::Zero();
  Vec7 move_start = Vec7::Zero(), move_goal = Vec7::Zero();
  double move_T = 0.0, move_t = 0.0;
  bool first = true;
  MomentumObserver<7> mom;   // restarts with every control session (first == true)
  // osc
  OscTarget target;
  double last_osc_t = -1.0;
  bool osc_pending = false;
  std::array<double, C::N> osc_cmd{};

  void to_hold(const Vec7& q, int flag) {
    mode = MODE_HOLD;
    q_hold = q;
    flags |= flag;
  }

  franka::Torques step(const franka::RobotState& st, franka::Duration dt) {
    t += dt.toSec();
    const Vec7 q = Eigen::Map<const Vec7>(st.q.data());
    const Vec7 dq = Eigen::Map<const Vec7>(st.dq.data());
    if (first) {
      first = false;
      q_hold = q;
      mode = MODE_HOLD;
      mom.reset();
    }
    // ---- commands (never block the 1 kHz loop)
    if (sh->mtx.try_lock()) {
      Pending& pd = sh->pending;
      if (pd.has_cmd) {
        pd.has_cmd = false;
        cmd_seq = pd.data[C::SEQ];
        const double* p = pd.data.data() + C::P;
        switch (pd.type) {
          case CMD_CONFIG:
            parse_config(pd.data, cfg);
            flags |= FLAG_CONFIGURED;
            break;
          case CMD_HOLD:
            to_hold(q, 0);
            flags &= ~(FLAG_SAFETY_FORCE | FLAG_SAFETY_SPEED | FLAG_SAFETY_BOX | FLAG_WATCHDOG);
            break;
          case CMD_MOVE: {
            move_start = q;
            for (int i = 0; i < 7; ++i) move_goal[i] = p[i];
            const double vmax = std::clamp(p[7], 0.02, 0.5);
            const double dmax = (move_goal - move_start).cwiseAbs().maxCoeff();
            move_T = std::max(2.0, 1.875 * dmax / vmax);  // quintic peak speed = 1.875 d / T
            move_t = 0.0;
            mode = MODE_MOVE;
            flags &= ~(FLAG_MOVE_DONE | FLAG_SAFETY_FORCE | FLAG_SAFETY_SPEED | FLAG_SAFETY_BOX | FLAG_WATCHDOG);
            break;
          }
          case CMD_OSC_START:
            if (cfg.ok) {
              if (p[0] > 0.5)
                for (int i = 0; i < 7; ++i) target.q_null[i] = p[1 + i];
              else
                target.q_null = q;
              target.valid = false;  // first CMD_OSC sets the pose target
              last_osc_t = t;
              mode = MODE_OSC;
              flags &= ~(FLAG_SAFETY_FORCE | FLAG_SAFETY_SPEED | FLAG_SAFETY_BOX | FLAG_WATCHDOG);
            }
            break;
          default:
            break;
        }
      }
      if (pd.has_osc) {
        pd.has_osc = false;
        osc_cmd = pd.osc;
        osc_pending = true;
      }
      sh->mtx.unlock();
    }

    // ---- kinematics
    const Eigen::Matrix4d O_T_F = mat4(model->pose(franka::Frame::kFlange, st));
    const Jac J_F = Eigen::Map<const Jac>(model->zeroJacobian(franka::Frame::kFlange, st).data());
    Eigen::Matrix4d O_T_ee;
    Jac J;
    ee_from_flange(O_T_F, J_F, cfg.F_T_ee, O_T_ee, J);
    const Vec3 p = O_T_ee.block<3, 1>(0, 3);
    const Mat3 R = O_T_ee.block<3, 3>(0, 0);
    const Vec6 v = J * dq;
    // external wrench at the flange: (J_F^T)^+ tau_ext, then into the flange frame
    const Mat7 M = Eigen::Map<const Mat7>(model->mass(st).data());
    Vec7 tau_ext = Eigen::Map<const Vec7>(st.tau_ext_hat_filtered.data());
    Vec6 w_b;
    if (cfg.est_mode == 1) {
      // momentum observer on the joint torque sensors: tau_J acts on the links; model gravity includes the
      // hand configured in Desk. Runs in every mode so that it is settled when a test starts.
      const Vec7 tau_J = Eigen::Map<const Vec7>(st.tau_J.data());
      const Vec7 grav = Eigen::Map<const Vec7>(model->gravity(st).data());
      const Vec7 cori = Eigen::Map<const Vec7>(model->coriolis(st).data());
      mom.set_cutoff(cfg.obs_hz);
      tau_ext = mom.update(M, dq, tau_J, cori, grav, dt.toSec() > 0 ? dt.toSec() : 1e-3);
      w_b = wrench_from_torque<7>(J_F, tau_ext);
    } else {
      w_b = J_F.transpose().completeOrthogonalDecomposition().pseudoInverse() * tau_ext;
    }
    const Mat3 RF = O_T_F.block<3, 3>(0, 0);
    Vec6 w_f;
    w_f.head<3>() = RF.transpose() * w_b.head<3>();
    w_f.tail<3>() = RF.transpose() * w_b.tail<3>();
    // force at the ee in the base frame for OSC feedback (the force is the same at any point of the hand)
    const Vec3 f_meas_b = cfg.fb_sign * w_b.head<3>();

    // ---- safety (only while moving under our control)
    if (mode == MODE_MOVE || mode == MODE_OSC) {
      if (cfg.ok && w_b.head<3>().norm() > cfg.f_stop) to_hold(q, FLAG_SAFETY_FORCE);
      else if (cfg.ok && v.head<3>().norm() > cfg.v_stop) to_hold(q, FLAG_SAFETY_SPEED);
      else if (cfg.has_box() && ((p.array() < cfg.box_min.array()).any() || (p.array() > cfg.box_max.array()).any()))
        to_hold(q, FLAG_SAFETY_BOX);
    }
    if (mode == MODE_OSC && t - last_osc_t > cfg.watchdog) to_hold(q, FLAG_WATCHDOG);

    // ---- control law
    Vec7 tau = Vec7::Zero();
    OscDebug dbg;
    if (mode == MODE_OSC) {
      if (osc_pending) {
        osc_pending = false;
        last_osc_t = t;
        Vec6 delta, wrench;
        Mat3 Rt;
        const double* c = osc_cmd.data() + C::P;
        for (int i = 0; i < 6; ++i) delta[i] = c[i], wrench[i] = c[6 + i];
        for (int r = 0; r < 3; ++r)
          for (int k = 0; k < 3; ++k) Rt(r, k) = c[12 + 3 * r + k];
        if (Rt.norm() < 1e-9) Rt = R;  // all zeros = "task frame is the ee itself" (support palm)
        set_command(target, p, R, Rt, delta, wrench);
        cmd_seq = osc_cmd[C::SEQ];
      }
      if (target.valid) {
        tau = compute(cfg.osc, target, J, M, q, dq, p, R, f_meas_b, &dbg);
      } else {  // OSC armed, no target yet: hold
        tau = kHoldK.cwiseProduct(q_hold - q) - kHoldD.cwiseProduct(dq);
      }
    } else if (mode == MODE_MOVE) {
      move_t += dt.toSec();
      const double s = std::min(move_t / move_T, 1.0);
      const double h = s * s * s * (10 - 15 * s + 6 * s * s);
      const double hd = (30 * s * s - 60 * s * s * s + 30 * s * s * s * s) / move_T;
      const Vec7 qr = move_start + h * (move_goal - move_start);
      const Vec7 dqr = hd * (move_goal - move_start);
      tau = kHoldK.cwiseProduct(qr - q) + kHoldD.cwiseProduct(dqr - dq);
      if (s >= 1.0) {
        q_hold = move_goal;
        mode = MODE_HOLD;
        flags |= FLAG_MOVE_DONE;
      }
    } else {  // HOLD
      tau = kHoldK.cwiseProduct(q_hold - q) - kHoldD.cwiseProduct(dq);
    }
    for (int i = 0; i < 7; ++i) tau[i] = std::clamp(tau[i], -cfg.tau_limit[i], cfg.tau_limit[i]);

    // ---- publish
    StateBuf s{};
    s[S::MAGIC] = kStateMagic;
    s[S::SEQ] = static_cast<double>(seq++);
    s[S::T] = t;
    s[S::MODE] = mode;
    s[S::FLAGS] = flags;
    s[S::SUCCESS_RATE] = st.control_command_success_rate;
    s[S::CMD_SEQ] = cmd_seq;
    s[S::ROBOT_MODE] = static_cast<double>(st.robot_mode);
    for (int i = 0; i < 7; ++i) {
      s[S::Q + i] = q[i];
      s[S::DQ + i] = dq[i];
      s[S::TAU_J + i] = st.tau_J[i];
      s[S::TAU_EXT + i] = tau_ext[i];
      s[S::TAU_CMD + i] = tau[i];
    }
    Eigen::Map<Eigen::Matrix4d>(s.data() + S::O_T_F) = O_T_F;
    Eigen::Map<Eigen::Matrix4d>(s.data() + S::O_T_EE) = O_T_ee;
    for (int i = 0; i < 6; ++i) {
      s[S::F_EXT_F + i] = w_f[i];
      s[S::O_F_EXT + i] = st.O_F_ext_hat_K[i];
      s[S::K_F_EXT + i] = st.K_F_ext_hat_K[i];
      s[S::V_EE + i] = v[i];
      s[S::POSE_ERR + i] = dbg.pose_err[i];
      s[S::F_CMD + i] = dbg.force_cmd_b[i];
    }
    ring->push(s);

    std::array<double, 7> out{};
    for (int i = 0; i < 7; ++i) out[i] = tau[i];
    franka::Torques cmd(out);
    if (sh->quit.load()) return franka::MotionFinished(cmd);
    return cmd;
  }
};

void udp_receiver(int port, Shared* sh) {
  int fd = socket(AF_INET, SOCK_DGRAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  addr.sin_port = htons(port);
  if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::perror("bind cmd port");
    sh->quit = true;
    return;
  }
  timeval tv{0, 100000};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  std::array<double, C::N> d{};
  while (!sh->quit.load()) {
    const ssize_t n = recv(fd, d.data(), sizeof(d), 0);
    if (n != static_cast<ssize_t>(sizeof(d)) || d[C::MAGIC] != kCmdMagic) continue;
    const int type = static_cast<int>(d[C::TYPE]);
    if (type == CMD_QUIT) {
      sh->quit = true;
      break;
    }
    if (type == CMD_RECOVER) {
      sh->recover = true;
      continue;
    }
    std::lock_guard<std::mutex> lk(sh->mtx);
    if (type == CMD_OSC) {
      sh->pending.osc = d;
      sh->pending.has_osc = true;
    } else {
      sh->pending.data = d;
      sh->pending.type = type;
      sh->pending.has_cmd = true;
    }
  }
  close(fd);
}

void udp_sender(const std::string& host, int port, Ring* ring, Shared* sh) {
  int fd = socket(AF_INET, SOCK_DGRAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
  uint64_t tail = 0;
  while (!sh->quit.load()) {
    const uint64_t head = ring->head.load(std::memory_order_acquire);
    if (head - tail > Ring::kSize) tail = head - Ring::kSize;  // fell behind: skip
    while (tail < head) {
      const StateBuf& s = ring->buf[tail % Ring::kSize];
      sendto(fd, s.data(), sizeof(StateBuf), 0, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
      ++tail;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }
  close(fd);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: bars_arm_server <robot-ip> [--name fr3] [--cmd-port 50111] [--state-host 127.0.0.1] "
                 "[--state-port 50110] [--no-rt]\n";
    return 1;
  }
  std::string ip = argv[1], name = "arm", state_host = "127.0.0.1";
  int cmd_port = 50111, state_port = 50110;
  bool rt = true;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--name" && i + 1 < argc) name = argv[++i];
    else if (a == "--cmd-port" && i + 1 < argc) cmd_port = std::stoi(argv[++i]);
    else if (a == "--state-port" && i + 1 < argc) state_port = std::stoi(argv[++i]);
    else if (a == "--state-host" && i + 1 < argc) state_host = argv[++i];
    else if (a == "--no-rt") rt = false;
  }
  Shared sh;
  Ring ring;
  std::thread rx(udp_receiver, cmd_port, &sh);
  std::thread tx(udp_sender, state_host, state_port, &ring, &sh);
  try {
    franka::Robot robot(ip, rt ? franka::RealtimeConfig::kEnforce : franka::RealtimeConfig::kIgnore);
    // generous collision thresholds: pressing 40 N and pulling ~45 N must not trigger a reflex
    robot.setCollisionBehavior({{40, 40, 36, 36, 32, 28, 24}}, {{60, 60, 55, 55, 45, 40, 35}},
                               {{40, 40, 36, 36, 32, 28, 24}}, {{60, 60, 55, 55, 45, 40, 35}},
                               {{60, 60, 60, 30, 30, 30}}, {{100, 100, 100, 40, 40, 40}},
                               {{60, 60, 60, 30, 30, 30}}, {{100, 100, 100, 40, 40, 40}});
    franka::Model model = robot.loadModel();
    std::cout << "[" << name << "] connected to " << ip << ", commands on udp:" << cmd_port << ", state to "
              << state_host << ":" << state_port << std::endl;
    Controller ctl;
    ctl.sh = &sh;
    ctl.ring = &ring;
    ctl.model = &model;
    while (!sh.quit.load()) {
      try {
        ctl.first = true;
        // limit_rate = true explicitly: libfranka 0.9 (Panda) defaults to true, >= 0.15 (FR3) to false, and without it
        // the FR3 stopped with "controller_torque_discontinuity" (2026-11-14). Same torque-rate limit on both arms.
        robot.control([&](const franka::RobotState& st, franka::Duration dt) { return ctl.step(st, dt); }, true);
      } catch (const franka::ControlException& e) {
        std::cerr << "[" << name << "] control exception: " << e.what() << std::endl;
        ctl.flags |= FLAG_REFLEX;
        ctl.mode = MODE_ERROR;
        // keep streaming the state until the client asks for recovery
        sh.recover = false;
        while (!sh.quit.load() && !sh.recover.load()) {
          robot.read([&](const franka::RobotState& st) {
            StateBuf s{};
            s[S::MAGIC] = kStateMagic;
            s[S::SEQ] = static_cast<double>(ctl.seq++);
            s[S::MODE] = MODE_ERROR;
            s[S::FLAGS] = ctl.flags;
            s[S::ROBOT_MODE] = static_cast<double>(st.robot_mode);
            for (int i = 0; i < 7; ++i) s[S::Q + i] = st.q[i], s[S::TAU_EXT + i] = st.tau_ext_hat_filtered[i];
            ring.push(s);
            return !sh.quit.load() && !sh.recover.load();
          });
        }
        if (sh.recover.load()) {
          sh.recover = false;
          try {
            robot.automaticErrorRecovery();
            ctl.flags &= ~FLAG_REFLEX;
            std::cout << "[" << name << "] recovered" << std::endl;
          } catch (const franka::Exception& e) {
            // e.g. the user stop is still pressed: stay in error (and keep streaming) instead of exiting
            std::cerr << "[" << name << "] recovery rejected: " << e.what() << std::endl;
            continue;
          }
        }
      }
    }
  } catch (const franka::Exception& e) {
    std::cerr << "[" << name << "] " << e.what() << std::endl;
    sh.quit = true;
    rx.join();
    tx.join();
    return 2;
  }
  sh.quit = true;
  rx.join();
  tx.join();
  return 0;
}
