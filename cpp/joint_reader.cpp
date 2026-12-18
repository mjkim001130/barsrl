// Read-only joint streamer: robot.read() only, never commands the robot (safe in Desk programming mode).
// usage: joint_reader <robot-ip> <udp-port> [hz=60]   -> UDP to 127.0.0.1:<port>, 7 little-endian doubles (q, rad)
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <franka/exception.h>
#include <franka/robot.h>
int main(int argc, char** argv) {
  if (argc < 3) { std::cerr << "usage: joint_reader <robot-ip> <udp-port> [hz]\n"; return 1; }
  double hz = argc > 3 ? std::atof(argv[3]) : 60.0;
  int fd = socket(AF_INET, SOCK_DGRAM, 0);
  sockaddr_in dst{}; dst.sin_family = AF_INET; dst.sin_port = htons(std::atoi(argv[2]));
  inet_pton(AF_INET, "127.0.0.1", &dst.sin_addr);
  try {
    franka::Robot robot(argv[1], franka::RealtimeConfig::kIgnore);
    std::cout << "[" << argv[1] << "] connected (read-only), server version " << robot.serverVersion() << std::endl;
    auto last = std::chrono::steady_clock::now(); long n = 0;
    robot.read([&](const franka::RobotState& st) {
      auto now = std::chrono::steady_clock::now();
      if (std::chrono::duration<double>(now - last).count() >= 1.0 / hz) {
        last = now;
        sendto(fd, st.q.data(), 7 * sizeof(double), 0, (sockaddr*)&dst, sizeof(dst));
        if (n++ % (long)(hz * 5) == 0) {
          std::cout << "[" << argv[1] << "] q(deg)";
          for (double v : st.q) std::cout << " " << (int)std::lround(v * 57.29578);
          std::cout << std::endl;
        }
      }
      return true;
    });
  } catch (const franka::Exception& e) {
    std::cerr << "[" << argv[1] << "] " << e.what() << std::endl; return 2;
  }
}
