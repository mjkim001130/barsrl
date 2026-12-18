// Reads rows "dt | M(49) | dq(7) | tau(7) | c(7) | g(7)" from stdin, prints r per row. Compared with the Python class.
#include <cstdio>
#include <iostream>
#include "momentum_observer.hpp"
int main(int argc, char** argv) {
  MomentumObserver<7> ob;
  ob.set_cutoff(argc > 1 ? atof(argv[1]) : 5.0);
  double dt;
  while (std::cin >> dt) {
    Eigen::Matrix<double, 7, 7> M;
    Eigen::Matrix<double, 7, 1> dq, tau, c, g;
    for (int i = 0; i < 7; ++i) for (int j = 0; j < 7; ++j) std::cin >> M(i, j);
    for (auto* v : {&dq, &tau, &c, &g}) for (int i = 0; i < 7; ++i) std::cin >> (*v)[i];
    const auto& r = ob.update(M, dq, tau, c, g, dt);
    for (int i = 0; i < 7; ++i) std::printf("%.12e ", r[i]);
    std::printf("\n");
  }
}
