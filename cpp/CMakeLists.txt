# BARS real-robot C++ programs.
#
#   bars_arm_server  one process per arm: 1 kHz torque loop (hold / joint move / sim-matched OSC), UDP to Python
#   joint_reader     read-only joint streamer (never commands the robot); used by scripts/real/preflight.sh
#   tool_id_log      static-pose torque logger for the hand + adapter load identification (bars.real.tool_id)
#   osc_test         stdin/stdout wrapper of osc.hpp               (bars.real.testing.check_osc)
#   mom_test         stdin/stdout wrapper of momentum_observer.hpp (bars.real.testing.check_observer)
#
# The robot programs link libfranka and must be built once per arm, against the libfranka that arm's system
# version needs (Panda: 0.9.x, FR3: the version from Franka's compatibility table, e.g. 0.18.x):
#   cmake -S cpp -B cpp/build_panda -DFranka_DIR=<libfranka-0.9 build dir>  && cmake --build cpp/build_panda -j
#   cmake -S cpp -B cpp/build_fr3   -DFranka_DIR=<libfranka-0.18 build dir> && cmake --build cpp/build_fr3 -j
# (a libfranka >= 0.14 build may need its own dependencies on CMAKE_PREFIX_PATH, e.g. pinocchio and fmt)
# The two test helpers need only Eigen:
#   cmake -S cpp -B cpp/build_test -DONLY_TEST=ON && cmake --build cpp/build_test -j
cmake_minimum_required(VERSION 3.10)
project(bars_real CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(ONLY_TEST "build only the Eigen-only test helpers (osc_test, mom_test); no libfranka needed" OFF)
option(BUILD_TEST_HELPERS "also build osc_test and mom_test in a libfranka build" ON)
option(BUILD_ARM_SERVER "build bars_arm_server (needs libfranka)" ON)
option(BUILD_TOOLS "build joint_reader and tool_id_log (need libfranka)" ON)

find_package(Eigen3 REQUIRED NO_MODULE)

if(ONLY_TEST OR BUILD_TEST_HELPERS)
  add_executable(osc_test osc_test.cpp)
  target_link_libraries(osc_test Eigen3::Eigen)
  add_executable(mom_test mom_test.cpp)
  target_link_libraries(mom_test Eigen3::Eigen)
endif()

if(NOT ONLY_TEST)
  find_package(Franka REQUIRED)
  find_package(Threads REQUIRED)
  message(STATUS "libfranka ${Franka_VERSION} from ${Franka_DIR}")
  if(BUILD_ARM_SERVER)
    add_executable(bars_arm_server bars_arm_server.cpp)
    target_link_libraries(bars_arm_server Franka::Franka Eigen3::Eigen Threads::Threads)
  endif()
  if(BUILD_TOOLS)
    add_executable(joint_reader joint_reader.cpp)
    target_link_libraries(joint_reader Franka::Franka)
    add_executable(tool_id_log tool_id_log.cpp)
    target_link_libraries(tool_id_log Franka::Franka)
  endif()
endif()
