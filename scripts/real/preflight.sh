#!/usr/bin/env bash
# Pre-run check of the real rig. Never moves a robot: it only reads joints (cpp joint_reader, robot.read()).
#
#   bash scripts/real/preflight.sh [--fr3-ip <FR3_IP>] [--panda-ip <PANDA_IP>] [--spec policies/microwave]
#                                  [--rig configs/real/rig.json] [--python python]
#
# Robot IPs: --fr3-ip / --panda-ip, else $FR3_IP / $PANDA_IP, else arms.<role>.robot_ip in the rig file.
# joint_reader binaries are expected in cpp/build_fr3 and cpp/build_panda (see docs/real_robot.md); override with
# $FR3_JOINT_READER / $PANDA_JOINT_READER.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT" || exit 1
PY=${PYTHON:-python}
RIG=configs/real/rig.json
SPEC=policies/microwave
while [ $# -gt 0 ]; do
  case "$1" in
    --fr3-ip) FR3_IP=$2; shift 2 ;;
    --panda-ip) PANDA_IP=$2; shift 2 ;;
    --spec) SPEC=$2; shift 2 ;;
    --rig) RIG=$2; shift 2 ;;
    --python) PY=$2; shift 2 ;;
    -h|--help) sed -n 2,9p "$0"; exit 0 ;;
    *) echo "unknown argument: $1"; exit 2 ;;
  esac
done
rig_ip() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['arms'][sys.argv[2]].get('robot_ip', ''))" "$RIG" "$1" 2>/dev/null; }
FR3_IP=${FR3_IP:-$(rig_ip pull)}
PANDA_IP=${PANDA_IP:-$(rig_ip support)}
FR3_JOINT_READER=${FR3_JOINT_READER:-cpp/build_fr3/joint_reader}
PANDA_JOINT_READER=${PANDA_JOINT_READER:-cpp/build_panda/joint_reader}

ok=0; bad=0
pass() { echo "[OK]   $*"; ok=$((ok+1)); }
fail() { echo "[FAIL] $*"; bad=$((bad+1)); }

for r in "pull FR3 ${FR3_IP:-none} $FR3_JOINT_READER" "support Panda ${PANDA_IP:-none} $PANDA_JOINT_READER"; do
  set -- $r
  if [ "$3" = none ]; then fail "$1 $2: no robot IP (--fr3-ip / --panda-ip, \$FR3_IP / \$PANDA_IP, or robot_ip in $RIG)"; continue; fi
  ping -c1 -W1 "$3" >/dev/null 2>&1 || { fail "$1 $2 $3: no network reply"; continue; }
  # a second FCI connection makes the robot drop the running server's connection: never probe while it runs
  if pgrep -f "bars_arm_server $3" >/dev/null; then pass "$1 $2 $3: bars_arm_server running (FCI probe skipped)"; continue; fi
  [ -x "$4" ] || { fail "$1 $2 $3: $4 not built (cmake -S cpp -B $(dirname "$4") -DFranka_DIR=...)"; continue; }
  out=$(timeout 3 "$4" "$3" 50199 5 2>&1 | head -2)
  if echo "$out" | grep -q "connected"; then pass "$1 $2 $3: FCI connected, $(echo "$out" | tail -1)"
  else fail "$1 $2 $3: $(echo "$out" | head -1)  -> in Desk (https://$3): release the stop, open the brakes, activate FCI"; fi
done

if timeout 10 rs-enumerate-devices -s 2>/dev/null | grep -q "RealSense"; then pass "RealSense: $(timeout 10 rs-enumerate-devices -s | grep RealSense | tail -1 | tr -s ' ')"
else fail "RealSense not found -> plug it into a USB 3 port again and check it with realsense-viewer"; fi
"$PY" -c "import pyrealsense2, pupil_apriltags, cv2" 2>/dev/null && pass "tracker Python packages" || fail "tracker packages: $PY -m pip install pyrealsense2 pupil-apriltags opencv-python"

for d in /dev/serial/by-id/*; do
  [ -e "$d" ] || { fail "no hand serial port"; break; }
  if [ -r "$d" ] && [ -w "$d" ]; then pass "hand port $(basename "$d") -> $(readlink -f "$d") readable/writable"
  else fail "hand port $(basename "$d"): no permission -> sudo usermod -aG dialout \$USER and log in again (temporary: sudo chmod 666 $(readlink -f "$d"))"; fi
done
while read -r role port; do
  if [ -e "$port" ]; then pass "rig hands.$role.port $port exists"; else fail "rig hands.$role.port $port does not exist (edit $RIG)"; fi
done < <("$PY" -c "import json,sys; h=json.load(open(sys.argv[1])).get('hands', {}); [print(r, h[r]['port']) for r in ('pull', 'support') if r in h]" "$RIG" 2>/dev/null)

[ -f "$SPEC/policy.pt" ] && [ -f "$SPEC/deploy_spec.json" ] && pass "policy: $SPEC" || fail "no policy.pt / deploy_spec.json in $SPEC"
echo "== $ok OK, $bad FAIL"
