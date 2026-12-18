# Make `pxr` importable WITHOUT starting the Kit app, for the CPU steps 1 and 3 and `combine`:
#
#     source scripts/init_pose/usd_env.sh        # in the env that has the isaacsim pip package
#     python scripts/init_pose/3_support_region.py
#
# It points PYTHONPATH / LD_LIBRARY_PATH at the USD libraries shipped inside the isaacsim pip package
# (extension omni.usd.libs). Any other USD build works too (e.g. `pip install usd-core` in a CPU-only env).
_bars_usd=$(python - <<'PY'
import importlib.util, pathlib, sysconfig
spec = importlib.util.find_spec("isaacsim")
if spec is None:
    raise SystemExit("isaacsim is not installed in this python")
libs = sorted((pathlib.Path(list(spec.submodule_search_locations)[0]) / "extscache").glob("omni.usd.libs-*"))
if not libs:
    raise SystemExit("no omni.usd.libs extension in the isaacsim package")
print(libs[-1], sysconfig.get_config_var("LIBDIR"))
PY
) || return 1
read -r _bars_libs _bars_libdir <<< "$_bars_usd"
export PYTHONPATH="$_bars_libs${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$_bars_libs/bin:$_bars_libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset _bars_usd _bars_libs _bars_libdir
python -c "from pxr import Usd; print('pxr', Usd.GetVersion(), 'ready (no Kit app)')"
