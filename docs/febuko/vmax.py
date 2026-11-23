# location of the largest wind speed and w in the plotfiles of a run: python3 vmax.py <run dir>
import glob, os, sys
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1]]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyse.py")).read()
exec(src.split("sites = {}")[0].split("SPINUP = ")[0])
exec("def read_plotfile" + src.split("def read_plotfile")[1].split("\nos.chdir")[0])
os.chdir(sys.argv[1])
for d in sorted(glob.glob("plt*"), key=lambda s: int(s[3:])):
    q, t = read_plotfile(d, ["x_velocity", "y_velocity", "z_velocity", "theta"])
    sp = np.hypot(q["x_velocity"], q["y_velocity"])
    i = np.unravel_index(np.argmax(sp), sp.shape)
    k = np.unravel_index(np.argmax(np.abs(q["z_velocity"])), sp.shape)
    th = q["theta"]
    print(f"{d} t {t:7.0f} max speed {sp[i]:6.1f} at {i}  max|w| {abs(q['z_velocity'][k]):5.2f} at {k}  theta {th.min():.1f}..{th.max():.1f}")
