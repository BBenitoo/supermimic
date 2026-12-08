import mujoco
from pathlib import Path

xml_path = (
    Path(__file__).resolve().parents[1]
    / "src/supermimic/robots/microduck/mjcf"
    / "robot_allcollisions.xml"
)

model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

print("nq:", model.nq)
print("nv:", model.nv)
print("nu:", model.nu)
print("Number of bodies:", model.nbody)
print("Number of joints:", model.njnt)

for i in range(model.njnt):
    print(
        i,
        mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            i,
        )
    )