import mujoco

model = mujoco.MjModel.from_xml_path(
    "scene.xml"
)

data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

print("Center of Mass")

print(data.subtree_com)