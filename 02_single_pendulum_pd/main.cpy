import math
import time

import mujoco
import mujoco.viewer


XML = """
<mujoco model="single_pendulum_pd">
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <worldbody>
    <light name="top_light" pos="0 0 3"/>

    <geom
      name="floor"
      type="plane"
      size="2 2 0.1"
      rgba="0.7 0.7 0.7 1"
    />

    <body name="pendulum" pos="0 0 1.2">
      <joint
        name="hinge"
        type="hinge"
        axis="0 1 0"
        damping="0.05"
      />

      <geom
        name="rod"
        type="capsule"
        fromto="0 0 0 0 0 -0.6"
        size="0.03"
        mass="1.0"
        rgba="0.2 0.4 0.8 1"
      />

      <geom
        name="bob"
        type="sphere"
        pos="0 0 -0.6"
        size="0.08"
        mass="1.0"
        rgba="0.8 0.2 0.2 1"
      />

      <site
        name="tip"
        pos="0 0 -0.6"
        size="0.03"
        rgba="0 1 0 1"
      />
    </body>
  </worldbody>

  <actuator>
    <motor
      name="hinge_motor"
      joint="hinge"
      gear="1"
      ctrllimited="true"
      ctrlrange="-20 20"
    />
  </actuator>
</mujoco>
"""


def print_model_info(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    print("=== Model info ===")
    print("nq:", model.nq)
    print("nv:", model.nv)
    print("nu:", model.nu)
    print("timestep:", model.opt.timestep)

    print("\n=== Names ===")
    print("joint id:", model.joint("hinge").id)
    print("actuator id:", model.actuator("hinge_motor").id)

    print("\n=== Initial data ===")
    print("qpos:", data.qpos)
    print("qvel:", data.qvel)
    print("ctrl:", data.ctrl)


def main() -> None:
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)
            
            elapsed = time.time() - step_start
            sleep_time = model.opt.timestep - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


if __name__ == "__main__":
    main()