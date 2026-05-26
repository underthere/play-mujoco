import time

import mujoco
import mujoco.viewer


XML = """
<mujoco model="drop_box">
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <worldbody>
    <light name="top_light" pos="0 0 3"/>

    <geom
      name="floor"
      type="plane"
      size="2 2 0.1"
      rgba="0.7 0.7 0.7 1"
    />

    <body name="box_body" pos="0 0 1">
      <freejoint name="box_freejoint"/>
      <geom
        name="box_geom"
        type="box"
        size="0.1 0.1 0.1"
        mass="1.0"
        rgba="0.8 0.2 0.2 1"
      />
    </body>
  </worldbody>
</mujoco>
"""


def print_model_info(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    print("=== Model info ===")
    print("nq:", model.nq)          # qpos length
    print("nv:", model.nv)          # qvel length
    print("nu:", model.nu)          # ctrl length
    print("nbody:", model.nbody)
    print("ngeom:", model.ngeom)
    print("timestep:", model.opt.timestep)

    print("\n=== Initial data ===")
    print("time:", data.time)
    print("qpos:", data.qpos)
    print("qvel:", data.qvel)
    print("ctrl:", data.ctrl)


def main() -> None:
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    print_model_info(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()

            mujoco.mj_step(model, data)

            # 每隔约 0.5 秒打印一次 box 高度
            if int(data.time * 2) != int((data.time - model.opt.timestep) * 2):
                box_z = data.body("box_body").xpos[2]
                print(f"time={data.time:.3f}, box_z={box_z:.3f}")

            viewer.sync()

            # 简单按仿真 timestep 近似实时运行
            elapsed = time.time() - step_start
            sleep_time = model.opt.timestep - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


if __name__ == "__main__":
    main()