"""Extract one office episode's raw streams from mcap into an npz + hevc bitstream."""
import json, struct, sys
from pathlib import Path
import numpy as np
from mcap_lite import Mcap, Decoder, CDR, decode_msg

VIDEO_TOPIC = "/clawbot_cam_right/color/image_raw/ffmpeg"


def stamp(h):
    return h["stamp"]["sec"] + h["stamp"]["nanosec"] * 1e-9


def collect(mcap_path, out_dir, tag):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    m = Mcap(mcap_path)
    topics = ["/arm/joint_states", "/hand/joint_states", "/joint_ee_state", "/wbc_teleop/ee_action",
              "/hand/right_hand_controller/command", "/right_hand/gesture_cmd", "/right_hand/gesture_status",
              "/data/sub_task", VIDEO_TOPIC]
    decs = {t: Decoder(m, t) for t in topics}
    acc = {k: [] for k in ["arm_t", "arm_q", "hand_t", "hand_q", "ee_t", "ee_p", "act_t", "act_p",
                           "hcmd_t", "hcmd_q", "vid_t", "vid_pts"]}
    gcmd, gstat, subtask, hcmd_action = [], [], [], []
    hevc = bytearray()
    for topic, lt, pl in m.messages(topics):
        d = decs[topic](pl)
        if topic == "/arm/joint_states":
            if len(d["position"]) != 6:
                continue
            acc["arm_t"].append(stamp(d["header"])); acc["arm_q"].append(d["position"])
        elif topic == "/hand/joint_states":
            if len(d["position"]) != 6:
                continue
            acc["hand_t"].append(stamp(d["header"])); acc["hand_q"].append(d["position"])
        elif topic == "/joint_ee_state":
            p = d["arm_ee_state"]["right_ee_pose"]; q = p["orientation"]; x = p["position"]
            acc["ee_t"].append(stamp(d["header"])); acc["ee_p"].append([x["x"], x["y"], x["z"], q["x"], q["y"], q["z"], q["w"]])
        elif topic == "/wbc_teleop/ee_action":
            p = d["right_ee_action"]; q = p["orientation"]; x = p["position"]
            acc["act_t"].append(stamp(d["header"])); acc["act_p"].append([x["x"], x["y"], x["z"], q["x"], q["y"], q["z"], q["w"]])
        elif topic == "/hand/right_hand_controller/command":
            if len(d["position"]) != 6:
                continue
            acc["hcmd_t"].append(lt * 1e-9); acc["hcmd_q"].append(d["position"]); hcmd_action.append(d["action"])
        elif topic == "/right_hand/gesture_cmd":
            gcmd.append((lt * 1e-9, d["data"]))
        elif topic == "/right_hand/gesture_status":
            gstat.append((lt * 1e-9, d["data"]))
        elif topic == "/data/sub_task":
            subtask.append((lt * 1e-9, d["data"]))
        elif topic == VIDEO_TOPIC:
            acc["vid_t"].append(stamp(d["header"])); acc["vid_pts"].append(d["pts"]); hevc += d["data"]
    arrs = {k: np.asarray(v, dtype=np.float64) for k, v in acc.items()}
    arrs["hcmd_action"] = np.asarray(hcmd_action)
    np.savez(out_dir / f"{tag}_raw.npz", **arrs)
    (out_dir / f"{tag}.h265").write_bytes(bytes(hevc))
    (out_dir / f"{tag}_events.json").write_text(json.dumps({"gesture_cmd": gcmd, "gesture_status": gstat, "sub_task": subtask}, ensure_ascii=False, indent=1))
    return arrs


if __name__ == "__main__":
    mcap_path, out_dir, tag = sys.argv[1:4]
    a = collect(mcap_path, out_dir, tag)
    for k, v in a.items():
        print(k, v.shape)
