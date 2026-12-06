"""Align the pinned V-JEPA Policy LIBERO client with its serving contract.

Target upstream revision: d0e75c44463f85942f3580813fbcfe904cc0cf15.
Run against a checkout of breez3young/VJEPA-Policy. This is an explicit
evaluation-only source change; it does not alter training or checkpoints.
"""

import argparse
from pathlib import Path
import subprocess


UPSTREAM = "d0e75c44463f85942f3580813fbcfe904cc0cf15"


def replace_once_or_done(text: str, old: str, new: str) -> str:
    if new in text:
        return text
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Pinned VJEPA-Policy checkout")
    args = parser.parse_args()
    repo = args.repo.resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != UPSTREAM:
        raise SystemExit(f"Expected upstream {UPSTREAM}, got {commit}")

    client = repo / "examples/libero/run_libero_client.py"
    text = client.read_text()
    for old, new in {
        '"observation/image": img,': '"observation.images.image": img,',
        '"observation/wrist_image": wrist_img,': '"observation.images.wrist_image": wrist_img,',
        '"observation/image_past": past_img,': '"observation.images.image_past": past_img,',
        '"observation/wrist_image_past": past_wrist,': '"observation.images.wrist_image_past": past_wrist,',
        '"observation/state": np.concatenate(': '"observation.state": np.concatenate(',
        '"prompt": str(task_description),': '"task": [str(task_description)],',
    }.items():
        text = replace_once_or_done(text, old, new)
    client_text = text

    server = repo / "src/vjepa_policy/policy_serving/libero.py"
    text = server.read_text()
    old = '''    def _to_uint8_hwc(image):
        if image.ndim == 4:
            image = image.squeeze(0)
        image = (image.float() * 255.0).clamp(0, 255).round().to(torch.uint8)
        return image.permute(1, 2, 0).cpu().numpy()
'''
    new = '''    def _to_uint8_hwc(image):
        if isinstance(image, np.ndarray):
            if image.ndim == 4:
                image = image.squeeze(0)
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
                raise ValueError(f"Expected uint8 HWC image, got {image.shape} {image.dtype}")
            return np.ascontiguousarray(image)
        if image.ndim == 4:
            image = image.squeeze(0)
        image = (image.float() * 255.0).clamp(0, 255).round().to(torch.uint8)
        return image.permute(1, 2, 0).cpu().numpy()
'''
    server_text = replace_once_or_done(text, old, new)
    # This run's RLDS-to-LeRobot converter preserved raw LIBERO gripper
    # commands (-1=open, +1=close). The upstream serving adapter assumes
    # 0/1 labels, so its 1-2*g conversion reverses these commands.
    gripper_conversion = "    action[..., -1] = 1.0 - 2.0 * action[..., -1]\n"
    if server_text.count(gripper_conversion) == 1:
        server_text = server_text.replace(gripper_conversion, "")
    elif server_text.count(gripper_conversion) != 0:
        raise ValueError("Unexpected gripper conversion block")
    launcher = repo / "examples/libero/evaluate_policy.sh"
    launcher_text = replace_once_or_done(
        launcher.read_text(),
        '"MUJOCO_EGL_DEVICE_ID=$gpu"',
        '"MUJOCO_EGL_DEVICE_ID=0"',
    )
    launcher_text = replace_once_or_done(
        launcher_text,
        '    "CUDA_VISIBLE_DEVICES=$gpu"\n',
        '    "CUDA_VISIBLE_DEVICES=${EVAL_GPUS:-0,1,2,3}"\n',
    )
    client.write_text(client_text)
    server.write_text(server_text)
    launcher.write_text(launcher_text)
    print("LIBERO_EVAL_PROTOCOL_OK", repo)


if __name__ == "__main__":
    main()
