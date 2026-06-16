# Third-party assets

This submission vendors the **LEAP Hand** MuJoCo model from the
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/leap_hand).

- Files: `assets/leap_hand/right_hand.xml` and `assets/leap_hand/assets/*.obj`
- License: MIT — see `assets/leap_hand/LICENSE` (Copyright 2023 Ananye Agarwal)

`right_hand.xml` is unmodified. Only the mesh files referenced by the **right**
hand are included (the left-hand meshes are omitted to keep the submission small).

Everything else in this folder — the manipulation scene
(`assets/leap_hand/dexlab_scene.xml`), the controller, the renderer, and the demo
scripts — is original work for Robothon 2026.
