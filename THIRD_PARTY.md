# Model provenance

The following upstream material retains its original MIT license.
The repository's MITNC terms apply to original contributions only.

| Upstream revision | Material | Notice |
| --- | --- | --- |
| [agilexrobotics/agx_arm_urdf](https://github.com/agilexrobotics/agx_arm_urdf/tree/680fa925cd00db7e2628563d2edc5540963045de) | NERO arm links, flange, both fingers and the basis of the adapted URDF | [MIT, 2026 aalicecc](licenses/agx_arm_urdf.txt) |
| [agilexrobotics/piper_ros](https://github.com/agilexrobotics/piper_ros/tree/ac41fcbcdda598f01b51cf6175ed9a24d0dacadc) | Piper gripper base | [MIT, 2024 RosenYin](licenses/piper_ros.txt) |

All 12 binary meshes in `assets/meshes/` match the upstream Git blob IDs at the revisions above.
The base, flange and seven arm links use their original names from `nero/meshes/`.
The two finger meshes correspond to `agx_gripper/meshes/gripper_link1.stl` and `gripper_link2.stl`.
The gripper base corresponds to `src/piper_description/meshes/gripper_base.STL`.

The combined URDF removes visuals, simplifies mesh paths and adds the gripper mount and wrist camera collision geometry.
The geometry is a model of a particular setup.
External libraries, optional model weights and hardware SDKs are separately distributed under their respective terms.
