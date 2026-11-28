# PC VR (OpenXR) for vk_gaussian_splatting

This fork can draw a 3D Gaussian Splat PLY in stereo on a Meta Quest 3 through a PC VR runtime. The path is opt-in. Without `--vr`, or when no OpenXR loader or runtime is present, the process is the normal desktop viewer.

The implementation is original to this fork and stays under Apache-2.0. The OpenXR headers come from the Khronos OpenXR-SDK (Apache-2.0), fetched by CMake. The loader (`openxr_loader.dll` / `libopenxr_loader.so.1`) is loaded at runtime, so a machine without a runtime can still launch the desktop viewer. Nothing here is taken from Inria gaussian-splatting, diff-gaussian-rasterization, VRSplat, SIBR, or CLOD-3DGS.

## What was checked, and what was not

On a Linux machine with Vulkan SDK 1.4.363 headers, the `vk_gaussian_splatting` target configured and compiled with `-DVKGS_WITH_OPENXR=ON -DUSE_DLSS=OFF`. `tests/vr_projection_test.cpp` passed: the symmetric eye matches this renderer's `perspectiveRH_ZO` plus Vulkan Y flip, near maps to NDC z = 0 and far to 1 (not reversed-Z), camera +Y maps to negative NDC Y, and an asymmetric frustum maps its side planes to NDC x = -1 and +1.

Running `./vk_gaussian_splatting --vr` with no active runtime logs the failure and continues into the desktop Vulkan path. That desktop `vkCreateInstance` then failed on this machine with `VK_ERROR_INCOMPATIBLE_DRIVER` because there is no Vulkan 1.4 GPU ICD. No headset, no Quest Link session, and no NVIDIA GPU were available, so none of the following have been observed on a device: swapchain images, stereo poses, controller actions, or frame rate. Treat the checklist at the bottom as the first real test, not as a claim that it already passed.

## Windows build

Tested-against toolchain for this sample, not something that was executed on Windows here:

- Visual Studio 2022, C++ desktop workload
- CMake 3.22 or newer
- Vulkan SDK **1.4.341 or newer** (nvpro_core2 refuses older SDKs). 1.4.363 was used for the Linux compile.
- An OpenXR runtime installed and set as the active runtime before you launch (see below)

From a "x64 Native Tools Command Prompt for VS 2022":

```bat
git clone --recurse-submodules https://github.com/spacetime53/Test00.git
cd Test00
cmake -S . -B build -DVKGS_WITH_OPENXR=ON
cmake --build build --config Release
build\Release\vk_gaussian_splatting.exe --vr path\to\model.ply
```

`--vr` takes no value. Scene placement and the other VR settings also have their own flags (`--vrScale`, `--vrYaw`, `--vrFlip`, `--vrPosition x y z`, `--vrResolutionScale`, `--vrPerEyeSort`, `--vrReuseSort`, `--vrMoveSpeed`, `--vrSnapTurn`, `--vrNear`, `--vrFar`). The same controls are in the **VR** panel.

`VKGS_WITH_OPENXR=OFF` builds the desktop viewer without fetching OpenXR headers.

## Which runtime is active

Windows has one active OpenXR runtime, stored in the registry value `ActiveRuntime` under `HKLM\SOFTWARE\Khronos\OpenXR\1`. Only that runtime receives the session. Set it before launch, then start the link so the runtime can see the headset. `--vr` asks the runtime for a system id at startup; if the headset link is down, the session is not created and the desktop viewer still opens.

- **Meta Quest Link / Air Link.** Install the Meta Quest software, connect the headset (cable or Air Link), and in the Quest software set the OpenXR runtime to Meta. The runtime JSON is typically `C:\Program Files\Oculus\Support\oculus-runtime\oculus_openxr_64.json`. Leave Link running.
- **Virtual Desktop.** Install the Virtual Desktop Streamer, connect the headset, and in the Streamer set the OpenXR runtime to VDXR. That replaces the Meta or SteamVR runtime until you switch it back.
- **SteamVR, Steam Link, ALVR.** Start SteamVR and use its settings to set SteamVR as the current OpenXR runtime (`steamxr_win64.json`). ALVR and Steam Link both present the headset through SteamVR's OpenXR runtime.

Quest Touch controllers are bound through `/interaction_profiles/oculus/touch_controller`. A runtime that only exposes `/interaction_profiles/khr/simple_controller` can still reset the rig (select click) but has no thumbstick, so it cannot move or turn.

## Controls

- Left thumbstick: smooth locomotion, relative to where the head is facing, on the stage floor.
- Left grip held, left stick Y: scene scale.
- Right thumbstick X: snap turn about the head (default 45 degrees).
- Right trigger: multiplies move speed by up to 2.
- A button, or the simple-controller select click: reset the locomotion rig. Scene scale, flip, and position are not reset.
- **Reset rig** in the VR panel does the same thing.

VSync is turned off once the stereo session is running so the desktop present does not add a second wait on top of `xrWaitFrame`. The mirror window keeps updating if it is minimized.

## Scene scale and orientation

PLY files are not in a shared coordinate system. Many COLMAP / original 3DGS captures are Y-down. This viewer, and OpenXR stage space, are Y-up.

- **Flip = Rotate 180 X** turns a Y-down capture into Y-up (Z flips as well). Try this first on an INRIA-style PLY. **Flip = None** if the file is already Y-up (some Postshot and similar exports).
- **Scale** is a uniform scale about the origin. Start at 1 and change it with the left grip, or set `--vrScale`.
- **Position** moves the model in meters. **Yaw** turns it after the flip.
- These apply only while a VR session is running, including the mirror. The desktop camera is unchanged when VR is off.

The splat pipeline forced on for the session is mesh shaders when the GPU has them, otherwise the vertex raster path, with the GPU radix sort. Lighting, depth of field, and DLSS are turned off for the session and restored when it stops. Those features either add attachments the VR pass does not bind or cost too much for 72–90 Hz.

## Settings for about 500k to 1M splats

These are starting points, not measurements. Nothing here was timed on a Quest.

- Resolution scale **0.6 to 0.75**. The swapchain stays at the runtime's recommended eye size; the raster target is smaller and blit up. Quest 3 eyes are large enough that 1.0 is unlikely to hold 90 Hz at a million splats.
- Leave **Sort each eye** off. One sort from the midpoint is the default. The cull frustum is the union of the two eye FOVs plus extra dilation, so a splat that only one eye can see is not dropped. The sort order itself is the midpoint's order. That is usually acceptable because the eyes are a few centimetres apart. Turn per-eye sort on only if transparency at the edges is wrong and you can afford a second radix sort.
- Leave **Reuse sort when still** on. If the midpoint moves less than about 5 mm and 0.35 degrees, the previous index buffer is kept. A real turn still sorts. This is the main way a still shot stays inside a 72–90 Hz budget. It is not a substitute for a lower resolution scale while you are moving.
- Spherical harmonics degree 0 or 1 if the frame time is still high. Degree 3 is the quality setting, not the VR setting.
- The mirror overlay shows CPU time after `xrWaitFrame` returns, through `xrEndFrame`, and the runtime's predicted display period (11.1 ms is 90 Hz, 13.9 ms is 72 Hz). The CPU number is not a GPU timestamp. There is no fence wait after submit.

## Foveation

`XR_FB_foveation` and its Vulkan companion are Quest standalone extensions. PC runtimes (Quest Link, SteamVR, Virtual Desktop) do not expose them to this app. The practical controls are resolution scale and the sort options above. Fixed foveated rendering by shading the periphery at a lower rate would need a fragment-shading-rate attachment. That is not wired, because the expensive part of this raster path is the distance compute and the radix sort, not the fragment shader.

## Dynamic splats later

`OpenXrSession::setSplatFramePrepare` is called at the start of the VR command buffer, after `xrWaitFrame`, with `predictedDisplayTime` in nanoseconds. A future 4DGS source can upload that frame's splat attributes there. Sorting and the eye draws stay as they are. 4DGS itself is not implemented.

## Known limitations

- No headset run has been done. Poses, swapchain layouts, and the action maps are written to the OpenXR 1.1 spec and to `XR_KHR_vulkan_enable2`, and the projection math matches the desktop camera on paper. They are still untested on Link, VDXR, and SteamVR.
- The Vulkan device is created by the runtime only when `--vr` is passed and a system id exists at launch. Turning VR on from the panel cannot recreate the device. If the link was down at launch, restart with `--vr` after the runtime sees the headset.
- VR renders the fast raster path only. Ray tracing, hybrid, 3DGUT, lighting, and DLSS are not used for the eyes.
- One midpoint sort is not a correct per-eye order. Expect small transparency differences between the eyes on overlapping splats.
- Reusing a sort while the head is still can leave a splat missing at the extreme edge until the next sort. The widened frustum is there to make that rare.
- The swapchain format must be `VK_FORMAT_R8G8B8A8_UNORM` or `VK_FORMAT_R8G8B8A8_SRGB`. A runtime that only offers BGRA is refused, with the format list in the log.
- An sRGB swapchain with resolution scale below 1 upscales in UNORM and then copies the bits, so the compositor decodes once. Filtering those already-encoded values is not a correct sRGB upsample.
- Index controllers are not given their own bindings. SteamVR can still emulate Touch, or the simple-controller reset binding applies.
- The mirror is the left eye, scaled into the viewport. It is not a third, centered camera.

## Test checklist (NVIDIA PC + Quest 3)

Do this with the runtime set and the headset awake before launch.

1. `vk_gaussian_splatting.exe model.ply` with no `--vr`. Confirm the desktop viewer is unchanged.
2. Stop the runtime, or clear the active runtime, and launch with `--vr`. Confirm a clear log line and that the desktop viewer still opens.
3. Set Quest Link as the active runtime, connect the headset, launch `--vr model.ply`. The mirror should show a moving stereo view, and the headset should show the same scene in both eyes without a doubled image or a swapped eye.
4. Repeat with Virtual Desktop's VDXR runtime, then with SteamVR. Only one of those can be active at a time.
5. Confirm the floor stays down with **Flip = Rotate 180 X** on a Y-down PLY, and with **Flip = None** on a Y-up PLY. Scale and position should move the model, not the controllers.
6. Left stick moves with the head, including after a snap turn. Right stick snaps. A resets the rig only. Grip changes scale. Trigger changes speed.
7. At about 500k and about 1M splats, compare resolution scale 1.0, 0.75, and 0.6. Record the overlay's period and CPU time, and whether the runtime is dropping frames (Link and SteamVR both have their own frame-time graphs).
8. Toggle **Sort each eye** and **Reuse sort when still** and look for missing edge splats or transparency pops while turning.
9. Unplug the headset mid-session. The app should log the session loss or exit and keep the desktop window. Relaunch is the supported way to connect again.
