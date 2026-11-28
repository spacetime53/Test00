/*
 * Copyright (c) 2026, the vk_gaussian_splatting authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * OpenXR view and projection matrices for this renderer.
 *
 * The formulas follow the OpenXR specification (pose is the eye in the
 * reference space; view is its inverse; FOV angles are on the OpenXR
 * right-handed view axes +X right, +Y up, -Z forward) and the Vulkan clip
 * convention used by XrMatrix4x4f_CreateProjection in
 * OpenXR-SDK-Source/src/common/xr_linear.h (Apache-2.0) for GRAPHICS_VULKAN:
 * zero-to-one depth, Y down in NDC. This renderer does NOT use reversed-Z.
 * nvutils::CameraManipulator::getPerspectiveMatrix() is glm::perspectiveRH_ZO
 * with element [1][1] negated, which is the symmetric special case of the
 * same convention. This file is original; it is not copied from xr_linear.h.
 */

#pragma once

#include <cmath>
#include <string>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>

namespace vk_gaussian_splatting {

// Column-vector, column-major. Maps OpenXR view space to Vulkan clip:
// x [-1, 1], y [-1, 1] with -1 at the top, z [0, 1] (near -> 0, far -> 1).
inline glm::mat4 vrProjectionVulkan(float angleLeft, float angleRight, float angleUp, float angleDown, float nearZ, float farZ)
{
  const float tanLeft  = std::tan(angleLeft);
  const float tanRight = std::tan(angleRight);
  const float tanUp    = std::tan(angleUp);
  const float tanDown  = std::tan(angleDown);

  const float tanWidth = tanRight - tanLeft;
  // Vulkan NDC Y points down, so the height uses down - up (negative for a
  // typical headset FOV). That bakes in the same Y flip as
  // perspectiveRH_ZO()[1][1] *= -1, including the off-axis term.
  const float tanHeight = tanDown - tanUp;

  glm::mat4 p(0.0f);
  p[0][0] = 2.0f / tanWidth;
  p[2][0] = (tanRight + tanLeft) / tanWidth;

  p[1][1] = 2.0f / tanHeight;
  p[2][1] = (tanUp + tanDown) / tanHeight;

  // Finite far plane, Vulkan [0, 1] Z. offsetZ is 0 (not the OpenGL near offset).
  p[2][2] = -farZ / (farZ - nearZ);
  p[2][3] = -1.0f;
  p[3][2] = -(farZ * nearZ) / (farZ - nearZ);
  return p;
}

// Inverse of an OpenXR rigid pose. orientation rotates view space into the
// reference space (GLM w, x, y, z). OpenXR stores the quaternion as x, y, z, w.
inline glm::mat4 vrViewFromPose(const glm::vec3& position, const glm::quat& orientation)
{
  const glm::mat3 rotation = glm::mat3_cast(orientation);
  const glm::mat3 inverseRotation = glm::transpose(rotation);
  const glm::vec3 translation     = -(inverseRotation * position);

  glm::mat4 view(1.0f);
  view[0] = glm::vec4(inverseRotation[0], 0.0f);
  view[1] = glm::vec4(inverseRotation[1], 0.0f);
  view[2] = glm::vec4(inverseRotation[2], 0.0f);
  view[3] = glm::vec4(translation, 1.0f);
  return view;
}

// Scene placement. flipMode: 0 none, 1 = 180 deg about X (Y-down PLY to Y-up),
// 2 = 180 deg about Z. Yaw is applied after the flip, about world Y.
// Column-vector: translate * yaw * flip * scale.
inline glm::mat4 vrSceneModel(float scale, float yawDegrees, int flipMode, const glm::vec3& position)
{
  const glm::mat4 identity(1.0f);
  glm::mat4       flip = identity;
  if(flipMode == 1)
    flip = glm::rotate(identity, glm::radians(180.0f), glm::vec3(1.0f, 0.0f, 0.0f));
  else if(flipMode == 2)
    flip = glm::rotate(identity, glm::radians(180.0f), glm::vec3(0.0f, 0.0f, 1.0f));

  const glm::mat4 yaw = glm::rotate(identity, glm::radians(yawDegrees), glm::vec3(0.0f, 1.0f, 0.0f));
  const float     s   = scale > 0.0f ? scale : 1.0f;
  return glm::translate(identity, position) * yaw * flip * glm::scale(identity, glm::vec3(s));
}

inline bool vrProjectionSelfTest(std::string* error)
{
  const auto fail = [&](const char* message) {
    if(error)
      *error = message;
    return false;
  };

  const float     half  = glm::radians(30.0f);
  const float     nearZ = 0.05f;
  const float     farZ  = 100.0f;
  const glm::mat4 ours  = vrProjectionVulkan(-half, half, half, -half, nearZ, farZ);
  glm::mat4       ref   = glm::perspectiveRH_ZO(glm::radians(60.0f), 1.0f, nearZ, farZ);
  ref[1][1] *= -1.0f;
  for(int c = 0; c < 4; ++c)
  {
    for(int r = 0; r < 4; ++r)
    {
      if(std::abs(ours[c][r] - ref[c][r]) > 1.0e-4f)
        return fail("symmetric OpenXR FOV does not match perspectiveRH_ZO with the Vulkan Y flip");
    }
  }

  const glm::vec4 nearClip = ours * glm::vec4(0.0f, 0.0f, -nearZ, 1.0f);
  const glm::vec4 farClip  = ours * glm::vec4(0.0f, 0.0f, -farZ, 1.0f);
  const float     nearNdc  = nearClip.z / nearClip.w;
  const float     farNdc   = farClip.z / farClip.w;
  if(std::abs(nearNdc) > 1.0e-4f || std::abs(farNdc - 1.0f) > 1.0e-3f)
    return fail("projection is not Vulkan zero-to-one (near -> 0, far -> 1)");

  const glm::vec4 upClip = ours * glm::vec4(0.0f, 1.0f, -2.0f, 1.0f);
  if(upClip.y / upClip.w >= 0.0f)
    return fail("camera +Y did not map to negative Vulkan NDC Y");

  // Off-axis: a point on the left edge of an asymmetric frustum is NDC x = -1.
  const float     leftAngle = -0.6f;
  const float     rightAngle = 0.4f;
  const glm::mat4 offAxis = vrProjectionVulkan(leftAngle, rightAngle, 0.5f, -0.4f, 0.1f, 50.0f);
  const glm::vec4 leftEdge = offAxis * glm::vec4(std::tan(leftAngle), 0.0f, -1.0f, 1.0f);
  const glm::vec4 rightEdge = offAxis * glm::vec4(std::tan(rightAngle), 0.0f, -1.0f, 1.0f);
  if(std::abs(leftEdge.x / leftEdge.w + 1.0f) > 1.0e-3f || std::abs(rightEdge.x / rightEdge.w - 1.0f) > 1.0e-3f)
    return fail("asymmetric OpenXR FOV did not map the side planes to NDC x = +/-1");

  const glm::quat identity(1.0f, 0.0f, 0.0f, 0.0f);
  const glm::mat4 view = vrViewFromPose(glm::vec3(0.0f, 1.0f, 2.0f), identity);
  const glm::vec4 atEye = view * glm::vec4(0.0f, 1.0f, 2.0f, 1.0f);
  const glm::vec4 ahead = view * glm::vec4(0.0f, 1.0f, 1.0f, 1.0f);
  if(glm::length(glm::vec3(atEye)) > 1.0e-4f)
    return fail("view matrix did not place the pose position at the eye origin");
  if(std::abs(ahead.x) > 1.0e-4f || std::abs(ahead.y) > 1.0e-4f || std::abs(ahead.z + 1.0f) > 1.0e-4f)
    return fail("view matrix forward is not OpenXR -Z");

  return true;
}

}  // namespace vk_gaussian_splatting
