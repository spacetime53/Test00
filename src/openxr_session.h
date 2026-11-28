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
 * PC OpenXR session (XR_KHR_vulkan_enable2) for a desktop mirror plus a headset.
 * The OpenXR loader is loaded at runtime so the viewer still starts when no
 * runtime is installed. 4DGS is not implemented; setSplatFramePrepare() is the
 * hook a later dynamic splat source would use once predictedDisplayTime is known.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <glm/mat4x4.hpp>
#include <glm/vec3.hpp>
#include <glm/gtc/quaternion.hpp>
#include <vulkan/vulkan_core.h>

namespace vk_gaussian_splatting {

// One eye after xrLocateViews / xrAcquireSwapchainImage. Poses are in the
// stage (or local) reference space, before locomotion and scene placement.
struct OpenXrEye
{
  bool       acquired        = false;
  bool       poseValid       = false;
  bool       firstUse        = true;
  VkImage    image           = VK_NULL_HANDLE;
  VkExtent2D swapchainExtent = {0, 0};
  glm::vec3  position        = {0.0f, 0.0f, 0.0f};
  glm::quat  orientation     = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
  float      angleLeft       = 0.0f;
  float      angleRight      = 0.0f;
  float      angleUp         = 0.0f;
  float      angleDown       = 0.0f;
};

// Called at the start of the VR render, after xrWaitFrame, with the command
// buffer that will sort and draw. A future 4DGS source can upload the splat
// state for predictedDisplayTimeNs here. Static 3DGS leaves this empty.
using OpenXrSplatFramePrepare = std::function<void(VkCommandBuffer cmd, int64_t predictedDisplayTimeNs)>;

class OpenXrSession
{
public:
  OpenXrSession() = default;
  ~OpenXrSession();

  OpenXrSession(const OpenXrSession&)            = delete;
  OpenXrSession& operator=(const OpenXrSession&) = delete;

  // Load the OpenXR loader, create an instance, and pick an HMD system.
  // Failure leaves the process usable as a desktop viewer.
  bool startup();

  // Destroy the session (call while the VkDevice still exists) and then the
  // instance (call after the VkDevice and VkInstance are destroyed).
  void shutdownSession();
  void shutdownInstance();

  bool readyForVulkan() const { return m_readyForVulkan; }
  const std::string& status() const { return m_status; }
  const std::string& runtimeName() const { return m_runtimeName; }
  const std::string& systemName() const { return m_systemName; }

  void appendInstanceExtensions(std::vector<const char*>& extensions) const;
  void appendDeviceExtensions(std::vector<const char*>& extensions) const;

  // nvvk::Context calls vkCreateInstance / vkCreateDevice directly. The OpenXR
  // spec requires xrCreateVulkanInstanceKHR / xrCreateVulkanDeviceKHR so the
  // runtime can add extensions and pNext structures. These hooks redirect the
  // volk entry points for the duration of context creation.
  bool beginVulkanInterception();
  void reinstallDeviceInterception();
  void endVulkanInterception();
  bool runtimeAcceptedVulkan() const { return m_vulkanAccepted; }

  // After the VkInstance exists, force the GPU the runtime returned from
  // xrGetVulkanGraphicsDevice2KHR. Returns false if that device is not in the list.
  bool chooseRuntimeDevice(VkInstance instance, int32_t& forceGpuIndex);

  // After the VkDevice exists. Creates the session, action sets, and swapchains
  // when the runtime accepted the Vulkan objects.
  void onVulkanReady(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device, uint32_t queueFamily, uint32_t queueIndex);

  void pollEvents();
  void beginFrame();
  void endFrame();

  bool sessionRunning() const { return m_sessionRunning; }
  bool shouldRenderEyes() const { return m_shouldRenderEyes; }
  int  eyeCount() const { return m_eyeCount; }
  const OpenXrEye& eye(int index) const { return m_eyes[index]; }

  VkFormat   swapchainFormat() const { return m_swapchainFormat; }
  bool       swapchainIsSrgb() const { return m_swapchainIsSrgb; }
  glm::mat4  rig() const { return m_rig; }
  void       resetRig();

  int64_t predictedDisplayTimeNs() const { return m_predictedDisplayTime; }
  float   cpuFrameMs() const { return m_cpuFrameMs; }
  float   displayPeriodMs() const { return m_displayPeriodMs; }

  void setSplatFramePrepare(OpenXrSplatFramePrepare callback) { m_splatFramePrepare = std::move(callback); }
  const OpenXrSplatFramePrepare& splatFramePrepare() const { return m_splatFramePrepare; }

  void setPresented(bool presented) { m_presented = presented; }
  void setFrameStats(uint32_t splatCount, VkExtent2D renderExtent, VkExtent2D swapExtent);

  uint32_t   lastSplatCount() const { return m_lastSplatCount; }
  VkExtent2D lastRenderExtent() const { return m_lastRenderExtent; }
  VkExtent2D lastSwapExtent() const { return m_lastSwapExtent; }

  void requestStart();
  void requestStop();
  bool canStart() const { return m_instance != 0 && m_systemId != 0 && m_device != VK_NULL_HANDLE && m_vulkanAccepted; }

private:
  struct Loader;
  struct Dispatch;

  struct Impl;
  friend struct OpenXrHookBridge;

  VkResult interceptCreateInstance(const VkInstanceCreateInfo* createInfo, const VkAllocationCallbacks* allocator, VkInstance* instance);
  VkResult interceptCreateDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo* createInfo, const VkAllocationCallbacks* allocator, VkDevice* device);

  bool loadLoader();
  bool createXrInstance();
  bool loadDispatch();
  bool resolveSystem();
  bool cacheVulkanExtensions();
  bool checkVulkanApiVersion();
  bool createActions();
  bool createSessionObjects();
  void destroySessionObjects();
  void handleSessionState();
  void beginSession();
  void endSessionRunning();
  void syncActionsAndLocomotion();
  void applyYawAroundHead(float deltaRadians, const glm::vec3& headStage);
  void setStatus(const std::string& text);

  std::string m_status = "VR off";
  std::string m_runtimeName;
  std::string m_systemName;

  void* m_loader = nullptr;
  bool  m_readyForVulkan = false;
  bool  m_vulkanAccepted = false;
  bool  m_sessionRunning = false;
  bool  m_shouldRenderEyes = false;
  bool  m_presented        = false;
  bool  m_frameBegun       = false;
  bool  m_actionsAttached  = false;
  bool  m_snapArmed        = true;
  bool  m_haveLastTime     = false;

  int m_eyeCount = 0;
  OpenXrEye m_eyes[2]{};

  VkFormat m_swapchainFormat = VK_FORMAT_UNDEFINED;
  bool     m_swapchainIsSrgb = false;

  glm::mat4 m_rig{1.0f};

  int64_t  m_predictedDisplayTime = 0;
  int64_t  m_lastDisplayTime      = 0;
  int64_t  m_cpuStartNs           = 0;
  float    m_cpuFrameMs           = 0.0f;
  float    m_displayPeriodMs      = 0.0f;
  uint32_t m_lastSplatCount       = 0;
  VkExtent2D m_lastRenderExtent{};
  VkExtent2D m_lastSwapExtent{};

  OpenXrSplatFramePrepare m_splatFramePrepare;

  // Opaque OpenXR handles. Stored as uint64_t so this header does not include openxr.h
  // (the X11/Vulkan "Status" macro and the size of that header stay out of the renderer).
  uint64_t m_instance = 0;
  uint64_t m_systemId = 0;
  uint64_t m_session  = 0;
  uint64_t m_space    = 0;
  uint64_t m_actionSet = 0;
  uint64_t m_actionLocomotion = 0;
  uint64_t m_actionTurn       = 0;
  uint64_t m_actionReset      = 0;
  uint64_t m_actionSpeed      = 0;
  uint64_t m_actionScale      = 0;
  uint64_t m_handLeft         = 0;
  uint64_t m_handRight        = 0;
  uint64_t m_swapchain[2]     = {0, 0};

  VkInstance       m_vkInstance       = VK_NULL_HANDLE;
  VkPhysicalDevice m_physicalDevice   = VK_NULL_HANDLE;
  VkDevice         m_device           = VK_NULL_HANDLE;
  uint32_t         m_queueFamily      = 0;
  uint32_t         m_queueIndex       = 0;

  int     m_sessionState = 0;
  int64_t m_blendMode    = 1;  // XR_ENVIRONMENT_BLEND_MODE_OPAQUE, replaced if the runtime lacks it

  std::vector<std::string> m_instanceExtensionStorage;
  std::vector<std::string> m_deviceExtensionStorage;

  // Per swapchain image: has this image been transitioned out of UNDEFINED?
  std::vector<uint8_t> m_imageInitialized[2];
  uint32_t             m_acquiredIndex[2] = {0, 0};

  Impl* m_impl = nullptr;
};

}  // namespace vk_gaussian_splatting
