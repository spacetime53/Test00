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
 * OpenXR session for PC VR. Call order follows the OpenXR 1.0/1.1 specification
 * (xrWaitFrame, xrBeginFrame, xrLocateViews at predictedDisplayTime, acquire,
 * wait, render, release, xrEndFrame) and XR_KHR_vulkan_enable2
 * (xrGetVulkanGraphicsRequirements2KHR, xrCreateVulkanInstanceKHR,
 * xrGetVulkanGraphicsDevice2KHR, xrCreateVulkanDeviceKHR).
 *
 * The Vulkan entry-point hooks exist because nvvk::Context creates the instance
 * and device itself. volkLoadInstance() replaces vkCreateDevice, so the device
 * hook is installed again after the instance exists.
 *
 * Not derived from Inria / SIBR / VRSplat / CLOD-3DGS. The loader is the
 * Khronos OpenXR-SDK loader (Apache-2.0), loaded at runtime.
 */

#include "openxr_session.h"

#include "parameters.h"
#include "vr_projection.hpp"

#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>

#include <volk.h>

#define XR_NO_PROTOTYPES 1
#define XR_USE_GRAPHICS_API_VULKAN 1
#if defined(_WIN32)
#define XR_USE_PLATFORM_WIN32 1
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <utility>
#include <vector>

namespace vk_gaussian_splatting {
namespace {

struct VulkanHookState
{
  PFN_vkGetInstanceProcAddr loaderGipa        = nullptr;
  PFN_vkCreateInstance      realCreateInstance = nullptr;
  PFN_vkCreateDevice        realCreateDevice   = nullptr;
  OpenXrSession*            session            = nullptr;
};

VulkanHookState g_hook;

uint64_t ptrToU64(void* pointer)
{
  return reinterpret_cast<uint64_t>(pointer);
}

template <typename T>
T u64ToPtr(uint64_t value)
{
  return reinterpret_cast<T>(value);
}

void appendUnique(std::vector<const char*>& destination, const std::vector<std::string>& source)
{
  for(const std::string& name : source)
  {
    bool found = false;
    for(const char* existing : destination)
    {
      if(existing && std::strcmp(existing, name.c_str()) == 0)
      {
        found = true;
        break;
      }
    }
    if(!found)
      destination.push_back(name.c_str());
  }
}

std::vector<std::string> splitExtensionList(const std::string& text)
{
  std::stringstream        stream(text);
  std::string              item;
  std::vector<std::string> names;
  while(stream >> item)
  {
    if(!item.empty())
      names.push_back(item);
  }
  return names;
}

}  // namespace

struct OpenXrHookBridge
{
  static VkResult VKAPI_CALL createInstance(const VkInstanceCreateInfo* info, const VkAllocationCallbacks* allocator, VkInstance* instance)
  {
    if(g_hook.session)
      return g_hook.session->interceptCreateInstance(info, allocator, instance);
    return g_hook.realCreateInstance(info, allocator, instance);
  }

  static VkResult VKAPI_CALL createDevice(VkPhysicalDevice                physicalDevice,
                                          const VkDeviceCreateInfo*       info,
                                          const VkAllocationCallbacks*    allocator,
                                          VkDevice*                       device)
  {
    if(g_hook.session)
      return g_hook.session->interceptCreateDevice(physicalDevice, info, allocator, device);
    return g_hook.realCreateDevice(physicalDevice, info, allocator, device);
  }
};

struct OpenXrSession::Impl
{
  PFN_xrGetInstanceProcAddr                     getInstanceProcAddr                     = nullptr;
  PFN_xrEnumerateInstanceExtensionProperties    enumerateInstanceExtensionProperties    = nullptr;
  PFN_xrCreateInstance                          createInstance                          = nullptr;
  PFN_xrDestroyInstance                         destroyInstance                         = nullptr;
  PFN_xrGetInstanceProperties                   getInstanceProperties                   = nullptr;
  PFN_xrResultToString                          resultToString                          = nullptr;
  PFN_xrGetSystem                               getSystem                               = nullptr;
  PFN_xrGetSystemProperties                     getSystemProperties                     = nullptr;
  PFN_xrCreateSession                           createSession                           = nullptr;
  PFN_xrDestroySession                          destroySession                          = nullptr;
  PFN_xrBeginSession                            beginSession                            = nullptr;
  PFN_xrEndSession                              endSession                              = nullptr;
  PFN_xrRequestExitSession                      requestExitSession                      = nullptr;
  PFN_xrPollEvent                               pollEvent                               = nullptr;
  PFN_xrWaitFrame                               waitFrame                               = nullptr;
  PFN_xrBeginFrame                              beginFrame                              = nullptr;
  PFN_xrEndFrame                                endFrame                                = nullptr;
  PFN_xrLocateViews                             locateViews                             = nullptr;
  PFN_xrEnumerateViewConfigurations             enumerateViewConfigurations             = nullptr;
  PFN_xrEnumerateViewConfigurationViews         enumerateViewConfigurationViews         = nullptr;
  PFN_xrEnumerateEnvironmentBlendModes          enumerateEnvironmentBlendModes          = nullptr;
  PFN_xrEnumerateReferenceSpaces                enumerateReferenceSpaces                = nullptr;
  PFN_xrCreateReferenceSpace                    createReferenceSpace                    = nullptr;
  PFN_xrDestroySpace                            destroySpace                            = nullptr;
  PFN_xrEnumerateSwapchainFormats               enumerateSwapchainFormats               = nullptr;
  PFN_xrCreateSwapchain                         createSwapchain                         = nullptr;
  PFN_xrDestroySwapchain                        destroySwapchain                        = nullptr;
  PFN_xrEnumerateSwapchainImages                enumerateSwapchainImages                = nullptr;
  PFN_xrAcquireSwapchainImage                   acquireSwapchainImage                   = nullptr;
  PFN_xrWaitSwapchainImage                      waitSwapchainImage                      = nullptr;
  PFN_xrReleaseSwapchainImage                   releaseSwapchainImage                   = nullptr;
  PFN_xrStringToPath                            stringToPath                            = nullptr;
  PFN_xrCreateActionSet                         createActionSet                         = nullptr;
  PFN_xrDestroyActionSet                        destroyActionSet                        = nullptr;
  PFN_xrCreateAction                            createAction                            = nullptr;
  PFN_xrSuggestInteractionProfileBindings       suggestInteractionProfileBindings       = nullptr;
  PFN_xrAttachSessionActionSets                 attachSessionActionSets                 = nullptr;
  PFN_xrSyncActions                             syncActions                             = nullptr;
  PFN_xrGetActionStateBoolean                   getActionStateBoolean                   = nullptr;
  PFN_xrGetActionStateFloat                     getActionStateFloat                     = nullptr;
  PFN_xrGetActionStateVector2f                  getActionStateVector2f                  = nullptr;
  PFN_xrGetVulkanGraphicsRequirements2KHR       getVulkanGraphicsRequirements2KHR       = nullptr;
  PFN_xrGetVulkanInstanceExtensionsKHR          getVulkanInstanceExtensionsKHR          = nullptr;
  PFN_xrGetVulkanDeviceExtensionsKHR            getVulkanDeviceExtensionsKHR            = nullptr;
  PFN_xrGetVulkanGraphicsDevice2KHR             getVulkanGraphicsDevice2KHR             = nullptr;
  PFN_xrCreateVulkanInstanceKHR                 createVulkanInstanceKHR                 = nullptr;
  PFN_xrCreateVulkanDeviceKHR                   createVulkanDeviceKHR                   = nullptr;

  std::vector<XrSwapchainImageVulkanKHR> images[2];

  template <typename T>
  bool load(T& function, const char* name, XrInstance instance)
  {
    PFN_xrVoidFunction pointer = nullptr;
    if(!getInstanceProcAddr || XR_FAILED(getInstanceProcAddr(instance, name, &pointer)) || pointer == nullptr)
      return false;
    function = reinterpret_cast<T>(pointer);
    return true;
  }
};

OpenXrSession::~OpenXrSession()
{
  shutdownSession();
  shutdownInstance();
}

void OpenXrSession::setStatus(const std::string& text)
{
  if(text == m_status)
    return;
  m_status = text;
  LOGI("OpenXR: %s\n", m_status.c_str());
}

bool OpenXrSession::loadLoader()
{
  if(m_loader)
    return true;

#if defined(_WIN32)
  m_loader = static_cast<void*>(LoadLibraryA("openxr_loader.dll"));
  if(!m_loader)
  {
    const std::filesystem::path beside = nvutils::getExecutablePath().parent_path() / "openxr_loader.dll";
    m_loader = static_cast<void*>(LoadLibraryA(beside.string().c_str()));
  }
  if(!m_loader)
  {
    setStatus("openxr_loader.dll was not found. Install Quest Link, SteamVR, or Virtual Desktop, then relaunch with --vr.");
    return false;
  }
  auto* symbol = reinterpret_cast<PFN_xrGetInstanceProcAddr>(GetProcAddress(static_cast<HMODULE>(m_loader), "xrGetInstanceProcAddr"));
#else
  m_loader = dlopen("libopenxr_loader.so.1", RTLD_NOW | RTLD_LOCAL);
  if(!m_loader)
    m_loader = dlopen("libopenxr_loader.so", RTLD_NOW | RTLD_LOCAL);
  if(!m_loader)
  {
    const std::filesystem::path beside = nvutils::getExecutablePath().parent_path() / "libopenxr_loader.so.1";
    m_loader                            = dlopen(beside.string().c_str(), RTLD_NOW | RTLD_LOCAL);
  }
  if(!m_loader)
  {
    setStatus("libopenxr_loader.so.1 was not found. An OpenXR runtime is required for --vr. Desktop viewing is unchanged.");
    return false;
  }
  auto* symbol = reinterpret_cast<PFN_xrGetInstanceProcAddr>(dlsym(m_loader, "xrGetInstanceProcAddr"));
#endif
  if(!symbol)
  {
    setStatus("The OpenXR loader is missing xrGetInstanceProcAddr.");
    shutdownInstance();
    return false;
  }

  m_impl                      = new Impl();
  m_impl->getInstanceProcAddr = symbol;
  if(!m_impl->load(m_impl->enumerateInstanceExtensionProperties, "xrEnumerateInstanceExtensionProperties", XR_NULL_HANDLE)
     || !m_impl->load(m_impl->createInstance, "xrCreateInstance", XR_NULL_HANDLE))
  {
    setStatus("The OpenXR loader did not export xrCreateInstance.");
    shutdownInstance();
    return false;
  }
  return true;
}

bool OpenXrSession::createXrInstance()
{
  uint32_t count = 0;
  if(XR_FAILED(m_impl->enumerateInstanceExtensionProperties(nullptr, 0, &count, nullptr)))
  {
    setStatus("xrEnumerateInstanceExtensionProperties failed.");
    return false;
  }
  std::vector<XrExtensionProperties> properties(count, {XR_TYPE_EXTENSION_PROPERTIES});
  if(count > 0 && XR_FAILED(m_impl->enumerateInstanceExtensionProperties(nullptr, count, &count, properties.data())))
  {
    setStatus("xrEnumerateInstanceExtensionProperties failed while reading names.");
    return false;
  }

  bool haveVulkan2 = false;
  for(const XrExtensionProperties& property : properties)
  {
    if(std::strcmp(property.extensionName, XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME) == 0)
      haveVulkan2 = true;
  }
  if(!haveVulkan2)
  {
    setStatus("The active OpenXR runtime does not support XR_KHR_vulkan_enable2.");
    return false;
  }

  const char* extensions[] = {XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME};

  XrInstanceCreateInfo info{XR_TYPE_INSTANCE_CREATE_INFO};
  std::strncpy(info.applicationInfo.applicationName, "vk_gaussian_splatting", XR_MAX_APPLICATION_NAME_SIZE - 1);
  std::strncpy(info.applicationInfo.engineName, "vk_gaussian_splatting", XR_MAX_ENGINE_NAME_SIZE - 1);
  info.applicationInfo.applicationVersion = 1;
  info.applicationInfo.engineVersion      = 1;
  info.applicationInfo.apiVersion         = XR_CURRENT_API_VERSION;
  info.enabledExtensionCount              = 1;
  info.enabledExtensionNames              = extensions;

  XrInstance instance = XR_NULL_HANDLE;
  XrResult   result   = m_impl->createInstance(&info, &instance);
  if(result == XR_ERROR_API_VERSION_UNSUPPORTED)
  {
    info.applicationInfo.apiVersion = XR_API_VERSION_1_0;
    result                          = m_impl->createInstance(&info, &instance);
  }
  if(XR_FAILED(result) || instance == XR_NULL_HANDLE)
  {
    setStatus("xrCreateInstance failed (" + std::to_string(static_cast<int>(result))
              + "). Is the active OpenXR runtime running (Quest Link, SteamVR, or Virtual Desktop)?");
    return false;
  }
  m_instance = ptrToU64(instance);
  return true;
}

bool OpenXrSession::loadDispatch()
{
  XrInstance instance = u64ToPtr<XrInstance>(m_instance);
  Impl&      d        = *m_impl;
  const bool ok =
      d.load(d.destroyInstance, "xrDestroyInstance", instance) && d.load(d.getInstanceProperties, "xrGetInstanceProperties", instance)
      && d.load(d.resultToString, "xrResultToString", instance) && d.load(d.getSystem, "xrGetSystem", instance)
      && d.load(d.getSystemProperties, "xrGetSystemProperties", instance) && d.load(d.pollEvent, "xrPollEvent", instance)
      && d.load(d.createSession, "xrCreateSession", instance) && d.load(d.destroySession, "xrDestroySession", instance)
      && d.load(d.beginSession, "xrBeginSession", instance) && d.load(d.endSession, "xrEndSession", instance)
      && d.load(d.requestExitSession, "xrRequestExitSession", instance) && d.load(d.waitFrame, "xrWaitFrame", instance)
      && d.load(d.beginFrame, "xrBeginFrame", instance) && d.load(d.endFrame, "xrEndFrame", instance)
      && d.load(d.locateViews, "xrLocateViews", instance)
      && d.load(d.enumerateViewConfigurations, "xrEnumerateViewConfigurations", instance)
      && d.load(d.enumerateViewConfigurationViews, "xrEnumerateViewConfigurationViews", instance)
      && d.load(d.enumerateEnvironmentBlendModes, "xrEnumerateEnvironmentBlendModes", instance)
      && d.load(d.enumerateReferenceSpaces, "xrEnumerateReferenceSpaces", instance)
      && d.load(d.createReferenceSpace, "xrCreateReferenceSpace", instance) && d.load(d.destroySpace, "xrDestroySpace", instance)
      && d.load(d.enumerateSwapchainFormats, "xrEnumerateSwapchainFormats", instance)
      && d.load(d.createSwapchain, "xrCreateSwapchain", instance) && d.load(d.destroySwapchain, "xrDestroySwapchain", instance)
      && d.load(d.enumerateSwapchainImages, "xrEnumerateSwapchainImages", instance)
      && d.load(d.acquireSwapchainImage, "xrAcquireSwapchainImage", instance)
      && d.load(d.waitSwapchainImage, "xrWaitSwapchainImage", instance)
      && d.load(d.releaseSwapchainImage, "xrReleaseSwapchainImage", instance) && d.load(d.stringToPath, "xrStringToPath", instance)
      && d.load(d.createActionSet, "xrCreateActionSet", instance) && d.load(d.destroyActionSet, "xrDestroyActionSet", instance)
      && d.load(d.createAction, "xrCreateAction", instance)
      && d.load(d.suggestInteractionProfileBindings, "xrSuggestInteractionProfileBindings", instance)
      && d.load(d.attachSessionActionSets, "xrAttachSessionActionSets", instance) && d.load(d.syncActions, "xrSyncActions", instance)
      && d.load(d.getActionStateBoolean, "xrGetActionStateBoolean", instance)
      && d.load(d.getActionStateFloat, "xrGetActionStateFloat", instance)
      && d.load(d.getActionStateVector2f, "xrGetActionStateVector2f", instance)
      && d.load(d.getVulkanGraphicsRequirements2KHR, "xrGetVulkanGraphicsRequirements2KHR", instance)
      && d.load(d.getVulkanInstanceExtensionsKHR, "xrGetVulkanInstanceExtensionsKHR", instance)
      && d.load(d.getVulkanDeviceExtensionsKHR, "xrGetVulkanDeviceExtensionsKHR", instance)
      && d.load(d.getVulkanGraphicsDevice2KHR, "xrGetVulkanGraphicsDevice2KHR", instance)
      && d.load(d.createVulkanInstanceKHR, "xrCreateVulkanInstanceKHR", instance)
      && d.load(d.createVulkanDeviceKHR, "xrCreateVulkanDeviceKHR", instance);
  if(!ok)
    setStatus("The OpenXR runtime is missing a required Vulkan or session entry point.");
  return ok;
}

bool OpenXrSession::resolveSystem()
{
  XrSystemGetInfo getInfo{XR_TYPE_SYSTEM_GET_INFO};
  getInfo.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
  XrSystemId systemId = XR_NULL_SYSTEM_ID;
  const XrResult result = m_impl->getSystem(u64ToPtr<XrInstance>(m_instance), &getInfo, &systemId);
  if(XR_FAILED(result) || systemId == XR_NULL_SYSTEM_ID)
  {
    setStatus("No head-mounted OpenXR system. Start Quest Link / Air Link, Virtual Desktop, or SteamVR, set it as the active OpenXR runtime, then relaunch with --vr.");
    return false;
  }
  m_systemId = systemId;

  XrSystemProperties systemProperties{XR_TYPE_SYSTEM_PROPERTIES};
  if(XR_SUCCEEDED(m_impl->getSystemProperties(u64ToPtr<XrInstance>(m_instance), systemId, &systemProperties)))
    m_systemName = systemProperties.systemName;

  XrInstanceProperties instanceProperties{XR_TYPE_INSTANCE_PROPERTIES};
  if(XR_SUCCEEDED(m_impl->getInstanceProperties(u64ToPtr<XrInstance>(m_instance), &instanceProperties)))
    m_runtimeName = instanceProperties.runtimeName;

  setStatus("Runtime \"" + m_runtimeName + "\" system \"" + m_systemName + "\"");
  return true;
}

bool OpenXrSession::cacheVulkanExtensions()
{
  auto readList = [&](PFN_xrGetVulkanInstanceExtensionsKHR function, std::vector<std::string>& storage, const char* label) {
    uint32_t bytes = 0;
    if(XR_FAILED(function(u64ToPtr<XrInstance>(m_instance), m_systemId, 0, &bytes, nullptr)) || bytes == 0)
    {
      setStatus(std::string(label) + " returned no Vulkan extensions.");
      return false;
    }
    std::string buffer(bytes, '\0');
    if(XR_FAILED(function(u64ToPtr<XrInstance>(m_instance), m_systemId, bytes, &bytes, buffer.data())))
    {
      setStatus(std::string(label) + " failed while reading extension names.");
      return false;
    }
    storage = splitExtensionList(buffer);
    return true;
  };

  if(!readList(m_impl->getVulkanInstanceExtensionsKHR, m_instanceExtensionStorage, "xrGetVulkanInstanceExtensionsKHR"))
    return false;
  if(!readList(m_impl->getVulkanDeviceExtensionsKHR, m_deviceExtensionStorage, "xrGetVulkanDeviceExtensionsKHR"))
    return false;

  std::string instanceList;
  for(const std::string& name : m_instanceExtensionStorage)
    instanceList += name + " ";
  std::string deviceList;
  for(const std::string& name : m_deviceExtensionStorage)
    deviceList += name + " ";
  LOGI("OpenXR Vulkan instance extensions: %s\n", instanceList.c_str());
  LOGI("OpenXR Vulkan device extensions: %s\n", deviceList.c_str());
  return true;
}

bool OpenXrSession::checkVulkanApiVersion()
{
  XrGraphicsRequirementsVulkanKHR requirements{XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN_KHR};
  const XrResult                  result =
      m_impl->getVulkanGraphicsRequirements2KHR(u64ToPtr<XrInstance>(m_instance), m_systemId, &requirements);
  if(XR_FAILED(result))
  {
    setStatus("xrGetVulkanGraphicsRequirements2KHR failed.");
    return false;
  }

  const XrVersion wanted = XR_MAKE_VERSION(1, 4, 0);
  const auto      text   = [](XrVersion version) {
    return std::to_string(XR_VERSION_MAJOR(version)) + "." + std::to_string(XR_VERSION_MINOR(version)) + "."
           + std::to_string(XR_VERSION_PATCH(version));
  };
  LOGI("OpenXR Vulkan API range %s .. %s; this app requests 1.4.\n", text(requirements.minApiVersionSupported).c_str(),
       text(requirements.maxApiVersionSupported).c_str());

  if(requirements.minApiVersionSupported > wanted)
  {
    setStatus("The OpenXR runtime requires a newer Vulkan API than this app creates.");
    return false;
  }
  if(requirements.maxApiVersionSupported != 0 && wanted > requirements.maxApiVersionSupported)
  {
    LOGW(
        "OpenXR runtime reports a maximum Vulkan version below 1.4. "
        "Instance creation still goes through xrCreateVulkanInstanceKHR and will fall back to the desktop viewer if the runtime rejects it.\n");
  }
  return true;
}

bool OpenXrSession::startup()
{
  std::string mathError;
  if(!vrProjectionSelfTest(&mathError))
  {
    setStatus(std::string("VR projection self-test failed: ") + mathError);
    return false;
  }

  if(!loadLoader() || !createXrInstance() || !loadDispatch() || !resolveSystem() || !cacheVulkanExtensions() || !checkVulkanApiVersion())
  {
    shutdownInstance();
    return false;
  }
  if(!createActions())
  {
    shutdownInstance();
    return false;
  }
  m_readyForVulkan = true;
  setStatus("OpenXR runtime ready (" + m_runtimeName + "). Vulkan device will be created with the runtime.");
  return true;
}

void OpenXrSession::appendInstanceExtensions(std::vector<const char*>& extensions) const
{
  appendUnique(extensions, m_instanceExtensionStorage);
}

void OpenXrSession::appendDeviceExtensions(std::vector<const char*>& extensions) const
{
  appendUnique(extensions, m_deviceExtensionStorage);
}

bool OpenXrSession::beginVulkanInterception()
{
  if(!m_readyForVulkan || m_impl == nullptr)
    return false;
  if(volkInitialize() != VK_SUCCESS)
  {
    setStatus("volkInitialize failed before OpenXR Vulkan interception.");
    return false;
  }
  g_hook.loaderGipa         = vkGetInstanceProcAddr;
  g_hook.realCreateInstance = vkCreateInstance;
  g_hook.realCreateDevice   = vkCreateDevice;
  g_hook.session            = this;
  if(g_hook.loaderGipa == nullptr || g_hook.realCreateInstance == nullptr || g_hook.realCreateDevice == nullptr)
  {
    setStatus("Volk did not load vkCreateInstance.");
    return false;
  }
  vkCreateInstance   = OpenXrHookBridge::createInstance;
  vkCreateDevice     = OpenXrHookBridge::createDevice;
  m_vulkanAccepted   = true;
  return true;
}

void OpenXrSession::reinstallDeviceInterception()
{
  // volkLoadInstance() inside Context::createInstance replaces device-level
  // entry points, including vkCreateDevice. Put the OpenXR hook back.
  if(g_hook.session == this && g_hook.realCreateDevice)
    vkCreateDevice = OpenXrHookBridge::createDevice;
}

void OpenXrSession::endVulkanInterception()
{
  if(g_hook.session == this)
  {
    if(g_hook.realCreateInstance)
      vkCreateInstance = g_hook.realCreateInstance;
    if(g_hook.realCreateDevice)
      vkCreateDevice = g_hook.realCreateDevice;
    g_hook.session = nullptr;
  }
}

VkResult OpenXrSession::interceptCreateInstance(const VkInstanceCreateInfo* createInfo,
                                                const VkAllocationCallbacks* allocator,
                                                VkInstance*                  instance)
{
  if(!m_vulkanAccepted || m_impl == nullptr || m_impl->createVulkanInstanceKHR == nullptr)
    return g_hook.realCreateInstance(createInfo, allocator, instance);

  XrVulkanInstanceCreateInfoKHR info{XR_TYPE_VULKAN_INSTANCE_CREATE_INFO_KHR};
  info.systemId               = m_systemId;
  info.createFlags            = 0;
  info.pfnGetInstanceProcAddr = g_hook.loaderGipa;
  info.vulkanCreateInfo       = createInfo;
  info.vulkanAllocator        = allocator;

  VkResult vkResult = VK_ERROR_INITIALIZATION_FAILED;
  const XrResult xrResult = m_impl->createVulkanInstanceKHR(u64ToPtr<XrInstance>(m_instance), &info, instance, &vkResult);
  if(XR_FAILED(xrResult) || vkResult != VK_SUCCESS || instance == nullptr || *instance == VK_NULL_HANDLE)
  {
    LOGE("xrCreateVulkanInstanceKHR failed (XrResult %d, VkResult %d). Falling back to vkCreateInstance; VR will stay off.\n",
         static_cast<int>(xrResult), static_cast<int>(vkResult));
    m_vulkanAccepted = false;
    return g_hook.realCreateInstance(createInfo, allocator, instance);
  }
  LOGI("Vulkan instance created by xrCreateVulkanInstanceKHR.\n");
  return vkResult;
}

VkResult OpenXrSession::interceptCreateDevice(VkPhysicalDevice             physicalDevice,
                                              const VkDeviceCreateInfo*    createInfo,
                                              const VkAllocationCallbacks* allocator,
                                              VkDevice*                    device)
{
  if(!m_vulkanAccepted || m_impl == nullptr || m_impl->createVulkanDeviceKHR == nullptr)
    return g_hook.realCreateDevice(physicalDevice, createInfo, allocator, device);
  if(m_physicalDevice != VK_NULL_HANDLE && physicalDevice != m_physicalDevice)
  {
    LOGE("Refusing xrCreateVulkanDeviceKHR: the selected VkPhysicalDevice is not the OpenXR runtime device.\n");
    m_vulkanAccepted = false;
    return g_hook.realCreateDevice(physicalDevice, createInfo, allocator, device);
  }

  XrVulkanDeviceCreateInfoKHR info{XR_TYPE_VULKAN_DEVICE_CREATE_INFO_KHR};
  info.systemId               = m_systemId;
  info.createFlags            = 0;
  info.pfnGetInstanceProcAddr = g_hook.loaderGipa;
  info.vulkanPhysicalDevice   = physicalDevice;
  info.vulkanCreateInfo       = createInfo;
  info.vulkanAllocator        = allocator;

  VkResult vkResult = VK_ERROR_INITIALIZATION_FAILED;
  const XrResult xrResult = m_impl->createVulkanDeviceKHR(u64ToPtr<XrInstance>(m_instance), &info, device, &vkResult);
  if(XR_FAILED(xrResult) || vkResult != VK_SUCCESS || device == nullptr || *device == VK_NULL_HANDLE)
  {
    LOGE("xrCreateVulkanDeviceKHR failed (XrResult %d, VkResult %d). Falling back to vkCreateDevice; VR will stay off.\n",
         static_cast<int>(xrResult), static_cast<int>(vkResult));
    m_vulkanAccepted = false;
    return g_hook.realCreateDevice(physicalDevice, createInfo, allocator, device);
  }
  LOGI("Vulkan device created by xrCreateVulkanDeviceKHR.\n");
  return vkResult;
}

bool OpenXrSession::chooseRuntimeDevice(VkInstance instance, int32_t& forceGpuIndex)
{
  m_vkInstance = instance;
  if(!m_vulkanAccepted || m_impl == nullptr)
    return false;

  XrVulkanGraphicsDeviceGetInfoKHR getInfo{XR_TYPE_VULKAN_GRAPHICS_DEVICE_GET_INFO_KHR};
  getInfo.systemId       = m_systemId;
  getInfo.vulkanInstance = instance;
  VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
  const XrResult   result = m_impl->getVulkanGraphicsDevice2KHR(u64ToPtr<XrInstance>(m_instance), &getInfo, &physicalDevice);
  if(XR_FAILED(result) || physicalDevice == VK_NULL_HANDLE)
  {
    setStatus("xrGetVulkanGraphicsDevice2KHR failed. VR will stay off.");
    m_vulkanAccepted = false;
    return false;
  }

  uint32_t count = 0;
  if(vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS || count == 0)
  {
    m_vulkanAccepted = false;
    return false;
  }
  std::vector<VkPhysicalDevice> devices(count);
  if(vkEnumeratePhysicalDevices(instance, &count, devices.data()) != VK_SUCCESS)
  {
    m_vulkanAccepted = false;
    return false;
  }
  for(uint32_t index = 0; index < count; ++index)
  {
    if(devices[index] == physicalDevice)
    {
      if(forceGpuIndex >= 0 && forceGpuIndex != static_cast<int32_t>(index))
        LOGW("OpenXR overrides --forcegpu with runtime physical device %u.\n", index);
      forceGpuIndex    = static_cast<int32_t>(index);
      m_physicalDevice = physicalDevice;
      return true;
    }
  }
  setStatus("The OpenXR physical device is not in this Vulkan instance's device list.");
  m_vulkanAccepted = false;
  return false;
}

bool OpenXrSession::createActions()
{
  XrInstance instance = u64ToPtr<XrInstance>(m_instance);

  auto path = [&](const char* text, uint64_t& slot) {
    XrPath value = XR_NULL_PATH;
    if(XR_FAILED(m_impl->stringToPath(instance, text, &value)))
      return false;
    slot = value;
    return true;
  };
  if(!path("/user/hand/left", m_handLeft) || !path("/user/hand/right", m_handRight))
  {
    setStatus("xrStringToPath failed for hand paths.");
    return false;
  }

  XrActionSetCreateInfo setInfo{XR_TYPE_ACTION_SET_CREATE_INFO};
  std::strncpy(setInfo.actionSetName, "gaussian_vr", XR_MAX_ACTION_SET_NAME_SIZE - 1);
  std::strncpy(setInfo.localizedActionSetName, "Gaussian VR", XR_MAX_LOCALIZED_ACTION_SET_NAME_SIZE - 1);
  setInfo.priority = 0;
  XrActionSet actionSet = XR_NULL_HANDLE;
  if(XR_FAILED(m_impl->createActionSet(instance, &setInfo, &actionSet)))
  {
    setStatus("xrCreateActionSet failed.");
    return false;
  }
  m_actionSet = ptrToU64(actionSet);

  auto makeAction = [&](const char* name, const char* localized, XrActionType type, uint64_t subaction, uint64_t& slot) {
    XrActionCreateInfo info{XR_TYPE_ACTION_CREATE_INFO};
    std::strncpy(info.actionName, name, XR_MAX_ACTION_NAME_SIZE - 1);
    std::strncpy(info.localizedActionName, localized, XR_MAX_LOCALIZED_ACTION_NAME_SIZE - 1);
    info.actionType             = type;
    XrPath sub                  = static_cast<XrPath>(subaction);
    info.countSubactionPaths    = 1;
    info.subactionPaths         = &sub;
    XrAction action             = XR_NULL_HANDLE;
    if(XR_FAILED(m_impl->createAction(actionSet, &info, &action)))
      return false;
    slot = ptrToU64(action);
    return true;
  };

  if(!makeAction("locomotion", "Locomotion", XR_ACTION_TYPE_VECTOR2F_INPUT, m_handLeft, m_actionLocomotion)
     || !makeAction("turn", "Snap turn", XR_ACTION_TYPE_VECTOR2F_INPUT, m_handRight, m_actionTurn)
     || !makeAction("reset", "Reset position", XR_ACTION_TYPE_BOOLEAN_INPUT, m_handRight, m_actionReset)
     || !makeAction("speed", "Move speed", XR_ACTION_TYPE_FLOAT_INPUT, m_handRight, m_actionSpeed)
     || !makeAction("scale", "Scene scale", XR_ACTION_TYPE_FLOAT_INPUT, m_handLeft, m_actionScale))
  {
    setStatus("xrCreateAction failed.");
    return false;
  }

  auto suggest = [&](const char* profile, const std::vector<std::pair<uint64_t, const char*>>& bindings) {
    std::vector<XrActionSuggestedBinding> suggested(bindings.size());
    for(size_t i = 0; i < bindings.size(); ++i)
    {
      XrPath bindingPath = XR_NULL_PATH;
      if(XR_FAILED(m_impl->stringToPath(instance, bindings[i].second, &bindingPath)))
        return;
      suggested[i].action = u64ToPtr<XrAction>(bindings[i].first);
      suggested[i].binding = bindingPath;
    }
    XrPath profilePath = XR_NULL_PATH;
    if(XR_FAILED(m_impl->stringToPath(instance, profile, &profilePath)))
      return;
    XrInteractionProfileSuggestedBinding info{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
    info.interactionProfile     = profilePath;
    info.countSuggestedBindings = static_cast<uint32_t>(suggested.size());
    info.suggestedBindings      = suggested.data();
    const XrResult result       = m_impl->suggestInteractionProfileBindings(instance, &info);
    if(XR_FAILED(result))
      LOGW("OpenXR binding suggestion failed for %s (%d). Other profiles still apply.\n", profile, static_cast<int>(result));
    else
      LOGI("OpenXR interaction profile suggested: %s\n", profile);
  };

  suggest("/interaction_profiles/oculus/touch_controller",
          {
              {m_actionLocomotion, "/user/hand/left/input/thumbstick"},
              {m_actionTurn, "/user/hand/right/input/thumbstick"},
              {m_actionReset, "/user/hand/right/input/a/click"},
              {m_actionSpeed, "/user/hand/right/input/trigger/value"},
              {m_actionScale, "/user/hand/left/input/squeeze/value"},
          });
  // khr/simple_controller has no thumbstick. Reset is bound so a generic controller can still recenter.
  suggest("/interaction_profiles/khr/simple_controller",
          {
              {m_actionReset, "/user/hand/right/input/select/click"},
          });
  return true;
}

void OpenXrSession::onVulkanReady(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device, uint32_t queueFamily, uint32_t queueIndex)
{
  m_vkInstance     = instance;
  m_physicalDevice = physicalDevice;
  m_device         = device;
  m_queueFamily    = queueFamily;
  m_queueIndex     = queueIndex;
  if(!m_vulkanAccepted)
  {
    setStatus("Vulkan was not created by the OpenXR runtime. VR stays off; desktop viewing still works.");
    return;
  }
  if(!createSessionObjects())
    setStatus(m_status.empty() ? "OpenXR session creation failed." : m_status);
}

bool OpenXrSession::createSessionObjects()
{
  if(m_session != 0 || m_device == VK_NULL_HANDLE)
    return m_session != 0;

  XrGraphicsBindingVulkan2KHR binding{XR_TYPE_GRAPHICS_BINDING_VULKAN2_KHR};
  binding.instance         = m_vkInstance;
  binding.physicalDevice   = m_physicalDevice;
  binding.device           = m_device;
  binding.queueFamilyIndex = m_queueFamily;
  binding.queueIndex       = m_queueIndex;

  XrSessionCreateInfo sessionInfo{XR_TYPE_SESSION_CREATE_INFO};
  sessionInfo.next     = &binding;
  sessionInfo.systemId = m_systemId;
  XrSession session = XR_NULL_HANDLE;
  const XrResult sessionResult = m_impl->createSession(u64ToPtr<XrInstance>(m_instance), &sessionInfo, &session);
  if(XR_FAILED(sessionResult) || session == XR_NULL_HANDLE)
  {
    setStatus("xrCreateSession failed (" + std::to_string(static_cast<int>(sessionResult))
              + "). The headset link may be down. Desktop viewing still works; relaunch with --vr once the runtime sees the headset.");
    return false;
  }
  m_session = ptrToU64(session);

  XrSessionActionSetsAttachInfo attachInfo{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
  XrActionSet                    actionSet = u64ToPtr<XrActionSet>(m_actionSet);
  attachInfo.countActionSets               = 1;
  attachInfo.actionSets                    = &actionSet;
  if(XR_FAILED(m_impl->attachSessionActionSets(session, &attachInfo)))
  {
    setStatus("xrAttachSessionActionSets failed.");
    destroySessionObjects();
    return false;
  }
  m_actionsAttached = true;

  uint32_t spaceCount = 0;
  m_impl->enumerateReferenceSpaces(session, 0, &spaceCount, nullptr);
  std::vector<XrReferenceSpaceType> spaceTypes(spaceCount);
  bool                              haveStage = false;
  if(spaceCount > 0 && XR_SUCCEEDED(m_impl->enumerateReferenceSpaces(session, spaceCount, &spaceCount, spaceTypes.data())))
  {
    haveStage = std::find(spaceTypes.begin(), spaceTypes.end(), XR_REFERENCE_SPACE_TYPE_STAGE) != spaceTypes.end();
  }

  XrReferenceSpaceCreateInfo spaceInfo{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
  spaceInfo.referenceSpaceType                 = haveStage ? XR_REFERENCE_SPACE_TYPE_STAGE : XR_REFERENCE_SPACE_TYPE_LOCAL;
  spaceInfo.poseInReferenceSpace.orientation.w = 1.0f;
  XrSpace space                                = XR_NULL_HANDLE;
  XrResult spaceResult                         = m_impl->createReferenceSpace(session, &spaceInfo, &space);
  // STAGE can be enumerated and still fail to create before the guardian is set.
  // LOCAL is always appropriate for a seated PC VR session.
  if(XR_FAILED(spaceResult) && spaceInfo.referenceSpaceType == XR_REFERENCE_SPACE_TYPE_STAGE)
  {
    LOGW("STAGE reference space was not created (%d). Using LOCAL.\n", static_cast<int>(spaceResult));
    spaceInfo.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    spaceResult                  = m_impl->createReferenceSpace(session, &spaceInfo, &space);
    haveStage                    = false;
  }
  if(XR_FAILED(spaceResult))
  {
    setStatus("xrCreateReferenceSpace failed (" + std::to_string(static_cast<int>(spaceResult)) + ").");
    destroySessionObjects();
    return false;
  }
  m_space = ptrToU64(space);
  LOGI("OpenXR reference space: %s\n", haveStage ? "STAGE" : "LOCAL");

  uint32_t configCount = 0;
  m_impl->enumerateViewConfigurations(u64ToPtr<XrInstance>(m_instance), m_systemId, 0, &configCount, nullptr);
  std::vector<XrViewConfigurationType> configs(configCount);
  bool                                 stereoSupported = false;
  if(configCount > 0
     && XR_SUCCEEDED(m_impl->enumerateViewConfigurations(u64ToPtr<XrInstance>(m_instance), m_systemId, configCount,
                                                         &configCount, configs.data())))
  {
    stereoSupported = std::find(configs.begin(), configs.end(), XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO) != configs.end();
  }
  if(!stereoSupported)
  {
    setStatus("The runtime has no XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO configuration.");
    destroySessionObjects();
    return false;
  }

  uint32_t blendCount = 0;
  m_impl->enumerateEnvironmentBlendModes(u64ToPtr<XrInstance>(m_instance), m_systemId, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
                                         0, &blendCount, nullptr);
  std::vector<XrEnvironmentBlendMode> blendModes(blendCount);
  if(blendCount == 0
     || XR_FAILED(m_impl->enumerateEnvironmentBlendModes(u64ToPtr<XrInstance>(m_instance), m_systemId,
                                                         XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, blendCount, &blendCount,
                                                         blendModes.data())))
  {
    setStatus("xrEnumerateEnvironmentBlendModes failed.");
    destroySessionObjects();
    return false;
  }
  m_blendMode = static_cast<int64_t>(blendModes[0]);
  for(XrEnvironmentBlendMode mode : blendModes)
  {
    if(mode == XR_ENVIRONMENT_BLEND_MODE_OPAQUE)
      m_blendMode = static_cast<int64_t>(mode);
  }
  LOGI("OpenXR environment blend mode %lld\n", static_cast<long long>(m_blendMode));

  uint32_t viewCount = 0;
  m_impl->enumerateViewConfigurationViews(u64ToPtr<XrInstance>(m_instance), m_systemId, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO,
                                          0, &viewCount, nullptr);
  std::vector<XrViewConfigurationView> configViews(viewCount, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
  if(viewCount < 2
     || XR_FAILED(m_impl->enumerateViewConfigurationViews(u64ToPtr<XrInstance>(m_instance), m_systemId,
                                                          XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, viewCount, &viewCount,
                                                          configViews.data())))
  {
    setStatus("The runtime did not report a stereo view configuration.");
    destroySessionObjects();
    return false;
  }

  uint32_t formatCount = 0;
  m_impl->enumerateSwapchainFormats(session, 0, &formatCount, nullptr);
  std::vector<int64_t> formats(formatCount);
  if(formatCount == 0 || XR_FAILED(m_impl->enumerateSwapchainFormats(session, formatCount, &formatCount, formats.data())))
  {
    setStatus("xrEnumerateSwapchainFormats failed.");
    destroySessionObjects();
    return false;
  }

  const VkFormat preferred[] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB};
  VkFormat       chosen      = VK_FORMAT_UNDEFINED;
  for(VkFormat candidate : preferred)
  {
    if(std::find(formats.begin(), formats.end(), static_cast<int64_t>(candidate)) != formats.end())
    {
      chosen = candidate;
      break;
    }
  }
  if(chosen == VK_FORMAT_UNDEFINED)
  {
    std::string offered;
    for(int64_t format : formats)
      offered += std::to_string(format) + " ";
    setStatus("No R8G8B8A8 UNORM or SRGB OpenXR swapchain format. Offered: " + offered);
    destroySessionObjects();
    return false;
  }
  m_swapchainFormat = chosen;
  m_swapchainIsSrgb = chosen == VK_FORMAT_R8G8B8A8_SRGB;
  LOGI("OpenXR swapchain format %d (%s)\n", static_cast<int>(chosen), m_swapchainIsSrgb ? "SRGB" : "UNORM");

  m_eyeCount = 2;
  for(int eye = 0; eye < 2; ++eye)
  {
    XrSwapchainCreateInfo swapInfo{XR_TYPE_SWAPCHAIN_CREATE_INFO};
    swapInfo.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT;
    swapInfo.format     = chosen;
    swapInfo.sampleCount = 1;
    swapInfo.width       = configViews[eye].recommendedImageRectWidth;
    swapInfo.height      = configViews[eye].recommendedImageRectHeight;
    swapInfo.faceCount   = 1;
    swapInfo.arraySize   = 1;
    swapInfo.mipCount    = 1;
    XrSwapchain swapchain = XR_NULL_HANDLE;
    XrResult    swapResult = m_impl->createSwapchain(session, &swapInfo, &swapchain);
    if(XR_FAILED(swapResult))
    {
      // A runtime may reject TRANSFER_DST. Retry with color-attachment usage only
      // is not useful: the splat pipeline cannot target an 8-bit image directly.
      setStatus("xrCreateSwapchain failed (" + std::to_string(static_cast<int>(swapResult))
                + "). The runtime must support color + transfer-dst usage.");
      destroySessionObjects();
      return false;
    }
    m_swapchain[eye] = ptrToU64(swapchain);
    m_eyes[eye].swapchainExtent = {swapInfo.width, swapInfo.height};

    uint32_t imageCount = 0;
    m_impl->enumerateSwapchainImages(swapchain, 0, &imageCount, nullptr);
    m_impl->images[eye].assign(imageCount, {XR_TYPE_SWAPCHAIN_IMAGE_VULKAN_KHR});
    if(imageCount == 0
       || XR_FAILED(m_impl->enumerateSwapchainImages(swapchain, imageCount, &imageCount,
                                                     reinterpret_cast<XrSwapchainImageBaseHeader*>(m_impl->images[eye].data()))))
    {
      setStatus("xrEnumerateSwapchainImages failed.");
      destroySessionObjects();
      return false;
    }
    m_imageInitialized[eye].assign(imageCount, 0);
    LOGI("OpenXR eye %d swapchain %u x %u, %u images\n", eye, swapInfo.width, swapInfo.height, imageCount);
  }

  setStatus("Session created (" + m_runtimeName + "). Waiting for the headset to become ready.");
  return true;
}

void OpenXrSession::destroySessionObjects()
{
  if(m_impl == nullptr)
  {
    m_session = 0;
    return;
  }
  for(int eye = 0; eye < 2; ++eye)
  {
    if(m_swapchain[eye] != 0)
    {
      m_impl->destroySwapchain(u64ToPtr<XrSwapchain>(m_swapchain[eye]));
      m_swapchain[eye] = 0;
    }
    m_impl->images[eye].clear();
    m_imageInitialized[eye].clear();
    m_eyes[eye] = {};
  }
  if(m_space != 0)
  {
    m_impl->destroySpace(u64ToPtr<XrSpace>(m_space));
    m_space = 0;
  }
  if(m_session != 0)
  {
    m_impl->destroySession(u64ToPtr<XrSession>(m_session));
    m_session = 0;
  }
  m_eyeCount         = 0;
  m_sessionRunning   = false;
  m_actionsAttached  = false;
  m_frameBegun       = false;
  m_shouldRenderEyes = false;
  m_sessionState     = XR_SESSION_STATE_UNKNOWN;
}

void OpenXrSession::shutdownSession()
{
  if(m_sessionRunning)
    endSessionRunning();
  destroySessionObjects();
}

void OpenXrSession::shutdownInstance()
{
  shutdownSession();
  // Action sets are destroyed before the instance that owns them.
  if(m_impl != nullptr && m_actionSet != 0 && m_impl->destroyActionSet)
    m_impl->destroyActionSet(u64ToPtr<XrActionSet>(m_actionSet));
  m_actionSet = 0;
  if(m_impl != nullptr && m_instance != 0 && m_impl->destroyInstance)
    m_impl->destroyInstance(u64ToPtr<XrInstance>(m_instance));
  m_instance          = 0;
  m_systemId          = 0;
  m_readyForVulkan    = false;
  delete m_impl;
  m_impl = nullptr;
  endVulkanInterception();
  if(m_loader)
  {
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(m_loader));
#else
    dlclose(m_loader);
#endif
    m_loader = nullptr;
  }
}

void OpenXrSession::requestStart()
{
  if(!canStart())
    return;
  if(m_session == 0)
  {
    if(!createSessionObjects())
      return;
  }
  setStatus("Waiting for XR_SESSION_STATE_READY.");
}

void OpenXrSession::requestStop()
{
  if(m_session != 0 && m_impl && m_impl->requestExitSession)
    m_impl->requestExitSession(u64ToPtr<XrSession>(m_session));
}

void OpenXrSession::handleSessionState()
{
  switch(static_cast<XrSessionState>(m_sessionState))
  {
    case XR_SESSION_STATE_IDLE:
      setStatus("Session idle.");
      break;
    case XR_SESSION_STATE_READY:
      if(!m_sessionRunning)
        beginSession();
      break;
    case XR_SESSION_STATE_SYNCHRONIZED:
      setStatus("Session synchronized.");
      break;
    case XR_SESSION_STATE_VISIBLE:
      setStatus("Session visible.");
      break;
    case XR_SESSION_STATE_FOCUSED:
      setStatus("Session focused.");
      break;
    case XR_SESSION_STATE_STOPPING:
      if(m_sessionRunning)
        endSessionRunning();
      setStatus("Session stopping.");
      break;
    case XR_SESSION_STATE_LOSS_PENDING:
      setStatus("Session loss pending. Destroying the session. Desktop viewing continues.");
      if(m_sessionRunning)
        endSessionRunning();
      destroySessionObjects();
      break;
    case XR_SESSION_STATE_EXITING:
      setStatus("Session exiting. Desktop viewing continues.");
      if(m_sessionRunning)
        endSessionRunning();
      destroySessionObjects();
      break;
    default:
      break;
  }
}

void OpenXrSession::beginSession()
{
  XrSessionBeginInfo info{XR_TYPE_SESSION_BEGIN_INFO};
  info.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
  const XrResult result = m_impl->beginSession(u64ToPtr<XrSession>(m_session), &info);
  if(XR_FAILED(result))
  {
    setStatus("xrBeginSession failed (" + std::to_string(static_cast<int>(result)) + ").");
    return;
  }
  m_sessionRunning = true;
  setStatus("Stereo session running.");
}

void OpenXrSession::endSessionRunning()
{
  if(!m_sessionRunning || m_session == 0 || m_impl == nullptr)
  {
    m_sessionRunning = false;
    return;
  }
  if(m_frameBegun)
    endFrame();
  const XrResult result = m_impl->endSession(u64ToPtr<XrSession>(m_session));
  if(XR_FAILED(result))
    LOGW("xrEndSession returned %d\n", static_cast<int>(result));
  m_sessionRunning   = false;
  m_shouldRenderEyes = false;
  m_frameBegun       = false;
}

void OpenXrSession::pollEvents()
{
  if(m_instance == 0 || m_impl == nullptr || m_impl->pollEvent == nullptr)
    return;

  XrEventDataBuffer event{XR_TYPE_EVENT_DATA_BUFFER};
  while(m_impl->pollEvent(u64ToPtr<XrInstance>(m_instance), &event) == XR_SUCCESS)
  {
    if(event.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED)
    {
      const auto* changed = reinterpret_cast<const XrEventDataSessionStateChanged*>(&event);
      if(m_session != 0 && changed->session == u64ToPtr<XrSession>(m_session))
      {
        m_sessionState = static_cast<int>(changed->state);
        handleSessionState();
      }
    }
    else if(event.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING)
    {
      setStatus("OpenXR instance loss pending. VR is disabled until relaunch.");
      shutdownSession();
      m_readyForVulkan = false;
      m_vulkanAccepted = false;
    }
    event = {XR_TYPE_EVENT_DATA_BUFFER};
  }
}

void OpenXrSession::applyYawAroundHead(float deltaRadians, const glm::vec3& headStage)
{
  const glm::mat4 identity(1.0f);
  const glm::vec3 sceneHead = glm::vec3(m_rig * glm::vec4(headStage, 1.0f));
  const glm::mat4 rotation  = glm::rotate(identity, deltaRadians, glm::vec3(0.0f, 1.0f, 0.0f));
  m_rig                     = glm::translate(identity, sceneHead) * rotation * glm::translate(identity, -sceneHead) * m_rig;
}

void OpenXrSession::syncActionsAndLocomotion()
{
  if(m_sessionState != XR_SESSION_STATE_FOCUSED || m_actionSet == 0)
    return;

  XrActiveActionSet activeSet{};
  activeSet.actionSet     = u64ToPtr<XrActionSet>(m_actionSet);
  activeSet.subactionPath = XR_NULL_PATH;
  XrActionsSyncInfo syncInfo{XR_TYPE_ACTIONS_SYNC_INFO};
  syncInfo.countActiveActionSets = 1;
  syncInfo.activeActionSets      = &activeSet;
  if(XR_FAILED(m_impl->syncActions(u64ToPtr<XrSession>(m_session), &syncInfo)))
    return;

  auto vector2 = [&](uint64_t action, uint64_t hand) {
    XrActionStateGetInfo getInfo{XR_TYPE_ACTION_STATE_GET_INFO};
    getInfo.action        = u64ToPtr<XrAction>(action);
    getInfo.subactionPath = static_cast<XrPath>(hand);
    XrActionStateVector2f state{XR_TYPE_ACTION_STATE_VECTOR2F};
    if(XR_FAILED(m_impl->getActionStateVector2f(u64ToPtr<XrSession>(m_session), &getInfo, &state)) || !state.isActive)
      return glm::vec2(0.0f);
    return glm::vec2(state.currentState.x, state.currentState.y);
  };
  auto number = [&](uint64_t action, uint64_t hand) {
    XrActionStateGetInfo getInfo{XR_TYPE_ACTION_STATE_GET_INFO};
    getInfo.action        = u64ToPtr<XrAction>(action);
    getInfo.subactionPath = static_cast<XrPath>(hand);
    XrActionStateFloat state{XR_TYPE_ACTION_STATE_FLOAT};
    if(XR_FAILED(m_impl->getActionStateFloat(u64ToPtr<XrSession>(m_session), &getInfo, &state)) || !state.isActive)
      return 0.0f;
    return state.currentState;
  };
  auto button = [&](uint64_t action, uint64_t hand, bool& pressed, bool& edge) {
    pressed = false;
    edge    = false;
    XrActionStateGetInfo getInfo{XR_TYPE_ACTION_STATE_GET_INFO};
    getInfo.action        = u64ToPtr<XrAction>(action);
    getInfo.subactionPath = static_cast<XrPath>(hand);
    XrActionStateBoolean state{XR_TYPE_ACTION_STATE_BOOLEAN};
    if(XR_FAILED(m_impl->getActionStateBoolean(u64ToPtr<XrSession>(m_session), &getInfo, &state)) || !state.isActive)
      return;
    pressed = state.currentState == XR_TRUE;
    edge    = state.changedSinceLastSync == XR_TRUE && pressed;
  };

  bool resetPressed = false;
  bool resetEdge    = false;
  button(m_actionReset, m_handRight, resetPressed, resetEdge);
  if(!resetEdge)
    button(m_actionReset, m_handLeft, resetPressed, resetEdge);
  if(resetEdge)
  {
    resetRig();
    return;
  }

  float dt = 0.0f;
  if(m_haveLastTime)
  {
    dt = static_cast<float>(static_cast<double>(m_predictedDisplayTime - m_lastDisplayTime) * 1.0e-9);
    dt = std::clamp(dt, 0.0f, 0.1f);
  }

  const glm::vec2 stick     = vector2(m_actionLocomotion, m_handLeft);
  const glm::vec2 turn      = vector2(m_actionTurn, m_handRight);
  const float     trigger   = std::clamp(number(m_actionSpeed, m_handRight), 0.0f, 1.0f);
  const float     grip      = std::clamp(number(m_actionScale, m_handLeft), 0.0f, 1.0f);
  const bool      poseValid = m_eyes[0].poseValid && m_eyes[1].poseValid;
  const glm::vec3 headStage = poseValid ? (m_eyes[0].position + m_eyes[1].position) * 0.5f : glm::vec3(0.0f);
  const glm::quat headRot   = poseValid ? glm::slerp(m_eyes[0].orientation, m_eyes[1].orientation, 0.5f) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);

  if(std::abs(turn.x) < 0.3f)
    m_snapArmed = true;
  else if(m_snapArmed && std::abs(turn.x) > 0.7f && poseValid && prmVr.snapTurnDegrees > 0.0f)
  {
    // Positive stick X turns the view to the right: negative yaw about Y.
    const float delta = (turn.x > 0.0f ? -1.0f : 1.0f) * glm::radians(prmVr.snapTurnDegrees);
    applyYawAroundHead(delta, headStage);
    m_snapArmed = false;
  }

  if(grip > 0.55f)
  {
    prmVr.scale *= std::exp(stick.y * dt * 0.8f);
    prmVr.scale = std::clamp(prmVr.scale, 0.001f, 1000.0f);
    return;
  }

  if(!poseValid || dt <= 0.0f)
    return;

  glm::vec3 forward = glm::mat3(m_rig) * (headRot * glm::vec3(0.0f, 0.0f, -1.0f));
  forward.y         = 0.0f;
  if(glm::length(forward) < 1.0e-4f)
    return;
  forward           = glm::normalize(forward);
  glm::vec3 right   = glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f));
  if(glm::length(right) < 1.0e-4f)
    return;
  right = glm::normalize(right);

  // The slider is the resting speed. A full right-trigger pull doubles it.
  const float     speed = prmVr.moveSpeed * (1.0f + trigger);
  const glm::vec3 move  = (forward * stick.y + right * stick.x) * speed * dt;
  m_rig                 = glm::translate(glm::mat4(1.0f), move) * m_rig;
}

void OpenXrSession::beginFrame()
{
  m_shouldRenderEyes = false;
  m_presented        = false;
  if(!m_sessionRunning || m_impl == nullptr || m_frameBegun)
    return;

  XrFrameWaitInfo waitInfo{XR_TYPE_FRAME_WAIT_INFO};
  XrFrameState    frameState{XR_TYPE_FRAME_STATE};
  if(XR_FAILED(m_impl->waitFrame(u64ToPtr<XrSession>(m_session), &waitInfo, &frameState)))
  {
    setStatus("xrWaitFrame failed.");
    return;
  }
  m_predictedDisplayTime = frameState.predictedDisplayTime;
  m_displayPeriodMs      = static_cast<float>(static_cast<double>(frameState.predictedDisplayPeriod) * 1.0e-6);

  XrFrameBeginInfo beginInfo{XR_TYPE_FRAME_BEGIN_INFO};
  if(XR_FAILED(m_impl->beginFrame(u64ToPtr<XrSession>(m_session), &beginInfo)))
  {
    setStatus("xrBeginFrame failed.");
    return;
  }
  m_frameBegun = true;
  m_cpuStartNs = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();

  if(frameState.shouldRender == XR_FALSE)
  {
    m_haveLastTime    = true;
    m_lastDisplayTime = m_predictedDisplayTime;
    return;
  }

  XrViewLocateInfo locateInfo{XR_TYPE_VIEW_LOCATE_INFO};
  locateInfo.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
  locateInfo.displayTime           = m_predictedDisplayTime;
  locateInfo.space                 = u64ToPtr<XrSpace>(m_space);
  XrViewState viewState{XR_TYPE_VIEW_STATE};
  XrView      views[2]             = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
  uint32_t    located              = 0;
  const bool  viewsOk              = XR_SUCCEEDED(m_impl->locateViews(u64ToPtr<XrSession>(m_session), &locateInfo, &viewState, 2, &located, views))
                        && located == 2
                        && (viewState.viewStateFlags & XR_VIEW_STATE_POSITION_VALID_BIT) != 0
                        && (viewState.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT) != 0;

  for(int eye = 0; eye < 2; ++eye)
  {
    m_eyes[eye].acquired  = false;
    m_eyes[eye].poseValid = false;
    m_eyes[eye].image     = VK_NULL_HANDLE;
    if(!viewsOk)
      continue;
    m_eyes[eye].poseValid    = true;
    m_eyes[eye].position     = glm::vec3(views[eye].pose.position.x, views[eye].pose.position.y, views[eye].pose.position.z);
    m_eyes[eye].orientation  = glm::quat(views[eye].pose.orientation.w, views[eye].pose.orientation.x,
                                         views[eye].pose.orientation.y, views[eye].pose.orientation.z);
    m_eyes[eye].angleLeft    = views[eye].fov.angleLeft;
    m_eyes[eye].angleRight   = views[eye].fov.angleRight;
    m_eyes[eye].angleUp      = views[eye].fov.angleUp;
    m_eyes[eye].angleDown    = views[eye].fov.angleDown;
  }

  syncActionsAndLocomotion();
  m_haveLastTime    = true;
  m_lastDisplayTime = m_predictedDisplayTime;

  if(!viewsOk)
    return;

  bool acquiredBoth = true;
  for(int eye = 0; eye < 2; ++eye)
  {
    XrSwapchain swapchain = u64ToPtr<XrSwapchain>(m_swapchain[eye]);
    XrSwapchainImageAcquireInfo acquireInfo{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    uint32_t                    index = 0;
    if(XR_FAILED(m_impl->acquireSwapchainImage(swapchain, &acquireInfo, &index)))
    {
      acquiredBoth = false;
      break;
    }
    XrSwapchainImageWaitInfo waitImage{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    waitImage.timeout = XR_INFINITE_DURATION;
    if(XR_FAILED(m_impl->waitSwapchainImage(swapchain, &waitImage)))
    {
      XrSwapchainImageReleaseInfo releaseInfo{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
      m_impl->releaseSwapchainImage(swapchain, &releaseInfo);
      acquiredBoth = false;
      break;
    }
    if(index >= m_impl->images[eye].size())
    {
      XrSwapchainImageReleaseInfo releaseInfo{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
      m_impl->releaseSwapchainImage(swapchain, &releaseInfo);
      acquiredBoth = false;
      break;
    }
    m_acquiredIndex[eye]        = index;
    m_eyes[eye].acquired        = true;
    m_eyes[eye].image           = m_impl->images[eye][index].image;
    m_eyes[eye].firstUse        = m_imageInitialized[eye][index] == 0;
  }

  if(!acquiredBoth)
  {
    for(int eye = 0; eye < 2; ++eye)
    {
      if(!m_eyes[eye].acquired)
        continue;
      XrSwapchainImageReleaseInfo releaseInfo{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
      m_impl->releaseSwapchainImage(u64ToPtr<XrSwapchain>(m_swapchain[eye]), &releaseInfo);
      m_eyes[eye].acquired = false;
    }
    return;
  }

  m_shouldRenderEyes = true;
}

void OpenXrSession::endFrame()
{
  if(!m_frameBegun || m_impl == nullptr || m_session == 0)
    return;

  for(int eye = 0; eye < 2; ++eye)
  {
    if(!m_eyes[eye].acquired)
      continue;
    XrSwapchainImageReleaseInfo releaseInfo{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
    m_impl->releaseSwapchainImage(u64ToPtr<XrSwapchain>(m_swapchain[eye]), &releaseInfo);
    if(m_acquiredIndex[eye] < m_imageInitialized[eye].size())
      m_imageInitialized[eye][m_acquiredIndex[eye]] = 1;
    m_eyes[eye].acquired = false;
    m_eyes[eye].firstUse = false;
  }

  XrCompositionLayerProjectionView projectionViews[2]{};
  XrCompositionLayerProjection     layer{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
  const XrCompositionLayerBaseHeader* layerPtr = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&layer);
  if(m_presented && m_shouldRenderEyes)
  {
    for(int eye = 0; eye < 2; ++eye)
    {
      projectionViews[eye].type = XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW;
      projectionViews[eye].pose.orientation.x = m_eyes[eye].orientation.x;
      projectionViews[eye].pose.orientation.y = m_eyes[eye].orientation.y;
      projectionViews[eye].pose.orientation.z = m_eyes[eye].orientation.z;
      projectionViews[eye].pose.orientation.w = m_eyes[eye].orientation.w;
      projectionViews[eye].pose.position.x = m_eyes[eye].position.x;
      projectionViews[eye].pose.position.y = m_eyes[eye].position.y;
      projectionViews[eye].pose.position.z = m_eyes[eye].position.z;
      projectionViews[eye].fov.angleLeft   = m_eyes[eye].angleLeft;
      projectionViews[eye].fov.angleRight  = m_eyes[eye].angleRight;
      projectionViews[eye].fov.angleUp     = m_eyes[eye].angleUp;
      projectionViews[eye].fov.angleDown   = m_eyes[eye].angleDown;
      projectionViews[eye].subImage.swapchain = u64ToPtr<XrSwapchain>(m_swapchain[eye]);
      projectionViews[eye].subImage.imageRect.offset = {0, 0};
      projectionViews[eye].subImage.imageRect.extent = {static_cast<int32_t>(m_eyes[eye].swapchainExtent.width),
                                                        static_cast<int32_t>(m_eyes[eye].swapchainExtent.height)};
      projectionViews[eye].subImage.imageArrayIndex = 0;
    }
    layer.space     = u64ToPtr<XrSpace>(m_space);
    layer.viewCount = 2;
    layer.views     = projectionViews;
  }

  XrFrameEndInfo endInfo{XR_TYPE_FRAME_END_INFO};
  endInfo.displayTime          = m_predictedDisplayTime;
  endInfo.environmentBlendMode = static_cast<XrEnvironmentBlendMode>(m_blendMode);
  if(m_presented && m_shouldRenderEyes)
  {
    endInfo.layerCount = 1;
    endInfo.layers     = &layerPtr;
  }
  else
  {
    endInfo.layerCount = 0;
    endInfo.layers     = nullptr;
  }
  const XrResult result = m_impl->endFrame(u64ToPtr<XrSession>(m_session), &endInfo);
  if(XR_FAILED(result))
    LOGW("xrEndFrame returned %d\n", static_cast<int>(result));

  if(m_cpuStartNs != 0)
  {
    const int64_t nowNs =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    m_cpuFrameMs = static_cast<float>(static_cast<double>(nowNs - m_cpuStartNs) * 1.0e-6);
    m_cpuStartNs = 0;
  }

  m_frameBegun       = false;
  m_shouldRenderEyes = false;
  m_presented        = false;
}

void OpenXrSession::resetRig()
{
  m_rig = glm::mat4(1.0f);
}

void OpenXrSession::setFrameStats(uint32_t splatCount, VkExtent2D renderExtent, VkExtent2D swapExtent)
{
  m_lastSplatCount   = splatCount;
  m_lastRenderExtent = renderExtent;
  m_lastSwapExtent   = swapExtent;
}

}  // namespace vk_gaussian_splatting
