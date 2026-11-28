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
 * Stereo rasterization of the existing 3DGS mesh/vertex path into OpenXR
 * swapchains. Sorting defaults to one GPU radix sort from the midpoint of the
 * eyes, with a frustum wide enough to cover both eyes. Per-eye sorting is
 * optional (prmVr.perEyeSort) and costs a second radix sort per frame.
 */

#include "gaussian_splatting.h"

#if defined(VKGS_WITH_OPENXR)

#include "hardware_support.h"
#include "parameters.h"
#include "vr_projection.hpp"

#include <nvvk/check_error.hpp>
#include <nvvk/debug_util.hpp>

#include <algorithm>
#include <cmath>

namespace vk_gaussian_splatting {
namespace {

void cmdImageBarrier(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
{
  if(image == VK_NULL_HANDLE || from == to)
    return;

  VkPipelineStageFlags2 srcStage  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkAccessFlags2        srcAccess = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
  switch(from)
  {
    case VK_IMAGE_LAYOUT_UNDEFINED:
      srcStage  = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
      srcAccess = 0;
      break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      srcStage  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      srcAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
      srcStage  = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
      srcAccess = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
      srcStage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
      srcAccess = VK_ACCESS_2_TRANSFER_READ_BIT;
      break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      srcStage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
      srcAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_GENERAL:
      srcStage  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
      srcAccess = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
      break;
    default:
      break;
  }

  VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
  barrier.srcStageMask        = srcStage;
  barrier.srcAccessMask       = srcAccess;
  barrier.dstStageMask        = dstStage;
  barrier.dstAccessMask       = dstAccess;
  barrier.oldLayout           = from;
  barrier.newLayout           = to;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image               = image;
  barrier.subresourceRange    = {aspect, 0, 1, 0, 1};

  VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  dep.imageMemoryBarrierCount = 1;
  dep.pImageMemoryBarriers    = &barrier;
  vkCmdPipelineBarrier2(cmd, &dep);
}

VkExtent2D scaledExtent(VkExtent2D full, float scale)
{
  scale = std::clamp(scale, 0.3f, 1.0f);
  return {std::max(1u, static_cast<uint32_t>(std::lround(static_cast<float>(full.width) * scale))),
          std::max(1u, static_cast<uint32_t>(std::lround(static_cast<float>(full.height) * scale)))};
}

}  // namespace

void GaussianSplatting::transitionColor(VkCommandBuffer cmd, VkImage image, VkImageLayout from, VkImageLayout to)
{
  VkPipelineStageFlags2 stage  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkAccessFlags2        access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
  switch(to)
  {
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
      stage  = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
      access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
      break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
      stage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
      access = VK_ACCESS_2_TRANSFER_READ_BIT;
      break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
      stage  = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
      access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
      break;
    case VK_IMAGE_LAYOUT_GENERAL:
      stage  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
      access = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
      break;
    default:
      break;
  }
  cmdImageBarrier(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, from, to, stage, access);
}

void GaussianSplatting::destroyVrTargets()
{
  if(m_vrColor.image != VK_NULL_HANDLE)
    m_alloc.destroyImage(m_vrColor);
  if(m_vrDepth.image != VK_NULL_HANDLE)
    m_alloc.destroyImage(m_vrDepth);
  if(m_vrLdr.image != VK_NULL_HANDLE)
    m_alloc.destroyImage(m_vrLdr);
  if(m_vrScaleScratch.image != VK_NULL_HANDLE)
    m_alloc.destroyImage(m_vrScaleScratch);
  m_vrColor        = {};
  m_vrDepth        = {};
  m_vrLdr          = {};
  m_vrScaleScratch = {};
  m_vrTargetExtent = {};
  m_vrTargetFormat = VK_FORMAT_UNDEFINED;
  m_vrColorLayout   = VK_IMAGE_LAYOUT_UNDEFINED;
  m_vrDepthLayout   = VK_IMAGE_LAYOUT_UNDEFINED;
  m_vrLdrLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
  m_vrScratchLayout = VK_IMAGE_LAYOUT_UNDEFINED;
}

void GaussianSplatting::ensureVrTargets(const VkExtent2D& size)
{
  if(size.width == 0 || size.height == 0)
    return;
  if(m_vrColor.image != VK_NULL_HANDLE && m_vrTargetExtent.width == size.width && m_vrTargetExtent.height == size.height
     && m_vrTargetFormat == prmRender.colorFormat)
    return;

  destroyVrTargets();

  auto makeColor = [&](nvvk::Image& image, VkFormat format, VkImageUsageFlags usage) {
    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType   = VK_IMAGE_TYPE_2D;
    imageInfo.format      = format;
    imageInfo.extent      = {size.width, size.height, 1};
    imageInfo.mipLevels   = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples     = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling      = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage       = usage;
    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.viewType         = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format           = format;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    NVVK_CHECK(m_alloc.createImage(image, imageInfo, viewInfo));
    image.extent = {size.width, size.height, 1};
    NVVK_DBG_NAME(image.image);
  };

  makeColor(m_vrColor, prmRender.colorFormat,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
  makeColor(m_vrLdr, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);

  VkImageCreateInfo depthInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  depthInfo.imageType   = VK_IMAGE_TYPE_2D;
  depthInfo.format      = m_depthFormat;
  depthInfo.extent      = {size.width, size.height, 1};
  depthInfo.mipLevels   = 1;
  depthInfo.arrayLayers = 1;
  depthInfo.samples     = VK_SAMPLE_COUNT_1_BIT;
  depthInfo.tiling      = VK_IMAGE_TILING_OPTIMAL;
  depthInfo.usage       = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  VkImageViewCreateInfo depthView{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  depthView.viewType         = VK_IMAGE_VIEW_TYPE_2D;
  depthView.format           = m_depthFormat;
  depthView.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
  NVVK_CHECK(m_alloc.createImage(m_vrDepth, depthInfo, depthView));
  m_vrDepth.extent = {size.width, size.height, 1};
  NVVK_DBG_NAME(m_vrDepth.image);

  m_vrTargetExtent = size;
  m_vrTargetFormat = prmRender.colorFormat;
}

void GaussianSplatting::copyVrImageToSwapchain(VkCommandBuffer cmd, VkImage source, VkExtent2D sourceExtent, VkImage destination, VkExtent2D destinationExtent)
{
  const bool sameSize = sourceExtent.width == destinationExtent.width && sourceExtent.height == destinationExtent.height;
  if(sameSize || !m_openXr->swapchainIsSrgb())
  {
    if(sameSize)
    {
      VkImageCopy region{};
      region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      region.extent         = {sourceExtent.width, sourceExtent.height, 1};
      vkCmdCopyImage(cmd, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
    else
    {
      VkImageBlit blit{};
      blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      blit.srcOffsets[1]  = {static_cast<int32_t>(sourceExtent.width), static_cast<int32_t>(sourceExtent.height), 1};
      blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      blit.dstOffsets[1]  = {static_cast<int32_t>(destinationExtent.width), static_cast<int32_t>(destinationExtent.height), 1};
      vkCmdBlitImage(cmd, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                     VK_FILTER_LINEAR);
    }
    return;
  }

  // SRGB swapchain + a resolution scale: blit UNORM->UNORM (keeps display-encoded
  // values), then copy the bits into the SRGB image so the compositor decodes once.
  if(m_vrScaleScratch.image == VK_NULL_HANDLE || m_vrScaleScratch.extent.width != destinationExtent.width
     || m_vrScaleScratch.extent.height != destinationExtent.height)
  {
    if(m_vrScaleScratch.image != VK_NULL_HANDLE)
      m_alloc.destroyImage(m_vrScaleScratch);
    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType   = VK_IMAGE_TYPE_2D;
    imageInfo.format      = VK_FORMAT_R8G8B8A8_UNORM;
    imageInfo.extent      = {destinationExtent.width, destinationExtent.height, 1};
    imageInfo.mipLevels   = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples     = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling      = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage       = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.viewType         = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format           = VK_FORMAT_R8G8B8A8_UNORM;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    NVVK_CHECK(m_alloc.createImage(m_vrScaleScratch, imageInfo, viewInfo));
    m_vrScaleScratch.extent = {destinationExtent.width, destinationExtent.height, 1};
    m_vrScratchLayout       = VK_IMAGE_LAYOUT_UNDEFINED;
  }

  cmdImageBarrier(cmd, m_vrScaleScratch.image, VK_IMAGE_ASPECT_COLOR_BIT, m_vrScratchLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
  m_vrScratchLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  VkImageBlit blit{};
  blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  blit.srcOffsets[1]  = {static_cast<int32_t>(sourceExtent.width), static_cast<int32_t>(sourceExtent.height), 1};
  blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  blit.dstOffsets[1]  = {static_cast<int32_t>(destinationExtent.width), static_cast<int32_t>(destinationExtent.height), 1};
  vkCmdBlitImage(cmd, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_vrScaleScratch.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                 &blit, VK_FILTER_LINEAR);
  cmdImageBarrier(cmd, m_vrScaleScratch.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
  m_vrScratchLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  VkImageCopy region{};
  region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.extent         = {destinationExtent.width, destinationExtent.height, 1};
  vkCmdCopyImage(cmd, m_vrScaleScratch.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                 &region);
}

void GaussianSplatting::applyVrCoercion(bool sessionRunning)
{
  if(sessionRunning && !m_vrCoercionApplied)
  {
    m_vrSavedPipeline  = prmSelectedPipeline;
    m_vrSavedSorting   = prmRaster.sortingMethod;
    m_vrSavedLighting  = prmRender.lightingEnabled;
    m_vrSavedVisualize = prmRender.visualize;
    m_vrSavedShadow    = prmRender.gsShadowMask;
    Camera camera      = m_assets.cameras.getCamera();
    m_vrSavedDof       = camera.dofMode;
#if defined(USE_DLSS)
    m_vrSavedDlss = m_dlss.isEnabled();
    if(m_dlss.isEnabled())
      m_dlss.setEnabled(false);
#endif
    const uint32_t rasterPipeline = isSupported.meshShader ? PIPELINE_MESH : PIPELINE_VERT;
    bool           changed        = false;
    if(prmSelectedPipeline != rasterPipeline)
    {
      prmSelectedPipeline = rasterPipeline;
      changed             = true;
    }
    if(prmRaster.sortingMethod != SORTING_GPU_SYNC_RADIX)
    {
      prmRaster.sortingMethod = SORTING_GPU_SYNC_RADIX;
      changed                 = true;
    }
    if(prmRender.lightingEnabled != 0)
    {
      prmRender.lightingEnabled = 0;
      changed                   = true;
    }
    if(prmRender.gsShadowMask)
    {
      prmRender.gsShadowMask = false;
      changed                = true;
    }
    if(prmRender.visualize != VISUALIZE_FINAL)
    {
      prmRender.visualize = VISUALIZE_FINAL;
      changed             = true;
    }
    if(camera.dofMode != DOF_DISABLED)
    {
      camera.dofMode = DOF_DISABLED;
      m_assets.cameras.setCamera(camera, true);
      changed = true;
    }
    if(changed)
      m_requestUpdateShaders = true;
    m_vrCoercionApplied = true;
    LOGI("VR raster path: %s, GPU radix sort, lighting off. Desktop settings return when the session stops.\n",
         rasterPipeline == PIPELINE_MESH ? "mesh" : "vertex");
  }
  else if(!sessionRunning && m_vrCoercionApplied)
  {
    prmSelectedPipeline       = m_vrSavedPipeline;
    prmRaster.sortingMethod   = m_vrSavedSorting;
    prmRender.lightingEnabled = m_vrSavedLighting;
    prmRender.visualize       = m_vrSavedVisualize;
    prmRender.gsShadowMask    = m_vrSavedShadow;
    Camera camera             = m_assets.cameras.getCamera();
    if(camera.dofMode != m_vrSavedDof)
    {
      camera.dofMode = m_vrSavedDof;
      m_assets.cameras.setCamera(camera, true);
    }
#if defined(USE_DLSS)
    if(m_vrSavedDlss)
      m_dlss.setEnabled(true);
#endif
    m_requestUpdateShaders = true;
    m_vrCoercionApplied    = false;
    m_vrMirrorValid        = false;
    m_vrHasSortPose        = false;
  }
  else if(sessionRunning)
  {
    const uint32_t rasterPipeline = isSupported.meshShader ? PIPELINE_MESH : PIPELINE_VERT;
    if(prmSelectedPipeline != rasterPipeline || prmRaster.sortingMethod != SORTING_GPU_SYNC_RADIX)
    {
      prmSelectedPipeline     = rasterPipeline;
      prmRaster.sortingMethod = SORTING_GPU_SYNC_RADIX;
      m_requestUpdateShaders  = true;
    }
  }
}

void GaussianSplatting::renderVrEye(VkCommandBuffer   cmd,
                                    const glm::mat4&  view,
                                    const glm::mat4&  projection,
                                    const glm::vec3&  eyeInSplat,
                                    const VkExtent2D& renderSize,
                                    bool              sortThisEye,
                                    bool              drawThisEye,
                                    bool              widenCulling,
                                    bool              waitForPriorUboReads,
                                    uint32_t          splatCount)
{
  m_eyeOverride.active               = true;
  m_eyeOverride.waitForPriorUboReads = waitForPriorUboReads;
  m_eyeOverride.frustumDilation      = widenCulling ? prmFrame.frustumDilation + 0.25f : -1.0f;
  m_eyeOverride.view                 = view;
  m_eyeOverride.projection           = projection;
  m_eyeOverride.eye                  = eyeInSplat;
  m_eyeOverride.viewport             = glm::vec2(renderSize.width, renderSize.height);
  m_eyeOverride.nearFar              = glm::vec2(prmVr.nearPlane, prmVr.farPlane);

  updateAndUploadFrameInfoUBO(cmd, splatCount);
  if(sortThisEye)
    processSortingOnGPU(cmd, splatCount);
  if(!drawThisEye)
    return;

  transitionColor(cmd, m_vrColor.image, m_vrColorLayout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  m_vrColorLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  cmdImageBarrier(cmd, m_vrDepth.image, VK_IMAGE_ASPECT_DEPTH_BIT, m_vrDepthLayout, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                  VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                  VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
  m_vrDepthLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;

  VkRenderingAttachmentInfo colorAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  colorAttachment.imageView   = m_vrColor.descriptor.imageView;
  colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  colorAttachment.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
  colorAttachment.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
  colorAttachment.clearValue  = {.color = {{0.0f, 0.0f, 0.0f, 1.0f}}};

  VkRenderingAttachmentInfo depthAttachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  depthAttachment.imageView   = m_vrDepth.descriptor.imageView;
  depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
  depthAttachment.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
  depthAttachment.storeOp     = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  depthAttachment.clearValue  = {.depthStencil = {1.0f, 0}};

  VkRenderingInfo renderingInfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
  renderingInfo.renderArea           = {{0, 0}, renderSize};
  renderingInfo.layerCount           = 1;
  renderingInfo.colorAttachmentCount = 1;
  renderingInfo.pColorAttachments    = &colorAttachment;
  renderingInfo.pDepthAttachment     = &depthAttachment;
  vkCmdBeginRendering(cmd, &renderingInfo);

  const VkViewport viewport{0.0f, 0.0f, static_cast<float>(renderSize.width), static_cast<float>(renderSize.height), 0.0f, 1.0f};
  const VkRect2D   scissor{{0, 0}, renderSize};
  vkCmdSetViewportWithCount(cmd, 1, &viewport);
  vkCmdSetScissorWithCount(cmd, 1, &scissor);
  drawSplatPrimitives(cmd, splatCount);
  vkCmdEndRendering(cmd);

  transitionColor(cmd, m_vrColor.image, m_vrColorLayout, VK_IMAGE_LAYOUT_GENERAL);
  m_vrColorLayout = VK_IMAGE_LAYOUT_GENERAL;
  transitionColor(cmd, m_vrLdr.image, m_vrLdrLayout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_UNDEFINED : m_vrLdrLayout,
                  VK_IMAGE_LAYOUT_GENERAL);
  m_vrLdrLayout = VK_IMAGE_LAYOUT_GENERAL;

  if(m_tonemapperData.isActive)
  {
    VkDescriptorImageInfo inImage{};
    inImage.sampler     = m_sampler;
    inImage.imageView   = m_vrColor.descriptor.imageView;
    inImage.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorImageInfo outImage{};
    outImage.imageView   = m_vrLdr.descriptor.imageView;
    outImage.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    m_tonemapper.runCompute(cmd, renderSize, m_tonemapperData, inImage, outImage);
    transitionColor(cmd, m_vrLdr.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    m_vrLdrLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  }
}

void GaussianSplatting::renderOpenXrFrame(VkCommandBuffer cmd)
{
  m_vrMirrorValid        = false;
  m_eyeOverride.active   = false;
  if(m_openXr == nullptr || !m_openXr->shouldRenderEyes())
    return;

  if(m_openXr->splatFramePrepare())
    m_openXr->splatFramePrepare()(cmd, m_openXr->predictedDisplayTimeNs());

  const uint32_t splatCount = m_assets.splatSets.getTotalGlobalSplatCount();
  const bool     meshReady  = prmSelectedPipeline == PIPELINE_MESH && m_graphicsPipelineGsMesh != VK_NULL_HANDLE;
  const bool     vertReady  = prmSelectedPipeline == PIPELINE_VERT && m_graphicsPipelineGsVert != VK_NULL_HANDLE;
  const bool     canDraw    = m_shaders.valid && m_tonemapperData.isActive && splatCount > 0 && usesGpuDistSort() && (meshReady || vertReady);

  auto prepareSwapchain = [&](int eye, VkImageLayout& current) {
    const OpenXrEye& target = m_openXr->eye(eye);
    const VkImageLayout from = target.firstUse ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    transitionColor(cmd, target.image, from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    current = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  };

  if(!canDraw)
  {
    for(int eye = 0; eye < m_openXr->eyeCount(); ++eye)
    {
      const OpenXrEye& target = m_openXr->eye(eye);
      if(!target.acquired || target.image == VK_NULL_HANDLE)
        continue;
      VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
      prepareSwapchain(eye, layout);
      const VkClearColorValue    clear{{0.02f, 0.02f, 0.025f, 1.0f}};
      const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      vkCmdClearColorImage(cmd, target.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);
      transitionColor(cmd, target.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    }
    m_openXr->setPresented(true);
    m_openXr->setFrameStats(splatCount, {0, 0}, m_openXr->eye(0).swapchainExtent);
    return;
  }

  VkExtent2D renderExtent{1, 1};
  for(int eye = 0; eye < 2; ++eye)
  {
    const VkExtent2D scaled = scaledExtent(m_openXr->eye(eye).swapchainExtent, prmVr.resolutionScale);
    renderExtent.width      = std::max(renderExtent.width, scaled.width);
    renderExtent.height     = std::max(renderExtent.height, scaled.height);
  }
  ensureVrTargets(renderExtent);
  if(m_vrColor.image == VK_NULL_HANDLE)
  {
    // Still leave acquired images in the layout the runtime expects on release.
    for(int eye = 0; eye < 2; ++eye)
    {
      const OpenXrEye& target = m_openXr->eye(eye);
      if(!target.acquired || target.image == VK_NULL_HANDLE)
        continue;
      const VkImageLayout from = target.firstUse ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      transitionColor(cmd, target.image, from, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    }
    return;
  }

  const glm::mat4 scene  = vrSceneModel(prmVr.scale, prmVr.yawDegrees, prmVr.flipMode, prmVr.position);
  const glm::mat4 rigInv = glm::inverse(m_openXr->rig());
  const glm::vec2 nearFar(prmVr.nearPlane, prmVr.farPlane);

  auto viewFor = [&](const glm::vec3& position, const glm::quat& orientation) {
    return vrViewFromPose(position, orientation) * rigInv * scene;
  };
  auto eyeInSplat = [](const glm::mat4& view) { return glm::vec3(glm::inverse(view)[3]); };

  // One sort from the midpoint, into a frustum that covers both eyes.
  // The index buffer is then reused for both eye draws. Per-eye mode sorts again below.
  // While the head is nearly still, the previous sort is kept so a 500k-1M splat
  // radix sort is not paid on every 72-90 Hz frame. The widened cull (below) covers
  // a few millimetres of motion; a real turn still sorts.
  bool waitForPriorReads = false;
  if(!prmVr.perEyeSort)
  {
    const OpenXrEye& left           = m_openXr->eye(0);
    const OpenXrEye& right          = m_openXr->eye(1);
    const glm::vec3  midPosition    = (left.position + right.position) * 0.5f;
    const glm::quat  midOrientation = glm::slerp(left.orientation, right.orientation, 0.5f);
    const float      tanLeft        = std::min(std::tan(left.angleLeft), std::tan(right.angleLeft));
    const float      tanRight       = std::max(std::tan(left.angleRight), std::tan(right.angleRight));
    const float      tanUp          = std::max(std::tan(left.angleUp), std::tan(right.angleUp));
    const float      tanDown        = std::min(std::tan(left.angleDown), std::tan(right.angleDown));
    const glm::mat4  view           = viewFor(midPosition, midOrientation);
    const glm::mat4  projection     = vrProjectionVulkan(std::atan(tanLeft), std::atan(tanRight), std::atan(tanUp), std::atan(tanDown),
                                                    nearFar.x, nearFar.y);

    bool reuseSort = false;
    if(prmVr.reuseSort && m_vrHasSortPose && m_vrSortSplatCount == splatCount)
    {
      const float moved = glm::length(midPosition - m_vrSortPosition);
      const float qdot  = std::abs(glm::dot(midOrientation, m_vrSortOrientation));
      const float angle = std::acos(std::clamp(qdot, 0.0f, 1.0f)) * 2.0f;
      reuseSort         = moved < 0.005f && angle < glm::radians(0.35f);
    }
    if(!reuseSort)
    {
      renderVrEye(cmd, view, projection, eyeInSplat(view), renderExtent, true, false, true, false, splatCount);
      m_vrHasSortPose      = true;
      m_vrSortSplatCount   = splatCount;
      m_vrSortPosition     = midPosition;
      m_vrSortOrientation  = midOrientation;
      waitForPriorReads    = true;
    }
  }

  bool mirrored = false;
  for(int eye = 0; eye < 2; ++eye)
  {
    const OpenXrEye& target     = m_openXr->eye(eye);
    const VkExtent2D eyeExtent  = scaledExtent(target.swapchainExtent, prmVr.resolutionScale);
    const glm::mat4  view       = viewFor(target.position, target.orientation);
    const glm::mat4  projection = vrProjectionVulkan(target.angleLeft, target.angleRight, target.angleUp, target.angleDown,
                                                    nearFar.x, nearFar.y);
    renderVrEye(cmd, view, projection, eyeInSplat(view), eyeExtent, prmVr.perEyeSort, true, false, waitForPriorReads, splatCount);
    waitForPriorReads = true;

    VkImageLayout swapLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    prepareSwapchain(eye, swapLayout);
    copyVrImageToSwapchain(cmd, m_vrLdr.image, eyeExtent, target.image, target.swapchainExtent);
    transitionColor(cmd, target.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

    if(eye == 0 && m_gBuffers.getSize().width > 0 && m_gBuffers.getSize().height > 0)
    {
      VkImage mirror = m_gBuffers.getColorImage(COLOR_LDR);
      transitionColor(cmd, mirror, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
      VkImageBlit blit{};
      blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      blit.srcOffsets[1]  = {static_cast<int32_t>(eyeExtent.width), static_cast<int32_t>(eyeExtent.height), 1};
      blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      blit.dstOffsets[1]  = {static_cast<int32_t>(m_gBuffers.getSize().width), static_cast<int32_t>(m_gBuffers.getSize().height), 1};
      vkCmdBlitImage(cmd, m_vrLdr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, mirror, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                     VK_FILTER_LINEAR);
      transitionColor(cmd, mirror, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
      mirrored = true;
    }
  }

  m_eyeOverride.active = false;
  m_openXr->setPresented(true);
  m_openXr->setFrameStats(splatCount, renderExtent, m_openXr->eye(0).swapchainExtent);
  m_vrMirrorValid = mirrored;
}

}  // namespace vk_gaussian_splatting

#endif
