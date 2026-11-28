// Standalone check for the OpenXR -> Vulkan matrix convention.
// Build: c++ -std=c++20 tests/vr_projection_test.cpp -I src $(pkg-config --cflags glm 2>/dev/null)
#include "vr_projection.hpp"

#include <iostream>

int main()
{
  std::string error;
  if(!vk_gaussian_splatting::vrProjectionSelfTest(&error))
  {
    std::cerr << error << "\n";
    return 1;
  }
  std::cout << "vr projection self-test passed\n";
  return 0;
}
