cmake_minimum_required(VERSION 3.1)

set(IMAGE_COMPOSITOR_LEGION_BUILD
    "${CMAKE_SOURCE_DIR}/../legion/language/build"
    CACHE PATH
    "Existing Legion CMake build used to link the multi-instance test")

find_library(IMAGE_COMPOSITOR_LEGION_LIBRARY
  NAMES legion liblegion.so.1
  PATHS "${IMAGE_COMPOSITOR_LEGION_BUILD}/lib"
  NO_DEFAULT_PATH)
find_library(IMAGE_COMPOSITOR_REALM_LIBRARY
  NAMES realm librealm.so.26
  PATHS "${IMAGE_COMPOSITOR_LEGION_BUILD}/lib"
  NO_DEFAULT_PATH)
set(IMAGE_COMPOSITOR_ROCM_ROOT
    "/opt/rocm-7.1.1"
    CACHE PATH
    "ROCm installation used by the existing Legion runtime")
find_library(IMAGE_COMPOSITOR_HIP_LIBRARY
  NAMES amdhip64
  PATHS "${IMAGE_COMPOSITOR_ROCM_ROOT}/lib"
  NO_DEFAULT_PATH)

if(NOT IMAGE_COMPOSITOR_LEGION_LIBRARY OR
   NOT IMAGE_COMPOSITOR_REALM_LIBRARY)
  message(FATAL_ERROR
    "The multi-instance test reuses an existing Legion build, but no "
    "liblegion/librealm were found under "
    "${IMAGE_COMPOSITOR_LEGION_BUILD}/lib. Set "
    "IMAGE_COMPOSITOR_LEGION_BUILD to the matching Legion build tree.")
endif()
if(NOT IMAGE_COMPOSITOR_HIP_LIBRARY)
  message(FATAL_ERROR
    "The existing Legion runtime was built with HIP, but libamdhip64 was "
    "not found under ${IMAGE_COMPOSITOR_ROCM_ROOT}/lib. Set "
    "IMAGE_COMPOSITOR_ROCM_ROOT to the matching ROCm installation.")
endif()

add_executable(image_compositor_multi_instance_test multi_instance_test.cc)
set_property(TARGET image_compositor_multi_instance_test
  PROPERTY CXX_STANDARD 17)
set_property(TARGET image_compositor_multi_instance_test
  PROPERTY CXX_STANDARD_REQUIRED ON)

target_include_directories(image_compositor_multi_instance_test PRIVATE
  "${CMAKE_SOURCE_DIR}/include"
  "${CMAKE_SOURCE_DIR}/../legion/runtime"
  "${CMAKE_SOURCE_DIR}/../legion/runtime/legion"
  "${CMAKE_SOURCE_DIR}/../legion/runtime/realm"
  "${CMAKE_SOURCE_DIR}/../legion/language/install/include"
  "${IMAGE_COMPOSITOR_LEGION_BUILD}/runtime"
  "${IMAGE_COMPOSITOR_LEGION_BUILD}/_deps/realm-build/include")

target_link_libraries(image_compositor_multi_instance_test PRIVATE
  ImageCompositor
  "${IMAGE_COMPOSITOR_LEGION_LIBRARY}"
  "${IMAGE_COMPOSITOR_REALM_LIBRARY}"
  "${IMAGE_COMPOSITOR_HIP_LIBRARY}"
  atomic)

set_target_properties(image_compositor_multi_instance_test PROPERTIES
  BUILD_RPATH
    "${CMAKE_BINARY_DIR}/src;${IMAGE_COMPOSITOR_LEGION_BUILD}/lib;${IMAGE_COMPOSITOR_ROCM_ROOT}/lib")

option(IMAGE_COMPOSITOR_REGISTER_FRONTIER_RUNTIME_TEST
  "Register the allocation-dependent Frontier run as a CTest test" OFF)
if(BUILD_TESTING AND IMAGE_COMPOSITOR_REGISTER_FRONTIER_RUNTIME_TEST)
  add_test(NAME image_compositor_multi_instance_frontier
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/run_frontier.sh"
      --build-dir "${CMAKE_BINARY_DIR}"
      --skip-build)
  set_tests_properties(image_compositor_multi_instance_frontier PROPERTIES
    LABELS "integration;frontier;legion-prof"
    TIMEOUT 300)
endif()
