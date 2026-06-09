cmake_minimum_required(VERSION 3.16)
project(onnx_bridge_test C Fortran)

# Standalone build of the exact bridge sources used by E3SM
# (components/eam/src/physics/crm/samxx/{ort_c_bridge.c,mmf_onnx_inference.F90})
# so the Fortran -> C -> ONNX Runtime chain can be validated in seconds
# without a full model build. See README.md in this directory.

if (NOT DEFINED ONNXRUNTIME_ROOT)
  if (DEFINED ENV{ONNXRUNTIME_ROOT})
    set(ONNXRUNTIME_ROOT $ENV{ONNXRUNTIME_ROOT})
  else()
    message(FATAL_ERROR "Set ONNXRUNTIME_ROOT to an onnxruntime install prefix (containing include/ and lib/)")
  endif()
endif()

find_library(ONNXRUNTIME_LIB onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH)
if (NOT ONNXRUNTIME_LIB)
  message(FATAL_ERROR "libonnxruntime not found in ${ONNXRUNTIME_ROOT}/lib")
endif()

set(BRIDGE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../components/eam/src/physics/crm/samxx)

add_executable(test_ort_bridge
  test_ort_bridge.F90
  ${BRIDGE_DIR}/ort_c_bridge.c
  ${BRIDGE_DIR}/mmf_onnx_inference.F90
)
target_include_directories(test_ort_bridge PRIVATE ${ONNXRUNTIME_ROOT}/include)
target_link_libraries(test_ort_bridge ${ONNXRUNTIME_LIB})
set_target_properties(test_ort_bridge PROPERTIES
  BUILD_RPATH ${ONNXRUNTIME_ROOT}/lib
  LINKER_LANGUAGE Fortran
)
