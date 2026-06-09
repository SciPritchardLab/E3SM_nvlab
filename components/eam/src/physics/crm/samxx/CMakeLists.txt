###############################################################################
## This assumes you have already run add_subdirectory(${YAKL_HOME} ${YAKL_BIN})
## It also assumes you've enabled CXX and C as languages (and CUDA if used)
###############################################################################

file(GLOB F90_SRC   cpp_interface_mod.F90 fft.F90 params.F90 fftpack5.F90 fftpack5_1d.F90)
file(GLOB CXX_SRC   *.cpp)
file(GLOB SAMXX_SRC ${CXX_SRC} ${F90_SRC})

# ONNX Runtime bridge for the MMF NN emulator (Fortran -> C -> ONNX Runtime
# C API; see ort_c_bridge.c / mmf_onnx_inference.F90). Only needed when the
# MMF_NN_EMULATOR macro is in CPPDEFS, so plain MMF builds require no ML
# runtime at all. Point ONNXRUNTIME_ROOT (cmake var or env var) at an
# onnxruntime install prefix containing include/ and lib/.
string(FIND "${CPPDEFS}" "MMF_NN_EMULATOR" HAS_MMF_NN_EMULATOR)
if (NOT HAS_MMF_NN_EMULATOR EQUAL -1)
  if (NOT DEFINED ONNXRUNTIME_ROOT)
    if (DEFINED ENV{ONNXRUNTIME_ROOT})
      set(ONNXRUNTIME_ROOT $ENV{ONNXRUNTIME_ROOT})
    else()
      message(FATAL_ERROR "MMF_NN_EMULATOR requires ONNX Runtime: set the ONNXRUNTIME_ROOT environment variable to an onnxruntime install prefix (containing include/ and lib/). On Perlmutter use the onnxruntime 1.14.1 GPU binaries; see climsim_scripts/perlmutter_scripts/setup_onnxruntime_on_perlmutter.md")
    endif()
  endif()
  find_library(ONNXRUNTIME_LIB onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH)
  if (NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "libonnxruntime not found in ${ONNXRUNTIME_ROOT}/lib")
  endif()
  message(STATUS "MMF_NN_EMULATOR: using ONNX Runtime at ${ONNXRUNTIME_ROOT}")
  list(APPEND SAMXX_SRC ${CMAKE_CURRENT_SOURCE_DIR}/ort_c_bridge.c)
endif()

# samxx will be a static library
add_library(samxx STATIC ${SAMXX_SRC})
if (${USE_CUDA})
  # samxx will be CUDA-linked with device symbols resolved at library creation
  set_target_properties(samxx PROPERTIES LINKER_LANGUAGE CUDA CUDA_SEPARABLE_COMPILATION OFF CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()
# samxx needs to link with the yakl library
target_link_libraries(samxx yakl)
if (NOT HAS_MMF_NN_EMULATOR EQUAL -1)
  target_include_directories(samxx PRIVATE ${ONNXRUNTIME_ROOT}/include)
  # plain signature propagates libonnxruntime to the final e3sm.exe link;
  # the rpath keeps the run independent of LD_LIBRARY_PATH
  target_link_libraries(samxx ${ONNXRUNTIME_LIB})
  set_property(TARGET samxx APPEND PROPERTY INTERFACE_LINK_OPTIONS "-Wl,-rpath,${ONNXRUNTIME_ROOT}/lib")
endif()
target_compile_features(samxx PUBLIC cxx_std_14)

# Set fortran compiler flags
set_source_files_properties(${F90_SRC} PROPERTIES COMPILE_FLAGS "${CPPDEFS} ${FFLAGS}")

# Set YAKL compiler flags
include(${YAKL_HOME}/yakl_utils.cmake)
yakl_process_cxx_source_files("${CXX_SRC}")
message(STATUS "YAKL Flags: ${YAKL_COMPILER_FLAGS}")

# Include YAKL source and library directories
include_directories(${YAKL_BIN})

