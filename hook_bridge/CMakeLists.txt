cmake_minimum_required(VERSION 3.20)
project(afr_hook_bridge LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(AFR_WITH_LLAMA "Link against libllama and libggml C ABI" OFF)
option(AFR_USE_FAST_LINKER "Use lld or mold linker when available" ON)

if(AFR_USE_FAST_LINKER)
  if(UNIX AND NOT APPLE)
    find_program(MOLD_LINKER mold)
    find_program(LLD_LINKER ld.lld)
    if(MOLD_LINKER)
      add_link_options(-fuse-ld=mold)
      message(STATUS "AFR: using mold linker (${MOLD_LINKER})")
    elseif(LLD_LINKER)
      add_link_options(-fuse-ld=lld)
      message(STATUS "AFR: using lld linker (${LLD_LINKER})")
    endif()
  elseif(WIN32)
    find_program(LLD_LINK_LINKER lld-link)
    if(LLD_LINK_LINKER AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      add_link_options(-fuse-ld=lld)
      message(STATUS "AFR: using lld-link linker (${LLD_LINK_LINKER})")
    endif()
  endif()
endif()

add_library(afr_hook_bridge SHARED
  src/afr_metrics.cpp
  src/afr_cb_eval.cpp
  src/afr_bridge_c_api.cpp
  src/afr_llama_runner.cpp
)

target_include_directories(afr_hook_bridge
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(afr_hook_bridge PRIVATE -O3 -Wall -Wextra -Wpedantic)
elseif(MSVC)
  target_compile_options(afr_hook_bridge PRIVATE /O2 /W4)
endif()

enable_testing()
add_executable(afr_cpp_tests tests/afr_cpp_tests.cpp)
target_include_directories(afr_cpp_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(afr_cpp_tests PRIVATE afr_hook_bridge)
add_test(NAME afr_cpp_tests COMMAND afr_cpp_tests)

if(AFR_WITH_LLAMA)
  # Locate llama.cpp / ggml v1.0+ installation via CMAKE_PREFIX_PATH or LLAMA_DIR.
  # LLAMA_BUILD_SUBDIR selects which build tree under LLAMA_DIR to link against
  # (e.g. "build" for a plain CPU build, "build_cuda" for one configured with
  # -DGGML_CUDA=ON), so a GPU build doesn't need manual -D*_LIBRARY overrides.
  set(LLAMA_BUILD_SUBDIR "build" CACHE STRING "llama.cpp build subdir under LLAMA_DIR to link (e.g. build_cuda)")
  # find_library results are cached, so switching trees would otherwise keep linking the old one.
  if(DEFINED AFR_RESOLVED_LLAMA_TREE AND NOT AFR_RESOLVED_LLAMA_TREE STREQUAL "$ENV{LLAMA_DIR}/${LLAMA_BUILD_SUBDIR}")
    unset(LLAMA_LIBRARY CACHE)
    unset(GGML_LIBRARY CACHE)
    unset(GGML_BASE_LIBRARY CACHE)
  endif()
  set(AFR_RESOLVED_LLAMA_TREE "$ENV{LLAMA_DIR}/${LLAMA_BUILD_SUBDIR}" CACHE INTERNAL "llama.cpp tree the cached libraries came from")
  find_path(LLAMA_INCLUDE_DIR llama.h HINTS $ENV{LLAMA_DIR}/include)
  find_path(GGML_INCLUDE_DIR ggml.h HINTS $ENV{LLAMA_DIR}/include $ENV{LLAMA_DIR}/ggml/include)
  find_library(LLAMA_LIBRARY llama HINTS
    $ENV{LLAMA_DIR}/${LLAMA_BUILD_SUBDIR}/src $ENV{LLAMA_DIR}/${LLAMA_BUILD_SUBDIR}/bin
    $ENV{LLAMA_DIR}/build/src $ENV{LLAMA_DIR}/build/bin
    $ENV{LLAMA_DIR}/build_cuda/src $ENV{LLAMA_DIR}/build_cuda/bin
    $ENV{LLAMA_DIR}/lib)
  find_library(GGML_LIBRARY ggml HINTS
    $ENV{LLAMA_DIR}/${LLAMA_BUILD_SUBDIR}/ggml/src $ENV{LLAMA_DIR}/${LLAMA_BUILD_SUBDIR}/bin
    $ENV{LLAMA_DIR}/build/ggml/src $ENV{LLAMA_DIR}/build/bin
    $ENV{LLAMA_DIR}/build_cuda/ggml/src $ENV{LLAMA_DIR}/build_cuda/bin
    $ENV{LLAMA_DIR}/lib)
  # ggml_backend_tensor_get/set (needed for GPU-safe tensor access in cb_eval) live in ggml-base,
  # not the top-level ggml library; link it too when present (older ggml trees may lack it).
  find_library(GGML_BASE_LIBRARY ggml-base HINTS
    $ENV{LLAMA_DIR}/${LLAMA_BUILD_SUBDIR}/ggml/src $ENV{LLAMA_DIR}/${LLAMA_BUILD_SUBDIR}/bin
    $ENV{LLAMA_DIR}/build/ggml/src $ENV{LLAMA_DIR}/build/bin
    $ENV{LLAMA_DIR}/build_cuda/ggml/src $ENV{LLAMA_DIR}/build_cuda/bin
    $ENV{LLAMA_DIR}/lib)

  if(LLAMA_INCLUDE_DIR AND GGML_INCLUDE_DIR AND LLAMA_LIBRARY AND GGML_LIBRARY)
    target_compile_definitions(afr_hook_bridge PUBLIC AFR_HAS_LLAMA=1)
    target_include_directories(afr_hook_bridge PRIVATE ${LLAMA_INCLUDE_DIR} ${GGML_INCLUDE_DIR})
    target_link_libraries(afr_hook_bridge PRIVATE ${LLAMA_LIBRARY} ${GGML_LIBRARY} ${GGML_BASE_LIBRARY})

    add_executable(afr_llama_smoke src/afr_llama_smoke.cpp)
    target_include_directories(afr_llama_smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${LLAMA_INCLUDE_DIR} ${GGML_INCLUDE_DIR})
    target_link_libraries(afr_llama_smoke PRIVATE afr_hook_bridge ${LLAMA_LIBRARY} ${GGML_LIBRARY} ${GGML_BASE_LIBRARY})
    # The test binary loads llama/ggml DLLs through the bridge; without this ctest hangs on Windows.
    if(WIN32 AND NOT CMAKE_VERSION VERSION_LESS 3.22)
      set_tests_properties(afr_cpp_tests PROPERTIES ENVIRONMENT_MODIFICATION
        "PATH=path_list_prepend:$ENV{LLAMA_DIR}/${LLAMA_BUILD_SUBDIR}/bin")
    endif()
    message(STATUS "AFR: linked libllama (${LLAMA_LIBRARY}), libggml (${GGML_LIBRARY}), libggml-base (${GGML_BASE_LIBRARY}) + afr_llama_smoke")
  else()
    message(FATAL_ERROR "AFR_WITH_LLAMA=ON but libllama/libggml headers or libraries were not found.")
  endif()
endif()
