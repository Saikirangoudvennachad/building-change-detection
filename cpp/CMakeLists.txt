cmake_minimum_required(VERSION 3.20)
project(bcd_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ONNX Runtime: an official prebuilt release, pinned by version and sha256.
# Pass -DONNXRUNTIME_ROOT=/path/to/onnxruntime-<platform>-<version> to use an existing copy; otherwise the
# tarball for this platform is downloaded into <repo>/third_party/ (gitignored) and its sha256 is checked.
set(ORT_VERSION 1.32.0)
set(ORT_SHA256_osx-arm64 8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043)
set(ORT_SHA256_linux-x64 bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503)

if(NOT ONNXRUNTIME_ROOT)
  if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(ORT_PLATFORM osx-arm64)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(ORT_PLATFORM linux-x64)
  else()
    message(FATAL_ERROR "No pinned ONNX Runtime tarball for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}; "
                        "pass -DONNXRUNTIME_ROOT=...")
  endif()
  set(ORT_NAME onnxruntime-${ORT_PLATFORM}-${ORT_VERSION})
  set(THIRD_PARTY ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)
  set(ONNXRUNTIME_ROOT ${THIRD_PARTY}/${ORT_NAME})
  if(NOT EXISTS ${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h)
    set(ORT_TGZ ${THIRD_PARTY}/${ORT_NAME}.tgz)
    file(DOWNLOAD
      https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_NAME}.tgz
      ${ORT_TGZ}
      EXPECTED_HASH SHA256=${ORT_SHA256_${ORT_PLATFORM}}
      SHOW_PROGRESS)
    file(ARCHIVE_EXTRACT INPUT ${ORT_TGZ} DESTINATION ${THIRD_PARTY})
  endif()
endif()

find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h PATHS ${ONNXRUNTIME_ROOT}/include NO_DEFAULT_PATH REQUIRED)
find_library(ORT_LIBRARY onnxruntime PATHS ${ONNXRUNTIME_ROOT}/lib NO_DEFAULT_PATH REQUIRED)
message(STATUS "ONNX Runtime: ${ORT_LIBRARY}")

add_executable(bcd_infer src/main.cpp)
target_include_directories(bcd_infer PRIVATE ${ORT_INCLUDE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/vendor/stb)
target_link_libraries(bcd_infer PRIVATE ${ORT_LIBRARY})
# Find libonnxruntime next to the one we linked, without DYLD_/LD_LIBRARY_PATH.
set_target_properties(bcd_infer PROPERTIES BUILD_RPATH ${ONNXRUNTIME_ROOT}/lib)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(bcd_infer PRIVATE -Wall -Wextra)
endif()
