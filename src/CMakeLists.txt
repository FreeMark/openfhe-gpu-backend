cmake_minimum_required(VERSION 3.25.2)
project(rlm_gpu_recall LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(fideslib REQUIRED CONFIG)
find_package(CUDAToolkit REQUIRED)
find_package(OpenFHE CONFIG REQUIRED)
find_package(OpenMP REQUIRED)

function(rlm_gpu_target name src)
  add_executable(${name} ${src})
  set_target_properties(${name} PROPERTIES
      CUDA_ARCHITECTURES 86
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
      INTERPROCEDURAL_OPTIMIZATION ON)
  target_compile_options(${name} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:--diag-suppress=3133,611;-Xcompiler=-fopenmp>)
  target_include_directories(${name} PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/src
      ${OpenFHE_INCLUDE}
      ${OpenFHE_INCLUDE}/third-party/include
      ${OpenFHE_INCLUDE}/core
      ${OpenFHE_INCLUDE}/pke
      ${OpenFHE_INCLUDE}/binfhe)
  target_link_libraries(${name} PRIVATE
      fideslib::fideslib CUDA::cudart CUDA::cuda_driver OpenMP::OpenMP_CXX
      /lib/x86_64-linux-gnu/libsqlite3.so.0)
endfunction()

rlm_gpu_target(rlm_gpu_recall  src/rlm_gpu_recall.cu)
rlm_gpu_target(rlm_gpu_recalld src/rlm_gpu_recalld.cu)
