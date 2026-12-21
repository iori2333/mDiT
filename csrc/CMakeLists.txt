cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120a-real)
endif()
project(mdit LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(MDIT_HAS_SM86 0)
set(MDIT_HAS_SM89 0)
set(MDIT_HAS_SM120 0)
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX MATCH "^[0-9]+" _arch_num "${_arch}")
    if(_arch_num STREQUAL "86")
        set(MDIT_HAS_SM86 1)
    elseif(_arch_num STREQUAL "89")
        set(MDIT_HAS_SM89 1)
    elseif(_arch_num STREQUAL "120")
        set(MDIT_HAS_SM120 1)
    endif()
endforeach()

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_ROOT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY
)
find_package(nanobind CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

file(GLOB_RECURSE MDIT_CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit/*.cu"
)
file(GLOB_RECURSE MDIT_RECIPE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit-recipes/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit-recipes/*.cu"
)
list(SORT MDIT_CORE_SOURCES)
list(SORT MDIT_RECIPE_SOURCES)

set(MDIT_NATIVE_SOURCES ${MDIT_CORE_SOURCES} ${MDIT_RECIPE_SOURCES})
if(NOT MDIT_HAS_SM86)
    list(FILTER MDIT_NATIVE_SOURCES EXCLUDE REGEX "/cuda/arch/sm86/")
endif()
if(NOT MDIT_HAS_SM89)
    list(FILTER MDIT_NATIVE_SOURCES EXCLUDE REGEX "/cuda/arch/sm89/")
endif()
if(NOT MDIT_HAS_SM120)
    list(FILTER MDIT_NATIVE_SOURCES EXCLUDE REGEX "/cuda/arch/sm120/")
endif()

nanobind_add_module(_native ${MDIT_NATIVE_SOURCES})
target_include_directories(_native PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit"
)
target_compile_definitions(_native PRIVATE
    MDIT_HAS_SM86=${MDIT_HAS_SM86}
    MDIT_HAS_SM89=${MDIT_HAS_SM89}
    MDIT_HAS_SM120=${MDIT_HAS_SM120}
    $<$<PLATFORM_ID:Windows>:NOMINMAX>
    $<$<PLATFORM_ID:Windows>:WIN32_LEAN_AND_MEAN>
)
target_compile_options(_native PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)
if(MSVC)
    target_compile_options(_native PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8 /Zc:preprocessor /Zc:__cplusplus>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8 -Xcompiler=/Zc:preprocessor -Xcompiler=/Zc:__cplusplus>
    )
endif()
target_link_libraries(_native PRIVATE
    CUDA::cuda_driver CUDA::cudart CUDA::cublas
    Threads::Threads
)
if(TARGET CUDA::nvtx3)
    target_link_libraries(_native PRIVATE CUDA::nvtx3)
endif()
install(TARGETS _native LIBRARY DESTINATION mdit)
