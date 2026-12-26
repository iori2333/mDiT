cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "86-real;89-real;120a-real")
endif()
project(mdit LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
endif()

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

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

file(GLOB_RECURSE MDIT_CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit/*.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit/*.cu"
)
# cxx bridge sources are compiled by cxx-build with generated headers in OUT_DIR
list(FILTER MDIT_CORE_SOURCES EXCLUDE REGEX "/bridge_.*\\.cpp$")
list(FILTER MDIT_CORE_SOURCES EXCLUDE REGEX "/bindings\\.cpp$")
if(NOT MDIT_HAS_SM86)
    list(FILTER MDIT_CORE_SOURCES EXCLUDE REGEX "/cuda/arch/sm86/")
endif()
if(NOT MDIT_HAS_SM89)
    list(FILTER MDIT_CORE_SOURCES EXCLUDE REGEX "/cuda/arch/sm89/")
endif()
if(NOT MDIT_HAS_SM120)
    list(FILTER MDIT_CORE_SOURCES EXCLUDE REGEX "/cuda/arch/sm120/")
endif()
list(SORT MDIT_CORE_SOURCES)

function(mdit_configure_target tgt)
    target_include_directories(${tgt} PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}"
        "${CMAKE_CURRENT_SOURCE_DIR}/mdit"
    )
    target_compile_definitions(${tgt} PUBLIC
        MDIT_HAS_SM86=${MDIT_HAS_SM86}
        MDIT_HAS_SM89=${MDIT_HAS_SM89}
        MDIT_HAS_SM120=${MDIT_HAS_SM120}
        $<$<PLATFORM_ID:Windows>:NOMINMAX>
        $<$<PLATFORM_ID:Windows>:WIN32_LEAN_AND_MEAN>
    )
    target_compile_options(${tgt} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    )
    if(MSVC)
        target_compile_options(${tgt} PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:/utf-8 /Zc:preprocessor /Zc:__cplusplus>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8 -Xcompiler=/Zc:preprocessor -Xcompiler=/Zc:__cplusplus>
        )
    endif()
    target_link_libraries(${tgt} PUBLIC
        CUDA::cuda_driver CUDA::cudart_static CUDA::cublas
        Threads::Threads
    )
    if(TARGET CUDA::nvtx3)
        target_link_libraries(${tgt} PUBLIC CUDA::nvtx3)
    endif()
endfunction()

add_library(mdit_core STATIC ${MDIT_CORE_SOURCES})
mdit_configure_target(mdit_core)

add_library(mdit_recipe_krea2 STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit-recipes/krea2/t2i.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit-recipes/krea2/i2i.cpp"
)
mdit_configure_target(mdit_recipe_krea2)
target_link_libraries(mdit_recipe_krea2 PUBLIC mdit_core)

add_library(mdit_recipe_flux3_klein STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit-recipes/flux3_klein/t2i.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit-recipes/flux3_klein/i2i.cpp"
)
mdit_configure_target(mdit_recipe_flux3_klein)
target_link_libraries(mdit_recipe_flux3_klein PUBLIC mdit_core)

add_library(mdit_recipe_moss_image STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit-recipes/moss_image/t2i.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/mdit-recipes/moss_image/i2i.cpp"
)
mdit_configure_target(mdit_recipe_moss_image)
target_link_libraries(mdit_recipe_moss_image PUBLIC mdit_core)
