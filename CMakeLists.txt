cmake_minimum_required(VERSION 3.20)
project(yomi_terrain VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)

function(yomi_configure_target tgt)
    target_link_libraries(${tgt} PRIVATE Threads::Threads)
    if(MSVC)
        target_compile_options(${tgt} PRIVATE /O2 /fp:precise /W4)
    else()
        target_compile_options(${tgt} PRIVATE -O3 -ffp-contract=off -Wall -Wextra -Wno-unused-parameter)
    endif()
    if(APPLE)
        set_target_properties(${tgt} PROPERTIES
            INSTALL_NAME_DIR "@rpath"
            BUILD_WITH_INSTALL_NAME_DIR ON
            VERSION ${PROJECT_VERSION}
            SOVERSION 0.1
        )
    endif()
endfunction()

add_library(yomi_runtime SHARED runtime/native/yomi_runtime.cpp)
target_include_directories(yomi_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/runtime/native)
yomi_configure_target(yomi_runtime)

add_library(yomi_caves SHARED volumetric/caves/native/yomi_caves.cpp)
target_include_directories(yomi_caves PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/volumetric/caves/native)
yomi_configure_target(yomi_caves)

add_library(yomi_physics SHARED physics/native/yomi_physics.cpp)
target_include_directories(yomi_physics PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/physics/native)
yomi_configure_target(yomi_physics)

add_library(yomi_sdk INTERFACE)
target_include_directories(yomi_sdk INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/runtime/native)
if(UNIX AND NOT APPLE)
    target_link_libraries(yomi_sdk INTERFACE ${CMAKE_DL_LIBS})
endif()

install(TARGETS yomi_runtime yomi_caves yomi_physics
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
    ARCHIVE DESTINATION lib
)
install(FILES
    runtime/native/yomi_terrain_sdk.h
    runtime/native/yomi_runtime.h
    runtime/native/yomi_hermite.h
    runtime/native/yomi_construction_contour.h
    runtime/native/yomi_dual_block.h
    runtime/native/yomi_dual_refine.h
    runtime/native/yomi_dual_crossing_cache.h
    volumetric/caves/native/yomi_caves.h
    physics/native/yomi_physics.h
    DESTINATION include
)
