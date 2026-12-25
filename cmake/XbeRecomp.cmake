# Original Xbox static recompilation: xbe_recomp, the host runtime and add_xbe_image()
include_guard(GLOBAL)

get_filename_component(XBE_SDK_DIR ${CMAKE_CURRENT_LIST_DIR}/.. ABSOLUTE)
# build scripts find the SDK's xdk folder and THIRD_PARTY.txt through this
file(TO_NATIVE_PATH "${XBE_SDK_DIR}" XBE_SDK_DIR_NATIVE)
file(WRITE ${CMAKE_BINARY_DIR}/sdk_dir.txt "${XBE_SDK_DIR_NATIVE}\n")


# clang targeting the MSVC ABI leaves CMAKE_<LANG>_FLAGS_<CONFIG> empty here, so a Release build
# compiled the host runtime, the dependencies and the tools at -O0 while only the generated guest
# code carried the -O2 set per source below. Measured consequence: the recorder's per-draw state
# compare cost several times what its byte count predicts. NDEBUG is deliberately left undefined -
# the log's verbose mode keys off it (core/log.cpp), and dropping to the release log format is a
# separate decision from optimising.
#
# Targeting Linux, clang does get CMake's own defaults, and those carry -DNDEBUG. That made the
# same Release build quiet on Linux and verbose on Windows: logs/<game>.log held the boot preamble
# and nothing after it, no rotation into <game>_001.log, and XBE_PERF / the present geometry lines
# the docs tell people to read produced nothing at all. The flags are stripped of NDEBUG here so
# one Release preset means one thing on both platforms.
foreach(cfg RELEASE RELWITHDEBINFO)
    foreach(lang C CXX)
        if(NOT CMAKE_${lang}_FLAGS_${cfg} MATCHES "[-/]O")
            set(CMAKE_${lang}_FLAGS_${cfg} "${CMAKE_${lang}_FLAGS_${cfg}} -O2")
        endif()
        string(REGEX REPLACE "[-/]D[ \t]*NDEBUG" "" stripped "${CMAKE_${lang}_FLAGS_${cfg}}")
        string(STRIP "${stripped}" stripped)
        set(CMAKE_${lang}_FLAGS_${cfg} "${stripped}" CACHE STRING "" FORCE)
    endforeach()
endforeach()
# A release binary carries __FILE__ strings (assertions and error messages in header-only dependencies such as
# toml++). Without a mapping they hold the absolute build and source folders, which a published build would show.
# The build folder is mapped first and the source folder after it, since the build folder usually sits inside the
# source folder. Debug builds keep real paths for debuggers.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    add_compile_options("$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:-ffile-prefix-map=${CMAKE_BINARY_DIR}=build>"
                        "$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:-ffile-prefix-map=${CMAKE_SOURCE_DIR}=.>")
endif()
# On Windows the linker also records where the debug symbols (.pdb) were written; keep only the file's name.
if(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    add_link_options("$<$<CONFIG:Release,RelWithDebInfo,MinSizeRel>:-Wl,/pdbaltpath:%_PDB%>")
endif()
include(FetchContent)
set(ZYDIS_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ZYDIS_BUILD_DOXYGEN OFF CACHE BOOL "" FORCE)
FetchContent_Declare(zydis GIT_REPOSITORY https://github.com/zyantific/zydis.git GIT_TAG v4.1.1 GIT_SHALLOW TRUE)
FetchContent_Declare(tomlplusplus GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git GIT_TAG v3.4.0 GIT_SHALLOW TRUE)
# v1.91.9b, not v1.91.0: the SDL3 platform backend in 1.91.0 predates SDL3's release and no longer
# compiles against SDL3 3.4 (SDL_SetRelativeMouseMode / SDL_CaptureMouse signatures). Measured on this
# box: 1.91.0 imgui_impl_sdl3.cpp = 2 errors, 1.91.9b = 0; imgui_impl_vulkan and the win32/dx12 pair
# compile clean on both, so the Windows build is unaffected.
FetchContent_Declare(imgui GIT_REPOSITORY https://github.com/ocornut/imgui.git GIT_TAG v1.91.9b GIT_SHALLOW TRUE)
# SDL3 for controllers, static so it links into the exe
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_RENDER ON CACHE BOOL "" FORCE)  # the launcher (app/launcher_sdl.cpp) draws with SDL's 2D renderer
set(SDL_GPU OFF CACHE BOOL "" FORCE)
set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
FetchContent_Declare(SDL3 GIT_REPOSITORY https://github.com/libsdl-org/SDL.git GIT_TAG release-3.4.16 GIT_SHALLOW TRUE)
# stb_image and stb_image_write (MIT or public domain), the PNG reader and writer of texture packs
# (gpu/texture_pack.cpp); headers only, so it is fetched and never built
FetchContent_Declare(stb GIT_REPOSITORY https://github.com/nothings/stb.git GIT_TAG 21866938dc8288aec83f31bb02e655a0d3847cd7)
if(CMAKE_CROSSCOMPILING)
    # Zydis is only for the tools, which a cross build takes from the build machine (below)
    FetchContent_MakeAvailable(tomlplusplus imgui SDL3 stb)
else()
    FetchContent_MakeAvailable(zydis tomlplusplus imgui SDL3 stb)
endif()

if(CMAKE_CROSSCOMPILING)
# xbe_recomp runs during the build, so a cross build takes it from a build of cmake/XbeTools.cmake
# for this (the build) machine instead of building it for the target. xbe_symbols is only run by hand.
set(XBE_HOST_TOOLS_DIR "" CACHE PATH "build directory of cmake/XbeTools.cmake for the build machine (xbe_recomp)")
set(XBE_RECOMP_HOST ${XBE_HOST_TOOLS_DIR}/xbe_recomp${CMAKE_HOST_EXECUTABLE_SUFFIX})
if(NOT XBE_HOST_TOOLS_DIR OR NOT EXISTS ${XBE_RECOMP_HOST})
    message(FATAL_ERROR "cross-compiling runs xbe_recomp on this machine, and XBE_HOST_TOOLS_DIR=\"${XBE_HOST_TOOLS_DIR}\" "
        "holds no xbe_recomp${CMAKE_HOST_EXECUTABLE_SUFFIX}: build cmake/XbeTools.cmake for this machine first "
        "and point XBE_HOST_TOOLS_DIR at that build directory")
endif()
add_executable(xbe_recomp IMPORTED)
set_target_properties(xbe_recomp PROPERTIES IMPORTED_LOCATION ${XBE_RECOMP_HOST})
else()
# x86 to C++ recompiler
file(GLOB XBE_RECOMP_SOURCES CONFIGURE_DEPENDS ${XBE_SDK_DIR}/tools/recomp/*.cpp)
add_executable(xbe_recomp ${XBE_RECOMP_SOURCES})
target_include_directories(xbe_recomp PRIVATE ${XBE_SDK_DIR}/runtime ${XBE_SDK_DIR}/tools/recomp)
target_compile_definitions(xbe_recomp PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(xbe_recomp PRIVATE Zydis tomlplusplus::tomlplusplus)

# XDK signature scanner that writes a new title's config
add_executable(xbe_symbols ${XBE_SDK_DIR}/tools/symbols/main.cpp)
target_include_directories(xbe_symbols PRIVATE ${XBE_SDK_DIR}/runtime)
target_compile_definitions(xbe_symbols PRIVATE _CRT_SECURE_NO_WARNINGS)
target_link_libraries(xbe_symbols PRIVATE Zydis tomlplusplus::tomlplusplus)
endif()

# The host stack is the SDL3 window, SDL audio and the Vulkan renderer, with Direct3D 12 as a second
# renderer on Windows (the "renderer" setting, gpu/backend_select.cpp).
set(XBE_IMGUI_SOURCES
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_sdlrenderer3.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
if(WIN32)
# Windows builds Direct3D 12 beside Vulkan; the settings pick one at start
list(APPEND XBE_IMGUI_SOURCES ${imgui_SOURCE_DIR}/backends/imgui_impl_dx12.cpp)
endif()

file(GLOB XBE_RUNTIME_SOURCES CONFIGURE_DEPENDS ${XBE_SDK_DIR}/runtime/*/*.cpp)
if(WIN32)
# Windows keeps its Win32 splash (WIC), so the PNG decoder and zlib stay Linux-only
list(REMOVE_ITEM XBE_RUNTIME_SOURCES ${XBE_SDK_DIR}/runtime/app/image_decode.cpp)
else()
# Direct3D 12, Windows' second renderer (the "renderer" setting, gpu/backend_select.cpp)
list(REMOVE_ITEM XBE_RUNTIME_SOURCES ${XBE_SDK_DIR}/runtime/gpu/d3d12.cpp)
endif()
# The startup menu's typefaces (res/fonts, SIL Open Font License 1.1, runtime/menu), compiled in as byte arrays
set(XBE_MENU_FONTS_CPP ${CMAKE_BINARY_DIR}/menu_fonts.cpp)
set(menu_fonts_src "// generated by cmake/XbeRecomp.cmake from res/fonts\n#include <cstddef>\n#include <cstdint>\nnamespace menu_fonts {\n")
foreach(font BarlowCondensed-BoldItalic BarlowCondensed-SemiBoldItalic BarlowCondensed-SemiBold BarlowCondensed-Bold Barlow-Regular Barlow-Medium)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${XBE_SDK_DIR}/res/fonts/${font}.ttf)
    file(READ ${XBE_SDK_DIR}/res/fonts/${font}.ttf hex HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," hex "${hex}")
    string(MAKE_C_IDENTIFIER ${font} id)
    string(APPEND menu_fonts_src "extern const uint8_t ${id}[] = {${hex}};\nextern const size_t ${id}_size = sizeof(${id});\n")
endforeach()
string(APPEND menu_fonts_src "}  // namespace menu_fonts\n")
file(CONFIGURE OUTPUT ${XBE_MENU_FONTS_CPP} CONTENT "${menu_fonts_src}")
list(APPEND XBE_RUNTIME_SOURCES ${XBE_MENU_FONTS_CPP})
find_package(Vulkan REQUIRED)
if(NOT WIN32)
find_package(ZLIB REQUIRED)  # runtime/app/image_decode.cpp: the splash PNG decoder
endif()
# Shader compilers for the Vulkan backend. runtime/gpu/spirv.cpp carries both paths and picks at run
# time: DXC is dlopen'd (libdxcompiler.so), so it is never linked - it only needs XBE_HAVE_DXC and its
# headers; glslang is linked and enabled by its own headers being present (__has_include). Both are
# offered when found. XBE_SHADER_BACKEND makes one of them required instead of optional.
set(XBE_SHADER_BACKEND "" CACHE STRING "require a Vulkan shader compiler: dxc or glslang (empty: whatever is found)")
set_property(CACHE XBE_SHADER_BACKEND PROPERTY STRINGS dxc glslang)
find_path(XBE_DXC_INCLUDE dxc/dxcapi.h HINTS /opt/dxc/include $ENV{VULKAN_SDK}/Include)
# XBE_GLSLANG_STATIC (Linux, on by default): glslang is built from source and linked into the executable,
# so it runs on a system without the same glslang (SteamOS ships none of version 16) and the build doesn't
# need it installed. Built without its optimizer (ENABLE_OPT): spirv.cpp never optimizes, so the SPIR-V is
# the same, and SPIRV-Tools isn't needed either. Off: the system's glslang, found below, as before.
if(WIN32)
    set(XBE_GLSLANG_STATIC_DEFAULT OFF)
else()
    set(XBE_GLSLANG_STATIC_DEFAULT ON)
endif()
option(XBE_GLSLANG_STATIC "build glslang from source and link it statically" ${XBE_GLSLANG_STATIC_DEFAULT})
set(XBE_SHADER_LIBS "")
set(XBE_SHADER_DEFINES "")
set(XBE_SHADER_INCLUDES "")
if(XBE_GLSLANG_STATIC)
    set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
    set(ENABLE_HLSL ON CACHE BOOL "" FORCE)
    set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
    set(ENABLE_SPVREMAPPER OFF CACHE BOOL "" FORCE)
    set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
    set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    set(ENABLE_CTEST OFF CACHE BOOL "" FORCE)
    set(XBE_SAVED_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS})
    set(BUILD_SHARED_LIBS OFF)
    FetchContent_Declare(glslang GIT_REPOSITORY https://github.com/KhronosGroup/glslang.git GIT_TAG 16.4.0 GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(glslang)
    set(BUILD_SHARED_LIBS ${XBE_SAVED_BUILD_SHARED_LIBS})
    list(APPEND XBE_SHADER_LIBS glslang glslang-default-resource-limits)
    if(TARGET SPIRV)
        list(APPEND XBE_SHADER_LIBS SPIRV)
    endif()
    list(APPEND XBE_SHADER_INCLUDES ${glslang_SOURCE_DIR})
    list(APPEND XBE_SHADER_DEFINES XBE_HAVE_GLSLANG=1 XBE_GLSLANG_BUILT=1)
    set(XBE_HAVE_GLSLANG_FOUND TRUE)
else()
    find_library(XBE_GLSLANG glslang)
    find_library(XBE_SPIRV SPIRV)
    find_library(XBE_GLSLANG_RES glslang-default-resource-limits)
    find_path(XBE_GLSLANG_INCLUDE glslang/Public/ShaderLang.h)
endif()
if(XBE_DXC_INCLUDE)
    list(APPEND XBE_SHADER_DEFINES XBE_HAVE_DXC=1)
    list(APPEND XBE_SHADER_INCLUDES ${XBE_DXC_INCLUDE})
    set(XBE_HAVE_DXC_FOUND TRUE)
endif()
if(NOT XBE_GLSLANG_STATIC AND XBE_GLSLANG AND XBE_SPIRV AND XBE_GLSLANG_RES AND XBE_GLSLANG_INCLUDE)
    list(APPEND XBE_SHADER_LIBS ${XBE_GLSLANG} ${XBE_SPIRV} ${XBE_GLSLANG_RES})
    list(APPEND XBE_SHADER_INCLUDES ${XBE_GLSLANG_INCLUDE})
    list(APPEND XBE_SHADER_DEFINES XBE_HAVE_GLSLANG=1)  # read on Windows only (gpu/spirv.cpp)
    set(XBE_HAVE_GLSLANG_FOUND TRUE)
endif()
if(XBE_SHADER_BACKEND STREQUAL "dxc" AND NOT XBE_HAVE_DXC_FOUND)
    message(FATAL_ERROR "XBE_SHADER_BACKEND=dxc but dxc/dxcapi.h was not found (expected /opt/dxc/include)")
elseif(XBE_SHADER_BACKEND STREQUAL "glslang" AND NOT XBE_HAVE_GLSLANG_FOUND)
    message(FATAL_ERROR "XBE_SHADER_BACKEND=glslang but glslang/SPIRV/glslang-default-resource-limits were not all found")
elseif(NOT XBE_HAVE_DXC_FOUND AND NOT XBE_HAVE_GLSLANG_FOUND)
    message(FATAL_ERROR "no HLSL to SPIR-V compiler: install DXC (headers in /opt/dxc/include) or glslang with its HLSL front end")
endif()
message(STATUS "Vulkan shader compilers: DXC=${XBE_HAVE_DXC_FOUND} glslang=${XBE_HAVE_GLSLANG_FOUND}")
# SDL's headers go to the input code alone (it is linked LINK_ONLY), so the generated sources' compile line stays the same
set_source_files_properties(${XBE_SDK_DIR}/runtime/core/input.cpp ${XBE_SDK_DIR}/runtime/core/pad_setup.cpp
                            PROPERTIES INCLUDE_DIRECTORIES "${sdl3_SOURCE_DIR}/include")

# One executable per recompiled image: its code from config/<config> (partitions as that config sets them),
# the SDK runtime, XBE_HOST_SOURCES shared by every image of the game, and src/<game_dir> hooks only this image has.
# Expects assets/<xbe> and the config's out = "generated/<game_dir>". At run time the game may be a disc image instead.
#
# With XBE_SPLIT_IMAGE the executable holds no recompiled code: it builds the game module from the player's own
# disc on first start (app/game_module.cpp) and loads it (cpu/x86_module.h). It then needs neither the xbe nor
# the generated code to build; the config's [xbe] sha1 names the release it is for.
option(XBE_SPLIT_IMAGE "build the executable without the recompiled code, which it builds from the player's disc" OFF)
function(add_xbe_image target xbe config partitions game_dir)
    if(XBE_SPLIT_IMAGE)
        add_xbe_split_image(${target} ${xbe} ${config} ${game_dir})
        return()
    endif()
    set(GEN ${CMAKE_CURRENT_SOURCE_DIR}/generated/${game_dir})
    set(GEN_SOURCES ${GEN}/x86_func_mapping.cpp)
    math(EXPR last "${partitions} - 1")
    foreach(i RANGE ${last})
        list(APPEND GEN_SOURCES ${GEN}/x86_recomp.${i}.cpp)
    endforeach()
    file(GLOB configs CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/config/*.toml ${XBE_SDK_DIR}/xdk/*/*.toml)
    add_custom_command(
        OUTPUT ${GEN}/codegen.stamp
        BYPRODUCTS ${GEN_SOURCES} ${GEN}/x86_recomp_shared.h ${GEN}/image_symbols.h
        COMMAND xbe_recomp config/${config} --xdk ${XBE_SDK_DIR}/xdk
        COMMAND ${CMAKE_COMMAND} -E touch ${GEN}/codegen.stamp
        DEPENDS xbe_recomp ${configs} ${CMAKE_CURRENT_SOURCE_DIR}/assets/${xbe}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Recompiling ${xbe}"
        VERBATIM)
    add_custom_target(recompile_${target} DEPENDS ${GEN}/codegen.stamp)
    set_source_files_properties(${GEN_SOURCES} PROPERTIES GENERATED TRUE
        COMPILE_OPTIONS "-O2;-fno-strict-aliasing;-Wno-unused-label;-Wno-parentheses-equality;-Wno-unused-variable")
    file(GLOB GAME_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/${game_dir}/*.cpp)
    xbe_image_identity(${target} ${xbe} ${config})
    if(WIN32)
    add_executable(${target} WIN32 ${XBE_RUNTIME_SOURCES} ${XBE_HOST_SOURCES} ${GAME_SOURCES} ${GEN_SOURCES} ${XBE_IMGUI_SOURCES} ${XBE_HASH})
    else()
    add_executable(${target} ${XBE_RUNTIME_SOURCES} ${XBE_HOST_SOURCES} ${GAME_SOURCES} ${GEN_SOURCES} ${XBE_IMGUI_SOURCES} ${XBE_HASH})
    endif()
    add_dependencies(${target} recompile_${target})
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${XBE_SDK_DIR}/runtime ${GEN})
    xbe_host_settings(${target} ${target})
endfunction()

# kImageSha1 and kImageTitleId (XBE_HASH in the caller): the release the executable is for. The SHA-1 is the
# config's [xbe] sha1 = "...", else that of assets/<xbe>; the title ID the config's title = 0x..., for telling
# another game from another release.
macro(xbe_image_identity target xbe config)
    set(xbe_sha1 "")
    file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/config/${config} sha1_line REGEX "^sha1 *= *\"[0-9a-fA-F]+\"")
    if(sha1_line)
        string(REGEX REPLACE "^sha1 *= *\"([0-9a-fA-F]+)\".*" "\\1" xbe_sha1 "${sha1_line}")
        string(TOLOWER "${xbe_sha1}" xbe_sha1)
    else()
        set(xbe_file ${CMAKE_CURRENT_SOURCE_DIR}/assets/${xbe})
        if(NOT EXISTS ${xbe_file})
            message(FATAL_ERROR "config/${config} has no [xbe] sha1 and assets/${xbe} is missing")
        endif()
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${xbe_file})
        file(SHA1 ${xbe_file} xbe_sha1)
    endif()
    set(XBE_HASH ${CMAKE_CURRENT_BINARY_DIR}/${target}_xbe.cpp)
    set(xbe_title_id 0)
    file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/config/${config} title_line REGEX "^title *= *0x[0-9A-Fa-f]+")
    if(title_line)
        string(REGEX REPLACE "^title *= *(0x[0-9A-Fa-f]+).*" "\\1" xbe_title_id "${title_line}")
    endif()
    file(CONFIGURE OUTPUT ${XBE_HASH} CONTENT "#include <cstdint>\nextern const char kImageSha1[] = \"${xbe_sha1}\";\nextern const uint32_t kImageTitleId = ${xbe_title_id};\n")
endmacro()

# The settings an image's host code compiles (src_target) and links (exe_target) with.
function(xbe_host_settings src_target target)
    target_include_directories(${src_target} SYSTEM PRIVATE ${imgui_SOURCE_DIR} ${stb_SOURCE_DIR})
    target_compile_options(${src_target} PRIVATE -fno-strict-aliasing)
    target_compile_definitions(${src_target} PRIVATE UNICODE _UNICODE _CRT_SECURE_NO_WARNINGS)
    if(WIN32)
    # Windows: the Linux stack's SDL3 and Vulkan, Direct3D 12, the Win32 splash's WIC, and the
    # OS-level libraries the rest of the runtime uses. DXC is LoadLibrary'd by gpu/spirv.cpp, never
    # linked; its DLL is copied beside the exe.
    target_compile_definitions(${src_target} PRIVATE ${XBE_SHADER_DEFINES})
    target_include_directories(${src_target} SYSTEM PRIVATE ${XBE_SHADER_INCLUDES})
    target_link_libraries(${src_target} PRIVATE tomlplusplus::tomlplusplus SDL3::SDL3-static Vulkan::Vulkan
        ${XBE_SHADER_LIBS} d3d12 dxgi dxguid d3dcompiler ole32 windowscodecs dbghelp winmm dwmapi ws2_32)
    if(EXISTS "$ENV{VULKAN_SDK}/Bin/dxcompiler.dll")
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "$ENV{VULKAN_SDK}/Bin/dxcompiler.dll" $<TARGET_FILE_DIR:${target}>)
    endif()
    else()
    # SDL3 plain, not LINK_ONLY: the app layer (main_sdl, vulkan surface) needs its headers too.
    # DXC is dlopen'd by gpu/spirv.cpp and so is never linked, only included.
    target_link_libraries(${src_target} PRIVATE tomlplusplus::tomlplusplus SDL3::SDL3-static Vulkan::Vulkan
        ${XBE_SHADER_LIBS} ZLIB::ZLIB pthread dl)
    target_compile_definitions(${src_target} PRIVATE ${XBE_SHADER_DEFINES})
    target_include_directories(${src_target} SYSTEM PRIVATE ${XBE_SHADER_INCLUDES})
    endif()
    # lld keeps the recompiled weak functions overridable by the host ones; the debug link writes the
    # PDB that names them in a Windows crash dump
    if(MSVC)
    # clang-cl: CMake runs CMAKE_LINKER itself rather than through the compiler driver
    if(NOT CMAKE_LINKER MATCHES "lld-link")
        message(FATAL_ERROR "the recompiled image links with lld-link; CMAKE_LINKER is ${CMAKE_LINKER}")
    endif()
    target_link_options(${target} PRIVATE /DEBUG)
    else()
    find_program(XBE_LLD_LINK ld.lld)
    if(XBE_LLD_LINK)
        target_link_options(${target} PRIVATE -fuse-ld=lld -g)
    else()
        # GNU ld also keeps the recompiled weak functions overridable
        target_link_options(${target} PRIVATE -g)
    endif()
    endif()
endfunction()

# XBE_SPLIT_IMAGE: the executable without the recompiled code, and beside it module-kit/, what it builds the game
# module with on the player's machine (app/game_module.cpp): xbe_recomp, the config, the XDK layouts, the
# headers the generated code includes and the list of functions the executable defines. The compiler comes
# from module-kit/toolchain.txt: a release puts the path of its bundled clang there, a development build the
# compiler it was built with.
# The module's catch continuations import the C++ runtime (__cxa_begin_catch, __gxx_personality_v0, the
# __class_type_info vtable). On Linux the exe exports only sub_* and x86_*, so a static libstdc++ in it leaves them
# unresolved, and dlopen fails at the player's first start.
function(xbe_split_check_libstdcxx target)
    get_target_property(options ${target} LINK_OPTIONS)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" config)
    set(linking " ${CMAKE_EXE_LINKER_FLAGS} ${CMAKE_EXE_LINKER_FLAGS_${config}} ${CMAKE_CXX_FLAGS} ${options} ")
    string(REPLACE ";" " " linking "${linking}")
    if(linking MATCHES " -static-libstdc\\+\\+ | -static ")
        message(FATAL_ERROR "XBE_SPLIT_IMAGE: link ${target} with the shared libstdc++, which the game module takes "
            "the C++ runtime from (found -static-libstdc++ or -static in its link flags)")
    endif()
endfunction()

function(add_xbe_split_image target xbe config game_dir)
    # checked once the directory is done, so that link options the game adds after this call count too
    if(NOT WIN32)
        cmake_language(EVAL CODE "cmake_language(DEFER CALL xbe_split_check_libstdcxx [[${target}]])")
    endif()
    set(SYMS ${CMAKE_CURRENT_BINARY_DIR}/${target}_symbols)
    file(GLOB configs CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/config/*.toml ${XBE_SDK_DIR}/xdk/*/*.toml)
    add_custom_command(
        OUTPUT ${SYMS}/image_symbols.h
        COMMAND xbe_recomp config/${config} - ${SYMS} --xdk ${XBE_SDK_DIR}/xdk --symbols-only
        DEPENDS xbe_recomp ${configs}
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Image symbols from ${config}"
        VERBATIM)
    file(GLOB GAME_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/${game_dir}/*.cpp)
    xbe_image_identity(${target} ${xbe} ${config})

    add_library(${target}_host OBJECT ${XBE_RUNTIME_SOURCES} ${XBE_HOST_SOURCES} ${GAME_SOURCES} ${XBE_IMGUI_SOURCES}
        ${XBE_HASH} ${SYMS}/image_symbols.h)
    target_include_directories(${target}_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${XBE_SDK_DIR}/runtime ${SYMS})
    target_compile_definitions(${target}_host PRIVATE X86_SPLIT_HOST)

    set(objects ${CMAKE_CURRENT_BINARY_DIR}/${target}_objects.txt)
    file(GENERATE OUTPUT ${objects} CONTENT "$<JOIN:$<TARGET_OBJECTS:${target}_host>,\n>\n")
    set(stubs ${CMAKE_CURRENT_BINARY_DIR}/${target}_stubs.cpp)
    set(host_funcs ${CMAKE_CURRENT_BINARY_DIR}/${target}_host_funcs.txt)
    set(def "")
    if(WIN32)
        set(def ${CMAKE_CURRENT_BINARY_DIR}/${target}_exports.def)
    endif()
    add_custom_command(
        OUTPUT ${stubs} ${host_funcs} ${def}
        COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DOBJECTS=${objects} -DSTUBS=${stubs} -DHOST_FUNCS=${host_funcs}
                -DDEF=${def} -P ${XBE_SDK_DIR}/cmake/XbeSplitStubs.cmake
        DEPENDS $<TARGET_OBJECTS:${target}_host> ${objects} ${XBE_SDK_DIR}/cmake/XbeSplitStubs.cmake
        COMMENT "Game module stubs for ${target}"
        VERBATIM)

    if(WIN32)
    add_executable(${target} WIN32 ${stubs} ${def})
    else()
    add_executable(${target} ${stubs})
    endif()
    target_link_libraries(${target} PRIVATE ${target}_host)
    target_include_directories(${target} PRIVATE ${XBE_SDK_DIR}/runtime)
    target_compile_definitions(${target} PRIVATE X86_SPLIT_HOST)
    xbe_host_settings(${target}_host ${target})
    # the module binds to the executable's runtime entry points (x86_*) and its own functions (sub_), and to
    # nothing else of it: on Linux only those are exported, so libraries the process loads later (graphics
    # drivers) never bind to the executable's copies of SDL or glslang
    if(WIN32)
        set_target_properties(${target} PROPERTIES ENABLE_EXPORTS ON)
    else()
        target_link_options(${target} PRIVATE "LINKER:--export-dynamic-symbol=sub_*" "LINKER:--export-dynamic-symbol=_Z*x86_*")
    endif()

    # module-kit/ beside the executable
    set(kit $<TARGET_FILE_DIR:${target}>/module-kit)
    if(CMAKE_CROSSCOMPILING)
        set(recomp ${XBE_RECOMP_HOST})
    else()
        set(recomp $<TARGET_FILE:xbe_recomp>)
    endif()
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${kit}/config ${kit}/runtime/cpu ${kit}/module
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${recomp} ${kit}/
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_CURRENT_SOURCE_DIR}/config/${config} ${kit}/config/game.toml
        COMMAND ${CMAKE_COMMAND} -E copy_directory ${XBE_SDK_DIR}/xdk ${kit}/xdk
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XBE_SDK_DIR}/runtime/cpu/x86_ops.h ${XBE_SDK_DIR}/runtime/cpu/x86_context.h
                ${XBE_SDK_DIR}/runtime/cpu/x86_freestanding.h ${XBE_SDK_DIR}/runtime/cpu/x86_module.h ${kit}/runtime/cpu/
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${XBE_SDK_DIR}/module/x86_module_main.cpp ${kit}/module/
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${host_funcs} ${kit}/host_funcs.txt
        VERBATIM)
    if(WIN32)
        get_filename_component(cxx_dir ${CMAKE_CXX_COMPILER} DIRECTORY)
        find_program(XBE_LLD_LINK_WIN lld-link HINTS ${cxx_dir} REQUIRED)
        # the import libraries the module links against: the executable's own (its exports above) and the C
        # runtime's, made from the SDK's lists of what the module calls
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory ${kit}/lib
            COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_LINKER_FILE:${target}> ${kit}/lib/host.lib
            COMMAND ${XBE_LLD_LINK_WIN} /lib /nologo /machine:x64 /def:${XBE_SDK_DIR}/module/windows/vcruntime140.def
                    /out:${kit}/lib/vcruntime140.lib
            COMMAND ${XBE_LLD_LINK_WIN} /lib /nologo /machine:x64 /def:${XBE_SDK_DIR}/module/windows/ucrtbase.def
                    /out:${kit}/lib/ucrtbase.lib
            VERBATIM)
    endif()
    # line 1 the compiler (clang with its GNU-style driver), line 2 the target CPU this build compiles for
    # (-march and -mtune of CMAKE_CXX_FLAGS), line 3 the module's link flags: lld where this build has it (a
    # release bundles clang and lld under toolchain/ and writes its own toolchain.txt)
    get_filename_component(cxx_dir ${CMAKE_CXX_COMPILER} DIRECTORY)
    find_program(XBE_MODULE_CXX NAMES clang++ clang HINTS ${cxx_dir} NO_DEFAULT_PATH)
    find_program(XBE_MODULE_CXX NAMES clang++ clang)
    string(REGEX MATCHALL "-m(arch|tune)=[^ ]+" cpu_flags "${CMAKE_CXX_FLAGS}")
    string(REPLACE ";" " " cpu_flags "${cpu_flags}")
    find_program(XBE_LLD_LINK ld.lld)
    set(link_flags "")
    if(XBE_LLD_LINK OR WIN32)
        set(link_flags "-fuse-ld=lld")
    endif()
    file(GENERATE OUTPUT ${kit}/toolchain.txt CONTENT "${XBE_MODULE_CXX}\n${cpu_flags}\n${link_flags}\n")
endfunction()
