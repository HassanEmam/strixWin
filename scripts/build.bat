@echo off
setlocal
rem Pure MSVC + Vulkan SDK build. Deliberately clears ROCm/HIP/TheRock build paths so no
rem ROCm or HIP toolchain header or library can ever be picked up.
set "VK_SDK_PATH=C:\VulkanSDK\1.4.357.0"
set "PATH=%VK_SDK_PATH%\Bin;C:\Windows\System32;C:\Windows;C:\ninja;C:\Program Files\CMake\bin"
set "HIP_PATH="
set "HIP_PATH_71="
set "HIP_PATH_72="
set "HIP_DEVICE_LIB_PATH="
set "LLVM_PATH="
set "ROCM_HOME="
set "ROCM_PATH="
set "HIP_PLATFORM="

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not "%ERRORLEVEL%"=="0" exit /b 1

cd /d "%~dp0\.."
set "BUILD_DIR=%CD%\build\win-release"
cmake -S . -B "%BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl.exe
if not "%ERRORLEVEL%"=="0" exit /b 1
cmake --build "%BUILD_DIR%" --parallel 8 %*
if not "%ERRORLEVEL%"=="0" exit /b 1
echo Built in %BUILD_DIR%
