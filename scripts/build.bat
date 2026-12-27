@echo off
setlocal
rem Pure MSVC + Vulkan SDK build. Deliberately clears ROCm/HIP/TheRock build paths so no
rem ROCm or HIP toolchain header or library can ever be picked up.
if not defined VK_SDK_PATH if defined VULKAN_SDK set "VK_SDK_PATH=%VULKAN_SDK%"
if not defined VK_SDK_PATH if exist "C:\VulkanSDK\1.4.357.0\Bin\glslc.exe" set "VK_SDK_PATH=C:\VulkanSDK\1.4.357.0"
if not defined VK_SDK_PATH if exist "C:\VulkanSDK" (
  for /f "delims=" %%D in ('dir /b /ad /o-n "C:\VulkanSDK" 2^>nul') do (
    if not defined VK_SDK_PATH if exist "C:\VulkanSDK\%%D\Bin\glslc.exe" set "VK_SDK_PATH=C:\VulkanSDK\%%D"
  )
)
if not defined VK_SDK_PATH (
  echo Vulkan SDK not found. Run scripts\install.ps1 or set VK_SDK_PATH.
  exit /b 1
)

set "VCVARS="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
  if not exist "%~dp0\..\build" mkdir "%~dp0\..\build"
  "%VSWHERE%" -latest -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -find VC\Auxiliary\Build\vcvars64.bat > "%~dp0\..\build\vcvars.path"
  set /p VCVARS=<"%~dp0\..\build\vcvars.path"
  del /q "%~dp0\..\build\vcvars.path" >nul 2>nul
)
if not defined VCVARS (
  for %%E in (Community BuildTools Professional Enterprise) do (
    if not defined VCVARS if exist "C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\%%E\VC\Auxiliary\Build\vcvars64.bat"
  )
)
if not defined VCVARS (
  echo MSVC C++ Build Tools not found. Run scripts\install.ps1.
  exit /b 1
)

set "ORIGINAL_PATH=%PATH%"
set "PATH=%VK_SDK_PATH%\Bin;C:\Windows\System32;C:\Windows;C:\ninja;C:\Program Files\CMake\bin"
set "HIP_PATH="
set "HIP_PATH_71="
set "HIP_PATH_72="
set "HIP_DEVICE_LIB_PATH="
set "LLVM_PATH="
set "ROCM_HOME="
set "ROCM_PATH="
set "HIP_PLATFORM="

call "%VCVARS%"
if not "%ERRORLEVEL%"=="0" exit /b 1
set "PATH=%PATH%;%ORIGINAL_PATH%"

cd /d "%~dp0\.."
if not defined BUILD_DIR set "BUILD_DIR=%CD%\build\win-release"
cmake -S . -B "%BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl.exe
if not "%ERRORLEVEL%"=="0" exit /b 1
cmake --build "%BUILD_DIR%" --parallel 8 %*
if not "%ERRORLEVEL%"=="0" exit /b 1
echo Built in %BUILD_DIR%
