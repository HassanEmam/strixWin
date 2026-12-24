@echo off
setlocal
set "VK_SDK_PATH=C:\VulkanSDK\1.4.357.0"
set "PATH=%VK_SDK_PATH%\Bin;C:\Windows\System32;C:\Windows"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0\.."
set "BUILD_DIR=%CD%\build\win-release"
if "%1"=="" (
    ctest --test-dir "%BUILD_DIR%" --output-on-failure
) else (
    "%BUILD_DIR%\%1.exe" %2 %3 %4 %5 %6
)
