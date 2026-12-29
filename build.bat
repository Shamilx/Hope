@echo off
setlocal enabledelayedexpansion

set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=all"

if /I "%TARGET%"=="clean" (
    if exist bin rmdir /s /q bin
    if exist build rmdir /s /q build
    echo Cleaned bin\ and build\
    exit /b 0
)

where cl >nul 2>&1
if errorlevel 1 (
    for %%E in (Community Professional Enterprise BuildTools) do (
        for %%Y in (2022 2019) do (
            if exist "C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Auxiliary\Build\vcvars64.bat" (
                call "C:\Program Files\Microsoft Visual Studio\%%Y\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
                goto :cl_ready
            )
            if exist "C:\Program Files (x86)\Microsoft Visual Studio\%%Y\%%E\VC\Auxiliary\Build\vcvars64.bat" (
                call "C:\Program Files (x86)\Microsoft Visual Studio\%%Y\%%E\VC\Auxiliary\Build\vcvars64.bat" >nul
                goto :cl_ready
            )
        )
    )
    echo [ERROR] MSVC cl.exe not found. Run from Developer Command Prompt for VS.
    exit /b 1
)

:cl_ready
if not exist bin mkdir bin
if not exist build mkdir build

set "CFLAGS=/nologo /std:c11 /O2 /openmp /W3 /Iinclude /D_CRT_SECURE_NO_WARNINGS"
set "LIBS=psapi.lib"

if /I "%TARGET%"=="all" (
    call :build_gate1
    if errorlevel 1 exit /b 1
    call :build_gate2
    if errorlevel 1 exit /b 1
    call :build_gate3
    if errorlevel 1 exit /b 1
    call :build_gate6a
    if errorlevel 1 exit /b 1
    call :build_gate4
    if errorlevel 1 exit /b 1
    exit /b 0
)
if /I "%TARGET%"=="gate1" (
    call :build_gate1
    if errorlevel 1 exit /b 1
    bin\gate1_rtrl.exe
    exit /b !errorlevel!
)
if /I "%TARGET%"=="gate2" (
    call :build_gate2
    if errorlevel 1 exit /b 1
    bin\gate2_pkm.exe
    exit /b !errorlevel!
)
if /I "%TARGET%"=="gate3" (
    call :build_gate3
    if errorlevel 1 exit /b 1
    bin\hope.exe
    exit /b !errorlevel!
)
if /I "%TARGET%"=="gate6a" (
    call :build_gate6a
    if errorlevel 1 exit /b 1
    bin\gate_v06a.exe
    exit /b !errorlevel!
)
if /I "%TARGET%"=="gate4" (
    call :build_gate4
    if errorlevel 1 exit /b 1
    bin\gate4_semantic.exe
    exit /b !errorlevel!
)
if /I "%TARGET%"=="chat" (
    call :build_chat
    if errorlevel 1 exit /b 1
    exit /b 0
)
if /I "%TARGET%"=="bench" (
    call :build_bench
    if errorlevel 1 exit /b 1
    bin\bench_vs_transformer.exe
    exit /b !errorlevel!
)

echo Usage: build.bat [all^|gate1^|gate2^|gate3^|gate6a^|bench^|clean]
exit /b 1

:build_gate1
cl %CFLAGS% /Fo:build\ tests\gate1_rtrl.c src\common.c src\quant.c src\rtrl.c /Fe:bin\gate1_rtrl.exe %LIBS%
exit /b %errorlevel%

:build_gate2
cl %CFLAGS% /Fo:build\ tests\gate2_pkm.c src\common.c src\pkm.c /Fe:bin\gate2_pkm.exe %LIBS%
exit /b %errorlevel%

:build_gate3
cl %CFLAGS% /Fo:build\ src\main.c src\common.c src\quant.c src\rtrl.c src\delta.c src\pkm.c src\hippocampus.c src\bpe.c src\model.c /Fe:bin\hope.exe %LIBS%
exit /b %errorlevel%

:build_chat
cl %CFLAGS% /Fo:build\ src\main.c src\common.c src\quant.c src\rtrl.c src\delta.c src\pkm.c src\hippocampus.c src\bpe.c src\model.c /Fe:bin\hope_chat.exe %LIBS%
exit /b %errorlevel%

:build_gate6a
cl %CFLAGS% /Fo:build\ tests\gate_v06a.c src\common.c src\quant.c src\rtrl.c src\delta.c src\pkm.c src\hippocampus.c src\bpe.c src\model.c /Fe:bin\gate_v06a.exe %LIBS%
exit /b %errorlevel%

:build_gate4
cl %CFLAGS% /Fo:build\ tests\gate4_semantic.c src\common.c src\quant.c src\rtrl.c src\delta.c src\pkm.c src\hippocampus.c src\bpe.c src\model.c /Fe:bin\gate4_semantic.exe %LIBS%
exit /b %errorlevel%

:build_bench
cl %CFLAGS% /Fo:build\ tests\bench_vs_transformer.c src\common.c src\quant.c src\rtrl.c src\delta.c src\pkm.c src\hippocampus.c src\bpe.c src\model.c /Fe:bin\bench_vs_transformer.exe %LIBS%
exit /b %errorlevel%
