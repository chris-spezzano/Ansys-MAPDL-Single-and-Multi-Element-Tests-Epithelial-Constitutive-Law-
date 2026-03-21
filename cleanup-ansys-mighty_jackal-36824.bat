@echo off
set LOCALHOST=%COMPUTERNAME%
if /i "%LOCALHOST%"=="mighty_jackal" (taskkill /f /pid 43116)
if /i "%LOCALHOST%"=="mighty_jackal" (taskkill /f /pid 37828)
if /i "%LOCALHOST%"=="mighty_jackal" (taskkill /f /pid 29088)
if /i "%LOCALHOST%"=="mighty_jackal" (taskkill /f /pid 36824)

del /F cleanup-ansys-mighty_jackal-36824.bat
