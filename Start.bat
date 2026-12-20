@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title MapHalo
pushd "%~dp0" || exit /b 1
if /i "%PROCESSOR_ARCHITECTURE%"=="AMD64" goto check
if /i "%PROCESSOR_ARCHITEW6432%"=="AMD64" goto check
echo Windows 10 1809 이상 또는 Windows 11의 x64 PC가 필요합니다.
goto failed

:check
if not exist "bootstrap.py" goto missing
if not exist "main.py" goto missing
set "RUNTIME=.runtime\py31210"
if exist "%RUNTIME%\python.exe" goto launch
echo [MapHalo] 최초 실행 준비 중입니다. 약 139 MB를 내려받습니다.
echo [1/5] Python 3.12.10 x64
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue';" ^
  "$base=[IO.Directory]::CreateDirectory([IO.Path]::Combine([Environment]::CurrentDirectory,'.runtime')).FullName;" ^
  "$temp=[IO.Path]::Combine($base,[guid]::NewGuid().ToString('N')); $zip=$temp+'.zip';" ^
  "try {" ^
  " [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12;" ^
  " Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' -OutFile $zip -TimeoutSec 180;" ^
  " if ((Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash -ne '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3') { throw 'Python SHA-256 mismatch' };" ^
  " Add-Type -AssemblyName System.IO.Compression.FileSystem;" ^
  " [IO.Compression.ZipFile]::ExtractToDirectory($zip,$temp);" ^
  " [IO.Directory]::Move($temp,[IO.Path]::Combine($base,'py31210'));" ^
  "} finally { if ([IO.File]::Exists($zip)) { [IO.File]::Delete($zip) } }"
if not "%errorlevel%"=="0" goto failed

:launch
"%RUNTIME%\python.exe" -B -X utf8 "bootstrap.py"
if not "%errorlevel%"=="0" goto failed
popd
exit /b 0

:missing
echo 먼저 ZIP 전체를 같은 폴더에 압축 해제하세요.
goto failed

:failed
echo.
echo MapHalo를 시작할 수 없습니다. 위 오류를 확인해 주세요.
echo 처음에는 인터넷 연결과 쓰기 가능한 폴더, 여유 공간 600 MB 이상이 필요합니다.
echo 파일이 손상되었다면 앱 종료 후 이 폴더의 .runtime만 지우고 다시 실행하세요.
popd
pause
exit /b 1
