@echo off
setlocal

REM Save the root directory
set "ROOT=%~dp0.."
cd /d "%ROOT%"

REM ============================================================
REM 1. Download SMPL model
REM ============================================================
@REM echo === Downloading SMPL model ===
@REM if not exist "deps" mkdir deps
@REM cd deps

@REM echo The smpl model will be stored in the './deps' folder
@REM echo Downloading...
@REM gdown "https://drive.google.com/uc?id=1qrFkPZyRwRGd0Q3EY76K8oJaIgs_WK9i"
@REM if %ERRORLEVEL% neq 0 ( echo ERROR: Failed to download SMPL model & goto :error )
@REM echo Extracting...
@REM tar -xzf smpl.tar.gz
@REM echo Cleaning...
@REM del smpl.tar.gz
@REM echo SMPL download done!

@REM cd /d "%ROOT%"

REM ============================================================
REM 2. Prepare GPT-2
REM ============================================================
echo === Preparing GPT-2 ===
if not exist "deps" mkdir deps
cd deps

git lfs install
git clone https://huggingface.co/openai-community/gpt2
if %ERRORLEVEL% neq 0 ( echo ERROR: Failed to clone GPT-2 & goto :error )
echo GPT-2 clone done!

cd /d "%ROOT%"

REM ============================================================
REM 3. Download T2M evaluators
REM ============================================================
echo === Downloading T2M evaluators ===
if not exist "deps" mkdir deps
cd deps

echo The t2m evaluators will be stored in the './deps' folder
echo Downloading...
gdown "https://drive.google.com/uc?id=1AYsmEG8I3fAAoraT4vau0GnesWBWyeT8"
if %ERRORLEVEL% neq 0 ( echo ERROR: Failed to download T2M evaluators & goto :error )
echo Extracting...
tar -xzf t2m.tar.gz
echo Cleaning...
del t2m.tar.gz
echo T2M evaluators download done!

cd /d "%ROOT%"

REM ============================================================
REM 4. Download MLD pretrained models
REM ============================================================
echo === Downloading MLD pretrained model ===
if not exist "checkpoints" mkdir checkpoints
cd checkpoints

echo The pretrained models will be stored in the 'checkpoints' folder
gdown "https://drive.google.com/uc?id=1hplrnQwUK_cZFHirZIOuVP0RSyZEC1YM"
if %ERRORLEVEL% neq 0 ( echo ERROR: Failed to download MLD pretrained model & goto :error )
echo MLD pretrained model download done!

cd /d "%ROOT%"

REM ============================================================
REM 5. Download pretrained MotionGPT3 model
REM ============================================================
echo === Downloading pretrained MotionGPT3 model ===
if not exist "checkpoints" mkdir checkpoints
cd checkpoints

echo The pretrained model motiongpt3.ckpt will be stored in the 'checkpoints' folder
gdown "https://drive.google.com/uc?id=1Wvx5PGJjVKPRvjcl8firChw1UVjUj36l"
if %ERRORLEVEL% neq 0 ( echo ERROR: Failed to download MotionGPT3 model & goto :error )
echo MotionGPT3 pretrained model download done!

cd /d "%ROOT%"

REM ============================================================
REM 6. Download openai/whisper-large-v2
REM ============================================================
echo === Downloading openai/whisper-large-v2 ===
if not exist "deps" mkdir deps
cd deps

git lfs install
git clone https://huggingface.co/openai/whisper-large-v2
if %ERRORLEVEL% neq 0 ( echo ERROR: Failed to clone whisper-large-v2 model & goto :error )
echo whisper-large-v2 model clone done!

cd /d "%ROOT%"

echo.
echo === All downloads completed successfully! ===
goto :eof

:error
echo.
echo === Script stopped due to an error. ===
exit /b 1
