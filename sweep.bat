@echo off
REM ============================================================
REM  sweep.bat  --  Parameter sweep launcher for epithelial USERMAT
REM
REM  Activates the conda environment, optionally recompiles the
REM  Fortran USERMAT, then runs the K_mod x gamma0 sweep.
REM
REM  Usage examples
REM  --------------
REM    Default 7x7 grid (K_mod x gamma0), no recompile:
REM      sweep.bat
REM
REM    Custom parameter ranges:
REM      sweep.bat --k-vals 0.25 0.5 1.0 2.0 --g-vals 0.5 1.0 2.0
REM
REM    Recompile Fortran before sweep:
REM      sweep.bat --compile "D:\ANSYS Inc\v252\ansys\custom\user\winx64\usermat.F"
REM
REM    Full secondary sweep over A0 and Lambda0:
REM      sweep.bat --a0-vals 0.5 1.0 2.0 --lambda0-vals -0.1 0.0 0.1
REM
REM    Narrow shear-ratio window for stricter filter:
REM      sweep.bat --shear-lo 0.30 --shear-hi 0.50
REM
REM    All extra arguments are forwarded verbatim to run_sweep.py.
REM ============================================================

CALL conda activate pymapdl_env
IF ERRORLEVEL 1 (
    echo [ERROR] Failed to activate conda environment "pymapdl_env"
    exit /b 1
)

python run_sweep.py %*
