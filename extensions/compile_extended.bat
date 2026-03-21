@echo off
rem compile_extended.bat — compile the extended epithelial USERMAT.
rem
rem Patches the original usermat.F with the extended usermatps deck
rem (kappa0 + M_ij shape tensor + wound-healing gradient) and compiles.
rem The original usermat.F is backed up as usermat_base_backup.F before patching.
rem
rem Usage:
rem   compile_extended.bat
rem   compile_extended.bat --src "path\to\other\usermat.F"

call conda activate pymapdl_env
python extensions\compile_extended.py %*
